"""The MLX engine.

Covers models that MLX-LM lays out as token table, a list of layers, a final
norm and an output layer (the Qwen and Llama families among them). Anything
else is refused when it is loaded, not guessed at.

All MLX work happens on threads that this engine owns, and nothing of MLX
ever leaves this module. Chunks are grouped into lanes (``place``; a device
agent makes a lane of each slot). A lane is one thread doing one thing at a
time, and different lanes compute at the same time. A chunk may be in
several lanes: each job on it then belongs to the lane its work was started
in, so jobs of one model can compute side by side without sharing a pass.
Everything that touches what a chunk remembers about a job runs in that
job's lane, so within a lane nothing needs a lock. Loading and size questions run on one more thread; unloading,
and moving a chunk to another lane, wait until no lane is computing.

An MLX array that has not been computed yet can only be computed on the
thread that made it. So whatever a chunk remembers is computed before the
chunk changes lane.

Chunks of the same model share what they have in common. Loading layers 0 to
14 while layers 0 to 12 are loaded reads only the two that are new, and
unloading one chunk frees only what no other chunk still uses. That is what
lets a cut be moved while work is running.

Jobs writing on a chunk may share their passes (``generate(shared=True)``).
The engine then keeps one batched state for the jobs that wrote together
last time and changes it only when a job joins or leaves. A pass starts as
soon as every job of the previous pass has asked for its next token, or
after a short wait for those that have not; a job whose reader is slow
simply misses that pass. A job alone in a pass is computed exactly as an
unshared one.
"""

from __future__ import annotations

import gc
import threading
import time
from collections import Counter
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ..contract import Array, ChunkRef, JobState, LayerState, Output, Sampling
from ..engine import EngineError, by_a_temperature_alone
from .layout import pieces, same_weights


@dataclass
class _Model:
    """One set of weights, with a count of the loaded chunks using each piece.
    A piece is a layer number, or "table" (token table) or "scores" (final
    norm and output layer). Pieces nobody uses stay on disk."""

    model: Any
    tied: bool
    users: dict = field(default_factory=dict)  # piece -> number of loaded chunks using it

    def module(self, piece):
        inner = self.model.model
        if piece == "table":
            return [inner.embed_tokens]
        if piece == "scores":
            return [inner.norm] + ([self.model.lm_head] if not self.tied else [])
        return [inner.layers[piece]]

    def nbytes(self, piece) -> int:
        from mlx.utils import tree_flatten

        return sum(value.nbytes for m in self.module(piece) for _, value in tree_flatten(m.parameters()))


@dataclass
class _Chunk:
    source: _Model
    pieces: list
    layers: list
    first_layer: int
    reads_tokens: bool
    gives_scores: bool
    home: dict[str, str] = field(default_factory=dict)  # job -> the lane its work was last started in
    jobs: dict[str, list] = field(default_factory=dict)  # job -> one cache per layer, for jobs kept apart
    read: dict[str, int] = field(default_factory=dict)  # job -> tokens read so far
    together: list[str] = field(default_factory=list)  # jobs kept in one batched state, in row order
    batched: list = field(default_factory=list)  # that state: one batched cache per layer

    @property
    def model(self):
        return self.source.model

    @property
    def tied(self) -> bool:
        return self.source.tied


class _Gate:
    """Many lanes may compute at once, or one thing may have the engine to
    itself. Something waiting to have it to itself holds new lane work back,
    so a steady flow of passes cannot keep it waiting for ever."""

    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._computing, self._waiting, self._alone = 0, 0, False

    @contextmanager
    def computing(self):
        with self._changed:
            self._changed.wait_for(lambda: not self._alone and not self._waiting)
            self._computing += 1
        try:
            yield
        finally:
            with self._changed:
                self._computing -= 1
                self._changed.notify_all()

    @contextmanager
    def alone(self):
        with self._changed:
            self._waiting += 1
            self._changed.wait_for(lambda: not self._alone and not self._computing)
            self._waiting -= 1
            self._alone = True
        try:
            yield
        finally:
            with self._changed:
                self._alone = False
                self._changed.notify_all()


def _own_stream() -> None:
    """Give the calling thread an MLX stream of its own, for as long as it lives."""
    import mlx.core as mx

    threading.current_thread().mlx_stream = mx.stream(mx.new_thread_local_stream(mx.default_device()))
    threading.current_thread().mlx_stream.__enter__()


class MlxEngine:
    def __init__(self, gather_seconds: float = 0.002, stay_warm: float = 0.0) -> None:
        """``gather_seconds`` is the longest a shared pass waits for a job
        that took part in the previous one and has not asked again yet.

        ``stay_warm`` is for how many seconds after a computation ends the
        graphics chip is kept busy with a trifle while nothing else computes
        here. A chip left idle for some ten milliseconds was measured to
        compute the next thing at about half speed; work that comes in
        turns (checking another device's guesses, a line cut between
        devices) is idle that long between every two passes. It costs
        power, so it is off unless asked for."""
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-engine")  # loading and sizes
        self._lanes: dict[str, ThreadPoolExecutor] = {}  # lane name -> its one thread
        self._lanes_of: dict[ChunkRef, tuple[str, ...]] = {}  # chunks not named here are in the lane ""
        self._gate = _Gate()
        self.most_at_once = 0  # the most lanes ever computing at the same moment
        self._now_computing = 0
        self._chunks: dict[ChunkRef, _Chunk] = {}
        self._models: dict[tuple, _Model] = {}  # with at least one chunk loaded
        self._unread: dict[tuple, _Model] = {}  # opened to look at sizes, nothing read
        self._gather_seconds = gather_seconds
        self._stay_warm, self._last_work, self._closed = stay_warm, 0.0, threading.Event()
        self._asked = threading.Condition()  # guards the four below
        self._wants: dict[ChunkRef, dict[str, tuple[int, Sampling, Future]]] = {}  # next tokens asked for
        self._writing: dict[ChunkRef, set[str]] = {}  # jobs with shared writing open
        self._expected: dict[ChunkRef, set[str]] = {}  # jobs of the previous shared pass
        self._gathering: set[ChunkRef] = set()  # chunks with a shared pass already scheduled
        self.pass_sizes: Counter[int] = Counter()  # how many jobs each shared pass served -> passes
        if stay_warm > 0:  # last: the thread reads what was set up above
            threading.Thread(target=self._keep_warm, name="mlx-warm", daemon=True).start()

    def _keep_warm(self) -> None:
        import mlx.core as mx

        _own_stream()
        trifle = mx.random.normal((64, 64))
        while not self._closed.is_set():
            with self._asked:
                idle = self._now_computing == 0
            if idle and time.monotonic() - self._last_work < self._stay_warm:
                mx.eval(trifle @ trifle)  # without pause: a pause of a few milliseconds is enough for the chip to slow
            else:
                time.sleep(0.0005 if not idle else 0.02)

    def close(self) -> None:
        self._closed.set()
        self._worker.shutdown()
        for lane in self._lanes.values():
            lane.shutdown()

    def _on_worker(self, fn, *args, **kwargs):
        return self._worker.submit(fn, *args, **kwargs).result()

    def _alone(self, fn, *args):
        """Run on the loading thread while no lane is computing."""
        with self._gate.alone():
            return self._on_worker(fn, *args)

    def _lane(self, name: str) -> ThreadPoolExecutor:
        with self._asked:
            if name not in self._lanes:
                self._lanes[name] = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix=f"mlx-lane-{name}", initializer=_own_stream
                )
            return self._lanes[name]

    def _where(self, ref: ChunkRef, job: str | None) -> str:
        """The lane a job's work on a chunk belongs in: the one it was last
        started in while the chunk is still there, else the chunk's first."""
        lanes = self._lanes_of.get(ref, ("",))
        chunk = self._chunks.get(ref)
        home = chunk.home.get(job) if chunk is not None and job is not None else None
        return home if home in lanes else lanes[0]

    def _submit(self, ref: ChunkRef, job: str | None, fn, *args) -> Future:
        """Queue something in the lane of a job on a chunk. If that is another
        lane by the time its turn comes (the chunk was moved), it goes to
        the back of that one instead: what a chunk remembers about a job is
        only ever touched by the thread of the lane the job is in."""
        done: Future = Future()

        def task(queued_in: str) -> None:
            with self._gate.computing():
                now = self._where(ref, job)
                if now == queued_in:
                    with self._asked:
                        self._now_computing += 1
                        self.most_at_once = max(self.most_at_once, self._now_computing)
                    try:
                        done.set_result(fn(*args))
                    except BaseException as error:
                        done.set_exception(error)
                    finally:
                        with self._asked:
                            self._now_computing -= 1
                            self._last_work = time.monotonic()
                    return
            queue(now)

        def queue(lane: str) -> None:
            while True:
                try:
                    self._lane(lane).submit(task, lane)
                    return
                except RuntimeError:  # that lane was closed just now; it is opened again
                    lane = self._where(ref, job)

        queue(self._where(ref, job))
        return done

    def _in_lane(self, ref: ChunkRef, job: str | None, fn, *args):
        return self._submit(ref, job, fn, *args).result()

    def _start_in(self, ref: ChunkRef, job: str, lane: str | None) -> None:
        """Note the lane a job's work is being started in, if one was named."""
        chunk = self._chunks.get(ref)
        if lane is not None and chunk is not None and lane in self._lanes_of.get(ref, ()):
            chunk.home[job] = lane

    def place(
        self, lanes: Mapping[str, Collection[ChunkRef]], running: Mapping[tuple[ChunkRef, str], str] | None = None,
        rooms: Mapping[str, int] | None = None,  # (a job's memory grows here as it reads: nothing to set aside)
    ) -> None:
        """Say what may compute at the same time: work in different lanes.
        A chunk in several lanes lets its jobs compute side by side, each in
        the lane its work is started in. A chunk not named keeps the lanes
        it has. What a chunk remembers moves with it, also while work on it
        is waiting its turn; lanes left without a chunk are closed."""
        wanted: dict[ChunkRef, list[str]] = {}
        for lane, refs in lanes.items():
            for ref in refs:
                wanted.setdefault(ref, []).append(lane)
        moving = {ref: tuple(names) for ref, names in wanted.items() if self._lanes_of.get(ref, ("",)) != tuple(names)}
        homes = {
            (ref, job): lane for (ref, job), lane in (running or {}).items()
            if ref in self._chunks and self._chunks[ref].home.get(job) != lane
        }
        if moving or homes:
            # No lane is computing while the map changes, and nothing here waits
            # for a lane: what chunks remember is always left computed (see
            # ``_apart``), so another thread can take it up as it is.
            with self._gate.alone():
                self._lanes_of.update(moving)
                for (ref, job), lane in homes.items():
                    self._chunks[ref].home[job] = lane
        self._retire(keep=set(lanes))

    def _retire(self, keep: Collection[str] = ()) -> None:
        """Close lanes that no chunk is in."""
        in_use = {lane for ref in self._chunks for lane in self._lanes_of.get(ref, ("",))} | set(keep)
        with self._asked:
            closing = [self._lanes.pop(name) for name in list(self._lanes) if name not in in_use]
        for lane in closing:
            lane.shutdown()  # what is still queued there runs first, and moves itself on

    def _chunk(self, ref: ChunkRef) -> _Chunk:
        try:
            return self._chunks[ref]
        except KeyError:
            raise EngineError(f"chunk is not loaded: {ref}") from None

    # -- loading

    def load(self, ref: ChunkRef) -> int:
        """Returns the bytes this chunk added: what it shares with chunks
        already loaded costs nothing more."""
        return self._on_worker(self._load, ref)

    def _open(self, weights: str) -> _Model:
        from mlx_lm import load

        model, _ = load(weights, lazy=True)  # lazy: nothing is read until it is used
        inner = getattr(model, "model", None)
        if inner is None or not all(hasattr(inner, name) for name in ("layers", "embed_tokens", "norm")):
            raise EngineError(f"{weights}: not laid out as token table, layers, norm and output layer")
        return _Model(model, bool(getattr(model.args, "tie_word_embeddings", False)))

    def _load(self, ref: ChunkRef) -> int:
        import mlx.core as mx

        if ref in self._chunks:
            raise EngineError(f"chunk is already loaded: {ref}")
        key = same_weights(ref)
        source = self._source(ref)
        pieces = self._pieces(source, ref)
        self._unread.pop(key, None)
        part = ref.part
        last = part.first_layer + sum(1 for piece in pieces if isinstance(piece, int))
        added = 0
        for piece in pieces:
            if not source.users.get(piece):
                mx.eval([m.parameters() for m in source.module(piece)])
                added += source.nbytes(piece)
            source.users[piece] = source.users.get(piece, 0) + 1
        self._models[key] = source
        layers = [source.model.model.layers[n] for n in range(part.first_layer, last)]
        self._chunks[ref] = _Chunk(source, pieces, layers, part.first_layer, part.reads_tokens, part.gives_scores)
        return added

    def _source(self, ref: ChunkRef) -> _Model:
        """The model a chunk belongs to, opened without reading its weights if need be."""
        key = same_weights(ref)
        if ref.version != "base":
            # This engine does not train, so it never holds anything but what the files hold;
            # opening them under another version's name would pass them off as that version.
            raise EngineError(f"{ref.weights}: version {ref.version} is not held here; this engine holds the base version only")
        if key not in self._models and key not in self._unread:
            self._unread[key] = self._open(ref.weights)
        return self._models.get(key) or self._unread[key]

    @staticmethod
    def _pieces(source: _Model, ref: ChunkRef) -> list:
        return pieces(ref, len(source.model.model.layers), source.tied)

    def numerics(self, ref: ChunkRef) -> tuple[str, str]:
        """The precision is that of the weights as they were stored: this
        engine computes in whatever it loads."""
        import mlx.core as mx

        def stored() -> str:
            return str(self._source(ref).model.model.norm.weight.dtype).rsplit(".", 1)[-1]

        # What the graphics device is driven through is part of the name: the same library on another
        # kind of graphics device is other arithmetic.
        kind = str(mx.default_device()).lower().partition("(")[2].partition(",")[0] or "device"  # "Device(gpu, 0)"
        if kind == "gpu":
            kind = "metal" if mx.metal.is_available() else "gpu-not-metal"
        return f"mlx/{kind}", self._on_worker(stored)

    def bytes_together(self, refs) -> int:
        def total() -> int:
            wanted: dict[tuple, tuple[_Model, set]] = {}
            for ref in refs:
                source = self._source(ref)
                wanted.setdefault(same_weights(ref), (source, set()))[1].update(self._pieces(source, ref))
            return sum(source.nbytes(piece) for source, pieces in wanted.values() for piece in pieces)

        return self._on_worker(total)

    def unload(self, ref: ChunkRef) -> None:
        self._alone(self._unload, ref)
        self._lanes_of.pop(ref, None)
        self._retire()

    def _unload(self, ref: ChunkRef) -> None:
        import mlx.core as mx

        chunk = self._chunk(ref)
        del self._chunks[ref]
        source, key = chunk.source, same_weights(ref)
        freed = []
        for piece in chunk.pieces:
            source.users[piece] -= 1
            if not source.users[piece]:
                del source.users[piece]
                freed.append(piece)
        if not source.users:
            del self._models[key]
        elif freed:
            # Weights that were read stay in memory for as long as their
            # module exists, so start from a fresh, unread copy of the model
            # and carry over only the pieces still in use.
            fresh = self._open(ref.weights)
            for piece in source.users:
                if piece == "table":
                    fresh.model.model.embed_tokens = source.model.model.embed_tokens
                elif piece == "scores":
                    fresh.model.model.norm = source.model.model.norm
                    if not source.tied:
                        fresh.model.lm_head = source.model.lm_head
                else:
                    fresh.model.model.layers[piece] = source.model.model.layers[piece]
            source.model = fresh.model
        del chunk
        gc.collect()
        mx.clear_cache()

    def room_bytes(self) -> int | None:
        return None  # the machine's memory is shared with everything else on it: what the owner lends is the measure

    def used_bytes(self) -> int:
        """Memory held by model weights, counting what chunks share once."""

        def total() -> int:
            return sum(source.nbytes(piece) for source in self._models.values() for piece in source.users)

        return self._on_worker(total)

    # -- one pass

    def run(
        self,
        ref: ChunkRef,
        job: str,
        *,
        tokens: Sequence[int] | None = None,
        hidden: Array | None = None,
        rewind: int = 0,
        last: int = 1,
        sampling: Sampling = Sampling(),
        with_scores: bool = False,
        lane: str | None = None,
        allowed=None,
    ) -> Output:
        if allowed is not None:
            raise EngineError("this engine does not choose among allowed tokens: what it writes keeps to no form")
        if ref.part.gives_scores:  # (a part that hands its stream on chooses nothing, whatever is asked of the choice)
            by_a_temperature_alone(sampling)
        self._start_in(ref, job, lane)
        return self._in_lane(ref, job, self._run, ref, job, tokens, hidden, rewind, last, sampling, with_scores)

    def _caches(self, chunk: _Chunk, job: str) -> list:
        from mlx_lm.models.cache import KVCache

        self._apart(chunk, job)
        if job not in chunk.jobs:
            chunk.jobs[job] = [KVCache() for _ in chunk.layers]
            chunk.read[job] = 0
        return chunk.jobs[job]

    def _rewind(self, ref: ChunkRef, job: str, count: int) -> None:
        chunk = self._chunk(ref)
        caches = self._caches(chunk, job)
        if count > chunk.read[job]:
            raise EngineError(f"cannot take back {count} tokens of {job}: only {chunk.read[job]} were read")
        for cache in caches:
            cache.trim(count)
        chunk.read[job] -= count

    def _run(self, ref, job, tokens, hidden, rewind, last, sampling, with_scores) -> Output:
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask

        chunk = self._chunk(ref)
        if (tokens is None) == (hidden is None):
            raise EngineError("pass either tokens or a hidden state")
        if (tokens is not None) != chunk.reads_tokens:
            raise EngineError("this chunk reads " + ("tokens" if chunk.reads_tokens else "a hidden state"))
        self._rewind(ref, job, rewind)
        caches = self._caches(chunk, job)
        inner = chunk.model.model
        if tokens is not None:
            h = inner.embed_tokens(mx.array(list(tokens))[None])
        else:
            h = _from_array(hidden)
        length = h.shape[1]
        if caches:
            mask = create_attention_mask(h, caches[0])
            for layer, cache in zip(chunk.layers, caches):
                h = layer(h, mask, cache)
        chunk.read[job] += length
        if not chunk.gives_scores:
            mx.eval(h, [c.state for c in caches])
            return Output(hidden=_to_array(h), read=chunk.read[job])
        if not 1 <= last <= length:
            raise EngineError(f"asked for the last {last} positions of a pass over {length}")
        # Scores for every position, then the ones asked for: computing only
        # the last positions gives slightly different numbers.
        x = inner.norm(h)
        logits = (inner.embed_tokens.as_linear(x) if chunk.tied else chunk.model.lm_head(x))[0, -last:]
        if sampling.temperature > 0:
            first = chunk.read[job] - last
            chosen = [
                mx.random.categorical(logits[i] / sampling.temperature, key=_key(sampling.seed, first + i))
                for i in range(last)
            ]
            chosen = mx.stack(chosen)
        else:
            chosen = mx.argmax(logits, axis=-1)
        mx.eval(chosen, logits, [c.state for c in caches])
        scores = _to_array(logits.astype(mx.float32)) if with_scores else None
        return Output(tokens=tuple(int(t) for t in chosen.tolist()), scores=scores, read=chunk.read[job])

    def generate(
        self, ref: ChunkRef, job: str, tokens: Sequence[int], max_tokens: int, sampling: Sampling = Sampling(),
        stop=(), shared: bool = False, lane: str | None = None,
    ) -> Iterator[int]:
        """The token written last has not been read back yet: a caller that
        continues the job elsewhere passes it on along with the state."""
        if max_tokens < 1:
            return
        self._start_in(ref, job, lane)
        # The prompt is read in a pass of its own, shared or not.
        token = self.run(ref, job, tokens=list(tokens), sampling=sampling).tokens[0]
        yield token
        if shared:
            with self._asked:
                self._writing.setdefault(ref, set()).add(job)
        try:
            for _ in range(max_tokens - 1):
                if token in stop:
                    return
                if shared:
                    token = self._ask(ref, job, token, sampling)
                else:
                    token = self.run(ref, job, tokens=[token], sampling=sampling).tokens[0]
                yield token
        finally:
            if shared:
                with self._asked:
                    self._writing[ref].discard(job)
                    self._asked.notify_all()  # a pass waiting for this job need not wait any more

    # -- passes shared by several jobs

    def _ask(self, ref: ChunkRef, job: str, token: int, sampling: Sampling) -> int:
        """The job's next token, from a pass it may share with others."""
        answer: Future = Future()
        with self._asked:
            self._wants.setdefault(ref, {})[job] = (token, sampling, answer)
            self._asked.notify_all()
            if ref not in self._gathering:
                self._gathering.add(ref)
                self._submit(ref, None, self._shared_pass, ref)
        return answer.result()

    def _shared_pass(self, ref: ChunkRef) -> None:
        """One pass for every job that has asked by the time it starts."""
        with self._asked:
            wants = self._wants[ref]
            # Jobs of the previous pass ask again as soon as their reader has
            # taken the token; starting before they do would split the batch.
            self._asked.wait_for(
                lambda: (self._expected.get(ref, set()) & self._writing.get(ref, set())) <= wants.keys(),
                self._gather_seconds,
            )
            self._wants[ref] = {}
            self._gathering.discard(ref)
            self._expected[ref] = set(wants)
        # A job this chunk no longer remembers fails by itself, not the pass.
        known = self._chunks[ref].read if ref in self._chunks else {}
        for job in [job for job in wants if not known.get(job)]:
            wants.pop(job)[2].set_exception(EngineError(f"nothing remembered for {job}"))
        if not wants:
            return
        try:
            chosen = self._write_together(ref, {job: (token, sampling) for job, (token, sampling, _) in wants.items()})
        except BaseException as error:
            for _, _, answer in wants.values():
                answer.set_exception(error)
            return
        self.pass_sizes[len(wants)] += 1
        for job, (_, _, answer) in wants.items():
            answer.set_result(chosen[job])

    def _apart(self, chunk: _Chunk, job: str, keep: bool = True) -> None:
        """Take a job out of the batched state, back into a state of its own
        (or nowhere, when it is being forgotten)."""
        import mlx.core as mx

        if job not in chunk.together:
            return
        row = chunk.together.index(job)
        if keep:
            chunk.jobs[job] = [cache.extract(row) for cache in chunk.batched]
            mx.eval([c.state for c in chunk.jobs[job]])
        chunk.together.pop(row)
        if not chunk.together:
            chunk.batched = []
            return
        rest = mx.array([i for i in range(len(chunk.together) + 1) if i != row])
        for cache in chunk.batched:
            cache.filter(rest)
        # Left computed: an array not yet computed can only be computed on this thread,
        # and the chunk may be in another lane by the time it is needed.
        mx.eval([cache.state for cache in chunk.batched])

    def _join(self, chunk: _Chunk, jobs: list[str]) -> None:
        """Put jobs that are apart into the batched state."""
        from mlx_lm.models.cache import BatchKVCache

        if not jobs:
            return
        new = [BatchKVCache.merge([chunk.jobs[job][n] for job in jobs]) for n in range(len(chunk.layers))]
        if chunk.together:
            for cache, more in zip(chunk.batched, new):
                cache.extend(more)
        else:
            chunk.batched = new
        chunk.together += jobs
        for job in jobs:
            del chunk.jobs[job]

    def _write_together(self, ref: ChunkRef, wants: dict[str, tuple[int, Sampling]]) -> dict[str, int]:
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask

        chunk = self._chunk(ref)
        if len(wants) == 1:
            ((job, (token, sampling)),) = wants.items()
            return {job: self._run(ref, job, [token], None, 0, 1, sampling, False).tokens[0]}
        if not (chunk.reads_tokens and chunk.gives_scores):
            raise EngineError("writing needs a chunk that is a whole model")
        for job in [j for j in chunk.together if j not in wants]:
            self._apart(chunk, job)
        self._join(chunk, [job for job in wants if job not in chunk.together])
        rows = chunk.together
        inner = chunk.model.model
        h = inner.embed_tokens(mx.array([[wants[job][0]] for job in rows]))
        mask = create_attention_mask(h, chunk.batched[0])
        for layer, cache in zip(chunk.layers, chunk.batched):
            h = layer(h, mask, cache)
        x = inner.norm(h)
        logits = (inner.embed_tokens.as_linear(x) if chunk.tied else chunk.model.lm_head(x))[:, -1]
        chosen = []
        for row, job in enumerate(rows):
            sampling = wants[job][1]
            if sampling.temperature > 0:
                chosen.append(
                    mx.random.categorical(logits[row] / sampling.temperature, key=_key(sampling.seed, chunk.read[job]))
                )
            else:
                chosen.append(mx.argmax(logits[row], axis=-1))
        chosen = mx.stack(chosen)
        mx.eval(chosen, [c.state for c in chunk.batched])
        for job in rows:
            chunk.read[job] += 1
        return dict(zip(rows, (int(t) for t in chosen.tolist())))

    # -- what a chunk remembers

    def rewind(self, ref: ChunkRef, job: str, tokens: int) -> None:
        self._in_lane(ref, job, self._rewind, ref, job, tokens)

    def given_back(self, ref: ChunkRef) -> int | None:
        return None  # every position's memory is its own

    def positions(self, ref: ChunkRef) -> int | None:
        return None  # what a job remembers grows as it reads: no table of positions fixes how far

    def reads_in_pieces(self, ref: ChunkRef) -> bool:
        return False  # floating point: the shape of a pass can change the last bits of a score

    def scored_tokens(self, ref: ChunkRef) -> int | None:
        return None  # (it chooses among no allowed tokens: nobody makes it a set)

    def table_before(self, ref: ChunkRef) -> int | None:
        return None  # no model this engine computes reads a table by its tokens

    def computes_table(self, ref: ChunkRef) -> bool:
        return False

    def tokens_read(self, ref: ChunkRef, job: str) -> int:
        # In the chunk's lane, behind whatever is queued there: a caller checking a position
        # must see the passes that were accepted before it asked.
        return self._in_lane(ref, job, lambda: self._chunk(ref).read.get(job, 0))

    def export_state(self, ref: ChunkRef, job: str) -> JobState:
        return self._in_lane(ref, job, self._export, ref, job)

    def _export(self, ref: ChunkRef, job: str) -> JobState:

        chunk = self._chunk(ref)
        self._apart(chunk, job)
        if job not in chunk.jobs:
            raise EngineError(f"nothing remembered for {job}")
        layers = {}
        for number, cache in enumerate(chunk.jobs[job], start=chunk.first_layer):
            keys, values = cache.keys[..., : cache.offset, :], cache.values[..., : cache.offset, :]
            layers[number] = LayerState(_to_array(keys), _to_array(values))
        return JobState(chunk.read[job], layers, ref.weights, ref.quantization, ref.compute_dtype, ref.version)

    def import_state(self, ref: ChunkRef, job: str, state: JobState) -> None:
        self._in_lane(ref, job, self._import, ref, job, state)

    def _import(self, ref: ChunkRef, job: str, state: JobState) -> None:
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache

        chunk = self._chunk(ref)
        self._apart(chunk, job, keep=False)
        if not state.same_model_as(ref):
            raise EngineError(f"state for {job} comes from a different model chunk")
        numbers = range(chunk.first_layer, chunk.first_layer + len(chunk.layers))
        missing = [n for n in numbers if n not in state.layers]
        if missing:
            raise EngineError(f"state for {job} lacks layers {missing}")
        if any(state.layers[n].keys.shape[2] != state.tokens_read for n in numbers):
            raise EngineError(f"state for {job} does not hold {state.tokens_read} tokens in every layer")
        caches = []
        for number in numbers:
            layer, cache = state.layers[number], KVCache()
            cache.keys, cache.values = _from_array(layer.keys), _from_array(layer.values)
            cache.offset = state.tokens_read
            caches.append(cache)
        mx.eval([cache.state for cache in caches])
        chunk.jobs[job], chunk.read[job] = caches, state.tokens_read

    def fork(self, ref: ChunkRef, job: str, as_job: str, upto: int | None = None) -> None:
        if job == as_job:
            raise EngineError(f"{job} cannot be forked into itself")
        state = self.export_state(ref, job)  # what it remembers, copied here: nothing crosses to another device
        if upto is not None and not 0 <= upto <= state.tokens_read:
            raise EngineError(f"{job} has read {state.tokens_read} tokens: it cannot be forked as it stood after {upto}")
        self.import_state(ref, as_job, state)
        if upto is not None and upto < state.tokens_read:
            try:
                self.rewind(ref, as_job, state.tokens_read - upto)
            except Exception:
                self.drop(ref, as_job)  # (it could not be taken back that far: no job is left that has read more than was asked)
                raise

    def drop(self, ref: ChunkRef, job: str) -> None:
        def forget() -> None:
            chunk = self._chunk(ref)
            self._apart(chunk, job, keep=False)
            chunk.jobs.pop(job, None)
            chunk.read.pop(job, None)

        self._in_lane(ref, job, forget)
        if ref in self._chunks:
            self._chunks[ref].home.pop(job, None)

    def take_back_bytes(self, ref: ChunkRef, job: str) -> int:
        return 0  # every position's memory is its own: giving one back is forgetting it

    def job_bytes(self, ref: ChunkRef, job: str) -> int:
        def measure() -> int:
            chunk = self._chunk(ref)
            if job in chunk.together:
                # Its share of the batched state, by tokens read; looking must not take the batch apart.
                share = chunk.read[job] / sum(chunk.read[j] for j in chunk.together)
                return int(share * sum(cache.nbytes for cache in chunk.batched))
            return sum(cache.nbytes for cache in chunk.jobs.get(job, ()))

        # Sizes are known without computing anything, so this does not queue behind a pass
        # (a device reports them while holding its own bookkeeping).
        try:
            return measure()
        except RuntimeError:  # the lane changed the job's state while we looked
            return self._in_lane(ref, job, measure)

    def active_memory(self) -> int:
        """Bytes MLX holds right now, for checking that unloading frees memory."""
        import mlx.core as mx

        return self._on_worker(mx.get_active_memory)


def _to_array(values) -> Array:
    """An MLX array as bytes. numpy has no 16-bit brain float, so that type
    crosses as its raw bits under its own name."""
    import mlx.core as mx
    import numpy as np

    if values.dtype == mx.bfloat16:
        return Array(tuple(values.shape), "bfloat16", np.array(values.view(mx.uint16)).tobytes())
    plain = np.array(values)
    return Array(tuple(plain.shape), str(plain.dtype), plain.tobytes())


def _from_array(array: Array):
    import mlx.core as mx
    import numpy as np

    if array.dtype == "bfloat16":
        return mx.array(np.frombuffer(array.data, dtype=np.uint16).reshape(array.shape)).view(mx.bfloat16)
    return mx.array(np.frombuffer(array.data, dtype=array.dtype).reshape(array.shape))


def _key(seed: int, position: int):
    """A random key that depends only on the seed and the position in the
    text, so a token is chosen the same way whatever else is being computed
    in the same pass."""
    import mlx.core as mx

    return mx.random.key((seed * 1_000_003 + position) % (2**63))
