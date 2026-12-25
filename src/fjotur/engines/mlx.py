"""The MLX engine.

Covers models that MLX-LM lays out as token table, a list of layers, a final
norm and an output layer (the Qwen and Llama families among them), whether
that is the whole of what it loads or the text model of a family that reads
pictures too. Anything else is refused when it is loaded, not guessed at: so is
a family laid out so that does more to the stream than its layers do, before
the first, after the last or to the scores (Gemma scales a token's numbers,
Muse Glimmer normalises them), or whose layers look back over a window.

What a job remembers of a layer is what the library keeps for that layer.
Of a layer that looks back those are the keys and values of each position,
and such a job can be taken back, handed over and written with others in
one pass. A layer that keeps a state as it stands (Qwen3.5's linear
attention) has nothing to cut back to: a job on a chunk with such a layer
reads on or is forgotten whole (``CannotTakeBack`` for anything between),
and writes in passes of its own. It is handed over and forked as it stands
(``contract.MatrixState``, in this library's own layout: only this engine
takes it), not as it stood some tokens ago.

Tokens may be chosen among allowed ones (``run``'s ``allowed``): the scores
of the others are left out before the choice, which is otherwise made as
without (the best, the first of equals; or drawn by the seed and position).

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
last time and changes it only when a job joins or leaves. Which jobs a pass
serves is ``gathering.Gathering``'s to say: those of the previous pass that
ask again in time, and whoever else has asked; a job whose reader is slow
simply misses that pass. A job alone in a pass is computed exactly as an
unshared one.
"""

from __future__ import annotations

import gc
import threading
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from ..contract import Allowed, Array, ChunkRef, JobState, LayerState, MatrixState, Output, Sampling
from ..engine import CannotTakeBack, EngineError, allowed_fit, by_a_temperature_alone, last_fits, read_fits, taken_back_fits, tokens_fit
from .gathering import Gathering
from .layout import pieces, same_weights


@dataclass
class _Model:
    """One set of weights, with a count of the loaded chunks using each piece.
    A piece is a layer number, or "table" (token table) or "scores" (final
    norm and output layer). Pieces nobody uses stay on disk.

    ``text``: of what the library loaded, the model that reads and writes
    text: all of it, but for a family that reads pictures too and keeps its
    text model apart."""

    text: Any
    users: dict = field(default_factory=dict)  # piece -> number of loaded chunks using it

    @property
    def inner(self):
        """The token table, the layers and the final norm."""
        return self.text.model

    @property
    def tied(self) -> bool:
        """Whether the token table, used the other way round, is what gives the scores."""
        return bool(getattr(self.text.args, "tie_word_embeddings", False))

    def scores(self, x):
        return self.inner.embed_tokens.as_linear(x) if self.tied else self.text.lm_head(x)

    def scored(self) -> int:
        """How many tokens are given a score."""
        return int((self.inner.embed_tokens if self.tied else self.text.lm_head).weight.shape[0])

    def tokens(self) -> int:
        """How many tokens the token table has a row for: the table's own rows, whatever the model's settings say."""
        return int(self.inner.embed_tokens.weight.shape[0])

    def memory(self) -> list:
        """A job's memory of every layer, empty, as the library makes it for this family."""
        from mlx_lm.models.cache import KVCache

        made = getattr(self.text, "make_cache", None)
        return made() if made is not None else [KVCache() for _ in self.inner.layers]

    def module(self, piece):
        inner = self.inner
        if piece == "table":
            return [inner.embed_tokens]
        if piece == "scores":
            return [inner.norm] + ([self.text.lm_head] if not self.tied else [])
        return [inner.layers[piece]]

    def nbytes(self, piece) -> int:
        from mlx.utils import tree_flatten

        return sum(value.nbytes for m in self.module(piece) for _, value in tree_flatten(m.parameters()))


class _Passing:
    """Stands where a layer stands and lets the stream through unchanged, keeping what came (``seen``); asked for
    anything else, it is the layer."""

    def __init__(self, layer, seen: list) -> None:
        self._layer, self._seen = layer, seen

    def __call__(self, h, *_, **__):
        self._seen.append(h)
        return h

    def __getattr__(self, name):
        return getattr(self._layer, name)


class _Given:
    """Stands where the token table and the output layer stand: every token is the numbers given, and what is scored
    comes back as it came."""

    def __init__(self, h) -> None:
        self._h = h

    def __call__(self, x):
        return self._h if x.ndim == 2 else x

    def as_linear(self, x):
        return x


def _does_more(model: _Model) -> str | None:
    """What the library does with this family that this engine does not, or None. Found by taking the library's own
    way from tokens to scores with nothing in it but the final norm: what reaches the layers is then what the table
    gave, and what comes out that norm of it, or the family has a step of its own. (Both are looked at: a norm gives
    the same for a stream made larger.) No layer and no table is read for it."""
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache

    other = sorted({type(kept).__name__ for kept in model.memory() if type(kept) not in (KVCache, ArraysCache)})
    if other:
        return f"its layers remember in a way not kept here ({', '.join(other)})"
    text, inner, head = model.text, model.inner, None if model.tied else model.text.lm_head
    layers, table, width = inner.layers, inner.embed_tokens, inner.norm.weight.shape[-1]
    h, seen = mx.random.normal((1, 3, width), key=mx.random.key(0)), []
    try:
        inner.layers, inner.embed_tokens = [_Passing(layer, seen) for layer in layers], _Given(h)
        if head is not None:
            text.lm_head = _Given(h)
        scored = text(mx.array([[0, 1, 2]]))
        same = all(got.shape == want.shape and mx.allclose(got.astype(mx.float32), want.astype(mx.float32), rtol=1e-3, atol=1e-5).item()
                   for got, want in ((seen[0], h), (seen[-1], h), (scored, inner.norm(h))))
    except Exception as error:  # whatever it is, it is not the way this engine takes
        return f"its own way from tokens to scores could not be followed ({type(error).__name__}: {error})"
    finally:
        inner.layers, inner.embed_tokens = layers, table
        if head is not None:
            text.lm_head = head
    return None if same else "it does more with a token's numbers or with the scores than its layers and its norm do"


@dataclass
class _Chunk:
    source: _Model
    pieces: list
    layers: list
    first_layer: int
    reads_tokens: bool
    gives_scores: bool
    stands: bool  # a layer keeps a state as it stands: a job reads on or is forgotten, and is alone in its passes
    home: dict[str, str] = field(default_factory=dict)  # job -> the lane its work was last started in
    jobs: dict[str, list] = field(default_factory=dict)  # job -> one cache per layer, for jobs kept apart
    read: dict[str, int] = field(default_factory=dict)  # job -> tokens read so far
    together: list[str] = field(default_factory=list)  # jobs kept in one batched state, in row order
    batched: list = field(default_factory=list)  # that state: one batched cache per layer
    kept_as: list | None = None  # what a job's memory of each layer is handed over as (``_kept_as``), once it was asked

    def memory(self) -> list:
        """A job's memory of this chunk's layers, empty."""
        return self.source.memory()[self.first_layer:self.first_layer + len(self.layers)]


# How a state that stands is handed over (``contract.MatrixState``): the library's two arrays of such a layer as they
# are, the state as ``matrix`` and what its short convolution read last as ``last``; how much of the matrix counts
# and how coarse it stands are no part of floating point, and are empty.
STANDS = "mlx_lm ArraysCache: last = the convolution's, matrix = the state"
_NOTHING = Array((0,), "uint8", b"")


def _through(layers, caches, h):
    """The stream through layers, each with a job's memory of it. A layer that looks back is told which
    positions each one may look at, a layer that keeps a state as it stands which positions are there at all:
    the library's two masks, each made once, for the first layer of its kind."""
    from mlx_lm.models.base import create_attention_mask, create_ssm_mask

    masks: dict = {}
    for layer, cache in zip(layers, caches):
        stands = bool(getattr(layer, "is_linear", False))
        if stands not in masks:
            masks[stands] = create_ssm_mask(h, cache) if stands else create_attention_mask(h, cache)
        h = layer(h, masks[stands], cache)
    return h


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
    """Give the calling thread an MLX stream of its own, for as long as it lives.

    Set as the thread's stream, with nothing kept that puts another back: a stream entered as a context and never
    left stayed behind when the thread ended, and MLX, freeing it, puts back the stream it replaced on the thread
    it takes for the one that entered it, which it tells by the thread's id. The system gives that id to a later
    thread: one on which a closed engine happened to be freed was given a stream it has not, and could compute
    nothing from then on. (A stream made for one thread only cannot be set so, MLX 0.32 takes a plain one alone;
    setting it leaves every other thread's stream as it was. MLX gives no stream back when its thread ends,
    either way: a thread costs one for good, where entering a context cost two. A lane left without a chunk is
    closed and its thread with it, so a model unloaded and loaded again in one process costs one more each time:
    about 0.08 MiB of the process, and 3,000 of them one after another computed as the first did.)"""
    import mlx.core as mx

    mx.set_default_stream(mx.new_stream(mx.default_device()))


def _cache_limit(most: int) -> int:
    """Set the most memory MLX keeps for handing out again; what it was before."""
    import mlx.core as mx

    return mx.set_cache_limit(most)


class MlxEngine:
    chooses_within = True  # ``run`` takes ``allowed`` and chooses among those tokens

    def __init__(self, gather_seconds: float = 0.002, stay_warm: float = 0.0, cache_bytes: int | None = 1 << 30) -> None:
        """``gather_seconds``: a shared pass waits for the jobs of the previous
        one for as long as they keep asking, until none has asked for so long
        (``Gathering``).

        ``cache_bytes``: the most memory MLX keeps, of what it has stopped
        using, to hand out again without asking the system. Left to itself
        it keeps all of it: a job's arrays grow with every token, each a
        size no later one asks for, so what is kept grew by 0.2 GiB a
        conversation on a 1.5B model while what was in use stayed the
        same, and none came back before the model was unloaded. With 1 GiB
        or a quarter of one, writing was as fast (66 to 68 tokens a
        second either way). It is one number for the whole process, put
        back when the engine is closed; None leaves it as it is.

        ``stay_warm`` is for how many seconds after a computation ends the
        graphics chip is kept busy with a trifle while nothing else computes
        here. A chip left idle for some ten milliseconds was measured to
        compute the next thing at about half speed; work that comes in
        turns (checking another device's guesses, a line cut between
        devices) is idle that long between every two passes. It costs
        power, so it is off unless asked for."""
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-engine")  # loading and sizes
        self._cache_before = None if cache_bytes is None else self._worker.submit(_cache_limit, cache_bytes).result()
        self._lanes: dict[str, ThreadPoolExecutor] = {}  # lane name -> its one thread
        self._lanes_of: dict[ChunkRef, tuple[str, ...]] = {}  # chunks not named here are in the lane ""
        self._gate = _Gate()
        self.most_at_once = 0  # the most lanes ever computing at the same moment
        self._now_computing = 0
        self._chunks: dict[ChunkRef, _Chunk] = {}
        self._models: dict[tuple, _Model] = {}  # with at least one chunk loaded
        self._unread: dict[tuple, _Model] = {}  # opened to look at sizes, nothing read
        self._stay_warm, self._last_work, self._closed = stay_warm, 0.0, threading.Event()
        self._lock = threading.RLock()  # guards the lanes and the count of those computing
        # which jobs share a pass; the pass, and its wait for them, in the chunk's lane
        self._shared = Gathering(self._written_together, gather_seconds, carry=lambda ref, a_pass: self._submit(ref, None, a_pass))
        self.pass_sizes = self._shared.pass_sizes  # how many jobs each shared pass served -> passes
        if stay_warm > 0:  # last: the thread reads what was set up above
            threading.Thread(target=self._keep_warm, name="mlx-warm", daemon=True).start()

    def _keep_warm(self) -> None:
        import mlx.core as mx

        _own_stream()
        trifle = mx.random.normal((64, 64))
        while not self._closed.is_set():
            with self._lock:
                idle = self._now_computing == 0
            if idle and time.monotonic() - self._last_work < self._stay_warm:
                mx.eval(trifle @ trifle)  # without pause: a pause of a few milliseconds is enough for the chip to slow
            else:
                time.sleep(0.0005 if not idle else 0.02)

    def close(self) -> None:
        self._closed.set()
        if self._cache_before is not None:
            self._worker.submit(_cache_limit, self._cache_before).result()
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
        with self._lock:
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
                    with self._lock:
                        self._now_computing += 1
                        self.most_at_once = max(self.most_at_once, self._now_computing)
                    try:
                        done.set_result(fn(*args))
                    except BaseException as error:
                        done.set_exception(error)
                    finally:
                        with self._lock:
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
        with self._lock:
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

    def _open(self, weights: str, dtype: str = "") -> _Model:
        """``dtype``: the floating-point numbers to compute in ("float32"); none said: as the files hold them."""
        import mlx.core as mx
        from mlx_lm import load

        model, _ = load(weights, lazy=True)  # lazy: nothing is read until it is used
        text = getattr(model, "language_model", model)  # (a family that reads pictures too keeps its text model apart)
        inner = getattr(text, "model", None)
        tied = bool(getattr(getattr(text, "args", None), "tie_word_embeddings", False))
        if inner is None or not all(hasattr(inner, name) for name in ("layers", "embed_tokens", "norm")) or not (tied or hasattr(text, "lm_head")):
            raise EngineError(f"{weights}: not laid out as token table, layers, norm and output layer")
        if dtype:
            kind = getattr(mx, dtype, None)
            if not isinstance(kind, mx.Dtype) or not mx.issubdtype(kind, mx.floating):
                raise EngineError(f"{weights}: asked to be computed in {dtype!r}, which is no kind of floating-point number here")
            text.set_dtype(kind)  # (still unread: each number is turned as it is read)
        opened = _Model(text)
        more = _does_more(opened)
        if more:
            raise EngineError(f"{weights}: not computed by this engine: {more}")
        return opened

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
        layers = [source.inner.layers[n] for n in range(part.first_layer, last)]
        stands = any(not cache.is_trimmable() for cache in source.memory()[part.first_layer:last])
        self._chunks[ref] = _Chunk(source, pieces, layers, part.first_layer, part.reads_tokens, part.gives_scores, stands)
        return added

    def _source(self, ref: ChunkRef) -> _Model:
        """The model a chunk belongs to, opened without reading its weights if need be."""
        key = same_weights(ref)
        if ref.version != "base":
            # This engine does not train, so it never holds anything but what the files hold;
            # opening them under another version's name would pass them off as that version.
            raise EngineError(f"{ref.weights}: version {ref.version} is not held here; this engine holds the base version only")
        if key not in self._models and key not in self._unread:
            self._unread[key] = self._open(ref.weights, ref.compute_dtype)
        return self._models.get(key) or self._unread[key]

    @staticmethod
    def _pieces(source: _Model, ref: ChunkRef) -> list:
        return pieces(ref, len(source.inner.layers), source.tied)

    def numerics(self, ref: ChunkRef) -> tuple[str, str]:
        """The precision is that of the weights as they were stored, unless the
        chunk says another (``compute_dtype``): this engine computes in whatever
        its weights are in."""
        import mlx.core as mx

        def stored() -> str:
            return str(self._source(ref).inner.norm.weight.dtype).rsplit(".", 1)[-1]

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
            fresh = self._open(ref.weights, ref.compute_dtype)
            for piece in source.users:
                if piece == "table":
                    fresh.inner.embed_tokens = source.inner.embed_tokens
                elif piece == "scores":
                    fresh.inner.norm = source.inner.norm
                    if not source.tied:
                        fresh.text.lm_head = source.text.lm_head
                else:
                    fresh.inner.layers[piece] = source.inner.layers[piece]
            source.text = fresh.text
        del chunk
        gc.collect()
        mx.clear_cache()

    def room_bytes(self) -> int | None:
        return None  # the machine's memory is shared with everything else on it: what the owner lends is the measure

    def room_by_length(self) -> dict | None:
        return None  # as ``room_bytes``: what the owner lends is the measure

    def job_holds_by_layer(self, ref: ChunkRef) -> dict | None:
        return None  # not said by the layer here: what was measured of the layers is the measure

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
        allowed: Allowed | None = None,
    ) -> Output:
        if ref.part.gives_scores:  # (a part that hands its stream on chooses nothing, whatever is asked of the choice)
            by_a_temperature_alone(sampling)
        self._start_in(ref, job, lane)
        return self._in_lane(ref, job, self._run, ref, job, tokens, hidden, rewind, last, sampling, with_scores, allowed)

    def _caches(self, chunk: _Chunk, job: str) -> list:
        self._apart(chunk, job)
        if job not in chunk.jobs:
            chunk.jobs[job] = chunk.memory()
            chunk.read[job] = 0
        return chunk.jobs[job]

    def _rewind(self, ref: ChunkRef, job: str, count: int) -> None:
        chunk = self._chunk(ref)
        caches = self._caches(chunk, job)
        taken_back_fits(count, chunk.read[job], job)
        if not count:
            return
        if chunk.stands:
            if count < chunk.read[job]:
                raise CannotTakeBack(f"cannot take back {count} of the {chunk.read[job]} tokens {job} has read: a layer of it keeps "
                                     "a state as it stands, not as it stood at each token (all of them can be taken back)")
            chunk.jobs[job] = chunk.memory()
        else:
            for cache in caches:
                cache.trim(count)
        chunk.read[job] -= count

    @staticmethod
    def _among(chunk: _Chunk, allowed: Allowed | None, last: int) -> list | None:
        """For each of a pass's last positions the tokens it may be chosen among (one truth to a token the model
        scores), or None for any; None where the pass was given no sets."""
        import mlx.core as mx
        import numpy as np

        from .whole.chance import allowed_tokens

        if allowed is None:
            return None
        allowed_fit(allowed, last, chunk.gives_scores)
        scored, sets = chunk.source.scored(), []
        try:
            for mask in allowed.masks:
                row = np.zeros(scored, dtype=bool)
                row[allowed_tokens(mask.data, scored)] = True
                sets.append(mx.array(row))
        except ValueError as error:
            raise EngineError(str(error)) from None
        return [None if which is None else sets[which] for which in allowed.at]

    def _run(self, ref, job, tokens, hidden, rewind, last, sampling, with_scores, allowed=None) -> Output:
        import mlx.core as mx

        chunk = self._chunk(ref)
        if (tokens is None) == (hidden is None):
            raise EngineError("pass either tokens or a hidden state")
        if (tokens is not None) != chunk.reads_tokens:
            raise EngineError("this chunk reads " + ("tokens" if chunk.reads_tokens else "a hidden state"))
        among = self._among(chunk, allowed, last)  # (refused here, where they do not fit: before anything of the job is touched)
        if tokens is not None:  # (the library takes a row past the table's end without a word)
            tokens = list(tokens)
            tokens_fit(tokens, chunk.source.tokens())
            length = len(tokens)
        else:  # (... and computes on whatever it is given: more jobs' streams than one, or whole numbers)
            norm = chunk.source.inner.norm.weight  # (the stream is as wide as the last norm, and of its kind of number)
            wide, kind = norm.shape[-1], str(norm.dtype).rsplit(".", 1)[-1]
            if not isinstance(hidden, Array) or len(hidden.shape) != 3 or hidden.shape[0] != 1 or hidden.shape[2] != wide or hidden.dtype != kind:
                raise EngineError(f"a hidden state of {getattr(hidden, 'shape', None)} in {getattr(hidden, 'dtype', None)}, "
                                  f"where this chunk reads (1, positions, {wide}) in {kind}")
            length = hidden.shape[1]
        if length < 1:  # (said before anything is taken back: of no positions there is nothing to compute)
            raise EngineError("a pass needs at least one position")
        if chunk.gives_scores:
            last_fits(last, length)
        self._rewind(ref, job, rewind)
        caches = self._caches(chunk, job)
        inner = chunk.source.inner
        if tokens is not None:
            h = inner.embed_tokens(mx.array(tokens)[None])
        else:
            h = _from_array(hidden)
        h = _through(chunk.layers, caches, h)
        chunk.read[job] += length
        if not chunk.gives_scores:
            mx.eval(h, [c.state for c in caches])
            return Output(hidden=_to_array(h), read=chunk.read[job])
        # Scores for every position, then the ones asked for: computing only
        # the last positions gives slightly different numbers.
        logits = chunk.source.scores(inner.norm(h))[0, -last:]
        among_these = logits  # the scores a token is chosen by: those of the tokens a position's set leaves out are no score at all
        if among is not None:
            none = mx.array(-float("inf"), dtype=logits.dtype)
            among_these = mx.stack([logits[i] if among[i] is None else mx.where(among[i], logits[i], none) for i in range(last)])
        if sampling.temperature > 0:
            first = chunk.read[job] - last
            chosen = [
                mx.random.categorical(among_these[i] / sampling.temperature, key=_key(sampling.seed, first + i))
                for i in range(last)
            ]
            chosen = mx.stack(chosen)
        else:
            chosen = mx.argmax(among_these, axis=-1)  # (the first of equals)
        mx.eval(chosen, logits, [c.state for c in caches])
        chosen = tuple(int(t) for t in chosen.tolist())
        unmasked = None
        if among is not None:  # what the model would have chosen, and how far the set went against it (scores in 2^-12)
            plain = logits.astype(mx.float32)
            best = mx.argmax(plain, axis=-1).tolist()
            unmasked = tuple(
                None if among[i] is None else (best[i], round(plain[i, best[i]].item() * 4096), round(plain[i, chosen[i]].item() * 4096))
                for i in range(last)
            )
        scores = _to_array(logits.astype(mx.float32)) if with_scores else None
        return Output(tokens=chosen, scores=scores, read=chunk.read[job], unmasked=unmasked)

    def generate(
        self, ref: ChunkRef, job: str, tokens: Sequence[int], max_tokens: int, sampling: Sampling = Sampling(),
        stop=(), shared: bool = False, lane: str | None = None,
    ) -> Iterator[int]:
        """The token written last has not been read back yet: a caller that
        continues the job elsewhere passes it on along with the state."""
        if max_tokens < 1:
            return
        if shared and ref in self._chunks and self._chunks[ref].stands:
            shared = False  # (a layer that keeps a state as it stands is computed for one job at a time: the same tokens, in passes of its own)
        self._start_in(ref, job, lane)
        # The prompt is read in a pass of its own, shared or not.
        token = self.run(ref, job, tokens=list(tokens), sampling=sampling).tokens[0]
        yield token
        if shared:
            self._shared.open(ref, job)
        try:
            for _ in range(max_tokens - 1):
                if token in stop:
                    return
                if shared:
                    token = self._shared.ask(ref, job, (token, sampling))
                else:
                    token = self.run(ref, job, tokens=[token], sampling=sampling).tokens[0]
                yield token
        finally:
            if shared:
                self._shared.close(ref, job)  # a pass waiting for this job need not wait any more

    # -- passes shared by several jobs

    def _written_together(self, ref: ChunkRef, wants: dict[str, tuple[int, Sampling]]) -> dict:
        """One more token for each of the jobs that asked together, or the
        error that is a job's own. In the chunk's lane."""
        # A job this chunk no longer remembers fails by itself, not the pass.
        known = self._chunks[ref].read if ref in self._chunks else {}
        answers: dict = {job: EngineError(f"nothing remembered for {job}") for job in wants if not known.get(job)}
        for job, (token, _) in wants.items():  # (a token that is none is its job's own error too, and the others' pass goes on)
            if job not in answers:
                try:
                    tokens_fit([token], self._chunks[ref].source.tokens())
                except EngineError as error:
                    answers[job] = error
        rest = {job: want for job, want in wants.items() if job not in answers}
        if rest:
            answers.update(self._write_together(ref, rest))
        return answers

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
        if chunk.stands:
            raise EngineError("a layer of this chunk keeps a state as it stands: its jobs are not computed several in one pass")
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
        inner = chunk.source.inner
        h = inner.embed_tokens(mx.array([[wants[job][0]] for job in rows]))
        h = _through(chunk.layers, chunk.batched, h)
        logits = chunk.source.scores(inner.norm(h))[:, -1]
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
        return 0 if self._chunk(ref).stands else None  # every position's memory is its own, but for a layer that keeps a state as it stands

    def goes_back(self, ref: ChunkRef) -> int | None:
        return 0 if self._chunk(ref).stands else None  # likewise

    def keeps_last(self, ref: ChunkRef) -> dict[int, int]:
        return {}  # every layer keeps every position

    def positions(self, ref: ChunkRef) -> int | None:
        return None  # what a job remembers grows as it reads: no table of positions fixes how far

    def reads_in_pieces(self, ref: ChunkRef) -> bool:
        return False  # floating point: the shape of a pass can change the last bits of a score

    def scored_tokens(self, ref: ChunkRef) -> int | None:
        return self._on_worker(lambda: self._source(ref).scored())  # the rows of what turns the stream into scores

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
        if chunk.stands and not chunk.read[job]:
            raise EngineError(f"{job} has read nothing: a layer that keeps a state has none yet to hand over")
        layers = {}
        for number, cache in enumerate(chunk.jobs[job], start=chunk.first_layer):
            if cache.is_trimmable():
                keys, values = cache.keys[..., : cache.offset, :], cache.values[..., : cache.offset, :]
                layers[number] = LayerState(_to_array(keys), _to_array(values))
            else:
                layers[number] = MatrixState(_to_array(cache[1]), _NOTHING, _NOTHING, _to_array(cache[0]), STANDS)
        return JobState(chunk.read[job], layers, ref.weights, ref.quantization, ref.compute_dtype, ref.version)

    def import_state(self, ref: ChunkRef, job: str, state: JobState) -> None:
        self._in_lane(ref, job, self._import, ref, job, state)

    def _import(self, ref: ChunkRef, job: str, state: JobState) -> None:
        import mlx.core as mx

        chunk = self._chunk(ref)
        if not state.same_model_as(ref):
            raise EngineError(f"state for {job} comes from a different model chunk")
        read_fits(state.tokens_read, job)
        numbers = range(chunk.first_layer, chunk.first_layer + len(chunk.layers))
        missing = [n for n in numbers if n not in state.layers]
        if missing:
            raise EngineError(f"state for {job} lacks layers {missing}")
        # Every array is held against what this engine's own job keeps of the layer before any is taken: the library
        # computes with whatever it is given, and arrays of another shape or kind of number are not this model's memory.
        taken = []
        for number, mine in zip(numbers, self._kept_as(chunk)):
            layer = state.layers[number]
            if isinstance(mine, LayerState):
                if not isinstance(layer, LayerState):
                    raise EngineError(f"state for {job} does not hold {state.tokens_read} tokens in every layer that looks back")
                should = mine.keys.shape[:2] + (state.tokens_read,) + mine.keys.shape[3:]
                arrays = ((layer.keys, should, mine.keys.dtype, "keys"), (layer.values, should, mine.values.dtype, "values"))
            else:
                if not isinstance(layer, MatrixState) or layer.layout != STANDS:
                    raise EngineError(f"state for {job}: layer {number} keeps a state as it stands, and what came for it is not one "
                                      f"laid out as this engine lays it ({STANDS!r})")
                arrays = ((layer.last, mine.last.shape, mine.last.dtype, "last"), (layer.matrix, mine.matrix.shape, mine.matrix.dtype, "matrix"))
            for array, shape, dtype, what in arrays:
                if not isinstance(array, Array) or tuple(array.shape) != tuple(shape) or array.dtype != dtype:
                    if (isinstance(mine, LayerState) and isinstance(array, Array) and array.dtype == dtype and len(array.shape) == len(shape)
                            and (*array.shape[:2], *array.shape[3:]) == (*shape[:2], *shape[3:])):  # (this layer's memory, of another count of positions)
                        raise EngineError(f"state for {job} does not hold {state.tokens_read} tokens in every layer that looks back")
                    raise EngineError(f"state for {job}, layer {number}, its {what}: {tuple(getattr(array, 'shape', ()))} in "
                                      f"{getattr(array, 'dtype', None)}, where this engine remembers {tuple(shape)} in {dtype}")
            taken.append(layer)
        caches = chunk.memory()
        for layer, cache in zip(taken, caches):
            if isinstance(layer, LayerState):
                cache.keys, cache.values = _from_array(layer.keys), _from_array(layer.values)
                cache.offset = state.tokens_read
            else:
                cache[0], cache[1] = _from_array(layer.last), _from_array(layer.matrix)
        mx.eval([cache.state for cache in caches])
        self._apart(chunk, job, keep=False)  # (here, where the state is taken: one that was refused left the job in the pass it shares)
        chunk.jobs[job], chunk.read[job] = caches, state.tokens_read

    @staticmethod
    def _kept_as(chunk: _Chunk) -> list:
        """What a job's memory of each of the chunk's layers is handed over as, by the shapes and the kind of number
        this engine's own job keeps them in: for a layer that looks back, its keys and values of one position; for a
        layer that keeps a state as it stands, that state. Read off a job made for it that reads one position (the
        library says what a layer remembers only by remembering), once for the chunk."""
        import mlx.core as mx

        if chunk.kept_as is None:
            norm = chunk.source.inner.norm.weight  # (the stream is as wide as the last norm, and of its kind of number)
            caches = chunk.memory()
            _through(chunk.layers, caches, mx.zeros((1, 1, norm.shape[-1]), dtype=norm.dtype))
            mx.eval([cache.state for cache in caches])
            chunk.kept_as = [
                LayerState(_to_array(cache.keys[..., :1, :]), _to_array(cache.values[..., :1, :])) if cache.is_trimmable()
                else MatrixState(_to_array(cache[1]), _NOTHING, _NOTHING, _to_array(cache[0]), STANDS) for cache in caches]
        return chunk.kept_as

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
