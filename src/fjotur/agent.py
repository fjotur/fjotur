"""The device agent: one per device.

It follows the device's rows of the assignment table (loading what they list,
unloading what they dropped), tells the engine that each slot computes by
itself, gives out the seats each slot has, runs work
chunks on the engine it was given, and reports what the device is doing.

It decides nothing about where chunks or work should go, and knows nothing
about any particular engine.

Loading and unloading happen while the agent's bookkeeping is locked, so
``cancel`` and ``live`` wait for a load in progress to finish.
"""

from __future__ import annotations

import inspect
from numbers import Integral
import threading
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from dataclasses import dataclass, replace

from .contract import Allowed, Array, ChunkRef, JobState, Output, Sampling, Settlement, Slot, Update
from .engine import Engine, NoRoom


class AgentError(Exception):
    """The agent was asked for something the device cannot do right now."""


class NoSeat(AgentError, NoRoom):
    """Every seat of the slot this work would take is held by work running here. Nothing is wrong with the job:
    whoever counted that seat free did not know of that work (a queue laid out anew over a device whose earlier work
    has not ended yet), and it can go on once that work ends, as when there is no room for it."""


@dataclass
class _Work:
    chunk_id: str
    job: str
    ref: ChunkRef
    kind: str
    started: float
    tokens: int = 0
    cancelled: bool = False
    slot: str = ""  # the slot whose seat it holds
    read: int = 0
    first_token: float | None = None


class _Stream:
    """The tokens of one generating work chunk. Holds its seat until it ends."""

    def __init__(self, agent: DeviceAgent, work: _Work, source: Iterator[int]) -> None:
        self._agent, self._work, self._source, self._open = agent, work, source, True

    def __iter__(self) -> _Stream:
        return self

    def _finish(self, outcome: str) -> None:
        if self._open:
            self._open = False
            self._agent._end(self._work, outcome)

    def _release(self) -> None:
        """Tell the engine this writing is over, so it stops expecting the
        job in shared passes. Only from the thread that takes the tokens:
        the source cannot be closed while it is computing one."""
        close = getattr(self._source, "close", None)
        if close is not None:
            close()

    def __next__(self) -> int:
        if not self._open:
            self._release()
            raise StopIteration
        if self._work.cancelled:
            self._finish("cancelled")
            self._release()
            raise StopIteration
        try:
            token = next(self._source)
        except StopIteration:
            self._finish("done")
            raise
        except Exception:
            self._finish("failed")
            raise
        if self._work.first_token is None:
            self._work.first_token = self._agent._clock()
        self._work.tokens += 1
        return token

    def close(self) -> None:
        """Stop taking tokens; the seat is given back."""
        self._finish("cancelled")
        try:
            self._release()
        except ValueError:
            pass  # another thread is inside a token right now; it releases when that returns

    def __del__(self) -> None:
        self.close()



def by_length(rooms: dict | None) -> dict | None:
    """An engine's room by length of text as a report carries it: the lengths as text (they are names in what
    crosses between devices)."""
    return None if rooms is None else {weights: {str(length): room for length, room in said.items()} for weights, said in rooms.items()}


def _counts_what_it_is_given(sampling: Sampling, ref: ChunkRef, tokens, hidden) -> None:
    """Refuse a pass a penalty would be counted wrong in, before anything is read: one that does not say where the
    answer begins, and one that reaches the chunk that chooses with a hidden state and not the tokens it is of (a
    device of an earlier release on the way hands on only the hidden state). Counted from nothing, the draw would
    be made as if nothing had been written, and say nothing of it."""
    if not sampling.counts:
        return
    if sampling.counted_from is None:
        raise AgentError("a penalty counts from where the answer begins, and this pass does not say where (counted_from)")
    if ref.part.gives_scores and hidden is not None and tokens is None:
        raise AgentError("a penalty counts the tokens read, and this pass came with a hidden state alone: "
                         "a device before this one did not hand them on")

class DeviceAgent:
    def __init__(
        self,
        name: str,
        engine: Engine,
        memory_bytes: int,
        clock: Callable[[], float] = time.time,
        owner_share: Callable[[], float] | None = None,
        keep_settled: int = 100_000,
    ) -> None:
        """``owner_share`` tells how much of a borrowed device its owner
        leaves to us right now (1.0 = all of it). Without it the device is
        reported as not checked, never as free."""
        self.name = name
        self._engine = engine
        self._memory = memory_bytes
        self._clock = clock
        self._owner_share = owner_share
        self._failed: dict[ChunkRef, str] = {}  # chunks that could not be loaded, and why
        self._lock = threading.RLock()
        # How far the chunk being loaded has come (bytes in memory, of how many): read without ``_lock``, which the
        # load holds, so that whoever waits for the load can be told how far it is.
        self._loading: tuple[int, int] | None = None
        self._loading_lock = threading.Lock()
        self._ended = threading.Condition(self._lock)  # told whenever a work chunk ends, or a job is stopped or dropped
        # job -> (passes of it waiting for their place, how many times it was stopped or dropped since): kept only
        # while one waits, so that a stop or drop makes it give up
        self._waiting: dict[tuple[ChunkRef, str], list[int]] = {}
        self._table: tuple[Slot, ...] = ()
        self._loaded: dict[ChunkRef, int] = {}  # chunk -> bytes it added when it was loaded
        self._jobs: dict[ChunkRef, set[str]] = {}  # chunk -> jobs it remembers
        self._working: dict[str, _Work] = {}  # work chunks holding a seat
        self._forgetting: set[tuple[ChunkRef, str]] = set()  # to forget once their work ends
        self.settled: list[Settlement] = []  # the latest ``keep_settled``, oldest first
        self._keep_settled = keep_settled
        self._settled_count = 0  # all there ever were; the next one's seq
        # Where each job stood after its last pass here, so that counting what a
        # pass read does not cost a question to the engine on every pass.
        self._stood: dict[tuple[ChunkRef, str], int] = {}
        self._home: dict[tuple[ChunkRef, str], str] = {}  # the slot each job is in, per chunk

    # -- the assignment table

    @property
    def table(self) -> tuple[Slot, ...]:
        """This device's current rows of the assignment table."""
        return self._table


    def assign(self, slots: Sequence[Slot]) -> None:
        """Replace this device's rows of the table and move towards them.

        A chunk the table no longer lists takes no new work and leaves memory
        once no work chunk is running on it; what it remembered about jobs
        goes with it. A chunk the table adds is loaded as soon as memory
        allows, in table order. A chunk listed again before it left is not
        loaded again.
        """
        slots = tuple(slots)
        with self._lock:
            self._check(slots)
            seats = self._reseat(slots)
            self._table = slots
            self._failed.clear()
            # Each slot computes by itself: its chunks are one lane of the engine.
            # A job stays in the slot it started in for as long as that slot holds the chunk.
            holds = {(slot.name, ref) for slot in slots for ref in slot.chunks}
            self._home = {key: name for key, name in self._home.items() if (name, key[0]) in holds}
            for work in self._working.values():
                if work.chunk_id in seats:
                    work.slot = seats[work.chunk_id]
                    self._home[(work.ref, work.job)] = work.slot
            running = {(work.ref, work.job): work.slot for work in self._working.values() if work.chunk_id in seats}
            self._engine.place({slot.name: slot.chunks for slot in slots}, running,
                               {slot.name: slot.room for slot in slots if slot.room is not None})
            self._follow()
            if self._failed:
                raise AgentError("; ".join(f"could not load {ref.weights}: {why}" for ref, why in self._failed.items()))

    def _check(self, slots: tuple[Slot, ...]) -> None:
        if len({slot.name for slot in slots}) != len(slots):
            raise AgentError("slot names repeat")
        refs = [ref for slot in slots for ref in slot.chunks]
        # A chunk may be in several slots: its jobs then compute side by side, one slot each,
        # and its weights are in memory once. Sharing passes is per chunk in the engine, so
        # a slot that batches cannot share a chunk with another slot.
        for slot in slots:
            if slot.batch and any(refs.count(ref) > 1 for ref in slot.chunks):
                raise AgentError(f"slot {slot.name} batches, so its chunks cannot be in another slot as well")
        for slot in slots:
            if slot.memory_bytes is not None and self._engine.bytes_together(slot.chunks) > slot.memory_bytes:
                raise AgentError(f"not enough memory in slot {slot.name}")
        budgets = sum(slot.memory_bytes for slot in slots if slot.memory_bytes is not None)
        needed = max(budgets, self._engine.bytes_together(refs))
        if needed > self._memory:
            raise AgentError(f"not enough memory on the device: {needed / (1 << 30):.2f} GiB to hold, {self._memory / (1 << 30):.2f} GiB lent")

    def _wanted(self) -> list[ChunkRef]:
        """Chunks the table lists, in table order."""
        return list(dict.fromkeys(ref for slot in self._table for ref in sorted(slot.chunks, key=repr)))

    def _slots_of(self, ref: ChunkRef) -> list[Slot]:
        return [slot for slot in self._table if ref in slot.chunks]

    def _seats_taken(self, slot: Slot) -> int:
        """Work holding a seat of this slot."""
        return sum(1 for work in self._working.values() if work.slot == slot.name and work.ref in slot.chunks)

    def _reseat(self, slots: tuple[Slot, ...]) -> dict[str, str]:
        """Where running work sits under a new table: work chunk -> slot.
        Work stays in its slot while that slot, by name, still holds its
        chunk. Otherwise (the slot was renamed, or given other chunks) it
        takes a free seat in a slot that holds the chunk now. Refused if the
        table has no seat for work that is running; work on a chunk the
        table drops altogether keeps running and is not counted."""
        left = {slot.name: slot.max_concurrency for slot in slots}
        holds = {(slot.name, ref) for slot in slots for ref in slot.chunks}
        seats, moving = {}, []
        for work in self._working.values():
            if (work.slot, work.ref) in holds:
                seats[work.chunk_id] = work.slot
                left[work.slot] -= 1
            else:
                moving.append(work)
        for name, free in left.items():
            if free < 0:
                raise AgentError(f"slot {name} already runs more than that")
        for work in moving:
            options = [slot.name for slot in slots if work.ref in slot.chunks]
            if not options:
                continue
            name = next((option for option in options if left[option] > 0), None)
            if name is None:
                raise AgentError(f"slot {options[0]} already runs more than that")
            seats[work.chunk_id] = name
            left[name] -= 1
        return seats

    def _in_use(self, ref: ChunkRef) -> bool:
        return any(work.ref == ref for work in self._working.values())

    def _follow(self) -> None:
        wanted = self._wanted()
        for ref in [r for r in self._loaded if r not in wanted]:
            if not self._in_use(ref):  # otherwise it leaves when its last work chunk does
                self._engine.unload(ref)
                self._stood = {key: at for key, at in self._stood.items() if key[0] != ref}
                del self._loaded[ref]
                self._jobs.pop(ref, None)
        for ref in wanted:
            if ref in self._loaded or ref in self._failed:
                continue
            # What matters is what this chunk and everything in memory take
            # together: a chunk that shares layers with a loaded one adds little.
            if self._engine.bytes_together([*self._loaded, ref]) > self._memory:
                break  # waits, with everything after it, for memory to be freed
            # A load that fails is remembered and reported, not raised: this
            # also runs when some unrelated work chunk ends.
            try:
                self._loaded[ref] = self._load(ref)
            except Exception as error:
                self._failed[ref] = str(error) or type(error).__name__
            finally:
                with self._loading_lock:
                    self._loading = None

    def _load(self, ref: ChunkRef) -> int:
        """Load a chunk, saying how far it has come where the engine tells (``loading``)."""
        load = self._engine.load
        try:
            takes_progress = "progress" in inspect.signature(load).parameters
        except (TypeError, ValueError):
            takes_progress = False
        if not takes_progress:
            return load(ref)

        def came(done: int, total: int) -> None:
            with self._loading_lock:
                self._loading = (int(done), int(total))
        return load(ref, progress=came)

    def loading(self) -> dict | None:
        """How far the chunk being loaded now has come: {"done": bytes in memory, "total": bytes}; None when nothing
        is loading, or the engine does not tell."""
        with self._loading_lock:
            found = self._loading
        return None if found is None else {"done": found[0], "total": found[1]}

    def size_of(self, refs: Sequence[ChunkRef]) -> int:
        """Memory these chunks would take here if loaded together. Nothing is loaded."""
        return self._engine.bytes_together(refs)

    def job_holds_by_layer(self, ref: ChunkRef) -> dict[int, tuple[int, ...]] | None:
        """What one job comes to hold here of each layer of the chunk's model, by how long a text it may read
        (``Engine.job_holds_by_layer``); None where the engine does not say it by the layer. Nothing is loaded."""
        return self._engine.job_holds_by_layer(ref)

    def positions(self, ref: ChunkRef) -> int | None:
        """The most positions a job on this loaded chunk can fill here (``Engine.positions``)."""
        return self._engine.positions(ref)

    def given_back(self, ref: ChunkRef) -> int | None:
        """How many positions of a pass asked about several a job on this chunk gives back (``Engine.given_back``)."""
        return self._engine.given_back(ref)

    def goes_back(self, ref: ChunkRef) -> int | None:
        """How many tokens a job at rest on this chunk can be taken back (``Engine.goes_back``)."""
        return self._engine.goes_back(ref)

    def keeps_last(self, ref: ChunkRef) -> dict[int, int]:
        """The layers of this chunk of which a job keeps only so many positions (``Engine.keeps_last``)."""
        return self._engine.keeps_last(ref)

    def take_back_bytes(self, ref: ChunkRef, job: str) -> int:
        """The most memory a job on this chunk comes to spend on giving positions back (``Engine.take_back_bytes``)."""
        return self._engine.take_back_bytes(ref, job)

    def reads_in_pieces(self, ref: ChunkRef) -> bool:
        """Whether reading a prompt over several passes changes nothing here (``Engine.reads_in_pieces``)."""
        return self._engine.reads_in_pieces(ref)

    def table_before(self, ref: ChunkRef) -> int | None:
        """The layer before which the model reads a table by its tokens, or None (``Engine.table_before``)."""
        return getattr(self._engine, "table_before", lambda ref: None)(ref)

    def computes_table(self, ref: ChunkRef) -> bool:
        """Whether this engine computes that step (``Engine.computes_table``); an engine that does not say does not."""
        return bool(getattr(self._engine, "computes_table", lambda ref: False)(ref))

    def guesses_itself(self, ref: ChunkRef) -> bool:
        """Whether this chunk has a guessing layer of its own (``Engine.guesses_itself``); an engine without one need
        not say."""
        return bool(getattr(self._engine, "guesses_itself", lambda ref: False)(ref))

    def guessing_bytes(self, ref: ChunkRef) -> tuple[int, int]:
        """What that layer remembers for a job, per position and however long its text (``Engine.guessing_bytes``)."""
        return tuple(getattr(self._engine, "guessing_bytes", lambda ref: (0, 0))(ref))

    def chooses_within(self) -> bool:
        """Whether this device's engine chooses among allowed tokens (``run``'s ``allowed``): an engine says so with
        ``chooses_within = True``; one that does not say does not."""
        return bool(getattr(self._engine, "chooses_within", False))

    def whole_model_only(self) -> bool:
        """Whether this device's engine runs a model whole and never a part of it: an engine says so with
        ``whole_model_only = True``; one that does not say runs parts too. Such a device is not timed layer by layer."""
        return bool(getattr(self._engine, "whole_model_only", False))

    def told_of(self, ref: ChunkRef) -> dict:
        """What can be said of a model held whole here without loading it: the bytes it takes, the positions a job may
        fill (None: nothing fixes it) and how many tokens it scores (None: it chooses among no allowed tokens). Only
        from a device that runs whole models only: of any other, timing its layers says this and more."""
        if not self.whole_model_only():
            raise AgentError(f"{self.name} runs parts of a model too: what it holds of one is told by timing its layers")
        return {"bytes": self._engine.bytes_together([ref]), "positions": self._engine.positions(ref), "scored": self.scored_tokens(ref)}

    def draws_narrowed(self) -> bool:
        """Whether this device's engine draws with more than a temperature (``Sampling.narrowed``: top_k, top_p, a
        penalty for what was written): an engine says so with ``draws_narrowed = True``; one that does not say does not."""
        return bool(getattr(self._engine, "draws_narrowed", False))

    def scored_tokens(self, ref: ChunkRef) -> int | None:
        """How many tokens this model gives a score to (``Engine.scored_tokens``): the length of a set of allowed
        tokens; None from an engine that chooses among no allowed tokens."""
        return getattr(self._engine, "scored_tokens", lambda ref: None)(ref)

    def numerics(self, ref: ChunkRef) -> tuple[str, str]:
        """What computes this chunk here, and the precision it computes in."""
        return tuple(self._engine.numerics(ref))

    # -- work chunks

    def _usable(self, ref: ChunkRef) -> list[Slot]:
        """The slots this chunk is in, or the reason it cannot be used."""
        slots = self._slots_of(ref)
        if ref in self._failed:
            raise AgentError(f"chunk could not be loaded: {self._failed[ref]}")
        if ref not in self._loaded:
            raise AgentError("chunk is not loaded here" if not slots else "chunk is still waiting for memory")
        if not slots:
            raise AgentError("chunk is being unloaded")
        return slots

    def _seat_for(self, ref: ChunkRef, job: str) -> Slot:
        """The slot whose seat the job's next work chunk takes: the slot the
        job is in if that has a seat, else any with one. A job with work
        still running on the chunk does not change slot: its two work chunks
        would then compute at the same time on the same memory."""
        slots = self._usable(ref)
        home = self._home.get((ref, job))
        running = any(work.ref == ref and work.job == job for work in self._working.values())
        ordered = sorted(slots, key=lambda slot: slot.name != home)  # its own slot first
        for slot in ordered[:1] if running and home is not None else ordered:
            if self._seats_taken(slot) < slot.max_concurrency:
                return slot
        raise NoSeat(f"slot {ordered[0].name} has no free seat")

    def _begin(self, chunk_id: str, ref: ChunkRef, job: str, kind: str) -> _Work:
        with self._lock:
            self._usable(ref)
            if chunk_id in self._working:
                raise AgentError(f"work chunk {chunk_id} is already running here")
            slot = self._seat_for(ref, job)
            if (ref, job) in self._forgetting:
                raise AgentError(f"job {job} is being forgotten here")
            work = _Work(chunk_id, job, ref, kind, self._clock(), slot=slot.name)
            self._home[(ref, job)] = slot.name
            self._working[chunk_id] = work
            self._jobs.setdefault(ref, set()).add(job)
            return work

    def work_now(self) -> tuple[int, int]:
        """The work chunks running here now, and how many have ended since it started."""
        with self._lock:
            return len(self._working), self._settled_count

    def _end(self, work: _Work, outcome: str) -> None:
        key = (work.ref, work.job)
        with self._lock:
            del self._working[work.chunk_id]
            self.settled.append(
                Settlement(
                    work.chunk_id, work.job, work.kind, work.started, self._clock(), outcome, work.tokens,
                    work.read, work.first_token, self._settled_count,
                )
            )
            self._settled_count += 1
            del self.settled[: -self._keep_settled]
            forget = key in self._forgetting and not any((w.ref, w.job) == key for w in self._working.values())
            self._ended.notify_all()
            if forget:
                self._forgetting.discard(key)
                self._jobs[work.ref].discard(work.job)
                # (with the lock held, as every change to these two: a layout makes them anew from what is in them)
                self._stood.pop(key, None)
                self._home.pop(key, None)
            self._follow()
        if forget:
            self._engine.drop(work.ref, work.job)

    def run(
        self,
        chunk_id: str,
        ref: ChunkRef,
        job: str,
        *,
        tokens: Sequence[int] | None = None,
        hidden: Array | None = None,
        rewind: int = 0,
        last: int = 1,
        sampling: Sampling = Sampling(),
        with_scores: bool = False,
        then: Sequence[tuple[DeviceAgent, ChunkRef]] = (),
        at: int | None = None,
        wait_for: float = 0.0,
        allowed: Allowed | None = None,
        draft: int | None = None,
        sure_above: int = 0,
    ) -> Output:
        """One pass through a chunk: the work chunk kinds that read a prompt,
        compute some layers, or check guesses.

        With ``then``, the hidden state this chunk produces is handed straight
        to the next device's chunk, and so on down the list; only the last
        one's answer comes back. Whoever asked never holds the hidden state.

        With ``at``, the pass is refused unless the chunk has read exactly
        that many tokens of the job once ``rewind`` is taken back. Over a
        network a reply can be lost after the work was done; the caller then
        does not know where the job stands, and this keeps a repeated or
        skipped pass from being read into the wrong place.

        With ``wait_for`` as well, a pass that comes before the chunk has read
        as far as ``at`` waits up to that many seconds for the passes ahead of
        it to be read (a prompt read in pieces that follow each other down the
        line, a piece sent before the one ahead of it is done). It gives up at
        once if the job is stopped or dropped here meanwhile. A pass past
        ``at`` is refused as before; so is one still short of it in time.

        ``allowed``: the tokens that may be chosen at the last positions
        (``contract.Allowed``), for the chunk that gives the scores: handed on
        with ``then`` to the last one.

        ``tokens`` with ``hidden``: the tokens at the positions the hidden
        state is of, which a penalty counts (``Sampling.counts``). Handed on
        with ``then`` where the sampling has one; only the chunk that gives
        the scores is given them, beside the hidden state it reads.

        ``draft``, ``sure_above``: for a line whose last chunk has a guessing layer of its own (``Engine.run``). Not
        None, the tokens are handed on down the line with the hidden state, since that layer reads every pass's
        tokens whether or not it drafts; and the last chunk, where it has the layer, is asked for that many drafts.
        """
        _counts_what_it_is_given(sampling, ref, tokens, hidden)
        with self._lock:
            self._usable(ref)  # say why here, before the engine is asked about a chunk it may not hold
            known = self._stood.pop((ref, job), None)
            # A pass sent to be read at its place is here, to a stop of its job, from the moment it comes: not only
            # once it is work, or waits for its place. Asking the engine where the job stands can take as long as
            # the pass before it (the engine answers when that is done), and a stop that came meanwhile found
            # nothing of this one: it went on down the line, and where the pass before it had been refused it
            # waited out all of ``wait_for`` for a place that could not come.
            here = self._come(ref, job) if at is not None else None
        try:
            if at is not None or known is None:
                known = self._engine.tokens_read(ref, job)  # a position to be checked is always the engine's own
            stands = known - rewind
            if at is not None and stands < at and wait_for > 0:
                stands = self._wait_for_place(ref, job, at + rewind, wait_for, here) - rewind
            with self._lock:
                if here is not None and here[0][1] != here[1]:
                    raise AgentError(f"{job} was stopped here before a pass of it sent for position {at} had begun")
                if at is not None and stands != at:
                    raise AgentError(f"out of step on {job}: expected position {at}, this chunk is at {stands}")
                work = self._begin(chunk_id, ref, job, "run")  # (under the same lock: from here a stop finds it as work)
                if here is not None:
                    # And no longer as one that has come, under that lock too. Taken again for this, the lock stood
                    # between the pass being work and its being handed to the engine: the same pass sent a second
                    # time then asked the engine where the job stood before this one was in its lane, was told the
                    # place before it, and was computed after it, where it is to be refused as out of step.
                    self._left(ref, job, here[0])
                    here = None
        finally:
            if here is not None:  # (refused, or it could not be asked where the job stands)
                self._gone(ref, job, here)
        try:
            # Tokens that came with a hidden state are what a penalty counts: the chunk that chooses is given them
            # beside it, one between only hands them on.
            # A guessing layer reads them too; a chunk that neither counts nor guesses is not given them, as an
            # engine takes a hidden state or tokens, not both.
            guessing = ref.part.gives_scores and not then and draft is not None and self.guesses_itself(ref)
            told = tokens if hidden is None or (ref.part.gives_scores and (sampling.counts or guessing)) else None
            out = self._engine.run(
                ref, job, tokens=told, hidden=hidden, rewind=rewind, last=last, sampling=sampling,
                with_scores=with_scores, lane=work.slot, **({"allowed": allowed} if allowed is not None and not then else {}),
                **({"draft": draft, "sure_above": sure_above} if guessing else {}),
            )
        except Exception:
            self._end(work, "failed")
            raise
        work.tokens, work.read = len(out.tokens), out.read - stands
        with self._lock:
            self._stood[(ref, job)] = out.read
        cancelled = work.cancelled
        self._end(work, "cancelled" if cancelled else "done")
        if then and cancelled:
            raise AgentError(f"work chunk {chunk_id} was cancelled; its result is not handed on")
        if then:
            if out.hidden is None:
                raise AgentError("nothing to hand on: this chunk gives scores, not a hidden state")
            (peer, peer_ref), rest = then[0], then[1:]
            # With a penalty the device that chooses counts the tokens read, and with a guessing layer it reads them;
            # it is given only the hidden state: the tokens go with it.
            return peer.run(
                f"{chunk_id}>", peer_ref, job, hidden=out.hidden, rewind=rewind, last=last,
                **({"tokens": tokens} if (sampling.counts or draft is not None) and tokens is not None else {}),
                sampling=sampling, with_scores=with_scores, then=rest, at=at,
                **({"wait_for": wait_for} if wait_for > 0 else {}), **({"allowed": allowed} if allowed is not None else {}),
                **({"draft": draft, "sure_above": sure_above} if draft is not None else {}),
            )
        return out

    def _come(self, ref: ChunkRef, job: str) -> tuple[list[int], int]:
        """A pass of this job sent to be read at its place on this chunk has come: what is kept of such passes of
        the job on the chunk (how many are here and not yet work, how often the job was stopped or dropped on it
        while any was), and how often that was when this one came. Under ``_lock``.

        By the chunk as well as the job: a job may have two chunks here under one name (the model's, and the small
        model's that writes guesses ahead for it), and one of them is stopped without the other."""
        waiting = self._waiting.setdefault((ref, job), [0, 0])
        waiting[0] += 1
        return waiting, waiting[1]

    def _gone(self, ref: ChunkRef, job: str, here: tuple[list[int], int]) -> None:
        """That pass has been refused, or it could not be asked where its job stands."""
        with self._lock:
            self._left(ref, job, here[0])

    def _left(self, ref: ChunkRef, job: str, waiting: list[int]) -> None:
        """A pass that had come is work now, or has been refused: one fewer of its job is here and not yet work.
        Under ``_lock``."""
        waiting[0] -= 1
        if not waiting[0] and self._waiting.get((ref, job)) is waiting:
            del self._waiting[(ref, job)]

    def _wait_for_place(self, ref: ChunkRef, job: str, place: int, seconds: float, here: tuple[list[int], int]) -> int:
        """Wait until the chunk has read ``place`` tokens of the job, the job is stopped or dropped here (since the
        pass came: ``here``), or ``seconds`` pass; where it stands then."""
        deadline = self._clock() + seconds
        waiting, stopped = here
        while True:
            with self._lock:
                if waiting[1] != stopped:
                    raise AgentError(f"{job} was stopped here while a pass of it waited for its place")
            stands = self._engine.tokens_read(ref, job)  # not under the lock: a pass running may hold the engine
            if stands >= place:
                return stands
            with self._lock:
                if waiting[1] != stopped:
                    raise AgentError(f"{job} was stopped here while a pass of it waited for its place")
                left = deadline - self._clock()
                if left <= 0:
                    return stands
                self._ended.wait(min(left, 0.5))

    def generate(
        self,
        chunk_id: str,
        ref: ChunkRef,
        job: str,
        tokens: Sequence[int],
        max_tokens: int,
        sampling: Sampling = Sampling(),
        stop: Collection[int] = (),
        at: int | None = None,
        wait: float = 30.0,
    ) -> Iterator[int]:
        """Read ``tokens`` and write up to ``max_tokens`` more, ending early
        after a token in ``stop``. The seat is held until the last token is
        taken, the caller stops taking them, or the work chunk is cancelled;
        what was written is kept either way. In a slot that batches, the
        writing shares its passes with the slot's other writing.

        With ``at``, the job is first set right: whatever work it has
        running on this chunk is stopped and waited for (up to ``wait``
        seconds), and the job is taken back to having read ``at`` tokens,
        from where it reads ``tokens``. That is one request for "you went
        wrong after position ``at``; the text goes on like this". Refused if
        the job has not read that far."""
        _counts_what_it_is_given(sampling, ref, tokens, None)
        if not isinstance(max_tokens, Integral) or isinstance(max_tokens, bool):  # (said before the job is touched: an engine counts by it only after it has read)
            raise TypeError(f"max_tokens is a whole number, not {str(max_tokens)[:40]!r}")
        if at is not None:
            self.stop(job, ref)
            if not self.idle(job, ref, wait):
                raise AgentError(f"work of {job} on {self.name} did not stop in time")
            stands = self.tokens_read(ref, job)
            if stands < at:
                raise AgentError(f"{job} has read {stands} tokens here, not the {at} it is to go on from")
            if stands > at:
                self.rewind(ref, job, stands - at)
        work = self._begin(chunk_id, ref, job, "generate")
        with self._lock:
            self._stood.pop((ref, job), None)
        shared = any(slot.batch for slot in self._table if slot.name == work.slot)
        try:
            work.read = len(tokens)  # (under the same care as the engine's refusal: what came as tokens may be nothing that has a length)
            source = self._engine.generate(
                ref, job, tokens, max_tokens, sampling, frozenset(stop), shared=shared, lane=work.slot
            )
        except Exception:
            self._end(work, "failed")  # an engine that refuses outright must not keep the seat
            raise
        return _Stream(self, work, source)

    # -- training

    def _trainer(self):
        if not all(hasattr(self._engine, name) for name in ("train_step", "evaluate", "apply")):
            raise AgentError(f"the engine of {self.name} does not train")
        return self._engine

    def _with_seat(self, chunk_id: str, ref: ChunkRef, job: str, kind: str, compute):
        """Run one training work chunk: it holds a seat like any other and is
        settled, and it leaves nothing remembered about its job."""
        self._trainer()
        work = self._begin(chunk_id, ref, job, kind)
        try:
            result, positions = compute()
        except Exception:
            self._end(work, "failed")
            raise
        finally:
            with self._lock:
                if not self._engine.tokens_read(ref, job):  # the job was only a name for this work
                    self._jobs.get(ref, set()).discard(job)
                    self._home.pop((ref, job), None)
        work.read = work.tokens = positions
        self._end(work, "cancelled" if work.cancelled else "done")
        return result

    def train_step(self, chunk_id: str, ref: ChunkRef, job: str, examples: Sequence[tuple]) -> Update:
        """One training work chunk: how the loss on these examples changes
        with the chunk's weights, as an update. The chunk is not changed.
        An example is what the chunk reads (tokens, or a hidden state) and
        the token that should follow each position."""
        def compute():
            update = self._engine.train_step(ref, examples)
            return update, update.positions

        return self._with_seat(chunk_id, ref, job, "train_step", compute)

    def evaluate(self, chunk_id: str, ref: ChunkRef, job: str, examples: Sequence[tuple]) -> tuple[float, int]:
        """The mean loss of the chunk as it is on these examples, and the positions it was taken over."""
        def compute():
            loss, positions = self._engine.evaluate(ref, examples)
            return (loss, positions), positions

        return self._with_seat(chunk_id, ref, job, "evaluate", compute)

    def apply_update(self, ref: ChunkRef, updates: Sequence[Update], rate: float, expect: str | None = None) -> ChunkRef:
        """Apply updates to a chunk here; the chunk, and every chunk of the
        same weights on this device, becomes a new version, which is given
        back. Without ``expect`` this copy is deciding what the chunk takes,
        which only a copy the table marks writable may. With ``expect`` it
        follows: it takes what the writable copy took, and nothing is
        changed unless that leads to the version named.

        Refused while any of those chunks has work running or remembers a
        job. The tables rows are renamed in place: nothing is loaded again,
        which would bring back the weights the files hold."""
        engine = self._trainer()
        with self._lock:
            self._usable(ref)
            if expect is None and not any(ref in slot.writable for slot in self._table):
                raise AgentError(f"the copy of {ref.weights} on {self.name} is not the writable one")

            def same(other: ChunkRef) -> bool:
                return (other.weights, other.quantization, other.compute_dtype, other.version) == (
                    ref.weights, ref.quantization, ref.compute_dtype, ref.version)

            if any(same(work.ref) for work in self._working.values()):
                raise AgentError(f"{ref.weights} has work running on {self.name}")
            if any(jobs for held, jobs in self._jobs.items() if same(held)):
                raise AgentError(f"{ref.weights} remembers jobs on {self.name}, read with the weights it has now")
            version = engine.apply(ref, list(updates), rate, expect)

            def renamed(other: ChunkRef) -> ChunkRef:
                return replace(other, version=version) if same(other) else other

            self._table = tuple(
                replace(slot, chunks=frozenset(map(renamed, slot.chunks)), writable=frozenset(map(renamed, slot.writable)))
                for slot in self._table
            )
            self._loaded = {renamed(held): size for held, size in self._loaded.items()}
            self._jobs = {renamed(held): jobs for held, jobs in self._jobs.items()}
            self._engine.place({slot.name: slot.chunks for slot in self._table}, {},
                               {slot.name: slot.room for slot in self._table if slot.room is not None})
            return renamed(ref)

    def cancel(self, chunk_id: str) -> None:
        """Stop a work chunk after the token it is on. Cancelling one that
        has ended, or was never here, is not an error."""
        with self._lock:
            work = self._working.get(chunk_id)
            if work is not None:
                work.cancelled = True

    def stop(self, job: str, ref: ChunkRef | None = None) -> None:
        """Stop a job's work here after the token it is on, and go on
        remembering the job: what it has read stays. Where it then stands
        is what ``tokens_read`` says once ``idle`` is true."""
        with self._lock:
            for work in self._working.values():
                if work.job == job and ref in (None, work.ref):
                    work.cancelled = True
            self._give_up_waiting(job, ref)

    def _give_up_waiting(self, job: str, ref: ChunkRef | None) -> None:
        """A pass of this job that has come here and is not yet work gives up: the job was stopped or dropped, on
        the chunk the pass is for or on every chunk (``ref`` None). Under ``_lock``."""
        told = [waiting for (chunk, name), waiting in self._waiting.items() if name == job and ref in (None, chunk)]
        for waiting in told:
            waiting[1] += 1
        if told:
            self._ended.notify_all()

    # -- what chunks remember about jobs

    def tokens_read(self, ref: ChunkRef, job: str) -> int:
        """How many tokens a chunk here has read of a job."""
        with self._lock:
            self._usable(ref)
            self._stood.pop((ref, job), None)
        return self._engine.tokens_read(ref, job)

    def rewind(self, ref: ChunkRef, job: str, tokens: int) -> None:
        with self._lock:
            self._usable(ref)
            self._stood.pop((ref, job), None)
        self._engine.rewind(ref, job, tokens)

    def export_state(self, ref: ChunkRef, job: str) -> JobState:
        with self._lock:
            if ref not in self._loaded:
                raise AgentError("chunk is not loaded here")
        return self._engine.export_state(ref, job)

    def import_state(self, ref: ChunkRef, job: str, state: JobState) -> None:
        with self._lock:
            self._usable(ref)
            self._jobs.setdefault(ref, set()).add(job)
            self._stood.pop((ref, job), None)
        self._engine.import_state(ref, job, state)

    def fork(self, ref: ChunkRef, job: str, as_job: str, upto: int | None = None) -> None:
        """Another job here that has read what ``job`` has read (its first ``upto`` tokens), with memory of its own
        from here on (``Engine.fork``): kept, dropped and counted as any job here is. Refused, nothing is left."""
        with self._lock:
            self._usable(ref)
            had = as_job in self._jobs.get(ref, set())
            self._jobs.setdefault(ref, set()).add(as_job)
            self._stood.pop((ref, as_job), None)
        try:
            self._engine.fork(ref, job, as_job, upto)
        except BaseException:
            if not had:
                with self._lock:
                    self._jobs.get(ref, set()).discard(as_job)
            raise

    def give_state(self, ref: ChunkRef, job: str, to: tuple[DeviceAgent, ChunkRef], as_job: str | None = None) -> int:
        """Hand what a chunk here remembers about a job straight to a chunk on
        another device, which takes the job over from there (under another
        name, if ``as_job`` is given). Whoever asked never holds the state.
        Returns the bytes handed over. This device still remembers the job
        afterwards; forgetting it is a separate request."""
        peer, peer_ref = to
        state = self.export_state(ref, job)
        peer.import_state(peer_ref, as_job or job, state)
        return state.nbytes

    def drop(self, job: str, ref: ChunkRef | None = None, *, stop: bool = False) -> None:
        """Forget a job on every chunk here, or on one of them.

        A job with work still running here is refused, unless ``stop``: then
        that work is cancelled and the job is forgotten as soon as it ends,
        without the caller waiting for it. That is how a copy that lost is
        told to stop and clean up in one message."""
        with self._lock:
            running = [work for work in self._working.values() if work.job == job and ref in (None, work.ref)]
            if running and not stop:
                raise AgentError(f"job {job} still has work running here")
            self._give_up_waiting(job, ref)
            for work in running:
                work.cancelled = True
            busy = {work.ref for work in running}
            holders = [r for r, jobs in self._jobs.items() if job in jobs and ref in (None, r)]
            self._forgetting |= {(r, job) for r in holders if r in busy}
            now = [r for r in holders if r not in busy]
            for r in now:
                self._jobs[r].discard(job)
                self._stood.pop((r, job), None)
                self._home.pop((r, job), None)
        for r in now:
            self._engine.drop(r, job)

    def idle(self, job: str, ref: ChunkRef | None = None, timeout: float = 30.0) -> bool:
        """Wait until no work of this job is running here (on one chunk, or on
        any), and say whether that came true in time. A seat is free again
        only when the work that held it has ended, which after a cancel is
        when the token it was on is done; this is how a caller learns that
        from the device rather than assuming it."""
        with self._ended:
            return self._ended.wait_for(
                lambda: not any(w.job == job and ref in (None, w.ref) for w in self._working.values()), timeout
            )

    def settled_since(self, seq: int = 0, limit: int = 5000) -> dict:
        """Up to ``limit`` settlements numbered ``seq`` and later, oldest
        first, with the number to ask from next (ask again while it is below
        ``total``) and how many of those asked for are no longer kept.
        Nothing is removed by reading, so a reply lost on the way costs
        nothing: ask again from the same number."""
        with self._lock:
            oldest = self._settled_count - len(self.settled)
            kept = [record for record in self.settled if record.seq >= seq][: max(1, limit)]
            following = kept[-1].seq + 1 if kept else max(seq, self._settled_count)
            return {
                "records": kept, "next": following, "total": self._settled_count, "missed": max(0, oldest - seq),
            }

    # -- reporting

    def live(self) -> dict:
        """The live part of this device's capability description."""
        with self._lock:
            wanted = self._wanted()
            remembered = {
                ref: {job: self._engine.job_bytes(ref, job) for job in sorted(jobs)}
                for ref, jobs in self._jobs.items()
                if ref in self._loaded
            }
            return {
                "device": self.name,
                "loaded": dict(self._loaded),
                "draining": [ref for ref in self._loaded if ref not in wanted],
                "waiting_for_memory": [ref for ref in wanted if ref not in self._loaded and ref not in self._failed],
                "failed_to_load": dict(self._failed),
                "owner": (
                    {"checked": False}
                    if self._owner_share is None
                    else {"checked": True, "available": self._owner_share()}
                ),
                "running": [
                    {"chunk_id": w.chunk_id, "job": w.job, "chunk": w.ref, "kind": w.kind, "tokens_so_far": w.tokens}
                    for w in self._working.values()
                ],
                "free_memory_bytes": self._memory - self._engine.used_bytes(),
                # the most the device itself can hold, whatever is lent: a card shared with the desktop has less
                "device_room_bytes": self._engine.room_bytes(),
                # the same where jobs are to read long texts, which take room of the device beside weights and what
                # jobs remember: weights' name -> positions of text -> bytes; None where the engine says no such thing
                "device_room_by_context": by_length(self._engine.room_by_length()),
                "job_memory_bytes": remembered,  # not counted against any slot's budget
                "measured_at": self._clock(),
            }
