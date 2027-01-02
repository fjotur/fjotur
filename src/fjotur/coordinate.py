"""Carrying out work across devices: who computes what, in which order.

Everything here tells device agents what to do and never computes anything
itself. It holds token ids and, briefly, job state on its way from one device
to another; hidden states go from device to device without passing through.

A ``Line`` is one model laid out over devices: an ordered list of (device,
chunk) whose chunks together make the whole model. A model on one device is
a line of one.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterator, Sequence
from typing import Protocol
from dataclasses import replace
from itertools import count

from .agent import DeviceAgent
from .contract import Allowed, Array, ChunkRef, JobState, Output, Sampling

Line = Sequence[tuple[DeviceAgent, ChunkRef]]


class DraftingLine(list):
    """A line whose last chunk has the model's own guessing layer (``Engine.guesses_itself``). That layer follows a
    job only through passes that reach it with the tokens, every one from the job's first position on, so every pass
    on such a line asks it for drafts, none where nothing else asks for some (``one_pass``): reading a prompt, in
    pieces or not, writing within a form, a copy raced against a helper, all alike."""

_ids = count()


def _id(job: str) -> str:
    return f"{job}#{next(_ids)}"


def one_pass(
    line: Line,
    job: str,
    tokens: Sequence[int],
    *,
    rewind: int = 0,
    last: int = 1,
    sampling: Sampling = Sampling(),
    with_scores: bool = False,
    at: int | None = None,
    wait_for: float = 0.0,
    allowed: Allowed | None = None,
    draft: int | None = None,
    sure_above: int = 0,
) -> Output:
    """Read ``tokens`` through the whole line; a token is chosen at each of
    the last positions. ``at`` is the position the job is expected to be at
    (after ``rewind``); every chunk on the line refuses the pass otherwise,
    unless, with ``wait_for``, the passes ahead of it are still being read
    there (``DeviceAgent.run``). ``allowed``: the tokens that may be chosen,
    for the last device (``contract.Allowed``). ``draft``, ``sure_above``: for
    a line whose last chunk has a guessing layer of its own, which is to be
    given every pass of a job, so not None on every pass there
    (``DeviceAgent.run``); the drafts asked for come back in the output."""
    if draft is None and isinstance(line, DraftingLine):
        draft = 0
    (first, ref), rest = line[0], line[1:]
    return first.run(
        _id(job), ref, job, tokens=tokens, rewind=rewind, last=last, sampling=sampling, with_scores=with_scores,
        then=rest, at=at, **({"wait_for": wait_for} if wait_for > 0 else {}), **({"allowed": allowed} if allowed is not None else {}),
        **({"draft": draft, "sure_above": sure_above} if draft is not None else {}),
    )


class Within(Protocol):
    """Part of what is written kept to a form (a call to a tool, within its grammar): the model writes by itself
    until it writes a token in ``opens``; from there each token is chosen among those the form allows, one pass a
    token, until the form is complete; then the model writes by itself again."""

    opens: frozenset[int]
    pending: bool  # the form must still be begun, whether or not the model opens it: ``forced`` and ``instead`` apply
    checks: frozenset[int]  # tokens after which ``forced`` is asked (while pending)
    reserve: int  # where so few tokens are left, ``forced`` is asked after each (while pending)
    narrows: bool  # whether tokens are chosen within a set (a form that only writes for the model asks no device to)

    def forced(self, written: Sequence[int], left: int) -> Sequence[int] | None:
        """Where the form must begin just after ``written`` though the model did not open it, ``left`` tokens of the
        answer's limit to go: the tokens written for the model, the form's opening last; None otherwise."""
        ...

    def instead(self, written: Sequence[int], token: int) -> Sequence[int] | None:
        """The model chose ``token`` (an end, or the form's opening) after ``written``: the tokens to write in its
        place, the form's opening last; None to keep the model's own."""
        ...

    def begin(self, written: Sequence[int]) -> object | None:
        """Where the form stands just after ``written`` (whose last token opens it), or None where it is not begun
        there (a call written inside the thinking, say): the model goes on by itself."""
        ...

    def allowed(self, state: object) -> Array:
        """The tokens that may come next (one bit a token, as ``Allowed`` takes them)."""
        ...

    def only(self, state: object) -> int | None:
        """The one token the form allows next, where it allows only one: written without a pass to choose it."""
        ...

    def after(self, state: object, token: int) -> object:
        ...

    def complete(self, state: object) -> bool:
        ...

    def chosen(self, unmasked: tuple | None) -> None:
        """What the device said of a token chosen under the form (``Output.unmasked``): what it would have chosen."""
        ...


WAIT_PER_POSITION_S = 0.05  # what a piece may wait on a device for each position read ahead of it (a slow processor's)
LEAST_PIECE = 16  # the shortest piece of a prompt, and what longer ones are a whole number of: a card's passes whole
WRITING_WAITS_S = 1.0  # about the longest a job writing on a line waits between its tokens behind a piece of another's prompt


class Pieces:
    """How long each piece of a prompt read in pieces is. With nothing else on the line, ``most`` positions, the
    fastest way to read it. With others on it, a piece is a pass every device takes before any of their next
    tokens, so it is as long as the slowest device reads in ``wait_s``, going by the pieces of this prompt read so far
    (``least`` until one has been), shared among as many of them as may wait on one device at once: a job writing
    beside it then waits about that long between two tokens, not the seconds a whole piece of ``most`` takes on a
    processor (or three of them, on a line of two devices whose pieces overlap). A piece's length changes nothing it reads: a position is
    read the same in a piece of any length (``Engine.reads_in_pieces``). One for each prompt read."""

    def __init__(self, most: int, others: Callable[[], bool] = lambda: False, wait_s: float = WRITING_WAITS_S,
                 least: int = LEAST_PIECE, clock: Callable[[], float] = time.monotonic):
        self.most, self.clock = most, clock
        self._others, self._wait_s, self._least = others, wait_s, max(1, min(least, most))
        self._per_position_s: float | None = None

    def next(self, ahead: int = 1) -> int:
        """How long the next piece is (0: the prompt is not read in pieces). ``ahead``: how many of this prompt's
        pieces may be waiting on one device at once, before another job's pass there."""
        if self.most <= 0 or not self._others():
            return self.most
        if self._per_position_s is None:
            return self._least
        fits = int(self._wait_s / max(1, ahead) / self._per_position_s) // self._least * self._least
        return max(self._least, min(self.most, fits))

    def took(self, positions: int, seconds: float) -> None:
        """A piece of ``positions`` came back ``seconds`` after the one before it (or after it was sent)."""
        if positions > 0 and seconds > 0:
            self._per_position_s = seconds / positions


def _pieces(read_in: int | Pieces) -> Pieces:
    return read_in if isinstance(read_in, Pieces) else Pieces(read_in)


def chooses_within(line: Line) -> bool:
    """Whether the device that chooses the line's tokens (its last) chooses among allowed ones: one here says so
    with ``chooses_within``, one over the wire in its hello's ops (``allowed``)."""
    agent, _ = line[-1]
    said = getattr(agent, "chooses_within", None)
    if callable(said):
        return bool(said())
    return bool(getattr(agent, "can", lambda op: False)("allowed"))


def whole_model_only(agent) -> bool:
    """Whether a device runs models whole and never a part of one: one here says so with ``whole_model_only``, one
    over the wire in its hello."""
    said = getattr(agent, "whole_model_only", False)
    return bool(said()) if callable(said) else said is True


def draws_narrowed(line: Line) -> bool:
    """Whether the device that chooses the line's tokens (its last) draws with more than a temperature
    (``Sampling.narrowed``): one here says so with ``draws_narrowed``, one over the wire in its hello's ops."""
    agent, _ = line[-1]
    said = getattr(agent, "draws_narrowed", None)
    if callable(said):
        return bool(said())
    return bool(getattr(agent, "can", lambda op: False)("narrowed"))


def scored_by(line: Line) -> int | None:
    """How many tokens the line's model scores, as its last device says where it is here; None where it cannot."""
    agent, ref = line[-1]
    said = getattr(agent, "scored_tokens", None)
    return said(ref) if callable(said) else None


def waits_in_order(line: Line) -> bool:
    """Whether every device of the line can take a pass before the one ahead of it is read (``run_in_order``)."""
    return all(getattr(agent, "can", lambda op: True)("run_in_order") for agent, _ in line)


def _stop_everywhere(line: Line, job: str) -> None:
    for agent, ref in line:
        try:
            agent.stop(job, ref)  # a piece waiting for its place there gives up
        except Exception:  # noqa: BLE001 - one that cannot be reached has nothing waiting that matters
            pass


def _read_overlapping(line: Line, job: str, tokens: list[int], start: int, pieces: Pieces, sampling: Sampling,
                      read: Callable[[int], None] | None, sharing: int = 1) -> Output:
    """Read ``tokens`` down the line in pieces (``pieces``), the job standing at ``start``: the next sent while those
    ahead of it are still on later devices, the last being the pass that writes the first token; that pass's output.
    A window of one piece more than the line has devices keeps each of them busy and bounds what waits. ``read`` is
    told how many have been read, in order, as the pieces but the last come back. If any fails, the job is stopped on
    every device (nothing is left waiting there) and the error is raised. ``sharing``: how many jobs the line may be
    serving at once, each of whose passes a device reads between this job's: a piece waits on a device that much
    longer for those ahead of it (8 jobs reading 7,400 tokens each on a PC's processor and card went past the wait of
    one job alone)."""
    from concurrent.futures import ThreadPoolExecutor

    window = len(line) + 1
    wait_for = window * pieces.most * WAIT_PER_POSITION_S * max(1, sharing)
    sent: deque = deque()  # (read when it is back, its length, the pass, whether it writes)
    back_at = [pieces.clock()]

    def back() -> Output:
        upto, length, future, last = sent.popleft()
        result = future.result()
        now = pieces.clock()
        pieces.took(length, now - back_at[0])  # the slowest device's time for it, once the line is full
        back_at[0] = now
        if read is not None and not last:
            read(upto)
        return result

    # The pieces' chosen tokens are not used; what a penalty counts is read in them all the same.
    counted = Sampling(presence=sampling.presence, frequency=sampling.frequency, counted_from=sampling.counted_from)
    with ThreadPoolExecutor(max_workers=window, thread_name_prefix=f"read-{job}") as pool:
        try:
            done, last = 0, False
            while not last:
                while len(sent) >= window:
                    back()
                size = pieces.next(window)
                last = len(tokens) - done <= size
                piece = tokens[done:] if last else tokens[done:done + size]
                future = pool.submit(one_pass, line, job, piece, sampling=sampling if last else counted, at=start + done,
                                     wait_for=wait_for)
                done += len(piece)
                sent.append((done, len(piece), future, last))
            out = None
            while sent:
                writes = sent[0][3]
                result = back()
                if writes:
                    out = result
            return out
        except BaseException:
            _stop_everywhere(line, job)
            for _, _, future, _ in sent:
                future.cancel()
            raise


def generate(
    line: Line,
    job: str,
    tokens: Sequence[int],
    max_tokens: int,
    sampling: Sampling = Sampling(),
    stop: Collection[int] = (),
    read_in: int | Pieces = 0,
    read: Callable[[int], None] | None = None,
    start: int | None = None,
    within: Within | None = None,
    sharing: int = 1,
) -> Iterator[int]:
    """Read ``tokens`` and write up to ``max_tokens`` more, ending early after
    a token in ``stop`` (the model's end-of-text token, say), which is still
    given. A model that is whole on one device writes there by itself; a
    model laid out over several takes one pass through the line per token.

    With ``read_in``, a prompt longer than that is read that many positions
    a pass, and ``read`` is told how many have been read after each pass
    but the last, which writes the first token as before. Only for a line
    whose every chunk reads in pieces exactly (``Engine.reads_in_pieces``).
    Given ``start`` (where the job stands on the line now), over several
    devices that can each take a pass before the one ahead of it is read,
    the pieces overlap: the first device reads the next while the later
    ones read those before it (``_read_overlapping``):
    the token chosen at the end of each piece is not used, and nothing
    after it differs. It is chosen as asked all the same (a choice by chance
    follows the seed and the position, nothing else), so that a device that
    refuses to choose that way says so at the first pass, as without pieces.

    ``within``: a part of what is written kept to a form (``Within``)."""
    if within is not None:
        yield from _written_within(line, job, tokens, max_tokens, sampling, stop, within, read_in, read, start, sharing)
        return
    tokens, at, pieces = list(tokens), None, _pieces(read_in)  # the first pass takes the job wherever it stands
    if (max_tokens > 0 and start is not None and len(line) > 1 and 0 < pieces.next() < len(tokens)
            and waits_in_order(line)):
        # Over several devices, with where the job stands known: the pieces overlap down the line.
        out = _read_overlapping(line, job, tokens, start, pieces, sampling, read, sharing)
        feed, at = list(out.tokens), out.read
        yield feed[0]
        if feed[0] in stop:
            return
        for _ in range(max_tokens - 1):
            out = one_pass(line, job, feed, sampling=sampling, at=at)
            feed, at = list(out.tokens), out.read
            yield feed[0]
            if feed[0] in stop:
                return
        return
    if max_tokens > 0:
        done, at = _read_in_turn(line, job, tokens, pieces, sampling, read)
        tokens = tokens[done:]
    if len(line) == 1:
        agent, ref = line[0]
        yield from agent.generate(_id(job), ref, job, tokens, max_tokens, sampling, stop)
        return
    feed = tokens
    for _ in range(max_tokens):
        out = one_pass(line, job, feed, sampling=sampling, at=at)
        feed, at = list(out.tokens), out.read
        yield feed[0]
        if feed[0] in stop:
            return


def _read_in_turn(line: Line, job: str, tokens: list[int], pieces: Pieces, sampling: Sampling,
                  read: Callable[[int], None] | None) -> tuple[int, int | None]:
    """Read all but the last piece of ``tokens``, a piece through the whole line before the next is sent; how many
    were read and where the job then stands (None where nothing was)."""
    done, at = 0, None
    while 0 < (size := pieces.next()) < len(tokens) - done:
        began = pieces.clock()
        at = one_pass(line, job, tokens[done:done + size], sampling=sampling, at=at).read
        pieces.took(size, pieces.clock() - began)
        done += size
        if read is not None:
            read(done)
    return done, at


def read_only(line: Line, job: str, tokens: Sequence[int], read_in: int | Pieces = 0, read: Callable[[int], None] | None = None,
              start: int | None = None, sampling: Sampling = Sampling(), sharing: int = 1) -> int:
    """Read ``tokens`` and write nothing; where the job stands after (how many tokens of it its line has read). Read
    as ``generate`` reads a prompt: in pieces of ``read_in`` where it is longer, overlapping down a line of several
    devices where they can and where the job stands is known (``start``), ``read`` told how many have been read after
    each piece but the last. The token chosen at the end is not used, and nothing is read after it: the job stands as
    it did when its last token was read. ``sampling``: the job's, of which only what a penalty counts is used (what is
    read is counted as when it is written on)."""
    tokens, pieces = list(tokens), _pieces(read_in)
    sampling = Sampling(presence=sampling.presence, frequency=sampling.frequency, counted_from=sampling.counted_from)
    if start is not None and len(line) > 1 and 0 < pieces.next() < len(tokens) and waits_in_order(line):
        return _read_overlapping(line, job, tokens, start, pieces, sampling, read, sharing).read
    done, at = _read_in_turn(line, job, tokens, pieces, sampling, read)
    return one_pass(line, job, tokens[done:], at=at, sampling=sampling).read


def _written_within(line: Line, job: str, tokens: Sequence[int], max_tokens: int, sampling: Sampling,
                    stop: Collection[int], within: Within, read_in: int | Pieces, read, start, sharing: int = 1) -> Iterator[int]:
    """``generate`` with a form (``Within``): the model's own writing stops at a token that opens it; that token,
    chosen but not yet read, is read by the first pass under the form. A token the form alone allows is not chosen:
    it is read with the next pass. Once the form is complete, its last token goes back to the model's own writing,
    read as it writes the next. A form cut by ``max_tokens`` is left as it is.

    Where the form must begin though the model did not open it, its opening (with what comes before it) is written
    for the model and read by the first pass under the form: at the start, once the prompt is read (so a line with no
    room for the job says so before anything is written); after a token the model chose (``forced``), read with
    them; in place of a token the model chose (``instead``: an end, or an opening where it may not stand), which is
    then never read."""
    written: list[int] = []

    def stops() -> frozenset[int]:
        return frozenset(stop) | within.opens | within.checks

    def stretch(left: int) -> int:
        """How far the model may write by itself: while the form must still begin, short of the room kept for it.
        A device writes ahead by itself, so the model's writing is cut only where a stretch ends or at a stop."""
        return left - within.reserve if within.pending and left > within.reserve else left

    given = within.forced(written, max_tokens)  # written for the model, before the form
    feed: list[int] = []
    if given:
        read_only(line, job, tokens, read_in=read_in, read=read, start=start, sampling=sampling, sharing=sharing)
    else:
        free = generate(line, job, tokens, stretch(max_tokens), sampling, stops(), read_in=read_in, read=read, start=start,
                        sharing=sharing)
    while True:
        while not given:  # the model writes by itself until a form begins
            opened, after = False, None
            try:
                for token in free:
                    if within.pending and (token in stop or token in within.opens):
                        given = within.instead(written, token)
                        if given:
                            feed = []  # the model's choice is dropped: never given, never read
                            break
                    written.append(token)
                    yield token
                    if token in stop:
                        return
                    if token in within.opens:
                        feed, opened = [token], True
                        break
                    if token in within.checks:  # the line stopped here: it was told to
                        after = token
                        break
                else:
                    after = written[-1] if written else None  # the stretch's end: its last token chosen, not read
                if opened or given or after is not None:
                    # A device writing by itself was told to stop at this token, and holds its seat a moment longer. Its
                    # word that it has ended is waited for: a pass sent before that is refused where there is one seat,
                    # and an answer refused inside a call is not carried on.
                    next(free, None)
            finally:
                free.close()
            if opened or given:
                break
            left = max_tokens - len(written)
            if after is None or left <= 0:
                return
            given = within.forced(written, left) if within.pending else None
            if given:
                feed = [after]  # read with what is written after it
            else:
                free = generate(line, job, [after], stretch(left), sampling, stops())
        if given:
            if max_tokens - len(written) < len(given):
                return
            for token in given:
                written.append(token)
                yield token
            feed, given = feed + list(given), None
        state = within.begin(written)
        while state is not None and not within.complete(state):
            if max_tokens - len(written) <= 0:
                return
            token = within.only(state)
            if token is None:
                out = one_pass(line, job, feed, sampling=sampling, allowed=Allowed((within.allowed(state),), (0,)))
                token, feed = out.tokens[0], [out.tokens[0]]
                within.chosen(out.unmasked[0] if out.unmasked else None)
            else:
                feed.append(token)
            written.append(token)
            yield token
            if token in stop:
                return
            state = within.after(state, token)
        if max_tokens - len(written) <= 0:
            return
        free = generate(line, job, feed, stretch(max_tokens - len(written)), sampling, stops())

def read_elsewhere(
    reader: tuple[DeviceAgent, ChunkRef],
    writer: tuple[DeviceAgent, ChunkRef],
    job: str,
    tokens: Sequence[int],
    max_tokens: int,
    sampling: Sampling = Sampling(),
    stop: Collection[int] = (),
) -> Iterator[int]:
    """One device reads the prompt, another writes the answer.

    Both hold the whole model. The reader reads ``tokens`` and chooses the
    first token; what it then remembers goes straight to the writer, which
    carries on from there. Cut at this point nothing is computed differently,
    so the answer is the one either device gives alone. The reader forgets
    the job once it has handed it over.

    This moves the reading; it does not remove it. One job done this way
    ends later than on the writer alone, by what the handover takes. It pays
    when the writer is busy while the prompt is read, or the reader reads
    faster.

    The writer keeps the job afterwards, as after any writing, and also when
    the handover fails halfway or the caller stops early: forgetting it
    there is the caller's part.
    """
    (reading, read_ref), (writing, write_ref) = reader, writer
    if max_tokens < 1:
        return
    first = reading.run(_id(job), read_ref, job, tokens=list(tokens), sampling=sampling).tokens[0]
    try:
        reading.give_state(read_ref, job, (writing, write_ref))
    finally:
        reading.drop(job, read_ref)
    yield first
    if first in stop or max_tokens == 1:
        return
    # The first token is not read yet: the writer reads it as it writes the second.
    yield from writing.generate(_id(job), write_ref, job, [first], max_tokens - 1, sampling, stop)


def guess_and_check(
    line: Line,
    guesser: tuple[DeviceAgent, ChunkRef],
    job: str,
    tokens: Sequence[int],
    max_tokens: int,
    guesses_per_round: int = 4,
    sampling: Sampling = Sampling(),
    stop: Collection[int] = (),
    give_up_below: float = 0.0,
    window: int = 8,
    one_request: bool = False,
) -> Iterator[tuple[int, bool]]:
    """Write with the line's model, letting another model guess ahead.

    Each round the guesser proposes a few tokens; the line reads them in one
    pass and chooses its own token at every position. Guesses that match are
    kept, the first that does not is replaced by the line's own choice, and
    both sides take back what they read past that point. Yields each token
    with whether it was a kept guess.

    Every token is the line's own choice, so the guesser may be any model.
    With sampling that still holds: the line draws its token at each position
    from its own scores, by the job's seed and the position, whatever was
    guessed; a guess is kept only if it is the token the line drew.
    Writing ends after a token in ``stop``; whatever was guessed past it is
    not given.

    The line waits for each round of guesses, and the guesser is asked once
    per guess; with ``one_request`` it is asked once per round and writes the
    round's guesses in one go, which is what matters when every question to
    it crosses a network. The guesses are the same either way. When the guesses kept per round, averaged over the last
    ``window`` rounds, fall below ``give_up_below``, the guesser is not asked
    again and the line writes the rest plainly: a job the guesser is bad at
    loses a few rounds, not its whole length.
    """
    helper, helper_ref = guesser
    written, at = 0, None
    feed_line, feed_helper, back_line, back_helper = list(tokens), list(tokens), 0, 0
    recent: deque[int] = deque(maxlen=window)
    guessing = guesses_per_round > 0
    while written < max_tokens:
        if guessing and len(recent) == window and sum(recent) / window < give_up_below:
            guessing = False
        k = min(guesses_per_round, max_tokens - written) if guessing else 0
        guesses, feed = [], feed_helper
        if k and one_request:
            if back_helper:
                helper.rewind(helper_ref, job, back_helper)
            guesses = list(helper.generate(_id(job), helper_ref, job, feed, k))
        for i in range(0 if one_request else k):
            # The guesser takes its own best token, also when the line samples. Having it draw
            # with the line's seed was tried and kept slightly fewer guesses (49% against 52%).
            out = helper.run(_id(job), helper_ref, job, tokens=feed, rewind=back_helper if i == 0 else 0)
            feed = [out.tokens[0]]
            guesses.append(feed[0])
        out = one_pass(line, job, feed_line + guesses, rewind=back_line, last=k + 1, sampling=sampling, at=at)
        choices = out.tokens
        kept = 0
        while kept < k and choices[kept] == guesses[kept]:
            kept += 1
        for i in range(min(kept + 1, max_tokens - written)):
            yield choices[i], i < kept
            if choices[i] in stop:
                return
        written += kept + 1
        recent.append(kept)
        # The line read all k guesses and the helper all but its last one.
        back_line, back_helper = k - kept, max(k - kept - 1, 0)
        at = out.read - back_line
        feed_line = [choices[kept]]
        feed_helper = ([guesses[-1]] if k and kept == k else []) + [choices[kept]]


def how_many_to_check(pass_ms: Mapping[int, float], accept: float, most: int) -> int:
    """How many guesses a pass should check for the most tokens per unit of
    time: ``pass_ms`` is what a pass over one token and k guesses was
    measured to cost, ``accept`` the chance that a guess is kept given that
    those before it were. A pass over k guesses yields 1 + accept + ... +
    accept^k tokens on average. Counts that were not measured are not
    considered."""
    best, best_rate = 0, 0.0
    for k in sorted(pass_ms):
        if k > most:
            break
        tokens = sum(accept**i for i in range(k + 1))
        if tokens / pass_ms[k] > best_rate:
            best, best_rate = k, tokens / pass_ms[k]
    return best


PROBE_EVERY = 8  # where drafts are not worth checking, one is asked for every so many passes all the same


def guess_ahead(
    line: Line,
    guesser: tuple[DeviceAgent, ChunkRef] | None,
    job: str,
    tokens: Sequence[int],
    max_tokens: int,
    most: int = 8,
    ahead: int = 32,
    sampling: Sampling = Sampling(),
    stop: Collection[int] = (),
    otherwise: Callable[[Sequence[int], int], Sequence[int]] | None = None,
    kept_from: dict | None = None,
    pass_ms: Mapping[int, float] | None = None,
    drafting: bool = False,
    sure_above: int = 0,
    draft_ms: float = 0.0,
) -> Iterator[tuple[int, bool]]:
    """Write with the line's model while another model keeps guessing ahead,
    and never wait for it.

    ``guess_and_check`` takes turns: the guesser guesses, then stands idle
    while the line checks. Here the guesser writes on without pause, taking
    its own guesses as given, and the line, each time it is about to
    compute, takes whatever guesses have arrived (up to ``most``) and checks
    them in the same pass that writes its next token. If none have arrived
    it writes a token plainly. So a round of the line is never longer than
    its own pass, and how many guesses a pass checks settles at what the
    guesser writes in the time a pass takes.

    When the line chooses something else than was guessed, everything the
    guesser wrote from there on is void. It is stopped, taken back to where
    the two still agreed, given what the line chose, and set writing again,
    all in one request; the line does not wait for that either. ``ahead`` is how far one run of
    the guesser goes before it has to be set off again.

    Every token is the line's own choice, as in ``guess_and_check``, so the
    guesser may be any model on any device. Yields each token with whether
    it was a kept guess. The guesser is told to stop when the writing ends,
    without that being waited for, and still remembers the job; making sure
    it has stopped and forgetting the job is the caller's.

    ``otherwise`` is a second source of guesses, asked when the guesser has
    none ready (just after it was set right, or when there is no guesser at
    all): given the text so far and how many guesses are wanted, it answers
    at once. ``lookup.repeats`` is one. ``kept_from``, if given, is added
    to: how many guesses were kept from the "guesser" and from "otherwise".

    Checking more guesses in a pass makes the pass longer, on some devices
    steeply. ``pass_ms`` is what a pass over one token and k guesses costs
    on this line, as measured; given it, each pass checks the number of
    guesses that is best for how often each source has been right so far in
    this job (``how_many_to_check``), never more than ``most``.

    The line really never waits: letting it wait a little for the guess that
    is on its way was tried (15, 25 and 40 ms against a pass of 36 ms) and
    was slower each time, although more guesses were kept.

    ``drafting``: the line's last chunk has the model's own guessing layer
    (``Engine.guesses_itself``). Every pass then asks it for drafts (none
    where they are not worth checking; it reads the pass all the same), and
    the drafts a pass gives are the next pass's guesses, where they follow
    the position the job then stands at and are worth more than what the
    other sources have: what each is expected to keep, by how often it has
    been right in this job. ``sure_above`` is passed on; ``draft_ms`` is what
    a draft costs the pass that gives it, counted against the guesses it
    makes, so that a pass asks for no more than are worth checking. Where
    none are, one is still asked for every ``PROBE_EVERY`` passes and held
    against what the line chooses, so that writing that turns predictable
    (a call to a tool after prose) is noticed. A ``DraftingLine`` that is
    not drafting is still fed every pass (``one_pass``).

    Where the writing ends on a pass whose last guesses did not hold, they
    are taken back on every device, so that what the line has read of the
    job is its text and it may be kept.
    """
    helper, helper_ref = guesser if guesser is not None else (None, None)
    lock = threading.Lock()
    text = list(tokens)  # everything decided so far, the prompt included
    # One run of the guesser: it had read text[:base] when it began to write ``drafted``.
    run = {"number": 0, "base": 0, "drafted": [], "over": True}
    record = {"guesser": [0, 0], "otherwise": [0, 0], "drafts": [0, 0]}  # per source: guesses that were right, and that were wrong

    def set_off(feed: list[int], base: int, at: int | None = None, whole: list[int] | None = None) -> None:
        """Have the guesser read ``feed`` and write on; ``base`` is how much
        of the text it will then have read. With ``at`` it is first stopped
        and taken back to that position, in the same request. ``whole`` is
        the text so far, given when the last setting-right failed: where the
        guesser stands is then asked of it first, not assumed."""
        with lock:
            if run.get("dead"):
                return  # the writing is over: nothing is started for it any more
            run["number"] += 1
            number = run["number"]
            run.update(base=base, drafted=[], over=False, judged=0)

        def take() -> None:
            stream = None
            try:
                start, reads = at, feed
                if whole is not None:  # it may stand short of where we thought: go on from where it really is
                    stands = stopped_and_remembered([(helper, helper_ref)], job, 10**12)
                    start = min(at, stands, len(whole) - 1)
                    reads = whole[start:]
                stream = helper.generate(_id(job), helper_ref, job, reads, ahead, at=start)
                for token in stream:
                    with lock:
                        if run["number"] != number:
                            break  # it has been set right since; this run is over for us
                        run["drafted"].append(token)
            except Exception:
                with lock:
                    if run["number"] == number:
                        run["failed"] = run.get("failed", 0) + 1
                        run["unsure"] = True  # of where it stands now
            finally:
                if stream is not None:
                    stream.close()  # gives the seat back, whether or not the run was read to its end
                with lock:
                    if run["number"] == number:
                        run["over"] = True
                    run["taking"] = run.get("taking", 1) - 1

        with lock:
            run["taking"] = run.get("taking", 0) + 1
        threading.Thread(target=take, daemon=True).start()

    def guesses() -> list[int]:
        """The guesses that follow what has been decided, if the guesser is
        still right about everything decided since it began. When it is not,
        or has run out, it is set right in one request, which the line does
        not wait for: stopped, taken back to where the two still agree, told
        how the text went on from there, and set writing again."""
        with lock:
            if helper is None or run.get("dead") or run.get("failed", 0) >= 3:  # one that keeps failing is left alone
                return []
            base, drafted = run["base"], list(run["drafted"])
            since = text[base:]
            both = min(len(since), len(drafted))
            # Every guess is held against what the line decided, whether it arrived in time to be
            # checked in a pass or only afterwards: both say how often this guesser is right.
            for position in range(run.get("judged", 0), both):
                if drafted[position] != since[position]:
                    record["guesser"][1] += 1
                    break
                record["guesser"][0] += 1
            run["judged"] = both
            right = drafted[:both] == since[:both]
            ready = drafted[len(since):] if right else []
            if right and (ready or not run["over"]):
                return ready
            decided, read = list(text), text[:base] + drafted
        agree, limit = 0, min(len(read), len(decided))
        while agree < limit and read[agree] == decided[agree]:
            agree += 1
        # The last guess it wrote it has not read, and it must be given at least one token.
        at = min(agree, len(read) - 1, len(decided) - 1)
        with lock:
            unsure = run.pop("unsure", False)
        set_off(decided[at:], len(decided), at=at, whole=decided if unsure else None)
        return []

    def give_up() -> None:
        """Its guesses are not worth checking any more in this job: it is told
        to stop, once, so that it does not go on writing for nothing."""
        with lock:
            run["number"] += 1
            run["dead"] = True

        def tell() -> None:
            try:
                helper.stop(job, helper_ref)
            except Exception:
                pass

        threading.Thread(target=tell, daemon=True).start()

    if helper is not None:
        set_off(list(tokens), len(tokens))
    written, at, back_line, feed_line = 0, None, 0, list(tokens)
    drafted: list[int] = []  # the drafts the last pass gave, where they follow the position the job stands at
    # Positions the line has read from the last token given on, and whether a pass is under way. Where the writing ends,
    # they are taken back, so that the line stands where ``generate`` leaves it: on the text but the token given last.
    # That is guesses that did not hold; and, where the writing ends on a guess that held (the tokens asked for are
    # written, or one is in ``stop``), that guess and whatever the pass read after it.
    beyond, passing, passes = 0, False, 0

    def chance(source: str) -> float:
        kept_, missed = record[source]
        return (kept_ + 1) / (kept_ + missed + 2)

    def worth(source: str, room: int) -> int:
        if pass_ms is None:
            return room
        costs = {k: ms + k * draft_ms for k, ms in pass_ms.items()} if source == "drafts" else pass_ms
        return how_many_to_check(costs, chance(source), room)

    def expected(source: str, guessed: Sequence[int]) -> float:
        return sum(chance(source) ** i for i in range(1, len(guessed) + 1))

    try:
        while written < max_tokens:
            room = min(most, max_tokens - written)

            if helper is not None and pass_ms is not None and not run.get("dead") and worth("guesser", room) == 0:
                give_up()
            given, source = guesses()[: worth("guesser", room)], "guesser"
            if not given and otherwise is not None and worth("otherwise", room):
                given, source = list(otherwise(text, worth("otherwise", room)))[: worth("otherwise", room)], "otherwise"
            from_drafts = drafted[: worth("drafts", room)]
            if from_drafts and expected("drafts", from_drafts) >= (expected(source, given) if given else 0.0):
                given, source = from_drafts, "drafts"
            unchecked = drafted if drafted and source != "drafts" else []  # held against what the line chooses all the same
            ends = next((i for i, token in enumerate(given) if token in stop), None)
            if ends is not None:
                given = given[: ends + 1]  # writing ends at that token if it holds: what follows it would be read for nothing
            k = len(given)
            asked = None
            if drafting:
                # This pass writes at least one token, and the next at least one after its drafts.
                asked = worth("drafts", max(0, min(most, max_tokens - written - 2)))
                if not asked and max_tokens - written > 1 and passes % PROBE_EVERY == PROBE_EVERY - 1:
                    asked = 1  # now and then one, not checked, to see whether they have become worth checking again
            passing = True
            out = one_pass(line, job, feed_line + given, rewind=back_line, last=k + 1, sampling=sampling, at=at,
                           draft=asked, sure_above=sure_above)
            passing, passes, beyond = False, passes + 1, 0  # until a token is given, a failure leaves the job to its caller
            choices = out.tokens
            kept = 0
            while kept < k and choices[kept] == given[kept]:
                kept += 1
            if unchecked:
                record["drafts"][0 if unchecked[0] == choices[0] else 1] += 1
            taken = choices[: min(kept + 1, max_tokens - written)]
            if k and source != "guesser":  # the guesser's are counted where its text is held against the line's
                record[source][0] += kept
                record[source][1] += kept < k  # a pass that ends in a miss shows one guess wrong
            if kept_from is not None and kept:
                kept_from[source] = kept_from.get(source, 0) + kept
            with lock:
                text.extend(taken)
            for i, token in enumerate(taken):
                beyond = k - i  # guess i and those after it have been read; the token the pass chose after them has not
                yield token, i < kept
                if token in stop:
                    return
            written += kept + 1
            back_line = k - kept
            at = out.read - back_line
            feed_line = [choices[kept]]
            # Drafts follow the token this pass chose after the guesses that held: the job stands there once it reads it.
            drafted = list(out.drafts) if out.drafted_after is not None and out.drafted_after == at + 1 else []
    finally:
        if beyond and not passing:
            # The line has read tokens that are not the text, or are its last token: taken back. A line that cannot
            # take them back forgets the job, which is then not kept.
            try:
                for agent, ref in line:
                    agent.rewind(ref, job, beyond)
            except Exception:
                try:
                    stop_and_forget(line, job)
                except Exception:
                    pass  # a device that cannot be reached has lost the job anyway, and keeps nothing of it
        with lock:
            run["number"] += 1  # whatever still arrives is ignored
            run["dead"] = True
        # The guesser is told to stop in the background: one that cannot be reached must not hold
        # back the end of the answer. A run that was set off a moment ago may not have reached it
        # yet, so the stop is sent now and again once every run's stream has ended.
        def close() -> None:
            for _ in range(2):
                try:
                    helper.stop(job, helper_ref)
                except Exception:
                    return
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    with lock:
                        if run.get("taking", 0) <= 0:
                            break
                    time.sleep(0.002)

        if helper is not None:
            threading.Thread(target=close, daemon=True).start()


class Signal(Protocol):
    """Something that becomes true at some point, such as "the main line has
    a free seat". Whoever decides that (dispatch) sets it; a
    ``threading.Event`` is one."""

    def is_set(self) -> bool: ...

    def wait(self, timeout: float | None = None) -> bool: ...


def helper_job(job: str) -> str:
    """The name a helper's copy of ``job`` goes under on its devices. Each
    copy has its own name, so the copies never share state."""
    return f"{job}/helper"


def _same_model(a: Line, b: Line) -> None:
    def model(line: Line):
        return {(ref.weights, ref.quantization, ref.compute_dtype, ref.version) for _, ref in line}

    if len(model(a) | model(b)) != 1:
        raise ValueError("the two lines are not the same model: one cannot stand in for the other unchecked")


def check_helper(main: Line, helper: Line) -> None:
    """A helper may run a second copy of the main line's jobs only if it is
    the same model and uses none of the main line's devices."""
    _same_model(main, helper)
    shared = {agent.name for agent, _ in main} & {agent.name for agent, _ in helper}
    if shared:
        raise ValueError(f"the helper may not use a device of the main line: {sorted(shared)}")


def check_numerics(main: Line, helper: Line, admitted: Collection[frozenset] = ()) -> None:
    """A helper's answer is used unchecked in place of the main line's, so
    every device of the helper must compute as every device of the main line
    does: the same engine at the same precision, by each device's own
    account. A pair that does not is refused, unless it is among those
    ``admitted`` (pairs of device names): then whoever admitted it answers
    for their numbers being close enough."""
    for agent, ref in main:
        for other, other_ref in helper:
            if frozenset((agent.name, other.name)) in admitted:
                continue
            mine, theirs = agent.numerics(ref), other.numerics(other_ref)
            if tuple(mine) != tuple(theirs):
                raise ValueError(
                    f"{other.name} computes with {theirs[0]} in {theirs[1]}, {agent.name} with {mine[0]} in {mine[1]}: "
                    "one's answer cannot be used for the other's unchecked"
                )


def stop_and_forget(line: Line, job: str) -> None:
    """Tell every device of a line to cancel a job's work and forget the job.
    Does not wait: the work ends when the token it is on is done."""
    for agent, ref in line:
        agent.drop(job, ref, stop=True)


def stopped_for_sure(line: Line, job: str, ask_every: float = 30.0) -> None:
    """Tell a copy to stop, forget it, and wait until every device says none
    of its work is running any more. Only then are its seats free: a
    cancelled work chunk holds its seat until the token it was on is done,
    and the first "token" includes reading the whole prompt, which can take
    long. So a device that answers "still running" is asked again, for as
    long as it takes; only a device that cannot be reached ends the wait, by
    raising, and then nothing is known about its seat."""
    stop_and_forget(line, job)
    for agent, ref in line:
        while not agent.idle(job, ref, ask_every):
            pass


def ended_for_sure(line: Line, job: str, ask_every: float = 30.0) -> None:
    """Wait until every device says none of the job's work is running, and
    leave what they remember about it in place."""
    for agent, ref in line:
        while not agent.idle(job, ref, ask_every):
            pass


def stopped_and_remembered(line: Line, job: str, known: int, ask_every: float = 30.0) -> int:
    """Stop a job's work on a line, keep what the line has read of it, and
    say how many tokens that is.

    Work stops after the token it is on, so every device is left with whole
    tokens; but they need not agree. On a line over several devices a pass
    that was stopped halfway has been read by the first and not by the last,
    and a device may have read a token it wrote that never reached whoever
    was taking them. So each device is asked, and those ahead take back what
    the others have not read, or what lies beyond the ``known`` tokens the
    caller can name."""
    for agent, ref in line:
        agent.stop(job, ref)
    ended_for_sure(line, job, ask_every)
    read = [agent.tokens_read(ref, job) for agent, ref in line]
    stands = min(*read, known)
    for (agent, ref), had in zip(line, read):
        if had > stands:
            agent.rewind(ref, job, had - stands)
    return stands


def fork_from(line: Line, kept: str, job: str, upto: int) -> None:
    """A new job on every device of a line that has read the first ``upto`` tokens of what a kept job read, each
    device copying its own memory of it (``DeviceAgent.fork``): nothing crosses between devices, and the kept job
    stays kept for others. ``CannotTakeBack`` from a device whose memory of it cannot be cut back to ``upto``."""
    for agent, ref in line:
        agent.fork(ref, kept, job, upto)


def carry_on(line: Line, earlier: str, job: str, held: int, keep: int) -> None:
    """A new job takes over what a line remembers about an earlier one, and
    keeps the first ``keep`` of the ``held`` tokens it had read: the text the
    two have in common. The earlier job is forgotten.

    Each device hands the state to itself under the new name, which copies
    it once; while that happens the device holds it twice."""
    for agent, ref in line:
        agent.give_state(ref, earlier, (agent, ref), as_job=job)
        agent.drop(earlier, ref)
        if held > keep:
            agent.rewind(ref, job, held - keep)


def take_over(
    helper: Line,
    main: Line,
    job: str,
    tokens: Sequence[int],
    max_tokens: int,
    main_free: Signal,
    sampling: Sampling = Sampling(),
    stop: Collection[int] = (),
) -> Iterator[tuple[int, bool]]:
    """A helper starts writing at once; the main line takes over when it is free.

    The helper's tokens are delivered as they are written. After each one,
    ``main_free`` is looked at. Once it is set, the helper is stopped and
    forgotten, and the main line reads the prompt and everything delivered so
    far in one go, then writes the rest. Only text changes hands. Yields each
    token with whether the helper wrote it.

    The helper stops before the main line starts reading, so there is a pause
    at the changeover. Both lines must be the same model: what the main line
    continues is the helper's text, taken as its own.
    """
    _same_model(helper, main)
    written, handed_over = [], False
    stream = generate(helper, helper_job(job), tokens, max_tokens, sampling, stop)
    try:
        for token in stream:
            written.append(token)
            yield token, True
            # No hand-over once the answer has ended: the main line would write past its end.
            if len(written) < max_tokens and token not in stop and main_free.is_set():
                handed_over = True
                break
    finally:
        stream.close()
        try:
            stop_and_forget(helper, helper_job(job))
        except Exception:
            # Once the hand-over is decided the answer must go on: a helper that
            # cannot be reached to clean up is no reason to cut the answer short.
            if not handed_over:
                raise
    if handed_over:  # otherwise the helper wrote the whole answer, or ended it itself
        for token in generate(main, job, [*tokens, *written], max_tokens - len(written), sampling, stop):
            yield token, False


class _Hedge:
    """The tokens of a hedged job; see ``hedged``."""

    def __init__(
        self, main, helper, job, tokens, max_tokens, main_free, sampling, on_stopped, ask_every, stop, main_reads,
        forget_main,
    ):
        self._ends_at, self._main_reads, self._forget_main = frozenset(stop), main_reads, forget_main
        # About the main line's copy: whether it began, the tokens it gave (also any it gave
        # after it was told to stop), whether it wrote its answer to the end, whether it failed.
        self.main_began = self.main_ended = self.main_failed = False
        self.main_wrote: list[int] = []
        self._on_stopped, self._ask_every = on_stopped, ask_every
        self._lines = {"main": (main, job), "helper": (helper, helper_job(job))}
        self._events: queue.Queue = queue.Queue()
        self._stop = {name: threading.Event() for name in self._lines}
        self._main_free, self._pending, self._closed = main_free, None, False
        self._adopted, self._adopted_ended = None, False
        self.cleanup_errors: list[Exception] = []  # a copy that could not be told to stop
        self._threads = [
            threading.Thread(target=self._copy, args=(name, list(tokens), max_tokens, sampling), daemon=True)
            for name in self._lines
        ]
        for thread in self._threads:
            thread.start()

    def _copy(self, name: str, tokens: list[int], max_tokens: int, sampling: Sampling) -> None:
        """One copy of the job, in its own thread. It reports every token, and
        cleans up after itself if it is told to stop."""
        line, job = self._lines[name]
        stop, ended_by_itself = self._stop[name], False
        try:
            if name == "main" and self._main_free is not None:
                while not self._main_free.wait(0.01):
                    if stop.is_set():
                        return
            if stop.is_set():  # answered elsewhere in the meantime: do not read the prompt for nothing
                return
            if name == "main":
                self.main_began = True
                if self._main_reads is not None:
                    tokens = list(self._main_reads())
            stream = generate(line, job, tokens, max_tokens, sampling, self._ends_at)
            try:
                for token in stream:
                    if name == "main":
                        self.main_wrote.append(token)
                    if stop.is_set():
                        break
                    self._events.put((name, "token", token))
            finally:
                stream.close()
            if not stop.is_set():
                ended_by_itself = True
                self.main_ended = name == "main" or self.main_ended
                self._events.put((name, "end", None))
        except Exception as error:  # reported to whoever is reading, never lost in the thread
            if not stop.is_set():
                self.main_failed = name == "main" or self.main_failed
                self._events.put((name, "failed", error))
            # Told to stop, a pass on its way down a line ends in an error: that is the stop, not a failure.
        finally:
            released = True
            if not ended_by_itself:  # stopped or failed: only its devices know whether it still holds a seat
                try:
                    if self._remembered(name):
                        for agent, ref in line:
                            agent.stop(job, ref)
                        ended_for_sure(line, job, self._ask_every)
                    else:
                        stopped_for_sure(line, job, self._ask_every)
                except Exception as error:
                    released = False
                    self.cleanup_errors.append(error)
            if self._on_stopped is not None:
                self._on_stopped(name, released)

    def _remembered(self, name: str) -> bool:
        return name == "main" and not self._forget_main

    def _lose(self, name: str) -> None:
        """Tell one copy to stop. The devices cancel its work and forget it
        once the token it is on is done; nobody waits for that here. The main
        line's copy is only stopped, if forgetting it was left to the caller."""
        if not self._stop[name].is_set():
            self._stop[name].set()
            line, job = self._lines[name]
            try:
                if self._remembered(name):
                    for agent, ref in line:
                        agent.stop(job, ref)
                else:
                    stop_and_forget(line, job)
            except Exception as error:  # its own thread tries again when it stops
                self.cleanup_errors.append(error)

    def _decide(self) -> Iterator[tuple[int, bool]]:
        held, failed = [], {}
        while True:
            name, what, value = self._events.get()
            if what == "closed":
                return
            if what == "failed":
                failed[name] = value
                if len(failed) == 2:
                    raise failed["main"]
            elif name == "helper" and what == "token":
                held.append(value)
            elif name == "helper":  # the helper finished first: its whole answer is adopted
                self._adopted, self._adopted_ended = "helper", True
                self._lose("main")
                yield from ((token, True) for token in held)
                return
            else:  # the main line produced something first: the helper is not needed
                self._adopted = "main"
                self._lose("helper")
                break
        while what != "end":
            if what == "failed":
                raise value
            yield value, False
            name, what, value = self._events.get()
            while name == "helper":  # late reports from the helper
                name, what, value = self._events.get()
            if what == "closed":
                return
        self._adopted_ended = True

    def __iter__(self) -> _Hedge:
        return self

    def __next__(self) -> tuple[int, bool]:
        if self._closed:
            raise StopIteration
        if self._pending is None:
            self._pending = self._decide()
        try:
            return next(self._pending)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Stop reading. Every copy is told to stop and is forgotten, except
        the one whose answer was used in full: its state is what the job goes
        on from. An answer that was cut short, by the reader or by a failure,
        leaves nothing behind."""
        if not self._closed:
            self._closed = True
            for name in self._lines:
                if not (name == self._adopted and self._adopted_ended):
                    self._lose(name)
            self._events.put(("", "closed", None))  # wakes a reader waiting in another thread

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until both copies have stopped and cleaned up."""
        for thread in self._threads:
            thread.join(timeout)
        return not any(thread.is_alive() for thread in self._threads)

    def __del__(self) -> None:
        self.close()


def hedged(
    main: Line,
    helper: Line,
    job: str,
    tokens: Sequence[int],
    max_tokens: int,
    main_free: Signal | None = None,
    sampling: Sampling = Sampling(),
    on_stopped: Callable[[str, bool], None] | None = None,
    ask_every: float = 30.0,
    stop: Collection[int] = (),
    main_reads: Callable[[], Sequence[int]] | None = None,
    forget_main: bool = True,
) -> _Hedge:
    """Give the same job to the main line and to a helper; use one answer.

    The main line does what it would do alone: it starts when ``main_free``
    is set (at once if none is given) and its tokens are delivered as they are
    written. What it would do alone may be less than reading ``tokens``: if
    the main line already remembers the start of them, ``main_reads`` says
    so. It is called when the main line's copy is about to start, and gives
    the tokens that copy still has to read; the helper always reads them all.
    The helper starts at once, and its answer is held back. If the
    helper has the whole answer before the main line has produced its first
    token, that answer is delivered in one piece and the main line is
    stopped. Otherwise the helper is stopped and nothing of its is used.

    So the first token and the last are never later than the main line alone,
    as long as the helper takes nothing the main line needs: the two lines
    may not share a device. Yields each token with whether the helper wrote
    it; the job's state afterwards is under ``job`` on the main line, or under
    ``helper_job(job)`` on the helper's when the helper's answer was used.

    ``on_stopped`` is called with "main" or "helper" once that copy has
    ended, and with whether its devices confirmed it holds no seat any more
    (they are asked every ``ask_every`` seconds until they do; ``False`` means
    a device could not be reached, so its seat cannot be counted as free).
    For the copy that lost, that is later than the answer.

    With ``forget_main`` off, the main line's copy is stopped but never
    forgotten here, whoever answered and however it ended: what it has read
    is left on the main line under ``job``, and keeping or forgetting it is
    for whoever is told by ``on_stopped``.
    """
    check_helper(main, helper)
    return _Hedge(main, helper, job, tokens, max_tokens, main_free, sampling, on_stopped, ask_every, stop, main_reads,
        forget_main,
    )


def move_cut(job: str, old: Line, new: Line) -> None:
    """Carry on a job on a different layout of the same model.

    The chunks of ``new`` must already be loaded. What each old chunk
    remembers about the job is collected layer by layer and given to whichever
    new chunk now holds that layer; old chunks that are not part of the new
    layout then forget the job. Nothing is recomputed.
    """
    states = [agent.export_state(ref, job) for agent, ref in old]
    read = {state.tokens_read for state in states}
    if len(read) != 1:
        raise ValueError(f"the chunks of the old layout disagree on how much of {job} was read: {sorted(read)}")
    layers = {number: state for part in states for number, state in part.layers.items()}
    tables = {number: table for part in states for number, table in part.tables.items()}  # wherever the table step was held
    chosen = {number: kept for part in states for number, kept in part.chosen.items()}  # likewise what positions are chosen by
    merged: JobState = replace(states[0], layers=layers, tables=tables, chosen=chosen)
    for agent, ref in new:
        agent.import_state(ref, job, merged)
    kept = {(agent.name, ref) for agent, ref in new}  # by name: two handles on one device are one device
    for agent, ref in old:
        if (agent.name, ref) not in kept:
            agent.drop(job, ref)
