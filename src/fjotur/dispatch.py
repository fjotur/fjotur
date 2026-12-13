"""Dispatch: which waiting job starts where.

Decisions only. A rule is shown the jobs that have not reached the main line
and how many seats are free, and answers with what to start. It never touches
a device, a connection or a clock; carrying its answers out is execution's
part (``jobs.py``).

The main line is whatever placement chose as the layout the work is held to:
what the fastest device that holds the model would do alone. A helper is any
other line of the same model that shares no device with it.

Scope: one model, one main line.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol


@dataclass(frozen=True)
class Queued:
    """A job that has not started on the main line. ``copied`` means a helper
    has been given a copy of it already, so it gets no second one. ``behind``:
    for a batch job, how many more jobs of the same batch whoever sent it
    still holds and will send after it (``HelpTheWaiting``'s give_margin)."""

    job: str
    copied: bool = False
    kind: str = "interactive"
    behind: int = 0
    may: frozenset | None = None  # the helpers it may be given to or copied to; None: any (where its content may go)


@dataclass(frozen=True)
class Helper:
    """``slower``: how many times longer than the main line it takes to write a token (1: as fast)."""

    name: str
    free_seats: int
    slower: float = 1.0


@dataclass(frozen=True)
class Running:
    """A job being written on the main line. ``can_yield``: it is a batch job that can step aside now (written by
    the main line alone, whoever reads it able to have it go on from where it stopped)."""

    job: str
    kind: str = "interactive"
    can_yield: bool = False


@dataclass(frozen=True)
class View:
    """queue: jobs not yet on the main line, in arrival order.
    main_free_seats: seats of the main line not held by anything admitted to
        it, counting copies that were stopped but have not let go yet.
    running: jobs on the main line, in the order they started there.
    yielding: batch jobs told to step aside whose seats are not free yet."""

    queue: tuple[Queued, ...]
    main_free_seats: int
    helpers: tuple[Helper, ...] = ()
    main_seats: int = 1  # seats of the main line that can still be vouched for, free or not
    running: tuple[Running, ...] = ()
    yielding: int = 0


@dataclass(frozen=True)
class StartMain:
    """Start a job on the main line. With ``guesses``, a smaller model
    proposes that many tokens a round and the main line checks them in one
    pass; the job goes back to plain writing if the guesses kept per round,
    averaged over the last few rounds, fall below ``give_up_below``."""

    job: str
    guesses: int = 0
    give_up_below: float = 0.0
    # What a pass of the main line costs with 0, 1, ... guesses to check, where that was measured:
    # with it, a guesser that is never waited for is dropped once its guesses stop paying.
    pass_ms: tuple[tuple[int, float], ...] = ()


@dataclass(frozen=True)
class StartCopy:
    """Give a helper a copy of a job. Its answer is held back and used only
    if it is whole before the main line has written the job's first token."""

    job: str
    helper: str


@dataclass(frozen=True)
class StartOnHelper:
    """Give a job to a helper outright: the helper writes it, and the main
    line never does. The job leaves the line."""

    job: str
    helper: str


@dataclass(frozen=True)
class YieldMain:
    """A batch job on the main line stops after the token it is on and gives its seat up; it goes on later from what
    it has written, which an engine that computes the same whatever else shares the pass writes on exactly as it
    would have."""

    job: str


Action = StartMain | StartCopy | StartOnHelper | YieldMain


class Dispatch(Protocol):
    def decide(self, view: View) -> Sequence[Action]:
        """Called after every arrival and every ending, and again after its
        own answers are carried out, until it answers with nothing."""
        ...


class HelpTheWaiting:
    """The main line serves interactive jobs first and batch jobs after them,
    each in arrival order. A helper with a free seat runs a copy of a job
    that is still waiting. When every seat of the main line is taken and an
    interactive job waits, a batch job on it steps aside (``YieldMain``).

    No job starts on the main line later than it would without helpers, so
    none is answered later, whatever the jobs' sizes and the helpers' speeds;
    the price is the work of copies that are thrown away. This is the rule
    the simulator's ``Hedge`` policy checks, with its defaults. An interactive
    job waits for no batch job: not for those that came before it, and not
    for those on the main line beyond the token each is on. A batch job may
    start later and be stopped and go on later; batch jobs are held to their
    average (as serving systems hold their offline class: Valve, HyGen).

    pick: which waiting job a helper copies. "last" takes the newest (it has
        the longest wait ahead, so a copy is most likely to matter), "first"
        the one next in line.
    min_waiting: helpers stay idle until this many jobs wait uncopied.
    patience: if given, a helper copies a job only when the copy stands a
        chance of being used. A copy is used only if it is whole before the
        job's turn comes on the main line, and a helper ``s`` times slower
        needs about ``s`` jobs' worth of the main line's work to pass first.
        So it copies a job only if (jobs ahead of it in the line) / (the main
        line's seats) + 1, the one being written counted whole, is at least
        ``s / patience``. With patience 2, helpers up to twice slower copy as
        they would without it, and one eight times slower waits until three
        jobs are ahead. Without it a slow helper writes copies nearly all of
        which are thrown away while the line is short: the simulator's
        ``hedging_patience`` shows what each patience keeps and saves. Fewer
        copies start no job later, so the promise above stands.
    give_margin: if given, a batch job may be given to a helper outright:
        the helper writes it and the main line never does. That is what adds
        to what the devices write together; a copy only ever saves one job's
        wait. A job given away can end later than on the main line alone, so
        it is done for batch jobs only, which are held to an average, and
        only where the job is expected to end no later on the helper: for a
        helper ``s`` times slower, (jobs ahead of it) / (the main line's
        seats) + 2, the one being written and the job itself counted whole,
        must be at least ``s * give_margin``. At 1 that is break-even as
        expected, which on the simulator made a tenth of the batch jobs late
        where the helper was only twice slower; at 1.5 batch jobs came out no
        worse than with copies alone at every speed and load tried, and under
        half a percent of them late (``hedging_give``). A helper with a free
        seat takes a job it may be given before it copies one. Interactive
        jobs are never given away: each of them is still never later.
        A batch job's ``behind`` counts as ahead of it here: the jobs of
        its batch not sent yet are the main line's to write too, so what is
        weighed is whether the whole batch ends sooner, not this one job. As
        a batch nears its end, fewer are behind, and a slow helper is given
        none of its last jobs, which would end after the main line's.
    interactive_first: interactive jobs start before batch jobs that came
        earlier, and a batch job steps aside for one when the main line is
        full. Without it every job is served in arrival order, as the
        simulator's ``Hedge`` is.
    """

    def __init__(self, pick: str = "last", min_waiting: int = 1, patience: float | None = None, give_margin: float | None = None,
                 interactive_first: bool = True) -> None:
        if pick not in ("first", "last"):
            raise ValueError(f"unknown pick rule {pick!r}")
        if patience is not None and patience <= 0:
            raise ValueError("patience is a positive number")
        if give_margin is not None and give_margin <= 0:
            raise ValueError("the margin for giving a job away is a positive number")
        self._pick, self._min_waiting, self.patience, self.give_margin = pick, min_waiting, patience, give_margin
        self.interactive_first = interactive_first

    def ahead_needed(self, slower: float, main_seats: int) -> float:
        """How many jobs must be ahead of a job in the line before a helper that much slower copies it."""
        if self.patience is None:
            return 0.0
        return max(0.0, (slower / self.patience - 1) * max(main_seats, 1))

    def ahead_needed_to_give(self, slower: float, main_seats: int) -> float | None:
        """How many jobs must be ahead of a batch job before a helper that much slower is given it; None: never given."""
        if self.give_margin is None:
            return None
        return max(0.0, (slower * self.give_margin - 2) * max(main_seats, 1))

    def decide(self, view: View) -> Sequence[Action]:
        # Interactive jobs go first, then batch jobs, each in arrival order: a batch job is held to an average,
        # an interactive one to its own time (priority scheduling, as serving systems do).
        line = sorted(view.queue, key=lambda entry: entry.kind == "batch") if self.interactive_first else list(view.queue)
        if view.main_free_seats > 0 and line:
            return [StartMain(entry.job) for entry in line[: view.main_free_seats]]
        # The main line is full and an interactive job waits: a batch job steps aside for it, the one that started
        # last (it has the least to write again), one for each interactive job not already being made room for.
        owed = sum(entry.kind != "batch" for entry in view.queue) - view.yielding
        if owed > 0 and self.interactive_first:
            stepping = [YieldMain(job.job) for job in reversed(view.running) if job.can_yield][:owed]
            if stepping:
                return stepping
        actions: list[Action] = []
        ahead = {entry.job: place for place, entry in enumerate(line)}
        batch = {entry.job for entry in view.queue if entry.kind == "batch"}
        standing = {entry.job: ahead[entry.job] + (entry.behind if entry.kind == "batch" else 0) for entry in view.queue}
        candidates = [entry.job for entry in line if not entry.copied]
        may = {entry.job: entry.may for entry in view.queue}
        for helper in view.helpers:
            needed = self.ahead_needed(helper.slower, view.main_seats)
            to_give = self.ahead_needed_to_give(helper.slower, view.main_seats)
            for _ in range(helper.free_seats):
                # A job whose content may not go to this helper is neither given nor copied to it.
                allowed = [job for job in candidates if may[job] is None or helper.name in may[job]]
                handed = [] if to_give is None else [job for job in allowed if job in batch and standing[job] >= to_give]
                if handed:
                    job = handed[-1]  # the one with the most ahead of it gains the most
                    candidates.remove(job)
                    actions.append(StartOnHelper(job, helper.name))
                    continue
                if not allowed or len(candidates) < self._min_waiting:
                    break
                within_reach = [job for job in allowed if ahead[job] >= needed]
                if not within_reach:
                    break  # nothing has enough ahead of it for this helper; a faster one may still copy
                job = within_reach[-1 if self._pick == "last" else 0]
                candidates.remove(job)
                actions.append(StartCopy(job, helper.name))
        return actions


@dataclass(frozen=True)
class GuessCosts:
    """What decides whether a smaller model guessing ahead pays. All measured
    for one pair of models on the devices in question.

    write_ms: the main line writing one token alone.
    pass_ms: number of guesses -> the main line's one pass over the token it
        is on plus that many guesses.
    guess_ms: the guesser writing one token.
    trip_ms: one round trip to the guesser, which is asked once per guess.
    accept: chance that a guess is what the main line would choose, given
        that the ones before it in the round were.
    """

    write_ms: float
    pass_ms: Mapping[int, float]
    guess_ms: float
    accept: float
    trip_ms: float = 0.0

    def round_ms(self, guesses: int) -> float:
        return guesses * (self.guess_ms + self.trip_ms) + self.pass_ms[guesses]

    def expected_tokens(self, guesses: int) -> float:
        """Per round: the kept guesses, then one token of the main line's own."""
        return 1 + sum(self.accept**i for i in range(1, guesses + 1))

    def gain(self, guesses: int) -> float:
        """Predicted speed against plain writing; above 1 is faster."""
        return self.expected_tokens(guesses) * self.write_ms / self.round_ms(guesses)

    def break_even(self, guesses: int) -> float:
        """Guesses that must be kept per round for a round to cost no more
        than writing the same tokens plainly."""
        return self.round_ms(guesses) / self.write_ms - 1


def choose_guesses(costs: GuessCosts, min_gain: float = 0.10) -> tuple[int, float]:
    """How many guesses a round, and the gain predicted for it; 0 guesses if
    none is predicted to be faster by at least ``min_gain``."""
    best = max(costs.pass_ms, key=costs.gain, default=None)
    if best is None or costs.gain(best) < 1 + min_gain:
        return 0, 1.0
    return best, costs.gain(best)


class GuessAheadForBatch:
    """Another rule's decisions, with a guesser that is never waited for
    added to batch jobs it starts on the main line.

    ``pass_ms`` is what one pass of the main line was measured to cost over
    the token it is on and 0, 1, ... guesses, on the layout in question. How
    many guesses a pass checks is settled while writing, from those costs
    and from how often the guesses are being kept, and a guesser whose
    guesses stop paying is dropped; here it is only said how many may be
    checked at most, which is as many as were measured. Batch jobs only, for
    the reason ``GuessForBatch`` gives."""

    def __init__(self, inner: Dispatch, pass_ms: Mapping[int, float]) -> None:
        if 0 not in pass_ms or len(pass_ms) < 2:
            raise ValueError("the cost of a pass is needed with no guess and with at least one")
        self._inner = inner
        self.guesses = max(pass_ms)
        self._pass_ms = tuple(sorted(pass_ms.items()))

    def decide(self, view: View) -> Sequence[Action]:
        waiting = {entry.job: entry for entry in view.queue}
        return [
            replace(action, guesses=self.guesses, pass_ms=self._pass_ms)
            if isinstance(action, StartMain) and waiting[action.job].kind == "batch" and not waiting[action.job].copied
            else action
            for action in self._inner.decide(view)
        ]


class GuessForBatch:
    """Another rule's decisions, with guessing added to batch jobs it starts
    on the main line.

    Guessing changes how long a job holds its seat. On average it is shorter
    (that is the condition for choosing it), but a single job can come out
    longer, and then whatever waits behind it starts later. So it is given
    only to batch jobs, which are held to an average; interactive jobs are
    started exactly as the wrapped rule says.

    An interactive job queued behind a guessing batch job can be delayed by
    it, and this rule does not prevent that. Measured on 32 prompts, a
    guessing job freed its seat earlier in 30 and up to 0.11 s later in 2
    (up to 0.30 s with a guesser that is never right), so holding guessing
    back whenever an interactive job waits would cost more than it saves.
    The per-request guarantee carries that bound as an exception.
    """

    def __init__(self, inner: Dispatch, costs: GuessCosts, min_gain: float = 0.10) -> None:
        self._inner = inner
        self.guesses, self.predicted_gain = choose_guesses(costs, min_gain)
        self._give_up_below = costs.break_even(self.guesses) if self.guesses else 0.0
        self._pass_ms = tuple(sorted({0: costs.write_ms, **costs.pass_ms}.items()))

    def decide(self, view: View) -> Sequence[Action]:
        actions = self._inner.decide(view)
        if not self.guesses:
            return actions
        waiting = {entry.job: entry for entry in view.queue}
        return [
            replace(action, guesses=self.guesses, give_up_below=self._give_up_below, pass_ms=self._pass_ms)
            if isinstance(action, StartMain) and waiting[action.job].kind == "batch" and not waiting[action.job].copied
            else action
            for action in actions
        ]
