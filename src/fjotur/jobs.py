"""Carrying out what dispatch decides: the line of waiting jobs.

Jobs for one model arrive here. After every arrival and every ending the
dispatch rule is asked what to start, and its answers are carried out through
the coordinator: a job starts on the main line, or a helper is given a copy
whose answer is held back.

This is the only thing that admits work to the seats it was given, and it
counts them itself. A seat counts as free again when the device that held the
work says the work has ended, not when the answer was decided: a copy that
lost keeps its seat until the token it was on is done.

Scope: one model, one main line, whole jobs (a prompt in, an answer out).
Once a job's answer has been delivered the devices are told to forget the
job, since state left behind would fill their memory.

The exception is ``keep``: the main line may go on remembering the last few
jobs it answered by itself. A later job whose prompt starts with the text of
one of them (the next turn of a conversation: the same messages, the answer,
and something new) takes that state over and reads only what is new. Whether
that happens is decided from the tokens alone; nothing is told to the caller,
and a job that finds nothing kept, or cannot take it over, reads its whole
prompt as before.
"""

from __future__ import annotations

import math
import queue
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from .contract import ChunkRef, Sampling
from .coordinate import (
    Line, Within, check_helper, check_numerics, chooses_within, draws_narrowed, ended_for_sure, scored_by, generate, guess_ahead, guess_and_check, hedged, helper_job,
    stop_and_forget, stopped_and_remembered, stopped_for_sure, fork_from, read_only, Pieces,
)
from .engine import CannotTakeBack, NoRoom
from .place import DraftCosts
from .starts import LEAST, Kept, Starts
from .dispatch import Dispatch, Helper, Queued, Running, StartCopy, StartMain, StartOnHelper, View, YieldMain

_END = object()
MAIN = "main"  # the line kept beginnings are on: this queue's main line


class LineLost(Exception):
    """No seat of the main line can be vouched for any more: every one was
    held by work whose device could not be asked whether it had ended."""

    @property
    def brief(self) -> str:
        """What a person is shown: the words themselves, unless a kind says them shorter (the whole stays ``str``)."""
        return str(self)


# Said whole to whoever asks, and not as the cause in brackets (``NotServed.brief``): what is to be done stands in it.
NOT_STARTED = ("The model has not started: the computer it runs on is short of memory. Closing some programs there, or keeping less "
               "for its owner, lets it start.")


class NotServed(LineLost):
    """Nothing serves the model now: no layout of it stands (its devices do not hold it, or none has come), and
    the words say why. Told apart from a line lost under a job (``code`` "not_served"): asking again at once gets
    the same answer, until the pool's devices or its settings change."""

    code = "not_served"

    def __init__(self, *args, cause: str = "") -> None:
        super().__init__(*args)
        self._cause = cause

    @property
    def brief(self) -> str:
        """The kind of cause in a sentence, or nothing. Not the words themselves: they name the pool's machines and
        what each holds, which are its owner's to read (the page, ``pool.json``, the log) and not for whoever asks
        with a key, which may have been handed to another program or person."""
        return self._cause


class NoRoomHere(LineLost):
    """Not served: no device of its line had room for the job (what it is to remember, or the passes it needs) for
    as long as it may wait for some. Said to its caller with why (``code`` "no_room"): as far as the device said, how
    many positions it was to remember (``positions``) and how far it had read (``read``); None where it did not say."""

    code = "no_room"

    def __init__(self, message: str, positions: int | None = None, read: int | None = None) -> None:
        super().__init__(message)
        self.positions, self.read = positions, read

    @property
    def brief(self) -> str:
        """One sentence a person can read: how many positions there was no room to remember, and how far the prompt
        was read, where the device said them. The device's reckoning of its memory is the whole (``str``)."""
        said = ("no device had room for this request" if self.positions is None
                else f"no device had room to remember {self.positions} positions for this request")
        return said if self.read is None else f"{said} (it stopped after reading {self.read} tokens of it)"


class TooLongNow(LineLost):
    """Not put in: the prompt fills every position of the layout that stands. It was taken while the model was served
    for more, and laid out for fewer before the job was put in, or before it was carried on. ``tokens``: how long the
    prompt is; ``context``: how many positions a request may fill now. Waiting does not help, and nothing was read."""

    code = "too_long"

    def __init__(self, tokens: int, context: int) -> None:
        super().__init__(f"the prompt is {tokens} tokens; the model is served for at most {context} now, "
                         "the prompt and the answer together")
        self.tokens, self.context = tokens, context


@dataclass(frozen=True)
class Reading:
    """How far a job's prompt has been read, before anything of its answer: ``done`` positions of ``total``."""

    done: int
    total: int


class Busy(LineLost):
    """Not put in: the seats are all taken and the wait for one is reckoned longer than the caller is let wait
    (``JobQueue.expected_wait``). ``retry_after`` is that reckoning, in whole seconds, for the caller to come back
    after. A kind of ``LineLost`` so every format answers it as the model being unable to take work now; nothing was
    started, so nothing is carried."""

    def __init__(self, message: str, retry_after: int) -> None:
        super().__init__(message)
        self.retry_after = retry_after


ENDING_S = 30.0  # a job that writes no more gives its seat up within this (what is under way ends first: a piece of a prompt
                 # at the longest); one that has not is on a device that does not answer, and nobody knows when it will
SEAT_TIMES_KEPT = 20  # how many of the main line's last seat holdings the wait for a seat is reckoned from


class Outside(LineLost):
    """The main line goes through a device the job's content may not go to (where it may go was said with it, when it
    was approved): it waits for a line within those machines, as for any line that cannot take it now."""


def on_machines(device: str, machines) -> bool:
    """Whether a device is one of these machines' (a device is named machine.kind, or by the machine alone)."""
    return device in machines or device.split(".")[0] in machines


class Yielded(Exception):
    """A batch job stepped aside on the main line for an interactive one: every token it wrote is out, nothing of it
    is wrong, and whoever reads it puts it in again with those tokens to go on from there (``Carried``)."""


@dataclass(eq=False)
class _Job:
    name: str
    tokens: list[int]
    max_tokens: int
    sampling: Sampling
    ends_at: frozenset = frozenset()
    out: queue.Queue = field(default_factory=queue.Queue)
    main_free: threading.Event = field(default_factory=threading.Event)
    stop: threading.Event = field(default_factory=threading.Event)
    hedge: object = None
    on_main: bool = False  # past the line: started on the main line, or no longer needs to
    main_copy_gone: bool = False
    finished: bool = False
    helper: str | None = None
    kind: str = "interactive"
    guessed: bool = False  # written with a guesser, which then remembers the job too
    drafted: bool = False  # written checking the main line's own drafts (``JobQueue``'s ``drafts``)
    copies_running: set = field(default_factory=set)  # of its two copies, those not yet confirmed ended
    carried: bool = False  # its work on the main line began from kept state
    reused: int = 0  # how many tokens of its prompt the main line did not read again, having begun from kept state
    began_from: str = ""  # the job whose kept state it began from
    began_key: str = ""  # ... and what that state is kept as
    opening: int = 0  # how many of its caller's prompt's last tokens open the answer; 0: not known
    begins: int = 0  # how many of its first tokens any conversation with the same instructions and tools begins with; 0: not known
    prompt_ends: int = 0  # where its caller's prompt ends in its tokens (before what it wrote, where it is carried on)
    read_kept: bool = False  # the main line was asked to keep it as it stood when its prompt was read (once)
    common_kept: bool = False  # ... and as it stood where its prompt parted from what the line kept (once)
    kept: bool = False  # the main line was left remembering it, for a later job to carry on from
    broken: bool = False  # its answer did not reach its end
    copy_used: bool = False  # a helper's copy answered it
    given: bool = False  # a helper was given it outright: the main line never writes it
    back: bool = False  # a helper that was given it would not begin it: it is the main line's now, and no helper's
    step_aside: threading.Event = field(default_factory=threading.Event)  # told to give its seat up (``YieldMain``)
    behind: int = 0  # a batch job: how many more of its batch are still to be sent after it (``Queued.behind``)
    machines: frozenset | None = None  # the machines its content may go to; None: any of the pool's
    caller: str = ""  # whose it is: what is kept of it starts only that caller's later jobs
    began_at: int = 0  # the order it started on the main line in
    within: Within | None = None  # a part of its answer kept to a form: written by the main line alone, never guessed
    seated_at: float | None = None  # when it took a seat of the main line, while it holds one


class Answer:
    """The tokens of one job as they are decided, each with whether a helper
    wrote it. A helper's answer arrives in one piece. Before them there may
    be ``Reading``: how far the main line has read the prompt. ``most``: how
    many tokens it may be, which can be fewer than its caller asked for."""

    def __init__(self, jobs: JobQueue, job: _Job) -> None:
        self._jobs, self._job, self._over, self.most = jobs, job, False, job.max_tokens

    def __iter__(self) -> Answer:
        return self

    def __next__(self) -> tuple[int, bool] | Reading:
        if self._over:
            raise StopIteration
        item = self._job.out.get()
        if item is _END:
            self._over = True
            raise StopIteration
        if isinstance(item, BaseException):
            self._over = True
            raise item
        return item

    @property
    def helper(self) -> str | None:
        """The helper that was last given the job or a copy of it (whose tokens are said ``by_helper``); None if none."""
        return self._job.helper

    @property
    def reused(self) -> int:
        """How many tokens of the prompt were not read again: the main line began from a beginning it kept."""
        return self._job.reused

    def close(self) -> None:
        """Stop reading. The job leaves the line, and whatever is running for it is stopped."""
        if not self._over:
            self._over = True
            self._jobs._abandon(self._job)
            # A reader on another thread may be waiting for the next token (the caller went away while the prompt was
            # read): it is woken, and ends. A job that never started puts nothing more in its line of tokens.
            self._job.out.put(_END)


class JobQueue:
    """helpers: name -> (line, seats). Each must be the same model as the main
    line and share no device with it.
    main_seats: how many jobs the main line runs at once. For "never later
    than the main line alone" it must be what the main line would use alone.
    admitted: pairs of device names whose numerics differ and were found
    close enough for one's answer to be used for the other's; any other
    helper that does not compute as the main line does is refused.
    guesser_apart: the guesser computes on a device of its own. It then
    writes ahead without pause and the main line never waits for it
    (``guess_ahead``). Otherwise the two take turns (``guess_and_check``),
    which is what was measured faster when both compute on one chip, where
    writing at the same time has them in each other's way.
    keep: how many answered jobs the main line goes on remembering, for a
    later job of the same caller that begins the same way (``starts``): it is
    forked from the one it shares most with (``keep_least`` tokens at the
    least) and reads only the rest, and that one stays remembered. A job that
    holds all of one remembered before it lets that one go; the least lately
    used goes when there are more. What they take in the devices' memory is
    not counted here yet.
    goes_back: how many tokens a job at rest on the main line can be taken
    back, the least its chunks say (``Engine.goes_back``); None, any number.
    Where it is a number, a kept job is of use only to a prompt that shares
    all of it but so many, and each job is also kept as it stood when its
    prompt was read, but for its last token (``starts``): the line then
    keeps twice as many.
    slower: helper -> how many times longer than the main line it takes to
    write a token, where that is known; the rule is told, and may hold a slow
    helper back from copies it could not finish in time.
    yields: batch jobs on the main line may step aside for interactive ones
    (``YieldMain``): one stops after the token it is on, gives its seat up
    once its devices say it has ended, and its reader is told ``Yielded``.
    Only for readers that put such a job in again (``Carried``); without it
    the rule is told no job can step aside.
    read_in: the main line reads a prompt longer than this so many positions
    a pass and says how far it has read (``Reading``) after each but the
    last. Only for a main line whose every chunk reads in pieces exactly
    (``Engine.reads_in_pieces``); 0 reads it in one pass. Said only for a
    job the main line writes by itself, without guesses. While another job
    holds a seat of the main line, a prompt's pieces are shorter, so that
    one writing there is not kept waiting behind them (``Pieces``).

    With helpers, the main line's copy of a job carries on from kept state
    exactly as it would alone, so each job is still never later than on the
    main line alone, given what the main line remembers when the job starts.
    A helper's copy reads everything. What the main line remembers can be
    less than it would be alone: when a helper's answer is used, the main
    line has not read that answer, and the turn after reads it too (or reads
    everything, if it no longer counts as continuing what was kept). The
    main line's copy is stopped then, not forgotten: whatever it had read by
    then is kept, as far as the devices can say where they stand.
    """

    def __init__(
        self,
        rule: Dispatch,
        main: Line,
        main_seats: int,
        helpers: Mapping[str, tuple[Line, int]] | None = None,
        ask_every: float = 30.0,
        guesser: tuple[object, ChunkRef] | None = None,
        keep: int = 0,
        admitted: Collection[frozenset] = (),
        guesser_apart: bool = False,
        slower: Mapping[str, float] | None = None,
        yields: bool = False,
        read_in: int = 0,
        keep_least: int = LEAST,
        goes_back: int | None = None,
        keep_common: int = 0,
        drafts: DraftCosts | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._held_for: deque[float] = deque(maxlen=SEAT_TIMES_KEPT)  # seconds each of the last jobs held its seat
        self._slower = dict(slower or {})
        # Where the main line drafts with the model's own guessing layer (``Serving.drafts``) and what that costs: each
        # job not kept to a form is then written checking its drafts, once its prompt is read as any other's.
        self._drafts = drafts
        self._read_in = read_in
        self._yields = yields
        # Told of every token the main line writes for a job by itself (no guesses, no copy racing it), as it is handed
        # out, with how many jobs the main line held then and where in the job's text it was written; and of the job's
        # end there. For watching its pace (``pace``).
        self.on_token: Callable[[str, int, int], object] | None = None
        self.on_main_ended: Callable[[str], object] | None = None
        self._began = 0  # jobs started on the main line so far, for their order
        self.stepped_aside = 0  # batch jobs that gave their seat up for an interactive one
        # What became of the copies helpers were given: one that was used answered its job before the main
        # line reached it; one thrown away was work for nothing.
        self.copies = {"started": 0, "used": 0, "thrown away": 0}
        # Jobs given to a helper outright (the main line never wrote them), and how many of those came out whole.
        self.given = {"started": 0, "written": 0, "taken back": 0}
        self._guesser = guesser  # a smaller model that guesses ahead, for jobs the rule starts that way
        self._guesser_apart = guesser_apart
        self._rule, self._main, self._main_seats, self._ask_every = rule, main, main_seats, ask_every
        self._helpers = dict(helpers or {})
        for line, _ in self._helpers.values():
            check_helper(main, line)
            check_numerics(main, line, admitted)
        # Every helper there has been, for telling its devices to forget a job after it has gone from the line's helpers.
        self._lines: dict[str, Line] = {name: line for name, (line, _) in self._helpers.items()}
        self._lock = threading.RLock()
        self._jobs: dict[str, _Job] = {}  # not finished, in arrival order
        self._names: set[str] = set()  # taken until every copy of the job has ended and been forgotten
        self._main_lost = 0  # seats of the main line that nobody can vouch for
        self._on_main: set[str] = set()  # jobs holding a seat of the main line
        self._held = self._over = False  # nothing new is started; another line stands in this one's place
        # Seats of it about to be free: whose, and since when that one writes no more (its answer given whole or failed, or
        # its reader gone) and its devices have yet to confirm that it ended. Of the seat, not of the job: one answered by a
        # helper is done with while its copy on the main line is still being stopped.
        self._ending: dict[str, float] = {}
        self._on_helper: dict[str, set[str]] = {name: set() for name in self._helpers}
        # A copy that could not be confirmed stopped or forgotten. Its seat stays counted as taken.
        self.cleanup_errors: list[Exception] = []
        self._keep = keep

        # What the main line goes on remembering of answered jobs (``starts``): a later job of the same caller that
        # begins the same is forked from one, and reads only what is new.
        # Two for a job where its read prompt is kept too: ``keep`` still counts conversations.
        # ... and so many more for what new conversations have in common (``keep_common``, below).
        keep_common = keep_common if keep > 0 and goes_back is not None else 0
        self._starts = Starts(time.monotonic, least=keep_least, most_on_a_line=keep * (1 if goes_back is None else 2),
                              most_common=keep_common)
        # A line whose jobs cannot be taken back part of the way also keeps each job as it stood when its prompt was
        # read (``starts``): what it wrote is kept too, but a next turn shares all of it only where the chat format
        # writes it back as it was written.
        # ... and as it stood where its prompt parted from the caller's kept jobs: a new conversation begins as the
        # last one did and shares all of neither that one's prompt nor its answer, so what the two have in common is
        # kept by itself, for the next new one: ``keep_common`` of them at the most, each a job's memory more on
        # the main line's devices, counted apart from the conversations (none unless whoever lays the line out has
        # that room: 0).
        self._goes_back, self._keeps_read, self._keep_least = goes_back, goes_back is not None, keep_least
        self._keep_common = keep_common
        self.kept_in_common = 0  # how many times a job was kept where its prompt parted from what was kept
        # How work on the main line began: from kept state, or reading everything; "lost" counts
        # those that found kept state and could not take it over. A job a helper answered before
        # the main line began it is in none of them.
        self.began = {"carried on": 0, "read whole": 0, "lost": 0}
        self.let_go_for_room = 0  # kept beginnings let go because a job's devices had no room for it
        # Jobs that could not be kept as they stood when their prompt was read, and why the last could not (for the log).
        self.not_kept, self.not_kept_why = 0, ""
        self._gone_callers: set[str] = set()  # whose jobs are no longer kept (``forget_caller``)
        # Kept state that a copy on the main line had taken over and that could not be kept when
        # the copy was stopped for a helper's answer: the devices could not say where they stood.
        self.kept_lost_to_helpers = 0

    def _keep_job(self, job: _Job, read: list[int]) -> None:
        """The main line still remembers this job, having read these tokens: keep that for the same caller's later
        jobs, and forget the least lately used kept job if the line now keeps too many."""
        with self._lock:
            # (Of a batch's job while someone talks to the model, nothing: ``Starts.room_beside_people``.)
            job.kept = stays = job.kind != "batch" or self._starts.room_beside_people(MAIN, job.name)
            # Nothing of the job it began from is let go here: only its own read prompt, once kept, takes that place.
            let_go = self._starts.keep(job.name, job.caller, MAIN, read, back=self._goes_back, held=0, prompt=job.prompt_ends,
                                       batch=job.kind == "batch") if stays else []
        if not stays:
            self._forget(self._main, job.name)
        self._let_go(let_go)

    def _keep_read(self, job: _Job, reach: int, common: bool = False) -> None:
        """Keep the job as it stands, having read the first ``reach`` tokens of its prompt: a copy on every device of
        the main line, for the same caller's later jobs. Not kept where a device has no room for the copy, or no
        longer has the job: the job goes on as it would have. ``common``: it stands where its prompt parts from what
        the line kept, and is kept for the caller's next new conversation rather than for this one's next turn.

        What this one takes the place of is let go before the copy is made, so that the line never holds more at once
        than it was laid out for: all but the state the job began from, which stays until the copy is there and is
        what the next turn goes on from where it could not be made."""
        key = f"{job.name}@{'common' if common else 'read'}"
        with self._lock:
            if key in self._names or job.caller in self._gone_callers:
                return
            if job.kind == "batch" and not self._starts.room_beside_people(MAIN, job.name, common):
                return
            if common and not self._starts.worth_a_place(MAIN, job.caller, reach):
                return
            self._names.add(key)
            let_go = self._starts.keep(key, job.caller, MAIN, job.tokens[:reach], back=self._goes_back, held=0, job=job.name,
                                       replaces=job.began_from if job.began_from and job.began_from != job.name else None,
                                       common=common, opens=job.tokens[reach:job.prompt_ends] if job.opening and not common else (), batch=job.kind == "batch")
        self._let_go(kept for kept in let_go if kept.key != job.began_key)
        began = [kept for kept in let_go if kept.key == job.began_key]
        try:
            fork_from(self._main, job.name, key, reach)
        except Exception as error:  # noqa: BLE001 - no room for the copy, or a device that could not: it is not kept
            self._forget(self._main, key)
            with self._lock:
                self._names.discard(key)
                self._starts.drop(key)
                for kept in began:
                    self._starts.put_back(kept)
                self.not_kept, self.not_kept_why = self.not_kept + 1, str(error) or type(error).__name__
            return
        with self._lock:
            self.kept_in_common += common
        self._let_go(began)

    def forget_caller(self, caller: str) -> int:
        """Let go of all that is kept of this caller's jobs, on every device of the main line; how many states. A job of
        its that still writes goes on to its end and is not kept, nor is any that comes after."""
        with self._lock:
            self._gone_callers.add(caller)
            kept = self._starts.of(caller)
        self._let_go(kept)
        return len(kept)

    def _let_go(self, kept: Iterable[Kept]) -> None:
        for each in kept:
            self._forget(self._main, each.key)
            with self._lock:
                self._names.discard(each.key)

    def submit(
        self,
        job: str,
        tokens: Sequence[int],
        max_tokens: int,
        sampling: Sampling = Sampling(),
        stop: Collection[int] = (),
        kind: str = "interactive",
        behind: int = 0,
        machines: Collection[str] | None = None,
        caller: str = "",
        within: Within | None = None,
        prompt_ends: int | None = None,
        opening: int = 0,
        begins: int = 0,
    ) -> Answer:
        """Put a job in the line. Its answer ends after ``max_tokens``, or
        earlier after a token in ``stop``. ``kind`` and ``behind`` are what the
        dispatch rule is told about it (``Queued``). ``machines``: the only
        machines its content may go to; a main line through any other is
        refused (``Outside``), and no helper on another is given or copied it.
        ``within``: a part of the answer kept to a form (``coordinate.Within``);
        such a job is written by the main line alone. One drawn with more than
        a temperature (``Sampling.narrowed``) is given only to helpers whose
        device that chooses says it draws so. ``prompt_ends``: where the
        caller's prompt ends in ``tokens`` (all of them where not said; a job
        carried on with what it wrote says where), for a line that keeps a job
        as it stood when its prompt was read. ``opening``: how many of that
        prompt's last tokens open the answer (``ChatCodec.opening``): it is
        kept as it stood before them. ``begins``: how many of its first tokens
        any conversation with the same instructions and tools begins with
        (``ChatCodec.begins``): on a line that keeps what new ones have in
        common, that is kept from the first of them on."""
        with self._lock:
            if job in self._names:
                raise ValueError(f"a job called {job} is already in the line")
            if self._over:
                raise LineLost("another layout stands")
            if self._main_lost >= self._main_seats:
                raise LineLost(self._why_lost())
            if within is not None and within.narrows and not chooses_within(self._main):
                raise ValueError("the device that chooses this line's tokens does not choose within a set of them")
            if sampling.narrowed and not draws_narrowed(self._main):
                raise ValueError("the device that chooses this line's tokens does not draw with top_k, top_p or penalties")
            if sampling.counts and sampling.counted_from is None:
                raise ValueError("a penalty counts from where the answer begins: counted_from is not said")
            if machines is not None:
                beyond = sorted(agent.name for agent, _ in self._main if not on_machines(agent.name, machines))
                if beyond:
                    raise Outside(f"the line goes through {', '.join(beyond)}, beyond where this work may go "
                                  f"({', '.join(sorted(machines))})")
            self._names.add(job)
            entry = self._jobs[job] = _Job(job, list(tokens), max_tokens, sampling, frozenset(stop), kind=kind, behind=behind,
                                           machines=None if machines is None else frozenset(machines), caller=caller,
                                           within=within, prompt_ends=len(tokens) if prompt_ends is None else prompt_ends,
                                           opening=opening, begins=begins)
            self._step()
        return Answer(self, entry)

    def set_helpers(self, helpers: Mapping[str, tuple[Line, int]], slower: Mapping[str, float] | None = None,
                    admitted: Collection[frozenset] = ()) -> None:
        """Helpers have come or gone and the main line is as it was: the line goes on, its jobs with it.

        A new queue in this one's place would count the main line's seats afresh while this one's jobs still
        sat in them, and the devices would refuse what it started. Work under way on a helper that has gone
        ends as its devices fail it: a copy's job is answered by the main line at its turn, and a job given
        to the helper outright fails for whoever reads it. A helper that stays keeps the count of what it is
        doing. The helpers are checked as when the queue is made (``check_helper``, ``check_numerics``),
        before anything is changed."""
        for line, _ in helpers.values():
            check_helper(self._main, line)
            check_numerics(self._main, line, admitted)

        def the_same(old: Line | None, new: Line) -> bool:  # the same devices holding the same chunks, whatever list they come in
            return old is not None and len(old) == len(new) and all(a is b and held == holds for (a, held), (b, holds) in zip(old, new))

        with self._lock:
            for name, (line, _) in helpers.items():
                if not the_same(self._lines.get(name), line):  # another process under that name: nothing of the old one's is counted against it
                    self._on_helper[name] = set()
                self._lines[name] = line
            self._helpers = dict(helpers)
            self._slower = dict(slower or {})
            self._step()

    def chooses_within(self) -> bool:
        """Whether a job's answer can be kept to a form on the main line (``submit``'s ``within``)."""
        return chooses_within(self._main)

    def draws_narrowed(self) -> bool:
        """Whether a job can be drawn with more than a temperature on the main line (``Sampling.narrowed``)."""
        return draws_narrowed(self._main)

    @property
    def scored(self) -> int | None:
        """How many tokens the model scores (the length of a set of allowed ones), where the main line's last
        device is here and says; None otherwise."""
        return scored_by(self._main)

    def idle(self) -> bool:
        """No job is in the line: none waiting and none being written."""
        with self._lock:
            return not self._jobs

    def alone(self, name: str) -> bool:
        """Nothing of this line's is on its devices beside the job of this name: no other job is in the line,
        waiting or being written, and the line keeps the beginning of none."""
        with self._lock:
            return not (set(self._jobs) - {name}) and not len(self._starts)

    def in_work(self) -> dict[str, int]:
        """How many jobs of this line are in work on each device: its seats on the main line, and on each helper."""
        with self._lock:
            found = {agent.name: len(self._on_main) for agent, _ in self._main}
            for helper, jobs in self._on_helper.items():
                found[helper] = found.get(helper, 0) + len(jobs)
            return found

    def writing(self) -> frozenset[str]:
        """The jobs that hold a seat of the main line now."""
        with self._lock:
            return frozenset(self._on_main)

    def free_seats(self) -> int:
        """Seats of the main line that no job holds: a seat a job has left counts once its devices have confirmed it."""
        with self._lock:
            return self._main_seats - len(self._on_main)

    def expected_wait(self) -> float | None:
        """Seconds an interactive job put in now is reckoned to wait for a seat of the main line: 0 when one is free,
        held by a batch job that would step aside for it, or by a job that writes no more (its answer given, or its reader
        gone) and has waited less than ``ENDING_S`` for its devices to confirm it; otherwise from how long the last jobs held their seats
        (the middle one), for each interactive job already waiting and the half of a holding still left of the one
        it will follow, shared over the seats. None while no job has held a seat and given it up yet."""
        with self._lock:
            seats = max(self._main_seats - self._main_lost, 1)
            # (A seat that was lost stays among those held, so it is taken off once: from all there were.)
            now = self._clock()
            open_now = self._main_seats - len(self._on_main) + sum(
                1 for name in self._on_main if now - self._ending.get(name, -math.inf) < ENDING_S
                or name in self._jobs and self._can_yield(self._jobs[name]))
            ahead = sum(1 for job in self._jobs.values() if not job.on_main and job.kind != "batch")
            if ahead < open_now:
                return 0.0
            if not self._held_for:
                return None
            return statistics.median(self._held_for) * (ahead - max(open_now, 0) + 0.5) / seats

    def _ends(self, job: _Job) -> None:
        """The job writes no more: said before its reader hears of it, who may ask again at once (``expected_wait``)."""
        with self._lock:
            if job.name in self._on_main:
                self._ending.setdefault(job.name, self._clock())

    def _seat_taken(self, job: _Job) -> None:
        self._on_main.add(job.name)
        job.seated_at = self._clock()

    def _seat_freed(self, job: _Job) -> None:
        if job.name in self._on_main and job.seated_at is not None:
            self._held_for.append(self._clock() - job.seated_at)
        self._on_main.discard(job.name)
        self._ending.pop(job.name, None)
        job.seated_at = None

    def waiting(self) -> list[str]:
        """Jobs that have not started on the main line, in arrival order."""
        with self._lock:
            return [job.name for job in self._jobs.values() if not job.on_main]

    # -- asking the rule, and carrying out its answers

    def _view(self) -> View:
        return View(
            queue=tuple(
                Queued(job.name, job.hedge is not None or job.back, job.kind, job.behind, self._may(job))
                for job in self._jobs.values() if not job.on_main
            ),
            main_free_seats=self._main_seats - len(self._on_main),
            helpers=tuple(
                Helper(name, seats - len(self._on_helper[name]), self._slower.get(name, 1.0)) for name, (_, seats) in self._helpers.items()
            ),
            main_seats=max(self._main_seats - self._main_lost, 1),
            running=tuple(
                Running(job.name, job.kind, self._can_yield(job))
                for job in sorted((self._jobs[name] for name in self._on_main if name in self._jobs), key=lambda job: job.began_at)
            ),
            yielding=sum(1 for name in self._on_main if name in self._jobs and self._jobs[name].step_aside.is_set()),
        )

    def _may(self, job: _Job) -> frozenset | None:
        """The helpers a job may be given to or copied to (``Queued.may``); None: any. Where its content may go, and
        for a draw beyond a temperature, those whose device that chooses says it draws so. A job kept to a form is
        written by the main line alone."""
        if job.within is not None:
            return frozenset()
        if job.machines is None and not job.sampling.narrowed:
            return None
        return frozenset(name for name, (line, _) in self._helpers.items()
                         if (job.machines is None or on_machines(name, job.machines))
                         and (not job.sampling.narrowed or draws_narrowed(line)))

    def _can_yield(self, job: _Job) -> bool:
        """A batch job written by the main line alone, not already told to, whose reader can have it go on, and
        none of whose answer is kept to a form."""
        return (self._yields and job.kind == "batch" and job.hedge is None and not job.guessed and not job.given
                and job.within is None  # where a form stands is not carried over to where it would go on
                and not job.step_aside.is_set() and not job.stop.is_set())

    def hold(self, held: bool = True) -> None:
        """Start nothing more, so that the line empties: what is written goes on, and what is put in waits in its place
        until this is taken back or the line is ``over``."""
        with self._lock:
            self._held = held
            self._step()

    def over(self) -> None:
        """Another line stands in this one's place. What is written here goes on for as long as its devices let it; the
        jobs that wait are told that they lost their line, in order, and nothing more is taken in (``LineLost``)."""
        with self._lock:
            self._over = True
            for job in [job for job in self._jobs.values() if not job.on_main]:
                job.on_main = True
                if job.hedge is None:
                    job.out.put(LineLost("another layout stands"))
                    self._finish(job)
                else:  # its helper may still answer; if not, the main line's refusal reaches the reader (as ``_seat_lost``)
                    job.main_free.set()

    def _step(self) -> None:
        with self._lock:
            while not self._held and not self._over:
                actions = self._rule.decide(self._view())
                if not actions:
                    return
                for action in actions:
                    job = self._jobs[action.job]
                    if isinstance(action, StartMain):
                        self._start_main(job, action)
                    elif isinstance(action, StartCopy):
                        self._start_copy(job, action.helper)
                    elif isinstance(action, StartOnHelper):
                        self._start_on_helper(job, action.helper)
                    elif isinstance(action, YieldMain):
                        job.step_aside.set()  # it stops after the token it is on (``_alone``)

    def _start_main(self, job: _Job, action: StartMain) -> None:
        job.on_main = True
        self._began += 1
        job.began_at = self._began
        if job.hedge is None:
            self._seat_taken(job)
            # A job that already has a copy on a helper is never also guessed for.
            # A guesser proposes its own best tokens, however the job is drawn: the main line, which draws as asked, decides.
            job.guessed = bool(action.guesses) and self._guesser is not None and job.within is None
            threading.Thread(target=self._alone, args=(job, action), daemon=True).start()
        elif not job.main_copy_gone:  # otherwise a helper has answered it already
            self._seat_taken(job)
            job.main_free.set()

    def _start_copy(self, job: _Job, helper: str) -> None:
        line, _ = self._helpers[helper]
        self._on_helper[helper].add(job.name)
        self.copies["started"] += 1
        job.helper, job.copies_running = helper, {"main", "helper"}
        job.hedge = hedged(
            self._main, line, job.name, job.tokens, job.max_tokens, job.main_free, job.sampling,
            on_stopped=lambda copy, released: self._copy_stopped(job, copy, released),
            ask_every=self._ask_every,
            stop=job.ends_at,
            main_reads=lambda: self._begin(job),
            forget_main=self._keep == 0,  # otherwise what it has read may be worth keeping: see _settle
        )
        threading.Thread(target=self._both, args=(job,), daemon=True).start()

    def _start_on_helper(self, job: _Job, helper: str) -> None:
        """The helper writes this job and the main line never does: it leaves the line now."""
        job.on_main = job.given = True
        job.helper, job.copies_running = helper, {"helper"}
        self._on_helper[helper].add(job.name)
        self._lines.setdefault(helper, self._helpers[helper][0])
        self.given["started"] += 1
        threading.Thread(target=self._by_helper, args=(job, helper), daemon=True).start()

    def _by_helper(self, job: _Job, helper: str) -> None:
        """One job written by a helper alone. A helper that will not begin it (no seat after all, a chunk it
        no longer holds) costs the job nothing but that moment: nothing of it has been given out, so it goes
        back to its place in the line and is the main line's. A helper that fails once tokens are out has
        failed the answer, and whoever reads it is told as it happened."""
        line = self._lines[helper]
        name = helper_job(job.name)
        stream = generate(line, name, job.tokens, job.max_tokens, job.sampling, job.ends_at)
        whole, wrote, back = False, 0, False
        try:
            for token in stream:
                if job.stop.is_set():
                    break
                job.out.put((token, True))
                wrote += 1
            else:
                whole = True
            job.out.put(_END)
        except Exception as error:
            back = wrote == 0 and not job.stop.is_set()
            if not back:
                job.out.put(error)
        finally:
            stream.close()
            try:
                stopped_for_sure(line, name, self._ask_every)  # confirmed ended, and forgotten: only then is the seat free
            except Exception as error:
                with self._lock:
                    self.cleanup_errors.append(error)  # the seat stays counted as taken
            else:
                with self._lock:
                    self._on_helper[helper].discard(job.name)
                    job.copies_running.discard("helper")
            with self._lock:
                self.given["written"] += whole
                self.given["taken back"] += back
                if back:
                    job.on_main = job.given = False
                    job.helper, job.back = None, True
                    self._step()
            if not back:
                self._finish(job)

    def _copy_stopped(self, job: _Job, copy: str, released: bool) -> None:
        """One of a job's two copies has ended. Its seat is free again only if
        its devices confirmed that; otherwise the seat stays counted as taken."""
        if copy == "main" and self._keep > 0:
            # Before the seat is passed on: the job that gets it may be the next turn of this one.
            self._settle(job, released)
        with self._lock:
            self.cleanup_errors.extend(job.hedge.cleanup_errors)
            job.hedge.cleanup_errors.clear()
            if copy == "main":
                job.main_copy_gone = True
                if released:
                    self._seat_freed(job)
                elif job.name in self._on_main:
                    self._seat_lost(job)
            elif released:
                self._on_helper[job.helper].discard(job.name)
            if released:
                job.copies_running.discard(copy)
            self._release_name(job)
            self._step()

    def _settle(self, job: _Job, released: bool) -> None:
        """The main line's copy of a job has ended and was not forgotten:
        keep what it has read, or forget it.

        It is kept when the copy wrote its answer to the end, and also when
        it was stopped because a helper's answer was used: the next turn
        then has that much less to read. It is forgotten when the copy
        failed, when whoever was reading has gone, or when the devices
        cannot say where they stand."""
        hedge, read = job.hedge, None
        if not hedge.main_began:
            return  # nothing was read, and what was kept of an earlier turn is untouched
        if released and not hedge.main_failed and not job.stop.is_set():
            try:
                if hedge.main_ended:
                    ended_for_sure(self._main, job.name, self._ask_every)
                    # The token written last has not been read back.
                    read = job.tokens + hedge.main_wrote[:-1] if hedge.main_wrote else None
                else:
                    known = job.tokens + hedge.main_wrote
                    read = known[: stopped_and_remembered(self._main, job.name, len(known), self._ask_every)]
            except Exception as error:
                with self._lock:
                    self.cleanup_errors.append(error)
                read = None
        if read:
            self._keep_job(job, read)
        with self._lock:
            # The answer may have been cut short in the meantime, by a failure or by its reader.
            keeping = job.kept and not job.broken and not job.stop.is_set() and job.caller not in self._gone_callers
            if not keeping:
                self._starts.drop(job.name)
                job.kept = False
                if job.carried and not job.broken and not job.stop.is_set():
                    self.kept_lost_to_helpers += 1
        if not keeping:
            self._forget(self._main, job.name)

    def _finish(self, job: _Job) -> None:
        with self._lock:
            job.finished = True
            self._jobs.pop(job.name, None)
            self._release_name(job)
            self._step()

    def _why_lost(self) -> str:
        cause = repr(self.cleanup_errors[-1]) if self.cleanup_errors else "not recorded"
        return f"the main line has no usable seat left; last cause: {cause}"

    def _seat_lost(self, of: _Job) -> None:
        """A seat of the main line stays counted as taken for good. When it was
        the last one, nothing that waits can ever start there: say so now
        instead of leaving the jobs waiting."""
        self._ending.pop(of.name, None)
        self._main_lost += 1
        if self._main_lost < self._main_seats:
            return
        for job in [job for job in self._jobs.values() if not job.on_main]:
            job.on_main = True
            if job.hedge is None:
                job.out.put(LineLost(self._why_lost()))
                self._finish(job)
            else:  # its helper may still answer; if not, the main line's refusal reaches the reader
                job.main_free.set()

    def _release_name(self, job: _Job) -> None:
        if job.finished and not job.copies_running and job.name not in self._starts:
            self._names.discard(job.name)

    def _forget(self, line: Line, name: str) -> None:
        try:
            stop_and_forget(line, name)
        except Exception as error:
            with self._lock:
                self.cleanup_errors.append(error)

    # -- one thread per job moves its tokens to whoever reads the answer

    def _both(self, job: _Job) -> None:
        whole = False
        try:
            for item in job.hedge:
                if item[1] and not job.on_main:
                    # The helper's answer is being used: the job has no more need of the main line,
                    # so it leaves the line now and no seat there is set aside for it.
                    with self._lock:
                        job.on_main = job.main_copy_gone = True
                if item[1] and not job.copy_used:
                    with self._lock:
                        job.copy_used = True
                        self.copies["used"] += 1
                job.out.put(item)
            self._ends(job)
            job.out.put(_END)
            whole = True
        except Exception as error:
            self._ends(job)
            job.out.put(error)
        finally:
            # The answer is out, and the helper's copy has no further use. Without keeping, neither
            # has the main line's. With it, what the main line's copy has read is kept or forgotten
            # when that copy has ended (_settle), which may be before now or after; here it is only
            # taken back if the answer did not reach its end or its reader has gone.
            with self._lock:
                self.copies["thrown away"] += not job.copy_used
                job.broken = not whole
                undo = job.kept and (job.broken or job.stop.is_set())
                if undo:
                    self._starts.drop(job.name)
                    job.kept = False
            if undo or self._keep == 0:
                self._forget(self._main, job.name)
            self._forget(self._lines[job.helper], helper_job(job.name))
            self._finish(job)

    def _alone(self, job: _Job, action: StartMain) -> None:
        with self._lock:
            job.copies_running = {"main"}
        drafts = self._drafts
        if job.guessed and self._guesser_apart:
            pairs = guess_ahead(
                self._main, self._guesser, job.name, job.tokens, job.max_tokens, most=action.guesses,
                sampling=job.sampling, stop=job.ends_at, pass_ms=dict(action.pass_ms) or None,
                **({"drafting": True, "draft_ms": drafts.draft_ms, "sure_above": drafts.sure_above} if drafts is not None else {}),
            )
            stream = (token for token, _ in pairs)
        elif job.guessed:
            pairs = guess_and_check(
                self._main, self._guesser, job.name, job.tokens, job.max_tokens, action.guesses, job.sampling,
                job.ends_at, give_up_below=action.give_up_below,
            )
            stream = (token for token, _ in pairs)  # every token is the main line's own choice, guessed or not
        else:
            def start():
                feed = self._begin(job)
                before, total = len(job.tokens) - len(feed), len(job.tokens)  # what was kept counts as read
                # All of the prompt but what opens the answer; at least its last token, which gives the scores the
                # answer begins from, is left to read.
                upto = job.prompt_ends - max(1, job.opening)
                if self._keep_common > 0 and not job.common_kept:
                    with self._lock:
                        parts = self._starts.shares(job.caller, MAIN, job.tokens)
                    if job.begins - before >= self._keep_least:
                        # Nothing kept has its instructions and tools: they are kept now, though no second conversation has
                        # been seen to share them. By the time one comes this one may be gone: a coding tool sums a long
                        # conversation up as another conversation, with other instructions, which takes the place of the one
                        # that is kept, and then goes on under the first instructions with another first message (2026-12-22,
                        # OpenCode: eight times in an evening those were read again).
                        parts = job.begins
                    if parts - before >= self._keep_least and parts < upto:
                        # Its prompt begins as a kept job does for longer than the line could carry on from: read to
                        # where the two part and keep the job as it stands there, for the next that begins so. Once,
                        # as below.
                        job.common_kept = True
                        reach = read_only(self._main, job.name, feed[:parts - before], read_in=self._pieces(), start=before,
                                          read=lambda done: job.out.put(Reading(before + done, total)), sampling=job.sampling,
                                          sharing=self._main_seats)
                        self._keep_read(job, reach, common=True)
                        feed, before = feed[parts - before:], reach
                if self._keeps_read and self._keep > 0 and not job.read_kept and upto > before and upto >= self._keep_least:
                    # Read so far, keep the job as it stands then, and write from there. Once: a job started again for
                    # room does not keep it again, or it would take the room it was started again for.
                    job.read_kept = True
                    reach = read_only(self._main, job.name, feed[:upto - before], read_in=self._pieces(), start=before,
                                      read=lambda done: job.out.put(Reading(before + done, total)), sampling=job.sampling,
                                      sharing=self._main_seats)
                    self._keep_read(job, reach)
                    feed, before = feed[upto - before:], reach
                if drafts is not None and job.within is None and job.max_tokens > 0:
                    # Its prompt read as any other's (in pieces, overlapping down the line), all but its last token;
                    # from there it is written checking the line's own drafts.
                    job.drafted = True
                    if len(feed) > 1:
                        before = read_only(self._main, job.name, feed[:-1], read_in=self._pieces(), start=before,
                                           read=lambda done: job.out.put(Reading(before + done, total)), sampling=job.sampling,
                                           sharing=self._main_seats)
                    yield from (token for token, _ in guess_ahead(
                        self._main, None, job.name, feed[-1:], job.max_tokens, most=drafts.most, sampling=job.sampling,
                        stop=job.ends_at, pass_ms=drafts.pass_ms, drafting=True, draft_ms=drafts.draft_ms,
                        sure_above=drafts.sure_above))
                    return
                yield from generate(self._main, job.name, feed, job.max_tokens, job.sampling, job.ends_at, read_in=self._pieces(),
                                    read=lambda done: job.out.put(Reading(before + done, total)), start=before, within=job.within,
                                    sharing=self._main_seats)

            stream = self._room_made(job, start)
        cut_short, written, failed, stepped = False, [], False, False
        try:
            for token in stream:
                if job.stop.is_set():
                    cut_short = True
                    break
                written.append(token)
                job.out.put((token, False))
                # (Not a job checking guesses: the tokens a pass keeps come all at once, and a pass that checks them
                # is longer than one that does not; neither says how fast the line writes a token.)
                if self.on_token is not None and not job.guessed and not job.drafted:
                    self.on_token(job.name, len(self._on_main), len(job.tokens) + len(written) - 1)
                if job.step_aside.is_set() and len(written) < job.max_tokens and token not in job.ends_at:
                    cut_short = stepped = True  # its seat is given up once its devices say it has ended (below)
                    break
            if not stepped:
                self._ends(job)
                job.out.put(_END)
        except Exception as error:
            failed = True
            self._ends(job)
            job.out.put(error)
        finally:
            stream.close()
            if self.on_main_ended is not None:
                self.on_main_ended(job.name)
            # A beginning shorter than the least worth starting from is never taken up, and kept it would push out a
            # longer one (a conversation's): a short side request (a title, a summary) is not kept.
            keeping = (self._keep > 0 and written and len(job.tokens) + len(written) - 1 >= self._keep_least
                       and not (cut_short or failed or job.guessed or job.stop.is_set() or job.caller in self._gone_callers))
            try:
                if keeping:
                    ended_for_sure(self._main, job.name, self._ask_every)  # ended, and still remembered
                else:
                    # Also after a whole answer: confirmed ended, and forgotten.
                    stopped_for_sure(self._main, job.name, self._ask_every)
                if job.guessed and not self._guesser_apart:
                    stopped_for_sure([self._guesser], job.name, self._ask_every)
            except Exception as error:
                with self._lock:
                    self.cleanup_errors.append(error)
                    self._seat_lost(job)
            else:
                if keeping:
                    self._keep_job(job, job.tokens + written[:-1])  # the token written last has not been read back
                with self._lock:
                    self._seat_freed(job)
                    job.copies_running.discard("main")
            if stepped:
                with self._lock:
                    self.stepped_aside += 1
                job.out.put(Yielded(f"{job.name} stepped aside for an interactive job after {len(written)} tokens"))
            self._finish(job)
            if job.guessed and self._guesser_apart:
                # A guesser on a device of its own holds no seat of the main line. If it cannot be
                # reached to stop and forget (a laptop that went to sleep), that is recorded, and
                # the line goes on; the next job does not wait for it either.
                try:
                    stopped_for_sure([self._guesser], job.name, self._ask_every)
                except Exception as error:
                    with self._lock:
                        self.cleanup_errors.append(error)

    def _pieces(self) -> Pieces:
        """How a prompt about to be read on the main line is cut: shorter while another job holds a seat there."""
        return Pieces(self._read_in, others=lambda: len(self._on_main) > 1)

    def _room_made(self, job: _Job, start):
        """The tokens ``start()``'s writing gives. Where the main line's devices have no room for the job before it has
        written anything (``NoRoom``) and the line keeps beginnings of earlier jobs, the one used least lately is let
        go, whatever was made of this job forgotten, and it starts again; with none left to let go, there is no room
        for it here, as before."""
        while True:
            stream = start()
            try:
                first = next(stream)
            except StopIteration:
                return
            except NoRoom:
                stream.close()
                with self._lock:
                    kept = self._starts.least_used(MAIN)
                if kept is None:
                    raise
                self._forget(self._main, kept.key)
                self._forget(self._main, job.name)
                with self._lock:
                    self._names.discard(kept.key)
                    self.let_go_for_room += 1
                continue
            try:
                yield first
                yield from stream
            finally:
                stream.close()
            return

    def _begin(self, job: _Job) -> list[int]:
        """What the main line still has to read for a job it is about to answer by itself: everything, or only what
        follows the longest beginning it shares with a job the line remembers for the same caller, forked from it."""
        with self._lock:
            found = self._starts.find(job.caller, MAIN, job.tokens) if self._keep > 0 else None
        if found is None:
            with self._lock:
                self.began["read whole"] += 1
            return job.tokens
        kept, upto = found.kept, found.upto
        try:
            fork_from(self._main, kept.key, job.name, upto)
        except Exception as error:
            self._forget(self._main, job.name)  # whatever was made of it on the devices that did fork
            if isinstance(error, CannotTakeBack):
                kept.back = 0  # of use only where all of it is shared, from now on (it had been taken back before)
            else:  # the devices no longer have it, or not all of it
                self._forget(self._main, kept.key)
                with self._lock:
                    self._starts.drop(kept.key)
                    self._names.discard(kept.key)
            with self._lock:
                self.began["lost"] += 1
                self.began["read whole"] += 1
            return job.tokens
        with self._lock:
            self.began["carried on"] += 1
            # What several conversations begin with is not this one's turn before: nothing of that job is let go
            # when this one's read prompt is kept.
            job.carried, job.reused, job.began_from, job.began_key = True, upto, "" if kept.common else kept.job, kept.key
            let_go = self._starts.goes_on_otherwise(kept.key, job.tokens) if upto == len(kept.tokens) else []
        self._let_go(let_go)
        return job.tokens[upto:]

    def _abandon(self, job: _Job) -> None:
        self._ends(job)
        with self._lock:
            job.stop.set()
            never_started = job.hedge is None and not job.on_main
            if never_started:
                self._finish(job)
        # Devices are told outside the lock: one that is slow to answer must not hold up the line.
        if job.hedge is not None:
            job.hedge.close()
        elif job.given:
            self._forget(self._lines[job.helper], helper_job(job.name))
        elif not never_started:  # tell the device now, rather than when the next token happens to arrive here
            self._forget(self._main, job.name)
            if job.guessed:
                self._forget([self._guesser], job.name)
