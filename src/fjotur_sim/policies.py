"""Dispatch policies.

Every policy implements ``decide(view) -> actions`` (see ``engine.Policy``).
Two families cover the literature's baselines:

- pool policies (``SingleServer``, ``Threshold``) leave jobs in the shared
  pool until a device takes one;
- ``BindOnArrival`` commits each job to a device when it arrives and keeps a
  first-come-first-served line per device; the rule that picks the device
  (earliest predicted completion, shortest queue, ...) is passed in.

``Hedge`` keeps the primary device's line exactly as if it were alone and
lets the other devices run copies of jobs that are still waiting in it.

``HomeFirstHedge`` does the same when every device has work of its own:
copies give way to the work a device is the home of.

``ActivateAt`` and ``ActivateOnQueue`` wrap another policy and add the
decision of when to let an inactive device join.

These policies treat a device as joined or not: they start work on a device
once it is active and assume every chunk it can run is then loaded. With
chunks loaded one at a time, use ``Composed`` with a placement of your own.

``Composed`` keeps the two decisions apart: a placement writes the
assignment table, a dispatch says which job runs on which assigned chunk.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from random import Random

from .model import (
    ACTIVE,
    INACTIVE,
    Action,
    Activate,
    Assign,
    Cancel,
    Dispatch,
    Placement,
    PolicyError,
    ServerView,
    Start,
    SystemView,
    WaitingJob,
    WakeAt,
)


def _limit(server: ServerView, concurrency: Mapping[str, int]) -> int:
    return min(concurrency.get(server.name, 1), server.max_concurrency)


class SingleServer:
    """Use one device only, first come first served. With the fastest feasible
    device and its best concurrency this is the baseline T*."""

    def __init__(self, server: str, concurrency: int = 1) -> None:
        self._server = server
        self._concurrency = concurrency

    def decide(self, view: SystemView) -> Sequence[Action]:
        server = view.servers[self._server]
        if server.state != ACTIVE:
            return []
        free = min(self._concurrency, server.max_concurrency) - len(server.running)
        actions = []
        for job in view.waiting:
            if free <= 0:
                break
            if server.feasible(job.chunk):
                actions.append(Start(job.id, self._server))
                free -= 1
        return actions


class Threshold:
    """Devices are tried in the given order (fastest first). A device with a
    free slot takes the oldest job it can run, but only while at least
    ``thresholds[device]`` such jobs are waiting (default 1: whenever any waits)."""

    def __init__(
        self,
        order: Sequence[str],
        thresholds: Mapping[str, int] | None = None,
        concurrency: Mapping[str, int] | None = None,
    ) -> None:
        self._order = list(order)
        self._thresholds = dict(thresholds or {})
        self._concurrency = dict(concurrency or {})

    def decide(self, view: SystemView) -> Sequence[Action]:
        pending = list(view.waiting)
        actions = []
        for name in self._order:
            server = view.servers[name]
            if server.state != ACTIVE:
                continue
            free = _limit(server, self._concurrency) - len(server.running)
            threshold = self._thresholds.get(name, 1)
            while free > 0:
                runnable = [j for j in pending if server.feasible(j.chunk)]
                if len(runnable) < threshold or not runnable:
                    break
                pending.remove(runnable[0])
                actions.append(Start(runnable[0].id, name))
                free -= 1
        return actions


@dataclass(frozen=True)
class ServerLoad:
    """What a binding rule may look at for one candidate device."""

    now: float
    server: ServerView
    queued: tuple[WaitingJob, ...]  # already bound to this device, not started
    concurrency: int

    @property
    def count(self) -> int:
        return len(self.server.running) + len(self.queued)

    def predicted_finish(self, job: WaitingJob) -> float:
        """When the job would finish if bound here now, from estimated sizes
        and rates. Exact at concurrency 1 with exact estimates. Above that it
        assumes every slot runs at the full-concurrency speed, which is
        pessimistic while the device is partly empty."""
        server = self.server
        factor = server.speed_factor(self.concurrency)
        available = self.now if server.state == ACTIVE else (server.ready_at or self.now)

        def duration(chunk: str, work: float) -> float:
            return work / (server.est_rates[chunk] * factor)

        slots = [available + duration(r.chunk, r.est_remaining) for r in server.running]
        slots += [available] * (self.concurrency - len(slots))
        heapq.heapify(slots)
        for queued in self.queued:
            heapq.heappush(slots, heapq.heappop(slots) + duration(queued.chunk, queued.est_work))
        return heapq.heappop(slots) + duration(job.chunk, job.est_work)


Chooser = Callable[[WaitingJob, Sequence[ServerLoad]], str]


def earliest_completion(job: WaitingJob, loads: Sequence[ServerLoad]) -> str:
    """Overflow rule: bind to the device predicted to finish this job first."""
    return min(loads, key=lambda l: l.predicted_finish(job)).server.name


def shortest_queue(job: WaitingJob, loads: Sequence[ServerLoad]) -> str:
    """JSQ: fewest jobs, speed-blind except for breaking ties."""
    return min(loads, key=lambda l: (l.count, -l.server.est_rates[job.chunk])).server.name


def shortest_expected_delay(job: WaitingJob, loads: Sequence[ServerLoad]) -> str:
    """SED: job counts and device speed, without job sizes."""
    return min(loads, key=lambda l: (l.count + 1) / l.server.est_rates[job.chunk]).server.name


def idle_else_random(rng: Random) -> Chooser:
    """JIQ: an idle device if there is one, otherwise any device at random."""

    def choose(job: WaitingJob, loads: Sequence[ServerLoad]) -> str:
        idle = [l for l in loads if l.count == 0]
        return rng.choice(idle or list(loads)).server.name

    return choose


class BindOnArrival:
    """Commit each arriving job to one device, then serve each device's line
    in arrival order. Devices that have not been activated are never chosen;
    a device that is still warming up can be, and its line waits for it."""

    def __init__(self, choose: Chooser, concurrency: Mapping[str, int] | None = None) -> None:
        self._choose = choose
        self._concurrency = dict(concurrency or {})
        self._bound: dict[int, str] = {}

    def decide(self, view: SystemView) -> Sequence[Action]:
        waiting_ids = {j.id for j in view.waiting}
        self._bound = {i: s for i, s in self._bound.items() if i in waiting_ids}
        lines: dict[str, list[WaitingJob]] = {name: [] for name in view.servers}
        unbound = []
        for job in view.waiting:
            if job.id in self._bound:
                lines[self._bound[job.id]].append(job)
            else:
                unbound.append(job)
        for job in unbound:
            loads = [
                ServerLoad(view.now, server, tuple(lines[name]), _limit(server, self._concurrency))
                for name, server in view.servers.items()
                if server.state != INACTIVE and server.feasible(job.chunk)
            ]
            if not loads:
                continue
            name = self._choose(job, loads)
            self._bound[job.id] = name
            lines[name].append(job)
        actions = []
        for name, line in lines.items():
            server = view.servers[name]
            if server.state != ACTIVE:
                continue
            free = _limit(server, self._concurrency) - len(server.running)
            actions.extend(Start(job.id, name) for job in line[: max(free, 0)])
        return actions


class Hedge:
    """The primary device serves jobs in arrival order, at the concurrency it
    would use alone. A helper with a free slot runs a copy of a job that is still waiting
    for the primary. If the copy finishes first the job leaves the line early;
    if the job's turn on the primary comes first it starts there as well, and
    whichever copy finishes first completes the job.

    No job can start on the primary later than it would without helpers, so
    no job finishes later, and none of this needs to know job sizes. The
    price is the work done by copies that lose.

    pick: which waiting job a helper copies. "last" takes the newest (longest
        wait ahead of it, so the copy is most likely to matter), "first" the
        one next in line.
    min_waiting: helpers stay idle until this many jobs wait.
    keep_copy: when a job reaches the primary while a helper is still running
        its copy, keep both (True) or cancel the helper's copy (False).
    concurrency: jobs each device runs at once (default 1). For the guarantee
        the primary must use the concurrency of the baseline it is held to.
    respect_owner: a helper whose owner is using it gets no copies, and the
        copies it is running are cancelled the moment the owner shows up.
    patience: if given, a helper copies a job only when the copy stands a
        chance of being whole before the job's turn comes on the primary: a
        helper ``s`` times slower than the primary needs about ``s`` jobs'
        worth of work to pass on the primary first, so it copies a job only if
        (jobs ahead of it in the line) / (the primary's slots) + 1, the one
        being written counted whole, is at least ``s / patience``. A helper as
        fast as the primary copies as before; a slow one waits for a line.
        Fewer copies start no job later, so the guarantee stands; what is
        given up is the copies of short jobs that would have won anyway.
    give: job classes whose jobs may be given to a helper outright: the helper
        writes the job and the primary never does, which is what adds to what
        the devices write together (a copy only ever saves a job's wait). A
        job given away can end later than it would on the primary alone, so
        this is for work held to an average, not for jobs each promised no
        delay. A helper ``s`` times slower takes such a job only if it is
        expected to end no later there: the jobs ahead of it over the
        primary's slots, plus the one being written and the job itself (+ 2),
        must come to at least ``s * give_margin``. A helper with a free slot
        takes a job it may be given before it copies one.
    give_at_seats: how ``s`` is reckoned for giving. False: from the two
        devices' speeds with one job alone. True: each job's speed with every
        slot taken, on the primary and on the helper (``speed_factor`` at
        their concurrency). The two are the same for a helper of one slot; a
        helper of several writes each of its jobs slower than alone, and a job
        given to it ends as it does with the others there.
    after: if given, a helper copies a job only once it has waited this many
        times what a job takes on the device ``after_of`` names (the helper,
        or the primary): a job still waiting by then is likely held up by a
        long one. Set against ``patience`` in ``experiments.hedging_patience``
        and found no better; the pool's own rule (dispatch.HelpTheWaiting)
        has ``patience`` and not this.
    """

    def __init__(
        self,
        primary: str,
        helpers: Sequence[str],
        pick: str = "last",
        min_waiting: int = 1,
        keep_copy: bool = True,
        concurrency: Mapping[str, int] | None = None,
        respect_owner: bool = False,
        patience: float | None = None,
        after: float | None = None,
        after_of: str = "helper",
        give: Sequence[str] = (),
        give_margin: float = 1.0,
        give_at_seats: bool = False,
    ) -> None:
        if pick not in ("first", "last"):
            raise ValueError(f"unknown pick rule {pick!r}")
        if patience is not None and patience <= 0:
            raise ValueError("patience is a positive number")
        self._patience = patience
        self._after, self._after_of = after, after_of
        self._give, self._give_margin, self._give_at_seats = frozenset(give), give_margin, give_at_seats
        self._given: set[int] = set()  # jobs a helper was given outright: the primary never starts them
        self._asked_again: set[float] = set()  # times it has asked to be consulted at
        self._primary = primary
        self._helpers = list(helpers)
        self._pick = pick
        self._min_waiting = min_waiting
        self._keep_copy = keep_copy
        self._concurrency = dict(concurrency or {})
        self._respect_owner = respect_owner

    def decide(self, view: SystemView) -> Sequence[Action]:
        primary = view.servers[self._primary]
        if self._respect_owner:
            evict = [
                Cancel(r.id, name)
                for name in self._helpers
                if view.servers[name].owner_present
                for r in view.servers[name].running
            ]
            if evict:
                return evict
        copied = {
            r.id: (r.arrival, name, r.chunk)
            for name in self._helpers
            for r in view.servers[name].running
            if r.id not in self._given
        }
        free = _limit(primary, self._concurrency) - len(primary.running) if primary.state == ACTIVE else 0
        if free > 0:
            on_primary = {r.id for r in primary.running}
            line = [(j.arrival, j.id, None, j.chunk) for j in view.waiting]
            line += [(arrival, i, name, cls) for i, (arrival, name, cls) in copied.items() if i not in on_primary]
            line = sorted(entry for entry in line if primary.feasible(entry[3]))
            actions: list[Action] = []
            for _, job_id, helper, _ in line[:free]:
                actions.append(Start(job_id, self._primary))
                if helper is not None and not self._keep_copy:
                    actions.append(Cancel(job_id, helper))
            if actions:
                return actions
        actions = []
        candidates = list(view.waiting)
        on_primary = {r.id for r in primary.running}
        # Everything that has not reached the primary, in the order it will: where a job stands in it is how
        # much of the primary's work is still ahead of it.
        line = sorted([(j.arrival, j.id) for j in view.waiting] + [(arrival, i) for i, (arrival, _, _) in copied.items() if i not in on_primary])
        place = {job_id: at for at, (_, job_id) in enumerate(line)}
        slots = max(_limit(primary, self._concurrency), 1)
        for name in self._helpers:
            helper = view.servers[name]
            if helper.state != ACTIVE or (self._respect_owner and helper.owner_present):
                continue
            for _ in range(_limit(helper, self._concurrency) - len(helper.running)):
                runnable = [j for j in candidates if helper.feasible(j.chunk)]
                seats = max(_limit(helper, self._concurrency), 1)

                def slower(j):
                    if not self._give_at_seats:
                        return primary.est_rates[j.chunk] / helper.est_rates[j.chunk]
                    return primary.est_job_rate(j.chunk, slots) / helper.est_job_rate(j.chunk, seats)
                handed = [j for j in runnable if j.job_class in self._give
                          and place[j.id] / slots + 2 >= slower(j) * self._give_margin]
                if handed:
                    job = handed[-1]  # the one with the most ahead of it: it gains the most, and so do fewest behind it lose their place in the line
                    candidates.remove(job)
                    self._given.add(job.id)
                    actions.append(Start(job.id, name))
                    continue
                if not runnable or len(runnable) < self._min_waiting:
                    break
                if self._after is not None:
                    # Only a job that has waited long enough is copied: so long that what holds it up is likely long.
                    def due(j):
                        rate = (helper if self._after_of == "helper" else primary).est_rates[j.chunk]
                        return j.arrival + self._after * j.est_work / rate
                    old_enough = [j for j in runnable if due(j) <= view.now + 1e-12]
                    if not old_enough:
                        soonest = min(due(j) for j in runnable)
                        if soonest > view.now and soonest not in self._asked_again:
                            self._asked_again.add(soonest)
                            actions.append(WakeAt(soonest))
                        break
                    runnable = old_enough
                if self._patience is not None:
                    runnable = [j for j in runnable
                                if place[j.id] / slots + 1 >= primary.est_rates[j.chunk] / helper.est_rates[j.chunk] / self._patience]
                    if not runnable:
                        break  # nothing has enough ahead of it for this helper; a faster one may still copy
                job = runnable[-1] if self._pick == "last" else runnable[0]
                candidates.remove(job)
                actions.append(Start(job.id, name))
        return actions


class HomeFirstHedge:
    """Hedging for a pool where every device has work of its own.

    Each job class has a home device (normally the fastest one that can hold
    it). A device serves its home classes in arrival order exactly as it would
    alone. Only while it has no home job running or waiting does it run copies
    of other devices' waiting jobs, and those copies are cancelled the moment
    a home job arrives. A job that reaches its home device has its guest copy
    elsewhere cancelled.

    So guest copies only ever use capacity the home work was not using, no
    home job starts later than it would with the device to itself, and none of
    this needs job sizes.
    """

    def __init__(self, home: Mapping[str, str], concurrency: Mapping[str, int] | None = None) -> None:
        self._home = dict(home)
        self._concurrency = dict(concurrency or {})

    def decide(self, view: SystemView) -> Sequence[Action]:
        running_on: dict[int, list[str]] = {}
        for name, server in view.servers.items():
            for r in server.running:
                running_on.setdefault(r.id, []).append(name)
        actions: list[Action] = []
        idle_of_home_work = []
        for name, server in view.servers.items():
            if server.state != ACTIVE:
                continue
            home_running = [r for r in server.running if self._home[r.job_class] == name]
            guests = [r for r in server.running if self._home[r.job_class] != name]
            line = [(j.arrival, j.id) for j in view.waiting if self._home[j.job_class] == name]
            line += [
                (r.arrival, r.id)
                for other in view.servers.values()
                if other.name != name
                for r in other.running
                if self._home[r.job_class] == name and name not in running_on[r.id]
            ]
            line.sort()
            if line and guests:
                actions += [Cancel(r.id, name) for r in guests]
                continue
            free = _limit(server, self._concurrency) - len(home_running)
            for _, job_id in line[: max(free, 0)]:
                actions.append(Start(job_id, name))
                actions += [Cancel(job_id, other) for other in running_on.get(job_id, ())]
            if not line and not home_running:
                idle_of_home_work.append(name)
        if actions:
            return actions
        candidates = list(view.waiting)
        for name in idle_of_home_work:
            server = view.servers[name]
            for _ in range(_limit(server, self._concurrency) - len(server.running)):
                runnable = [j for j in candidates if server.feasible(j.chunk)]
                if not runnable:
                    break
                candidates.remove(runnable[-1])
                actions.append(Start(runnable[-1].id, name))
        return actions


class ActivateAt:
    """Let devices join at fixed times; everything else is the inner policy's."""

    def __init__(self, inner, times: Mapping[str, float]) -> None:
        self._inner = inner
        self._pending = dict(times)
        self._asked = False

    def decide(self, view: SystemView) -> Sequence[Action]:
        actions: list[Action] = []
        if not self._asked:
            self._asked = True
            actions += [WakeAt(t) for t in self._pending.values() if t > view.now]
        for name, time in list(self._pending.items()):
            if view.now >= time:
                del self._pending[name]
                if view.servers[name].state == INACTIVE:
                    actions.append(Activate(name))
        return actions or self._inner.decide(view)


class ActivateOnQueue:
    """Let a device join the first time at least ``queue_length`` jobs wait."""

    def __init__(self, inner, server: str, queue_length: int) -> None:
        self._inner = inner
        self._server = server
        self._queue_length = queue_length

    def decide(self, view: SystemView) -> Sequence[Action]:
        if view.servers[self._server].state == INACTIVE and len(view.waiting) >= self._queue_length:
            return [Activate(self._server)]
        return self._inner.decide(view)


class Composed:
    """Placement and dispatch as two separate decisions.

    Placement returns the assignment table it wants; only the rows that
    differ from the current table are sent on. Dispatch is asked once the
    table is what placement wants, so it never plans against a table that is
    about to change. Dispatch may only start and cancel work."""

    _DISPATCH = (Start, Cancel, WakeAt)

    def __init__(self, placement: Placement, dispatch: Dispatch) -> None:
        self._placement = placement
        self._dispatch = dispatch

    def decide(self, view: SystemView) -> Sequence[Action]:
        wanted = self._placement.place(view)
        unknown = [name for name in wanted if name not in view.servers]
        if unknown:
            raise PolicyError(f"placement names devices that are not there: {unknown}")
        changes = [
            Assign(name, tuple(slots)) for name, slots in wanted.items() if tuple(slots) != view.servers[name].slots
        ]
        if changes:
            return changes
        actions = self._dispatch.dispatch(view)
        for action in actions:
            if not isinstance(action, self._DISPATCH):
                raise PolicyError(f"dispatch may not issue {action!r}")
        return actions
