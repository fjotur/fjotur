"""Event-driven simulation of a pool of heterogeneous devices.

Jobs wait in one pool until the policy starts them on a device. A device runs
up to ``max_concurrency`` jobs at once; each job's speed depends on how many
run beside it, so remaining work is tracked per job and completion times are
recomputed whenever a device's occupancy changes.

A device runs a job only while the model chunk the job needs is assigned to
one of its slots by the assignment table and loaded. The engine plays the
device's part: it loads what the table lists and unloads what it dropped.
A copy may take over from a copy on another device: it re-reads what that
copy produced, then continues from that point.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from .model import (
    ACTIVE,
    INACTIVE,
    WARMING,
    Action,
    Activate,
    Assign,
    Cancel,
    Job,
    JobRecord,
    Load,
    LoadSpec,
    Policy,
    PolicyError,
    RunningJob,
    ServerSpec,
    ServerView,
    Slot,
    Start,
    SystemView,
    Unload,
    WaitingJob,
    WakeAt,
)

__all__ = ["DeviceUsage", "Policy", "PolicyError", "SimResult", "Simulator", "StarvationError"]

# Tie-break order for simultaneous events: free capacity before using it.
_DONE, _READY, _OWNER, _WAKE, _ARRIVAL = 0, 1, 2, 3, 4
_MAX_DECISION_ROUNDS = 10_000


class StarvationError(Exception):
    """The run ended with jobs the policy never started."""


@dataclass(frozen=True)
class DeviceUsage:
    """What one device spent over a run."""

    busy_time: float  # seconds with at least one job running
    useful_work: float  # work on copies that completed their job
    wasted_work: float  # work on copies that were cancelled
    wasted_copy_time: float  # seconds cancelled copies spent running (summed over copies)
    owner_time: float = 0.0  # seconds the device's owner was using it
    intrusion_time: float = 0.0  # of those, seconds scheduled jobs ran alongside
    reread_time: float = 0.0  # seconds copies spent re-reading inherited output (summed over copies)

    @property
    def discarded_share(self) -> float:
        """Share of this device's work that was thrown away."""
        total = self.useful_work + self.wasted_work
        return self.wasted_work / total if total else 0.0


@dataclass(frozen=True)
class SimResult:
    records: tuple[JobRecord, ...]  # ordered by job id
    activations: Mapping[str, tuple[float, float]]  # server -> (requested, ready)
    end_time: float
    devices: Mapping[str, DeviceUsage]
    loads: tuple[tuple[str, str, float, float], ...] = ()  # (server, chunk, requested, ready)

    @property
    def wasted_work(self) -> float:
        """Work done by copies that were cancelled, over all devices."""
        return sum(d.wasted_work for d in self.devices.values())

    @property
    def busy_time(self) -> float:
        """Device-seconds spent with something running, over all devices."""
        return sum(d.busy_time for d in self.devices.values())


class _Copy:
    """One device's attempt at a job."""

    __slots__ = ("job", "remaining", "start", "reread", "inherited", "uid", "parent", "has_child")

    def __init__(self, job: Job, remaining: float, start: float, uid: int, parent: int | None = None) -> None:
        self.job = job
        self.remaining = remaining  # work still to generate
        self.start = start
        self.inherited = job.work - remaining  # progress taken over from another copy
        self.reread = self.inherited  # of that, still to re-read before generating
        self.uid = uid
        self.parent = parent
        self.has_child = False  # some copy took over from this one

    @property
    def progress(self) -> float:
        return self.job.work - max(self.remaining, 0.0)


class _Server:
    def __init__(self, spec: ServerSpec) -> None:
        self.spec = spec
        self.loaded: set[str] = set(spec.starts_loaded())
        self.table: tuple[Slot, ...] = (Slot("0", spec.max_concurrency, None, spec.starts_loaded()),)
        self.true_load = {chunk: spec.load_spec(chunk) for chunk in spec.rates}
        self.loading: dict[str, float] = {}  # chunk -> ready time
        self.running: dict[int, _Copy] = {}
        self.last = 0.0
        self.version = 0
        self.drag = 1.0  # slowdown from chunks being loaded, here or elsewhere
        self.busy_time = 0.0
        self.useful_work = 0.0
        self.wasted_work = 0.0
        self.wasted_copy_time = 0.0
        self.available = 1.0
        self.owner_time = 0.0
        self.intrusion_time = 0.0
        self.reread_time = 0.0

    @property
    def state(self) -> str:
        if self.loaded or (not self.spec.rates and self.spec.initially_active):
            return ACTIVE
        return WARMING if self.loading else INACTIVE

    def memory_used(self) -> float:
        return sum(self.spec.load_spec(c).memory for c in (*self.loaded, *self.loading))

    def assigned(self) -> list[str]:
        """Chunks the table lists, in table order."""
        return [chunk for slot in self.table for chunk in sorted(slot.chunks)]

    def slot_of(self, chunk: str) -> Slot | None:
        return next((slot for slot in self.table if chunk in slot.chunks), None)

    def in_use(self, chunks) -> int:
        return sum(1 for copy in self.running.values() if copy.job.needs in chunks)

    def factors(self) -> Callable[[str], float]:
        """Speed multiplier per chunk at the present occupancy."""
        if self.spec.sharing is None:
            factor = self.spec.speed_factor(len(self.running))
            return lambda chunk: factor
        occupancy: dict[str, int] = {}
        for copy in self.running.values():
            occupancy[copy.job.needs] = occupancy.get(copy.job.needs, 0) + 1
        sharing, slots = self.spec.sharing, self.table
        return lambda chunk: sharing(chunk, occupancy, slots)

    def advance(self, now: float) -> None:
        dt = now - self.last
        if dt > 0:
            if self.available < 1.0:
                self.owner_time += dt
            if self.running:
                self.busy_time += dt
                if self.available < 1.0:
                    self.intrusion_time += dt
                factor = self.factors()
                speed = self.drag * self.available
                for copy in self.running.values():
                    left = dt
                    chunk = copy.job.needs
                    if copy.reread > 0:
                        read = self.spec.read_rates.get(chunk, 0.0) * factor(chunk) * speed
                        if read <= 0:
                            continue  # paused: neither reads nor writes
                        needed = copy.reread / read
                        if needed <= left:
                            copy.reread = 0.0
                            self.reread_time += needed
                            left -= needed
                        else:
                            copy.reread -= read * left
                            self.reread_time += left
                            left = 0.0
                    copy.remaining -= self.spec.rates[chunk] * factor(chunk) * speed * left
        self.last = now

    def next_completion(self) -> tuple[float, int] | None:
        speed = self.drag * self.available
        if not self.running or speed <= 0:
            return None
        factor = self.factors()
        best = None
        for copy in self.running.values():
            chunk = copy.job.needs
            time = max(copy.remaining, 0.0) / (self.spec.rates[chunk] * factor(chunk) * speed)
            if copy.reread > 0:
                time += copy.reread / (self.spec.read_rates.get(chunk, 0.0) * factor(chunk) * speed)
            if best is None or (time, copy.job.id) < best:
                best = (time, copy.job.id)
        return best


class Simulator:
    def __init__(
        self,
        servers: Sequence[ServerSpec],
        policy: Policy,
        estimate_work: Callable[[Job], float] | None = None,
        est_rates: Mapping[str, Mapping[str, float]] | None = None,
        est_read_rates: Mapping[str, Mapping[str, float]] | None = None,
        est_load: Mapping[str, Mapping[str, LoadSpec]] | None = None,
    ) -> None:
        self._specs = list(servers)
        self._policy = policy
        self._estimate_work = estimate_work or (lambda job: job.work)
        self._est_rates = est_rates or {}
        self._est_read_rates = est_read_rates or {}
        self._est_load = est_load or {}

    def run(self, jobs: Sequence[Job]) -> SimResult:
        servers = {s.name: _Server(s) for s in self._specs}
        open_jobs: dict[int, Job] = {}  # arrived and not finished, arrival order
        copies: dict[int, set[str]] = {}  # job id -> devices running a copy
        ledger: dict[int, dict[int, tuple[_Copy, str]]] = {}  # job id -> uid -> (copy, device), every copy ever
        retired: dict[int, list[tuple[_Copy, str, float]]] = {}  # stopped copies some copy took over from
        estimates: dict[int, float] = {}
        records: dict[int, JobRecord] = {}
        activations: dict[str, tuple[float, float]] = {}
        loads: list[tuple[str, str, float, float]] = []
        heap: list[tuple] = []
        seq = 0
        uid = 0
        now = 0.0

        def settle(copy: _Copy, name: str, end: float, cut: float | None) -> None:
            """Book a stopped copy's own work. ``cut`` is the progress at which
            the winning line of copies took over from it, if it did."""
            server = servers[name]
            if cut is None:
                server.wasted_work += copy.progress - copy.inherited
                server.wasted_copy_time += end - copy.start
            else:
                server.useful_work += cut - copy.inherited
                server.wasted_work += copy.progress - cut

        def drop_copy(job_id: int, name: str, cuts: Mapping[int, float] | None = None) -> None:
            """Stop a copy. ``cuts`` is given once the job is finished: for
            each copy the winner descends from, where it was taken over."""
            server = servers[name]
            server.advance(now)
            copy = server.running.pop(job_id)
            if not copy.has_child:
                settle(copy, name, now, None)
            elif cuts is None:
                retired.setdefault(job_id, []).append((copy, name, now))  # useful only if its heir wins
            else:
                settle(copy, name, now, cuts.get(copy.uid))
            reschedule(server)
            reconcile(server)

        def push(time: float, kind: int, *payload) -> None:
            nonlocal seq
            seq += 1
            heapq.heappush(heap, (time, kind, seq, *payload))

        def reschedule(server: _Server) -> None:
            server.version += 1
            nxt = server.next_completion()
            if nxt is not None:
                push(now + nxt[0], _DONE, server.spec.name, server.version, nxt[1])

        def set_drag() -> None:
            """Recompute what loading costs everyone, after the set of chunks
            being loaded changed."""
            new: dict[str, float] = {}
            for name in servers:
                drag = 1.0
                for other in servers.values():
                    if other.loading:
                        specs = [other.spec.load_spec(c) for c in other.loading]
                        if other.spec.name == name:
                            drag *= min(s.drag_self for s in specs)
                        else:
                            drag *= min(s.drag_others for s in specs)
                new[name] = drag
            if all(new[name] == s.drag for name, s in servers.items()):
                return
            for s in servers.values():
                s.advance(now)
            for name, s in servers.items():
                s.drag = new[name]
            for s in servers.values():
                reschedule(s)

        def check_table(server: _Server, slots: tuple[Slot, ...]) -> None:
            spec, name = server.spec, server.spec.name
            if len({slot.name for slot in slots}) != len(slots):
                raise PolicyError(f"table for {name}: slot names repeat")
            chunks = [chunk for slot in slots for chunk in slot.chunks]
            if len(set(chunks)) != len(chunks):
                raise PolicyError(f"table for {name}: a chunk is in two slots")
            if not all(spec.feasible(chunk) for chunk in chunks):
                raise PolicyError(f"table for {name}: lists a chunk the device cannot run")
            for slot in slots:
                if slot.memory is not None and sum(spec.load_spec(c).memory for c in slot.chunks) > slot.memory:
                    raise PolicyError(f"table for {name}: not enough memory in slot {slot.name}")
                if server.in_use(slot.chunks) > slot.max_concurrency:
                    raise PolicyError(f"table for {name}: slot {slot.name} already runs more than that")
            if spec.memory is not None:
                budgets = sum(slot.memory for slot in slots if slot.memory is not None)
                if max(budgets, sum(spec.load_spec(c).memory for c in chunks)) > spec.memory:
                    raise PolicyError(f"table for {name}: not enough memory on the device")

        def set_table(server: _Server, slots: tuple[Slot, ...]) -> None:
            check_table(server, slots)
            server.table = slots
            reconcile(server)

        def reconcile(server: _Server) -> None:
            """The device's part: move what is in memory towards the table."""
            wanted = server.assigned()
            if len(wanted) == len(server.loaded) and server.loaded.issuperset(wanted):
                return
            for chunk in [c for c in server.loaded if c not in wanted]:
                if not server.in_use((chunk,)):
                    server.loaded.discard(chunk)  # otherwise it leaves when its last job does
            spec = server.spec
            used = server.memory_used()
            starting: dict[float, list[str]] = {}  # load time -> chunks
            for chunk in wanted:
                if chunk in server.loaded or chunk in server.loading:
                    continue
                cost = spec.load_spec(chunk)
                if spec.memory is not None and used + cost.memory > spec.memory:
                    break  # waits, and so does everything after it, for memory to be freed
                used += cost.memory
                starting.setdefault(cost.seconds, []).append(chunk)
            if not starting:
                return
            server.advance(now)
            for seconds, chunks in starting.items():
                ready = now + seconds
                loads.extend((spec.name, chunk, now, ready) for chunk in chunks)
                if seconds <= 0:
                    server.loaded.update(chunks)
                else:
                    for chunk in chunks:
                        server.loading[chunk] = ready
                    push(ready, _READY, spec.name, tuple(chunks))
            set_drag()

        def with_chunk(server: _Server, chunk: str) -> tuple[Slot, ...]:
            first = server.table[0] if server.table else Slot("0", server.spec.max_concurrency)
            grown = Slot(first.name, first.max_concurrency, first.memory, first.chunks | {chunk})
            return (grown, *server.table[1:])

        def view() -> SystemView:
            for s in servers.values():
                s.advance(now)  # progress shown to the policy must be current
            return SystemView(
                now=now,
                waiting=tuple(
                    WaitingJob(j.id, j.arrival, j.job_class, estimates[j.id], j.needs)
                    for j in open_jobs.values()
                    if not copies.get(j.id)
                ),
                servers={
                    name: ServerView(
                        name=name,
                        state=s.state,
                        ready_at=min(s.loading.values()) if s.loading and not s.loaded else None,
                        running=tuple(
                            RunningJob(
                                c.job.id,
                                c.job.job_class,
                                estimates[c.job.id],
                                c.job.work - c.remaining,
                                c.job.arrival,
                                c.job.needs,
                                c.reread,
                            )
                            for c in s.running.values()
                        ),
                        max_concurrency=s.spec.max_concurrency,
                        est_rates=self._est_rates.get(name, s.spec.rates),
                        speed_factor=s.spec.speed_factor,
                        available=s.available,
                        loaded=frozenset(s.loaded),
                        loading=dict(s.loading),
                        memory_free=None if s.spec.memory is None else s.spec.memory - s.memory_used(),
                        est_read_rates=self._est_read_rates.get(name, s.spec.read_rates),
                        slots=s.table,
                        memory=s.spec.memory,
                        est_load=self._est_load.get(name) or s.true_load,
                    )
                    for name, s in servers.items()
                },
            )

        def apply(action: Action) -> None:
            nonlocal uid
            if isinstance(action, Start):
                server = servers.get(action.server)
                job = open_jobs.get(action.job_id)
                if server is None or job is None:
                    raise PolicyError(f"cannot start {action}: unknown server or job not open")
                if server.spec.name in copies.get(job.id, ()):
                    raise PolicyError(f"cannot start {action}: already running there")
                if job.needs not in server.loaded:
                    raise PolicyError(f"cannot start {action}: chunk {job.needs} is not loaded there")
                slot = server.slot_of(job.needs)
                if slot is None:
                    raise PolicyError(f"cannot start {action}: chunk {job.needs} is being unloaded")
                if len(server.running) >= server.spec.max_concurrency or server.in_use(slot.chunks) >= slot.max_concurrency:
                    raise PolicyError(f"cannot start {action}: no free slot")
                remaining, parent = job.work, None
                if action.resume_from is not None:
                    if action.resume_from not in copies.get(job.id, ()):
                        raise PolicyError(f"cannot start {action}: no copy on {action.resume_from} to take over")
                    if server.spec.read_rates.get(job.needs, 0.0) <= 0.0:
                        raise PolicyError(f"cannot start {action}: {server.spec.name} cannot re-read {job.needs}")
                    source_server = servers[action.resume_from]
                    source_server.advance(now)
                    source = source_server.running[job.id]
                    source.has_child = True
                    remaining, parent = max(source.remaining, 0.0), source.uid
                server.advance(now)
                uid += 1
                copy = _Copy(job, remaining, now, uid, parent)
                copies.setdefault(job.id, set()).add(server.spec.name)
                ledger.setdefault(job.id, {})[uid] = (copy, server.spec.name)
                server.running[job.id] = copy
                reschedule(server)
            elif isinstance(action, Cancel):
                if action.server not in copies.get(action.job_id, ()):
                    raise PolicyError(f"cannot cancel {action}: no such copy")
                copies[action.job_id].discard(action.server)
                drop_copy(action.job_id, action.server)
            elif isinstance(action, Activate):
                server = servers.get(action.server)
                if server is None or server.state != INACTIVE:
                    raise PolicyError(f"cannot activate {action}")
                first = server.table[0] if server.table else Slot("0", server.spec.max_concurrency)
                joined = Slot(first.name, first.max_concurrency, first.memory, first.chunks | set(server.spec.rates))
                set_table(server, (joined, *server.table[1:]))
                ready = max(server.loading.values(), default=now)
                activations[server.spec.name] = (now, ready)
            elif isinstance(action, Load):
                server = servers.get(action.server)
                if server is None or not server.spec.feasible(action.chunk):
                    raise PolicyError(f"cannot load {action}: unknown server or chunk it cannot run")
                if server.slot_of(action.chunk) is not None:
                    raise PolicyError(f"cannot load {action}: already loaded or loading")
                set_table(server, with_chunk(server, action.chunk))
            elif isinstance(action, Unload):
                server = servers.get(action.server)
                if server is None or action.chunk not in server.loaded or server.slot_of(action.chunk) is None:
                    raise PolicyError(f"cannot unload {action}: not loaded there")
                if server.in_use((action.chunk,)):
                    raise PolicyError(f"cannot unload {action}: work is running on it")
                set_table(
                    server,
                    tuple(Slot(s.name, s.max_concurrency, s.memory, s.chunks - {action.chunk}) for s in server.table),
                )
            elif isinstance(action, Assign):
                server = servers.get(action.server)
                if server is None:
                    raise PolicyError(f"cannot assign {action}: unknown server")
                set_table(server, tuple(action.slots))
            elif isinstance(action, WakeAt):
                if action.time > now:
                    push(action.time, _WAKE)
            else:
                raise PolicyError(f"unknown action {action!r}")

        def consult() -> None:
            for _ in range(_MAX_DECISION_ROUNDS):
                actions = self._policy.decide(view())
                if not actions:
                    return
                for action in actions:
                    apply(action)
            raise PolicyError("policy keeps issuing actions without the system changing")

        for job in jobs:
            push(job.arrival, _ARRIVAL, job)
        for server in servers.values():
            for time, share in server.spec.owner_load:
                push(time, _OWNER, server.spec.name, share)
        consult()

        while heap:
            time, kind, _, *payload = heapq.heappop(heap)
            now = time
            if kind == _ARRIVAL:
                (job,) = payload
                open_jobs[job.id] = job
                estimates[job.id] = self._estimate_work(job)
            elif kind == _DONE:
                name, version, job_id = payload
                server = servers[name]
                if version != server.version:
                    continue
                server.advance(now)
                winner = server.running.pop(job_id)
                job = winner.job
                records[job.id] = JobRecord(job, name, winner.start, now)
                server.useful_work += job.work - winner.inherited
                del open_jobs[job.id]
                reschedule(server)
                reconcile(server)
                cuts: dict[int, float] = {}  # ancestor uid -> progress at which its heir took over
                heir = winner
                while heir.parent is not None:
                    cuts[heir.parent] = heir.inherited
                    heir = ledger[job.id][heir.parent][0]
                for other in copies.pop(job.id) - {name}:
                    drop_copy(job.id, other, cuts)
                for copy, where, end in retired.pop(job.id, ()):
                    settle(copy, where, end, cuts.get(copy.uid))
                del ledger[job.id]
            elif kind == _OWNER:
                name, share = payload
                server = servers[name]
                server.advance(now)
                server.available = share
                reschedule(server)
            elif kind == _READY:
                name, chunks = payload
                server = servers[name]
                server.advance(now)
                for chunk in chunks:
                    del server.loading[chunk]
                    server.loaded.add(chunk)
                set_drag()
                reconcile(server)
            consult()

        for server in servers.values():
            server.advance(now)
        if open_jobs:
            raise StarvationError(f"{len(open_jobs)} jobs were never finished")
        return SimResult(
            records=tuple(records[i] for i in sorted(records)),
            activations=activations,
            end_time=now,
            devices={
                name: DeviceUsage(
                    s.busy_time,
                    s.useful_work,
                    s.wasted_work,
                    s.wasted_copy_time,
                    s.owner_time,
                    s.intrusion_time,
                    s.reread_time,
                )
                for name, s in servers.items()
            },
            loads=tuple(loads),
        )
