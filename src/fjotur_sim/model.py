"""Data types shared by the engine and the policies.

The engine works on true values (``Job.work``, ``ServerSpec.rates``). Policies
only ever see the ``*View`` types, whose sizes and rates are estimates, so a
policy cannot accidentally depend on information a real scheduler would not
have.

A job names the model chunk it needs. A device can run it only while that
chunk is loaded there; loading takes memory and time.

Which chunk belongs where is written in the assignment table: for each
device, its slots, and for each slot a memory budget, how many jobs it takes
at once, and the chunks assigned to it. The table is data. Placement writes
it, the device works towards it (loading what is missing, unloading what was
removed once nothing uses it), and dispatch reads it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

INACTIVE = "inactive"
WARMING = "warming"
ACTIVE = "active"


def no_slowdown(n: int) -> float:
    return 1.0


@dataclass(frozen=True)
class Job:
    """One unit of work. ``work`` belongs to the job, not to the server that
    ends up running it, so two policies can be compared on the same sample path."""

    id: int
    arrival: float
    job_class: str
    work: float
    chunk: str | None = None  # model chunk it needs; the class name when not given

    @property
    def needs(self) -> str:
        return self.chunk if self.chunk is not None else self.job_class


@dataclass(frozen=True)
class LoadSpec:
    """What it costs one device to put one model chunk in memory.

    Who pays while it loads is a parameter, not a fixed rule: ``drag_others``
    scales every other device's speed, ``drag_self`` scales work already
    running on the loading device (1.0 = undisturbed, 0.0 = paused)."""

    memory: float = 0.0
    seconds: float = 0.0
    drag_others: float = 1.0
    drag_self: float = 1.0


@dataclass(frozen=True)
class Slot:
    """One row of the assignment table: a place on a device that holds model
    chunks and takes jobs. ``memory`` is its budget (``None`` = not budgeted)."""

    name: str
    max_concurrency: int
    memory: float | None = None
    chunks: frozenset[str] = frozenset()


Sharing = Callable[[str, Mapping[str, int], "tuple[Slot, ...]"], float]


def shared(speed_factor: Callable[[int], float]) -> Sharing:
    """Every job on the device slows every other, whatever slot it is in."""
    return lambda chunk, occupancy, slots: speed_factor(sum(occupancy.values()))


def isolated(speed_factor: Callable[[int], float]) -> Sharing:
    """A job is slowed only by the jobs in its own slot. A chunk the table
    no longer lists counts as a slot of its own while it drains."""

    def factor(chunk: str, occupancy: Mapping[str, int], slots: tuple[Slot, ...]) -> float:
        own = next((slot.chunks for slot in slots if chunk in slot.chunks), frozenset({chunk}))
        return speed_factor(sum(n for c, n in occupancy.items() if c in own))

    return factor


@dataclass(frozen=True)
class ServerSpec:
    """A device.

    rates: work per second for one job running alone, per model chunk. A
        chunk that is missing cannot run on this device at all.
    speed_factor: per-job speed multiplier when n jobs run together;
        ``n * speed_factor(n)`` is the device's total throughput at concurrency n.
    join_cost, join_drag: load time and ``drag_others`` for every chunk that
        has no entry in ``load`` (1.0 = joining disturbs nobody, 0.0 =
        everything else pauses, as when a pipeline has to be repartitioned).
    memory: room for loaded chunks; ``None`` means it is not modelled.
    load: per-chunk load cost, overriding the join defaults.
    initially_loaded: chunks in memory at time 0. ``None`` means all of
        ``rates`` when ``initially_active``, otherwise none.
    read_rates: work per second at which this device re-reads output another
        device already produced, per chunk, before it can continue from
        there. A chunk that is missing cannot take over here.
    sharing: how jobs on this device slow each other: given a chunk, the
        number of running jobs per chunk and the device's slots, the speed
        multiplier for a job on that chunk. ``None`` means
        ``shared(speed_factor)``; see ``isolated``.
        ``max_concurrency`` caps the device as a whole either way.
    owner_load: work on this device that the scheduler does not control (its
        owner using it, a resident service). A list of (time, share) pairs:
        from that time on, jobs here run at ``share`` of their normal speed
        (1.0 = the owner is away). Times must increase.
    """

    name: str
    rates: Mapping[str, float]
    max_concurrency: int = 1
    speed_factor: Callable[[int], float] = no_slowdown
    join_cost: float = 0.0
    join_drag: float = 1.0
    initially_active: bool = True
    owner_load: Sequence[tuple[float, float]] = ()
    memory: float | None = None
    load: Mapping[str, LoadSpec] = field(default_factory=dict)
    initially_loaded: frozenset[str] | None = None
    read_rates: Mapping[str, float] = field(default_factory=dict)
    sharing: Sharing | None = None

    def feasible(self, chunk: str) -> bool:
        return self.rates.get(chunk, 0.0) > 0.0

    def load_spec(self, chunk: str) -> LoadSpec:
        return self.load.get(chunk) or LoadSpec(seconds=self.join_cost, drag_others=self.join_drag)

    def starts_loaded(self) -> frozenset[str]:
        if self.initially_loaded is not None:
            return self.initially_loaded
        return frozenset(self.rates) if self.initially_active else frozenset()


@dataclass(frozen=True)
class JobRecord:
    job: Job
    server: str
    start: float
    finish: float

    @property
    def sojourn(self) -> float:
        return self.finish - self.job.arrival


@dataclass(frozen=True)
class WaitingJob:
    id: int
    arrival: float
    job_class: str
    est_work: float
    chunk: str = ""


@dataclass(frozen=True)
class RunningJob:
    id: int
    job_class: str
    est_work: float
    done: float  # progress is observable (e.g. tokens emitted so far)
    arrival: float = 0.0
    chunk: str = ""
    reread_left: float = 0.0  # inherited output this copy still has to re-read

    @property
    def est_remaining(self) -> float:
        return max(self.est_work - self.done, 0.0)


@dataclass(frozen=True)
class ServerView:
    name: str
    state: str
    ready_at: float | None
    running: tuple[RunningJob, ...]
    max_concurrency: int
    est_rates: Mapping[str, float]
    speed_factor: Callable[[int], float]
    available: float = 1.0  # share of the device left by its owner right now
    loaded: frozenset[str] = frozenset()  # chunks in memory right now
    loading: Mapping[str, float] = field(default_factory=dict)  # chunk -> ready time
    memory_free: float | None = None
    est_read_rates: Mapping[str, float] = field(default_factory=dict)
    slots: tuple[Slot, ...] = ()  # this device's rows of the assignment table
    memory: float | None = None
    est_load: Mapping[str, LoadSpec] = field(default_factory=dict)  # per chunk it could run

    @property
    def owner_present(self) -> bool:
        return self.available < 1.0

    def feasible(self, chunk: str) -> bool:
        """The device could run this chunk once it is loaded."""
        return self.est_rates.get(chunk, 0.0) > 0.0

    def slot_of(self, chunk: str) -> Slot | None:
        """The slot the table assigns this chunk to, if any."""
        return next((slot for slot in self.slots if chunk in slot.chunks), None)

    @property
    def draining(self) -> frozenset[str]:
        """Still in memory but no longer in the table: takes no new jobs."""
        return self.loaded - frozenset().union(*(slot.chunks for slot in self.slots))

    def can_run(self, chunk: str) -> bool:
        """Assigned by the table and loaded."""
        return chunk in self.loaded and self.slot_of(chunk) is not None

    def free_in(self, chunk: str) -> int:
        """How many more jobs this chunk's slot takes now, the device's own limit included."""
        slot = self.slot_of(chunk)
        if slot is None or chunk not in self.loaded:
            return 0
        in_slot = sum(1 for r in self.running if r.chunk in slot.chunks)
        return max(min(slot.max_concurrency - in_slot, self.max_concurrency - len(self.running)), 0)

    def can_take_over(self, chunk: str) -> bool:
        return self.can_run(chunk) and self.est_read_rates.get(chunk, 0.0) > 0.0

    def est_job_rate(self, chunk: str, n: int = 1) -> float:
        return self.est_rates[chunk] * self.speed_factor(n)

    def est_read_rate(self, chunk: str, n: int = 1) -> float:
        return self.est_read_rates.get(chunk, 0.0) * self.speed_factor(n)


@dataclass(frozen=True)
class SystemView:
    now: float
    waiting: tuple[WaitingJob, ...]  # jobs running nowhere, in arrival order
    servers: Mapping[str, ServerView]

    @property
    def table(self) -> Mapping[str, tuple[Slot, ...]]:
        """The assignment table: device -> slots."""
        return {name: server.slots for name, server in self.servers.items()}


@dataclass(frozen=True)
class Start:
    """Begin running a job on a device that has its chunk loaded and a free
    slot. A job that is already running elsewhere gets a second copy:
    whichever copy finishes first completes the job and the others are
    cancelled.

    With ``resume_from``, the new copy takes over from the copy on that
    device: it first re-reads what that copy has produced so far (at this
    device's read rate), then continues from there. The other copy keeps
    running until it is cancelled."""

    job_id: int
    server: str
    resume_from: str | None = None


@dataclass(frozen=True)
class Activate:
    """Join an inactive device: assign every chunk it can run to its first slot."""

    server: str


@dataclass(frozen=True)
class Load:
    """Assign one more chunk to a device's first slot."""

    chunk: str
    server: str


@dataclass(frozen=True)
class Unload:
    """Take a chunk that nothing is using out of a device's table."""

    chunk: str
    server: str


@dataclass(frozen=True)
class Assign:
    """Replace one device's rows of the assignment table.

    The device then works towards the table. A chunk the table no longer
    lists takes no new jobs and leaves memory once nothing runs on it; a
    chunk that was still loading finishes first. A chunk the table adds is
    loaded as soon as memory allows, in the table's order. A chunk that is
    listed again before it left needs no reload."""

    server: str
    slots: tuple[Slot, ...]


@dataclass(frozen=True)
class WakeAt:
    """Ask to be consulted again at a given time even if nothing else happens."""

    time: float


@dataclass(frozen=True)
class Cancel:
    """Stop one running copy of a job; its progress on that device is lost."""

    job_id: int
    server: str


Action = Start | Cancel | Activate | Load | Unload | Assign | WakeAt


class PolicyError(Exception):
    """A decision asked for something the system cannot do."""


class Policy(Protocol):
    def decide(self, view: SystemView) -> Sequence[Action]:
        """Called after every event, and again after its own actions are
        applied, until it returns nothing."""
        ...


class Placement(Protocol):
    def place(self, view: SystemView) -> Mapping[str, Sequence[Slot]]:
        """The assignment table it wants, device -> slots, given the current
        one in ``view.table``. Devices it leaves out keep their rows."""
        ...


class Dispatch(Protocol):
    def dispatch(self, view: SystemView) -> Sequence[Action]:
        """Which job runs on which assigned, loaded chunk: ``Start``, ``Cancel``, ``WakeAt``."""
        ...
