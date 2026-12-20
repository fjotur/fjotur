"""Reconciliation: what the work really cost, set against what was planned.

Pure arithmetic over records that were written elsewhere: the entry's record
of each request, each device's settlements, and the placement in effect.
Nothing here calls a device or reads a clock.

It answers four things.

- Per request: the time each device spent on it, which copy was used, and
  what was spent on copies that were thrown away.
- Per device: how long it was busy, how much of that was thrown away, and how
  fast it read and wrote, by how many work chunks it had at once.
- Whether the main line wrote as fast as placement predicted, judged only on
  requests that had the whole system to themselves, with a suggested
  correction. The correction is reported, never applied. For a main line
  that is whole on one device the device's own times are used; for one cut
  over several, the entry's, which also contain how fast the answer was read.
- Whether each request ended no later than the main line alone would have
  ended it. The main line alone was not run, so this replays the arrivals
  through it at the speeds observed, and says "cannot tell" when it has no
  honest basis.

Clocks: the entry and every device have their own. Times are only ever
compared within one clock.

Not covered: checking that answers kept their equivalence level (that needs a
sample to be run again), requests of one name used twice, and lines other
than one main line with whole-model helpers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import median

from .contract import Settlement
from .coordinate import helper_job
from .entry import Record
from .place import Concurrency, Serving

KEPT, BROKEN, UNKNOWN = "kept", "broken", "cannot tell"


@dataclass(frozen=True)
class JobAccount:
    """One request. Seconds are summed over work chunks, each in its own device's clock."""

    job: str
    outcome: str
    by_helper: bool | None
    device_seconds: Mapping[str, float]
    used_seconds: float  # on the copy whose answer was given
    discarded_seconds: float  # on copies that were thrown away
    discarded_tokens: int
    guarantee: str  # KEPT, BROKEN or UNKNOWN
    seconds_after_alone: float | None  # how much later than the main line alone; negative is earlier


@dataclass(frozen=True)
class DeviceAccount:
    """One device, over the settlements given. The first four line up with
    the simulator's ``DeviceUsage``; ``useful`` and ``wasted`` are in seconds
    here, since real work has no other unit yet."""

    busy_time: float  # seconds with at least one work chunk running
    useful_seconds: float
    wasted_seconds: float
    wasted_tokens: int
    write_ms: Mapping[int, tuple[float, int]]  # jobs at once -> (median ms per token written, samples)
    read_ms: tuple[float, int] | None  # median ms per prompt token with the device to itself, samples

    @property
    def discarded_share(self) -> float:
        total = self.useful_seconds + self.wasted_seconds
        return self.wasted_seconds / total if total else 0.0


@dataclass(frozen=True)
class SpeedCheck:
    """The main line's writing speed against placement's prediction, from
    requests it answered while nothing else was in the system.

    factor: observed over predicted; multiply the timings placement was given
        by this to make the prediction match. ``None`` without samples.
    """

    predicted_ms: float
    observed_ms: float | None
    samples: int
    factor: float | None
    off: bool  # further from 1 than the tolerance


@dataclass(frozen=True)
class Report:
    jobs: tuple[JobAccount, ...]
    devices: Mapping[str, DeviceAccount]
    speed: SpeedCheck
    guarantee_basis: str  # what the replay of the main line alone rests on
    unmatched: tuple[tuple[str, str], ...]  # (device, job) of settlements no request accounts for
    repeated: tuple[str, ...]  # request names seen more than once; their accounts are not to be trusted
    warnings: tuple[str, ...]


class NotMeasured(Exception):
    """The replay reached a number of jobs at once that the curve has no speed for."""


def replay_alone(
    jobs: Sequence[tuple[float, int, int]],
    seats: int,
    read_ms: float,
    curve: Concurrency,
) -> list[float]:
    """When a line would finish each job if it served them alone, in arrival
    order, with ``seats`` jobs at once. Each job is (arrival time, prompt
    tokens, tokens written); the answer is in the order given, on the clock
    the arrivals are on.

    A job first has its prompt read (``read_ms`` per token, the speed with
    the device to itself), which gives its first token, then writes the rest
    at the speed the curve gives for however many jobs are writing just then.

    What happens to the others while a prompt is read depends on how the
    seats run. Sharing passes, the device does one thing at a time: a prompt
    being read holds every writer up until it is done, and prompts are read
    one after another. With a slot per job, reading goes on beside the
    writing; nothing was measured about that, so it is assumed that a job
    reading slows the others, and is slowed, as a job writing would be.

    Raises ``NotMeasured`` if it needs the speed for a number of jobs the
    curve does not have. Nothing is interpolated.
    """

    def speed(k: int) -> float:
        if k not in curve.ms_per_token:
            raise NotMeasured(f"{k} jobs at once")
        return curve.ms_per_token[k] / 1000

    order = sorted(range(len(jobs)), key=lambda i: jobs[i][0])
    ends: list[float] = [0.0] * len(jobs)
    waiting, active = list(order), []  # active: [job index, seconds of reading left, tokens left to write]
    now = jobs[order[0]][0] if order else 0.0
    while waiting or active:
        while waiting and len(active) < seats and jobs[waiting[0]][0] <= now + 1e-12:
            i = waiting.pop(0)
            active.append([i, jobs[i][1] * read_ms / 1000, max(jobs[i][2] - 1, 0)])
        if not active:
            now = jobs[waiting[0]][0]
            continue
        arrival = jobs[waiting[0]][0] - now if waiting and len(active) < seats else float("inf")
        readers = [job for job in active if job[1] > 0]
        writers = [job for job in active if job[1] <= 0]
        if curve.batch:
            if readers:
                step = min(readers[0][1], arrival)
                readers[0][1] -= step
            else:
                each = speed(len(writers))
                step = min(min(job[2] for job in writers) * each, arrival)
                for job in writers:
                    job[2] -= step / each
        else:
            each = speed(len(active))
            slowed = each / speed(1)
            step = min([job[1] * slowed for job in readers] + [job[2] * each for job in writers] + [arrival])
            for job in readers:
                job[1] -= step / slowed
            for job in writers:
                job[2] -= step / each
        now += step
        for job in list(active):
            if job[1] <= 1e-12:
                job[1] = 0.0
                if job[2] <= 1e-9:
                    ends[job[0]] = now
                    active.remove(job)
    return ends


def _levels(records: Sequence[Settlement]) -> dict[int, int | None]:
    """For each writing work chunk (by seq): how many work chunks the device
    had at once while it wrote, if that number never changed; else ``None``."""
    edges = sorted({t for r in records for t in (r.started, r.finished)})
    found: dict[int, int | None] = {}
    for record in records:
        if record.kind != "generate" or record.first_token is None:
            continue
        seen = set()
        for a, b in zip(edges, edges[1:]):
            if b <= record.first_token or a >= record.finished:
                continue
            seen.add(sum(1 for other in records if other.started <= a and other.finished >= b))
        found[record.seq] = seen.pop() if len(seen) == 1 else None
    return found


def _busy(records: Sequence[Settlement]) -> float:
    total, end = 0.0, None
    for record in sorted(records, key=lambda r: r.started):
        if end is None or record.started > end:
            total += record.finished - record.started
            end = record.finished
        elif record.finished > end:
            total += record.finished - end
            end = record.finished
    return total


def reconcile(
    requests: Sequence[Record],
    settlements: Mapping[str, Sequence[Settlement]],
    serving: Serving,
    *,
    speed_tolerance: float = 0.20,
    late_tolerance: float = 0.10,
    curve: Concurrency | None = None,
) -> Report:
    """``speed_tolerance``: how far observed writing speed may be from the
    prediction before it is reported as off. ``late_tolerance``: how much
    longer than the replayed main line a request may take, as a share of that
    replayed time, before the guarantee counts as broken. Both are judgement
    calls, not measurements.

    ``curve`` is the main line's measured concurrency curve. A main line
    with several seats can only be replayed with it; without it, or where
    it lacks a level the replay needs, the answer is "cannot tell"."""
    main_devices = [stage.device for stage in serving.plan.chosen.stages]
    names = [request.job for request in requests]
    repeated = tuple(sorted({name for name in names if names.count(name) > 1}))
    by_name = {request.job: request for request in requests}
    copy_of = {**{name: (name, False) for name in by_name}, **{helper_job(name): (name, True) for name in by_name}}

    # -- which settlement belongs to which request, and whether its copy was used
    mine: dict[str, list[tuple[str, Settlement, bool]]] = {name: [] for name in by_name}
    unmatched = []
    for device, records in settlements.items():
        for record in records:
            if record.job not in copy_of:
                unmatched.append((device, record.job))
                continue
            name, helper_copy = copy_of[record.job]
            if helper_copy != (device not in main_devices):
                unmatched.append((device, record.job))  # a copy on a device its line does not use
                continue
            used = by_name[name].by_helper is not None and by_name[name].by_helper == helper_copy
            mine[name].append((device, record, used))

    # -- devices
    devices = {}
    for device, records in settlements.items():
        levels = _levels(records)
        used_by_seq = {record.seq: used for parts in mine.values() for d, record, used in parts if d == device}
        write: dict[int, list[float]] = {}
        read = []
        for record in records:
            if record.kind != "generate" or record.first_token is None:
                continue
            starts_alone = not any(
                other.seq != record.seq and other.started < record.first_token and other.finished > record.started
                for other in records
            )
            if starts_alone and record.read:
                read.append((record.first_token - record.started) * 1000 / record.read)
            level = levels.get(record.seq)
            if level is not None and record.tokens >= 2:
                write.setdefault(level, []).append((record.finished - record.first_token) * 1000 / (record.tokens - 1))
        useful = sum(r.finished - r.started for r in records if used_by_seq.get(r.seq))
        wasted = [r for r in records if r.seq in used_by_seq and not used_by_seq[r.seq]]
        devices[device] = DeviceAccount(
            busy_time=_busy(records),
            useful_seconds=useful,
            wasted_seconds=sum(r.finished - r.started for r in wasted),
            wasted_tokens=sum(r.tokens for r in wasted),
            write_ms={level: (median(times), len(times)) for level, times in sorted(write.items())},
            read_ms=(median(read), len(read)) if read else None,
        )

    # -- the main line's speed, from requests that had the system to themselves
    def alone_in_the_system(request: Record) -> bool:
        return not any(
            other is not request and other.arrived < request.ended and other.ended > request.arrived
            for other in requests
        )

    def write_ms(request: Record) -> float | None:
        """What the main line took per token after the first. On a whole main
        line the device's own times say it, free of how fast the answer was
        read; on a cut line only the entry sees the whole trip."""
        if len(main_devices) == 1:
            works = [r for _, r, used in mine[request.job] if used and r.kind == "generate" and r.tokens >= 2]
            if len(works) != 1:
                return None
            return (works[0].finished - works[0].first_token) * 1000 / (works[0].tokens - 1)
        if request.tokens < 2 or request.first_text is None:
            return None
        return (request.ended - request.first_text) * 1000 / (request.tokens - 1)

    solo_requests = [
        r for r in requests
        if r.by_helper is False and r.outcome == "done" and alone_in_the_system(r) and r.job not in repeated
        and write_ms(r) is not None
    ]
    solo = [write_ms(r) for r in solo_requests]
    predicted = serving.plan.chosen.ms_per_token
    observed = median(solo) if solo else None
    factor = observed / predicted if solo and predicted is not None and predicted > 0 else None  # (None: a layout nothing was timed for)
    speed = SpeedCheck(predicted, observed, len(solo), factor, factor is not None and abs(factor - 1) > speed_tolerance)

    # -- the guarantee: replay the arrivals through the main line alone
    verdicts: dict[str, tuple[str, float | None]] = {name: (UNKNOWN, None) for name in by_name}
    # Reading speed from the same requests as writing speed: the ones that had the system to themselves.
    reads = [
        (work.first_token - work.started) * 1000 / work.read
        for request in solo_requests if len(main_devices) == 1
        for _, work, used in mine[request.job] if used and work.kind == "generate" and work.read
    ]
    main_read = (median(reads), len(reads)) if reads else None
    several = serving.main_seats != 1
    mismatch = None
    if several and curve is not None and len(main_devices) == 1:
        slot = serving.table[main_devices[0]][0]
        chunk = next(iter(slot.chunks))
        if curve.batch != slot.batch:
            mismatch = "the curve was measured " + ("sharing passes" if curve.batch else "with a slot per job") \
                + ", which is not how the main line's seats run"
        elif (curve.device, curve.chunk) not in ((main_devices[0], chunk), ("", None)):
            mismatch = f"the curve was measured on {curve.device}, not on the main line's chunk on {main_devices[0]}"
    if several and curve is None:
        basis = "cannot tell: the main line has several seats, and how fast it is at each number of jobs is not measured"
    elif mismatch:
        basis = f"cannot tell: {mismatch}"
    elif several and len(main_devices) != 1:
        basis = "cannot tell: the main line has several seats and is cut over several devices"
    elif repeated:
        basis = "cannot tell: a request name was used more than once"
    elif observed is None or main_read is None:
        basis = (
            "cannot tell: no request was answered by a whole main line with the system to itself, "
            "so there is no observed speed to replay with"
        )
    else:
        def device_seconds(request: Record) -> float:
            # The first token comes out of the pass that reads the prompt.
            return (request.prompt_tokens * main_read[0] + max(request.tokens - 1, 0) * observed) / 1000

        # What a request costs beyond the device's own work (the entry, the
        # connection, turning tokens into text), as seen on the requests that ran alone.
        outside = max(0.0, median(r.ended - r.arrived - device_seconds(r) for r in solo_requests))
        basis = (
            f"replayed in arrival order through one seat at the main line's observed speed alone: "
            f"{main_read[0]:.3f} ms per prompt token ({main_read[1]} samples), {observed:.3f} ms per token written "
            f"({len(solo)} samples), plus {outside * 1000:.1f} ms per request outside the device"
        )
        in_order = sorted(requests, key=lambda r: r.arrived)
        if several:
            try:
                done = replay_alone(
                    [(r.arrived, r.prompt_tokens, r.tokens) for r in in_order], serving.main_seats, main_read[0], curve
                )
            except NotMeasured as missing:
                done, basis = None, f"cannot tell: the replay needs the main line's speed with {missing}, which the curve lacks"
            else:
                basis = (
                    f"replayed in arrival order through {serving.main_seats} seats "
                    f"({'sharing passes' if curve.batch else 'a slot per job'}) at the speeds of the measured curve, "
                    f"prompts read at {main_read[0]:.3f} ms per token ({main_read[1]} samples), "
                    f"plus {outside * 1000:.1f} ms per request outside the device"
                    + ("" if curve.batch else "; assuming a job reading its prompt slows the others as one writing does")
                )
        else:
            done, free = [], None
            for request in in_order:
                start = request.arrived if free is None else max(request.arrived, free)
                free = start + device_seconds(request)
                done.append(free)
                free += outside  # the next one starts once this one is wholly out of the way
        for request, end in zip(in_order, done or ()):
            if request.outcome != "done":
                continue  # it took its turn in the replay, but it has no end to compare
            alone_end = end + outside
            allowed = (alone_end - request.arrived) * (1 + late_tolerance)
            later = request.ended - alone_end
            verdicts[request.job] = (KEPT if request.ended - request.arrived <= allowed else BROKEN, later)

    # -- requests
    jobs = []
    for request in requests:
        parts = mine[request.job]
        seconds: dict[str, float] = {}
        for device, record, _ in parts:
            seconds[device] = seconds.get(device, 0.0) + record.finished - record.started
        verdict, later = verdicts[request.job]
        jobs.append(JobAccount(
            job=request.job, outcome=request.outcome, by_helper=request.by_helper, device_seconds=seconds,
            used_seconds=sum(r.finished - r.started for _, r, used in parts if used),
            discarded_seconds=sum(r.finished - r.started for _, r, used in parts if not used),
            discarded_tokens=sum(r.tokens for _, r, used in parts if not used),
            guarantee=verdict, seconds_after_alone=later,
        ))

    warnings = []
    if speed.off:
        warnings.append(
            f"the main line wrote at {speed.observed_ms:.3f} ms per token where placement predicted "
            f"{speed.predicted_ms:.3f} ({speed.factor:.2f} times; {speed.samples} samples)"
        )
    warnings += [
        f"{job.job} ended {job.seconds_after_alone:.3f} s later than the main line alone would have"
        for job in jobs if job.guarantee == BROKEN
    ]
    if repeated:
        warnings.append(f"request names used more than once: {', '.join(repeated)}")
    if unmatched:
        warnings.append(f"{len(unmatched)} settlements belong to no request given here")
    return Report(tuple(jobs), devices, speed, basis, tuple(unmatched), repeated, tuple(warnings))

