"""Noticing that a main line has become slower than it was, which of its devices made it so, and by how much.

A device measured fast when it came can be slowed later by something else on its machine (another program's training
run on a shared computer, say) while it goes on serving; the whole line then writes at its pace. The owner's own use
is not this: that makes the machine step aside (``host``), and the pool is laid out without it. This is for the slowing
that nothing announces.

Pure arithmetic over times handed in: nothing here asks a device or reads a clock.

What is compared with what:

- The line's speed is watched where it is felt: the time between two tokens of a job the line writes alone, taken
  as the queue hands each token out, on the front's clock. Only stretches with one job on the main line count, since
  more jobs at once make each slower by design. That time is compared with a reference for this layout: what the
  placement predicted for it, or what the line was seen to do in its first full stretch if that was faster (the
  prediction rests on probes timed from the front, which carry a round trip a streamed token does not). A first
  stretch slower than the prediction is never taken as the reference: that would take a slowdown already there for
  normal.
- Time is cut into stretches of ``stretch_s`` seconds by when the tokens were written; a stretch counts only with
  enough intervals spread over enough of it (one burst is one stall, not a trend). The line is slow when two counted
  stretches in a row, the earlier at most ``keep_for_s`` before the later, are each ``slower`` times the reference or
  more. A stretch with too few tokens is no evidence either way: an idle line is neither slow nor recovered.
- A token costs more the more of the text it looks back over, so a long prompt is slower by design. Each stretch is
  put in a band by where in their texts its tokens were written (``band_of``: under 1,024 positions, then each doubling),
  and is compared only with the reference of its band: the first stretch seen in it (the prediction, which rests on
  short probes, stands for the first band only).
- Which device: on a line of one device, that device. On a line cut over several, each device's own time per pass
  (taken on its own clock, before it hands the pass on, so it carries no network) in the slow stretches against the
  time it was first seen to take in that band: what it did, not what its timings predicted, since a prediction can be
  off for one device more than for another from the start. The device whose time grew most, by at least ``blame``,
  is the one; if none grew so,
  the devices compute as before and what slowed is the way between them, which no new layout of the same devices
  mends: the reference is then moved to what the line now does, so as not to say it again every minute.

What becomes of it is the pool's (``front``): the device's timings are counted that many times slower when the model
is laid out, for a while (``Slowdowns``), and the placement decides whether anything moves.
"""

from __future__ import annotations

import threading
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from statistics import median

from .capability import Capabilities, Timing
from .contract import Settlement
from .place import Concurrency

STRETCH_S = 60.0  # how long one stretch of evidence is
LEAST = 16  # intervals a stretch needs to count
LEAST_SPREAD = 0.25  # of the stretch they must spread over
SLOWER = 1.5  # what counts as slow, against the reference
BLAME = 1.3  # how much a device's own time must have grown for it to be the one
KEEP_FOR_S = 300.0  # how far apart two slow stretches may be and still be taken together
FIRST_BAND = 1024  # positions below which a token is in the first band; each band after it is twice as long
KEEP_JOBS = 1000  # jobs remembered as having had the line alone
PAUSE = 10.0  # an interval this many times the stretch's median is a pause (a carried job, a stalled reader), not a pace


@dataclass(frozen=True)
class Stretch:
    """What one counted stretch saw: the line's mean ms between tokens, and each device's mean ms per pass."""

    index: int
    ms: float
    passes: Mapping[str, float]
    tokens: int = 0  # how many intervals between tokens it rests on
    band: int = 0  # where in their texts its tokens were written (``band_of``)


@dataclass(frozen=True)
class Found:
    """The line is slow. ``device`` is the one that made it so, or None when every device computes as before.
    ``factor``: how many times slower the device computes than in the reference stretch (or the line writes than its
    reference, when no device is named)."""

    device: str | None
    factor: float
    line_factor: float
    reference_ms: float
    now_ms: float


def _mean(values: Sequence[float]) -> float:
    middle = median(values)
    kept = [v for v in values if v <= PAUSE * middle]
    return sum(kept) / len(kept)


@dataclass
class _Open:
    tokens: list[tuple[float, float]] = field(default_factory=list)  # (when, ms since the job's token before)
    positions: list[int] = field(default_factory=list)  # where in its text each of those tokens was written
    passes: dict[str, list[float]] = field(default_factory=dict)


def band_of(position: float) -> int:
    """0 for a token written before ``FIRST_BAND`` positions of its text, then 1, 2, ... for each doubling."""
    band, edge = 0, FIRST_BAND
    while position >= edge:
        band, edge = band + 1, edge * 2
    return band


class LineWatch:
    """One layout's main line, watched while it writes. ``stages``: its devices in order. ``predicted_ms``: what the
    placement predicted per token. ``expected_pass_ms``: each device's own time per pass as its timings predict it,
    used only when the line was slow from the start and no stretch of it can stand for how it was."""

    def __init__(self, predicted_ms: float, stages: Sequence[str], expected_pass_ms: Mapping[str, float], *,
                 stretch_s: float = STRETCH_S, least: int = LEAST, slower: float = SLOWER, blame: float = BLAME,
                 keep_for_s: float = KEEP_FOR_S) -> None:
        self.predicted_ms, self.stages, self._expected = predicted_ms, list(stages), dict(expected_pass_ms)
        self._stretch_s, self._least, self._slower, self._blame, self._keep_for = stretch_s, least, slower, blame, keep_for_s
        self._lock = threading.Lock()  # tokens are told from the queue's threads, the verdict asked from the pool's
        self._last: dict[str, float] = {}  # job -> when its token before was handed out, while it had the line alone
        # Jobs that have had the line to themselves at every token so far, oldest first: the stretch each token fell in.
        self._alone: dict[str, list[int]] = {}
        self._filed: dict[tuple[str, str], int] = {}  # (device, job) -> how many of its passes there were taken in
        self._mixed: set[str] = set()
        self._seen: dict[str, None] = {}  # every job the line wrote a token of, alone or not (the most recent ones)
        self._open: dict[int, _Open] = {}
        self._counted: list[Stretch] = []
        self._references: dict[int, Stretch] = {}  # band -> what the line is compared with there
        self._first: dict[int, dict[str, float]] = {}  # band -> each device's time per pass as first seen there
        self.latest: Stretch | None = None  # the last stretch that counted, whatever it was taken for

    @property
    def reference(self) -> Stretch | None:
        """What the line is compared with in the first band (short texts)."""
        return self._references.get(0)

    def _at(self, when: float) -> _Open:
        return self._open.setdefault(int(when // self._stretch_s), _Open())

    @property
    def alone_jobs(self) -> frozenset[str]:
        """Jobs that have had the line to themselves at every token so far (the most recent ``KEEP_JOBS`` of them)."""
        with self._lock:
            return frozenset(self._alone)

    @property
    def jobs(self) -> frozenset[str]:
        """Jobs the line wrote a token of, alone or not (the most recent ``KEEP_JOBS`` of them)."""
        with self._lock:
            return frozenset(self._seen)

    def token(self, job: str, when: float, alone: bool, position: int = 0) -> None:
        """A token of ``job`` was handed out at ``when``; ``alone``: the main line held no other job then; ``position``:
        where in the job's text it was written (its prompt and what came before it)."""
        with self._lock:
            if job not in self._seen:
                self._seen[job] = None
                for old in list(self._seen)[:-KEEP_JOBS]:
                    del self._seen[old]
            if not alone:
                self._last.pop(job, None)
                self._mixed.add(job)
                self._alone.pop(job, None)
                return
            if job not in self._mixed and job not in self._alone:
                self._alone[job] = []
                for old in list(self._alone)[:-KEEP_JOBS]:  # their passes have long been read
                    del self._alone[old]
                self._filed = {key: n for key, n in self._filed.items() if key[1] in self._alone}
            if job in self._alone:
                self._alone[job].append(int(when // self._stretch_s))
            before = self._last.get(job)
            self._last[job] = when
            if before is not None:
                stretch = self._at(when)
                stretch.tokens.append((when, (when - before) * 1000))
                stretch.positions.append(position)

    def ended(self, job: str) -> None:
        with self._lock:
            self._last.pop(job, None)
            self._mixed.discard(job)

    def passes(self, device: str, job: str, ms: Iterable[float | None]) -> None:
        """The device's own times for its next passes of ``job`` that wrote one token each, in order (None for one that
        did not end well). The first token of a job comes out of reading its prompt; the n-th pass after it gave the
        (n+1)-th token, and is put in the stretch that token was handed out in: the device's clock is not the front's,
        and passes are read later than they were computed."""
        with self._lock:
            stretches = self._alone.get(job)
            if stretches is None:
                return
            done = self._filed.get((device, job), 0)
            for ms_ in ms:
                done += 1
                if ms_ is not None and done < len(stretches) and stretches[done] in self._open:
                    self._open[stretches[done]].passes.setdefault(device, []).append(ms_)
            self._filed[(device, job)] = done

    def _close(self, now: float) -> None:
        current = int(now // self._stretch_s)
        for index in sorted(i for i in self._open if i < current):
            got = self._open.pop(index)
            times = [when for when, _ in got.tokens]
            if len(times) < self._least or max(times) - min(times) < LEAST_SPREAD * self._stretch_s:
                continue  # too little to say anything: neither slow nor recovered
            band = band_of(median(got.positions)) if got.positions else 0
            stretch = Stretch(index, _mean([ms for _, ms in got.tokens]),
                              {device: _mean(ms) for device, ms in got.passes.items() if ms}, len(got.tokens), band)
            self.latest = stretch
            first = self._first.setdefault(band, {})
            for device, ms in stretch.passes.items():
                first.setdefault(device, ms)  # what each device did when first seen in this band
            if band not in self._references:
                if band > 0 or stretch.ms <= self.predicted_ms:
                    self._references[band] = stretch
                    continue
                # Slower than predicted from the start: the prediction stands for how the line should be.
                self._references[0] = Stretch(-1, self.predicted_ms, dict(self._expected))
            self._counted.append(stretch)

    def verdict(self, now: float) -> Found | None:
        """Whether the line has been slow in two counted stretches in a row; after a verdict it starts counting
        afresh, so the same slowness is said once."""
        with self._lock:
            return self._verdict(now)

    def _verdict(self, now: float) -> Found | None:
        self._close(now)
        if len(self._counted) < 2:
            return None
        a, b = self._counted[-2:]
        reference = self._references[b.band]
        bar = self._slower * reference.ms
        if a.band != b.band or a.ms < bar or b.ms < bar or (b.index - a.index) * self._stretch_s > self._keep_for \
                or now - (b.index + 1) * self._stretch_s > self._keep_for:  # the later one too long ago to say how it is now
            return None
        self._counted.clear()
        now_ms = (a.ms + b.ms) / 2
        line_factor = now_ms / reference.ms
        if len(self.stages) == 1:
            return Found(self.stages[0], line_factor, line_factor, reference.ms, now_ms)
        grown = {}
        for device in self.stages:
            then = self._first.get(b.band, {}).get(device) or (self._expected.get(device) if b.band == 0 else None)
            seen = [s.passes[device] for s in (a, b) if device in s.passes]
            if then and seen:
                grown[device] = (sum(seen) / len(seen)) / then
        worst = max(grown, key=grown.get, default=None)
        if worst is None or grown[worst] < self._blame:
            # Every device computes as it did: what slowed lies between them. Taken as how this line now is.
            found = Found(None, line_factor, line_factor, reference.ms, now_ms)
            self._references[b.band] = replace(b, ms=now_ms)
            self._first[b.band] = {**self._first.get(b.band, {}), **b.passes}
            return found
        return Found(worst, grown[worst], line_factor, reference.ms, now_ms)


def busy_otherwise(records: Iterable[Settlement], mine: Collection[str], window_s: float) -> float:
    """What share of the last ``window_s`` seconds a device spent on work that is not of ``mine`` (another model's
    jobs, a measurement, a check), from its settlements, on its own clock: the window ends where its last work of
    ``mine`` ended. Such work slows the line too, and is ours: the machine is not slower for it."""
    records = list(records)
    ends = [r.finished for r in records if r.job in mine]
    if not ends or window_s <= 0:
        return 0.0
    end = max(ends)
    start = end - window_s
    spans = sorted((max(r.started, start), min(r.finished, end)) for r in records
                   if r.job not in mine and r.finished > start and r.started < end)
    busy, reach = 0.0, start
    for a, b in spans:
        if b > reach:
            busy += b - max(a, reach)
            reach = b
    return busy / window_s


@dataclass(frozen=True)
class Slowdown:
    factor: float
    since: float
    until: float
    relapses: int  # how many times before this the device was found slow again soon after being forgiven


class Slowdowns:
    """Devices found slower than they were measured, shared by the pools over them (slowness is the machine's, not one
    model's). Each is counted slower for ``forgive_after_s`` seconds, then as measured again; one found slow again
    within ``relapse_s`` of being forgiven is counted slower twice as long each time, up to ``longest_s``: a machine
    that heats up while it serves, cools while it does not and heats up again, or a training run with pauses, should
    not have the model moved back and forth every few minutes. What was measured is never changed by this."""

    def __init__(self, forgive_after_s: float = 600.0, longest_s: float = 4800.0, relapse_s: float = 3600.0) -> None:
        self._forgive, self._longest, self._relapse = forgive_after_s, longest_s, relapse_s
        self._lock = threading.RLock()  # pools look from their own threads, and the status is written from others
        self._now: dict[str, Slowdown] = {}
        self._before: dict[str, Slowdown] = {}  # the last one each device had, for telling a relapse

    def slowed(self, device: str, factor: float, now: float) -> Slowdown:
        with self._lock:
            return self._slowed(device, factor, now)

    def _slowed(self, device: str, factor: float, now: float) -> Slowdown:
        self.in_force(now)
        if device in self._now:  # still counted slower: found so again, which is no relapse
            relapses = self._now[device].relapses
        else:
            last = self._before.get(device)
            relapses = last.relapses + 1 if last is not None and now - last.until <= self._relapse else 0
        found = Slowdown(factor, now, now + min(self._forgive * 2 ** relapses, self._longest), relapses)
        self._now[device] = found
        return found

    def in_force(self, now: float) -> dict[str, Slowdown]:
        with self._lock:
            for device in [d for d, s in self._now.items() if s.until <= now]:
                self._before[device] = self._now.pop(device)
            return dict(self._now)

    def factors(self, now: float) -> dict[str, float]:
        return {device: s.factor for device, s in self.in_force(now).items()}


def scaled(cap: Capabilities, factors: Mapping[str, float]) -> Capabilities:
    """What was measured, with each named device counted ``factor`` times slower where it computes: its time per layer
    and to choose a token, and its curves of jobs at once. Its time per pass is left: part of it is the round trip
    from where it was timed, which a slower processor does not lengthen. A copy; ``cap`` is not changed."""
    if not factors:
        return cap
    out = Capabilities(timings=dict(cap.timings), models=dict(cap.models), curves=dict(cap.curves), links=dict(cap.links),
                       guesses=dict(cap.guesses), profiles=dict(cap.profiles), builds=dict(cap.builds))
    for (device, key), (timing, source) in cap.timings.items():
        if device in factors:
            f = factors[device]
            out.timings[(device, key)] = (Timing(timing.ms_per_layer * f, timing.ms_per_pass, timing.ms_to_score * f, timing.after_wait,
                                                 None if timing.read_ms_per_position is None else timing.read_ms_per_position * f,
                                                 timing.read_ms_per_pass), source)
    for key, (curve, source) in cap.curves.items():
        if key[0] in factors:
            f = factors[key[0]]
            out.curves[key] = (Concurrency(curve.batch, {n: ms * f for n, ms in curve.ms_per_token.items()}, curve.device, curve.chunk), source)
    return out
