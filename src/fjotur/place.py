"""Placement of one model as one line of devices.

Pure arithmetic over facts that were measured elsewhere: nothing here loads a
model or opens a connection. Given the devices, the links between them and
the model, it lists every way to lay the model out (whole on one device, or
cut into contiguous layer ranges over two or more), drops the ones that do
not fit in memory, and predicts the steady-state time per generated token
for the rest.

The best single device is always a candidate and is reported beside the
choice. A cut layout is chosen only when no single device can hold the model
or when it is predicted to beat the best single device by a margin, because
the timings these predictions rest on are not exact.

``plan_serving`` adds what a queue needs around that line: how many jobs the
line takes at once, and which devices outside it hold a whole copy of the
model to help with jobs that are waiting.

Not covered: reading the prompt, the cost of loading or of changing an
existing layout, how many seats a line should have (given, not chosen: no
curve of speed against jobs at once is measured yet), a guessing model's
slot, and several models at once.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol
from itertools import accumulate, permutations, product
from math import comb, perm

from .contract import ChunkRef, Part, Slot


MOST_LOOKED = 1_500_000  # steps of one search for the lines that fit, whatever devices it is given (``_Steps``): see plan_line
MOST_WEIGHED = 200_000  # layouts weighed again, over all the ways of varying the timings, when asking whether a choice is fragile


@dataclass(frozen=True)
class DeviceFacts:
    """What placement needs to know about one device.

    ms_per_layer: time one token spends in one layer here.
    ms_per_pass: what every pass costs here whatever the number of layers.
    ms_to_score: turning the last hidden state into a chosen token here.
    model: the model's sizes as this device holds it, when it has been
        measured there. Two devices that keep the same weights in different
        number types do not hold it at the same sizes. Without it the sizes
        given to the planner are used.
    free_bytes: what the owner lends there. Placement fills ``headroom``
        of it at most, leaving itself room for what it does not count.
    holds_bytes: what the device itself says it can hold, where it says (a
        card): having kept back already what its passes take and what is
        never taken, so placement fills it to the full, and no more than
        ``headroom`` of what is lent all the same.
    after_wait: (ms idle before a pass, how many times slower the pass is
        then), as measured there, in order. A card whose driver lowers its
        clocks while it waits (docs/card-clocks.md) computes its part of a
        line more slowly the longer the rest of the line takes each token.
    read_ms_per_position: time one position of a prompt spends in one layer
        here when the prompt is read many positions a pass; None where it was
        not measured. Not ``ms_per_layer`` over again: a pass of many
        positions reads each weight once for all of them, so a device can be
        the slower to write and as fast or faster to read.
    read_ms_per_pass: what such a pass costs here whatever the layers.
    """

    name: str
    free_bytes: int
    ms_per_layer: float
    ms_per_pass: float = 0.0
    ms_to_score: float = 0.0
    model: ModelFacts | None = None
    holds_bytes: int | None = None
    after_wait: tuple = ()
    read_ms_per_position: float | None = None
    read_ms_per_pass: float = 0.0

    def slower_after(self, idle_ms: float) -> float:
        """How many times slower a pass is here after ``idle_ms`` idle: between the points measured, a straight line
        from none slower at no wait; past the last, as at the last."""
        before = (0.0, 1.0)
        for gap, times in self.after_wait:
            if idle_ms <= gap:
                return before[1] + (times - before[1]) * (idle_ms - before[0]) / (gap - before[0]) if gap > before[0] else times
            before = (gap, times)
        return before[1]


def _usable(device: DeviceFacts, headroom: float) -> float:
    """What placement may fill on a device: ``headroom`` of what is lent, and no more than the device says it
    holds (which keeps back for the device's own needs already: the headroom is not taken off it again)."""
    lent = headroom * device.free_bytes
    return lent if device.holds_bytes is None else min(lent, device.holds_bytes)


@dataclass(frozen=True)
class ModelFacts:
    """What placement needs to know about one model.

    layer_bytes: one layer, the layers' average. ``layer_sizes``: each layer's own, where the device can tell:
        layers of one model can differ (a mixture of experts whose first layers are larger, say), and a stage of
        early layers counted at the average was found 0.16 GiB short on a Mac.
    table_bytes: the token table. With ``tied`` it also turns the last hidden
        state into scores, so a cut model needs it at both ends.
    head_bytes: what else giving scores needs (the final norm, and the output
        layer when it is not the table).
    state_bytes: what one layer remembers per token read, per job (of the layers that keep every position).
    hidden_bytes: the hidden state for one token, which is what crosses a cut.
    job_bytes: what one layer remembers per job however long the text: what the layers that keep a matrix hold
        (``contract.MatrixState``), and the most the layers that keep only their last positions come to hold
        (``Engine.keeps_last``), spread over all the layers. Both are averages over the model's layers, which may
        be of two sorts; a stage is taken to hold them in the same mix.
    takes_back: a job can be taken back part of the way, any number of tokens at any time. Not where a layer keeps
        a matrix, or anything else as it stands only, or only the last positions it looks at.
    given_back: how many positions of a pass asked about several the next pass may take back (``Engine.given_back``):
        what guessing and checking takes back of the guesses that did not hold. None: any number. See ``gives_back``.
    goes_back: how many tokens a job at rest can be taken back, from the furthest it has read
        (``Engine.goes_back``): what a kept job a later one starts from can be cut back. See ``back_at_rest``.
    positions: the most positions a job can fill on the model as this device holds it (its file's table); None:
        nothing fixes it.
    pieces: a prompt read over several passes changes nothing on this device (``Engine.reads_in_pieces``).
    table_before: the layer before which the model reads a table by its tokens; None: it reads none. The layers up to
        and with it go on the first stage, the one that reads the tokens.
    computes_table: this device's engine computes that step: only such a device is the first stage of such a model.
    drafts: the stage that gives scores has the model's own guessing layer there, which drafts the tokens to come
        (``Engine.guesses_itself``). Its weights are in ``head_bytes`` (and the token table it reads makes the model
        ``tied``); what it remembers for each job is ``draft_state_bytes`` per position and ``draft_job_bytes``.
    holds_by_layer: what one job comes to hold of each layer, where the device tells it (``Engine.job_holds_by_layer``):
        (length, (bytes of layer 0, of layer 1, ...)) pairs, shortest first, a job that may read up to that length.
        Layers differ in what a job keeps of them (every position, a matrix, the last positions only), and the
        averages above, measured of the first half of a model, counted a part of the later layers short: 65 MiB at
        65,536 positions for one job on the last 18 layers of a model whose every fourth layer keeps every position.
        The device's own sums are the ones it opens and grows a job by, so the two cannot drift apart. Where a
        stage's length is between two of these it is counted at the longer one: never short, at most twice.
    """

    weights: str
    layers: int
    layer_bytes: int
    table_bytes: int
    head_bytes: int
    tied: bool
    state_bytes: int
    hidden_bytes: int
    quantization: str = ""
    compute_dtype: str = ""
    version: str = "base"
    job_bytes: int = 0
    takes_back: bool = True
    given_back: int | None = None
    goes_back: int | None = None
    positions: int | None = None
    pieces: bool = False
    table_before: int | None = None
    computes_table: bool = False
    scored: int | None = None  # tokens the model scores, where this device chooses among allowed ones; the length of a set
    layer_sizes: tuple[int, ...] = ()
    drafts: bool = False
    draft_state_bytes: int = 0
    draft_job_bytes: int = 0
    holds_by_layer: tuple[tuple[int, tuple[int, ...]], ...] = ()

    def gives_back(self) -> int | None:
        """How many guesses of a pass the next may take back here: None, any. A model measured before devices said so
        gives back none where it cannot be taken back part of the way (it was then never guessed on)."""
        return 0 if self.given_back is None and not self.takes_back else self.given_back

    def back_at_rest(self) -> int | None:
        """How many tokens a job at rest can be taken back here: None, any number. Where it cannot be taken back any
        number and the device said no more (one measured before devices said so; a layer that keeps a matrix), none."""
        return None if self.takes_back else self.goes_back or 0

    def layers_bytes(self, first: int, last: int) -> int:
        """The weights of layers ``first`` to ``last`` (not with it): each its own size where known."""
        if len(self.layer_sizes) == self.layers:
            return sum(self.layer_sizes[first:last])
        return (last - first) * self.layer_bytes

    def layers_hold(self, first: int, last: int, context_tokens: int) -> int:
        """What one job reading up to ``context_tokens`` remembers of layers ``first`` to ``last`` (not with it): by
        the device's own word for the shortest length it tells that is no shorter, where it tells one; else by the
        layers' averages."""
        for length, each in self.holds_by_layer:
            if length >= context_tokens:
                return sum(each[first:last])
        return (last - first) * (self.state_bytes * context_tokens + self.job_bytes)


# How much of its speed alone each job is to keep when a line takes several jobs at once and
# nobody says otherwise. More seats spare later jobs the wait in line and slow every job down;
# on the three models measured so far, the total written per second stops growing about where
# each job is down to this share, so seats beyond it only make everyone slower. Read off those
# curves; not derived.
KEEP_SHARE = 0.65


class SeatRule(Protocol):
    """How many jobs a device takes at once, read off its measured curve: the most jobs at once among those measured
    that the rule allows. One is always allowed, even when the rule would not allow it: a device takes at least that."""

    def allows(self, curve: Concurrency, jobs: int) -> bool: ...

    def said(self) -> str: ...


@dataclass(frozen=True)
class KeepShare:
    """Each job keeps at least this share of its speed alone."""

    share: float = KEEP_SHARE

    def allows(self, curve: Concurrency, jobs: int) -> bool:
        return curve.share_of_alone(jobs) >= self.share

    def said(self) -> str:
        return f"keeping each job at {self.share:.0%} of its speed alone"


@dataclass(frozen=True)
class WithinBudget:
    """Each job writes a token within this many milliseconds. This is how serving systems set it: a budget per token
    for whoever reads, and as many jobs at once as stay within it. Against a job's speed alone, a device whose one job
    takes a path of its own (a card's kernel for one position) keeps every job sharing a pass far below any share,
    and then takes one job however many it could write within the budget."""

    ms_per_token: float

    def allows(self, curve: Concurrency, jobs: int) -> bool:
        return curve.ms_per_token[jobs] <= self.ms_per_token

    def said(self) -> str:
        return f"each job writing a token within {self.ms_per_token:g} ms"


def most_jobs(curve: Concurrency, rule: SeatRule) -> int:
    """The most jobs at once, among those measured, that the rule allows; one if it allows none."""
    return max((n for n in curve.ms_per_token if rule.allows(curve, n)), default=1)


# How far off layer timings are taken to be, when saying whether a choice is fragile.
TIMING_ERROR = 0.20


@dataclass(frozen=True)
class Concurrency:
    """How fast one model chunk writes on one device when several jobs write
    at once: jobs at once -> milliseconds each job takes per token.

    There are two such curves for a chunk, and they are different things.
    With ``batch`` the jobs share each pass, and results differ slightly at
    near ties; without, each job has a slot of its own and results are
    exactly those of a job alone.
    """

    batch: bool
    ms_per_token: Mapping[int, float]
    device: str = ""  # where it was measured, and on which chunk: it says nothing about any other
    chunk: ChunkRef | None = None
    cut_at_ms: float | None = None  # measuring ended at this per-token budget, not where jobs stopped gaining

    def total_per_second(self, jobs: int) -> float:
        """Tokens written per second by all the jobs together."""
        return jobs * 1000 / self.ms_per_token[jobs]

    def share_of_alone(self, jobs: int) -> float:
        """Each job's speed as a share of its speed alone."""
        return self.ms_per_token[1] / self.ms_per_token[jobs]

    @property
    def speed_monotone(self) -> bool:
        """With fewer jobs at once, none is slower. The per-request guarantee
        rests on this; it is read off the measurements as they are."""
        counts = sorted(self.ms_per_token)
        return all(self.ms_per_token[a] <= self.ms_per_token[b] for a, b in zip(counts, counts[1:]))

    def most_jobs(self, min_share: float) -> int:
        """The most jobs at once, among those measured, at which each still
        writes at ``min_share`` of its speed alone or better."""
        return max(n for n in self.ms_per_token if self.share_of_alone(n) >= min_share)


@dataclass(frozen=True)
class Link:
    """A measured route between two devices."""

    gbps: float
    round_trip_ms: float

    def one_way_ms(self, payload_bytes: int) -> float:
        return self.round_trip_ms / 2 + payload_bytes * 8 / (self.gbps * 1e9) * 1000


@dataclass(frozen=True)
class Stage:
    device: str
    first_layer: int
    last_layer: int  # exclusive

    @property
    def layers(self) -> int:
        return self.last_layer - self.first_layer


@dataclass(frozen=True)
class Layout:
    """``ms_per_token``: what a written token is predicted to take on it; None where nothing was timed (``whole_on``).
    ``weighed``: what it was chosen by, the same unless it was weighed by a ``Request`` (``by``): then what that
    request was predicted to take, with the reading of its prompt in it only where ``reads`` (every device's reading
    was timed; otherwise its writing alone)."""

    stages: tuple[Stage, ...]
    ms_per_token: float | None
    weighed: float | None = None
    by: Request | None = None
    reads: bool = False

    @property
    def cost(self) -> float:
        return self.ms_per_token if self.weighed is None else self.weighed

    @property
    def whole(self) -> bool:
        return len(self.stages) == 1


@dataclass(frozen=True)
class Plan:
    """The chosen layout, the best single device for comparison (``None`` if
    no device holds the whole model), and how sure the choice is.

    ``fragile`` means the choice between cutting and not cutting would flip
    if some devices were really faster and others slower than measured, by
    the stated error.
    """

    chosen: Layout
    single: Layout | None
    fragile: bool
    considered: int
    table: Mapping[str, tuple[Slot, ...]] = field(default_factory=dict)
    narrowed: tuple[int, ...] = ()  # for lines over this many devices, only a short list of the devices was weighed

    @property
    def speedup_over_single(self) -> float | None:
        return None if self.single is None or self.chosen.ms_per_token is None else self.single.ms_per_token / self.chosen.ms_per_token


class NoPlacement(Exception):
    """The devices cannot hold the model however it is cut. ``missing``: what would make it fit, where it can be
    worked out (``missing_room``). That takes a hundred searches, and most of these are caught by a search that goes on
    to more devices and never asks: so it may be given as a function, called once, when it is first read."""

    def __init__(self, *args, missing: dict | Callable[[], dict] | None = None):
        super().__init__(*args)
        self._missing = missing

    @property
    def missing(self) -> dict | None:
        if callable(self._missing):
            self._missing = self._missing()
        return self._missing


class _Spent(Exception):
    """A search has taken all the steps it may."""


class _Steps:
    """How much a search may still do, counted and not timed: it ends at the same place on a fast and a slow computer."""

    def __init__(self, most: int):
        self.left = most

    def take(self, steps: int = 1) -> None:
        self.left -= steps
        if self.left < 0:
            raise _Spent


ANOTHER = "another machine"  # the name ``missing_room`` gives a device that is not there


def missing_room(devices: Sequence[DeviceFacts], links: Mapping[frozenset, Link],
                 fits: Callable[[Sequence[DeviceFacts], Mapping[frozenset, Link]], bool], *,
                 headroom: float = 0.9, step: int = 2**26, most: int = 2**40) -> dict:
    """When a model does not fit: how much more each device would have to lend for it to, and how much one more
    device as slow as the slowest here would have to lend, each by ``fits`` (the placement itself, so the answer is
    what placement would accept). Bytes, rounded up to ``step``.

    A device is left out where lending more would not help: one held back by what it says it holds (a card whose
    driver leaves less than is lent), or one that could lend up to ``most`` more and still not make it fit. The
    other machine is taken to reach each device as the slowest one does, and that one by its slowest link."""

    def least(works: Callable[[int], bool], upto: int) -> int | None:
        if upto <= 0 or not works(upto):
            return None
        low, high = 0, -(-upto // step)  # in steps: works(high), and not works(low) (it did not fit as it is)
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (low, middle) if works(middle * step) else (middle, high)
        return high * step

    more: dict[str, int] = {}
    for i, device in enumerate(devices):
        if device.holds_bytes is not None and headroom * device.free_bytes >= device.holds_bytes:
            continue  # what it says it holds is what stops it
        upto = most if device.holds_bytes is None else int(device.holds_bytes / headroom) - device.free_bytes

        def lent(extra: int, i=i, device=device) -> bool:
            return fits([*devices[:i], replace(device, free_bytes=device.free_bytes + extra), *devices[i + 1:]], links)

        found = least(lent, upto)
        if found is not None:
            more[device.name] = found
    said: dict = {"lend_more": more}
    if devices:
        slowest = max(devices, key=lambda d: (d.ms_per_layer, d.name))
        theirs = {pair: link for pair, link in links.items() if slowest.name in pair}
        widest = max(theirs.values(), key=lambda link: link.round_trip_ms, default=Link(gbps=1.0, round_trip_ms=5.0))
        joined = {**links, frozenset((ANOTHER, slowest.name)): widest,
                  **{frozenset((ANOTHER, *(pair - {slowest.name}))): link for pair, link in theirs.items()}}
        another = least(lambda bytes_: fits([*devices, replace(slowest, name=ANOTHER, free_bytes=bytes_, holds_bytes=None)], joined),
                        most)
        if another is not None:
            said["another_machine"] = another
    return said


TOKEN_BYTES = 8  # a token id on the wire, give or take


@dataclass(frozen=True)
class Request:
    """A layout weighed by how long one request takes on it: reading a new prompt of ``prompt`` positions, ``piece``
    at a time, then writing ``written`` tokens. Over several devices the pieces overlap down the line (a device takes
    the next piece while the one after it reads the last: ``coordinate._read_overlapping``), so the slowest stage
    sets the pace and a more even split reads sooner, where writing, one token through the whole line at a time,
    favours putting the layers on the device faster at that."""

    prompt: int
    written: int
    piece: int = 512

    def reading_ms(self, steps: Sequence[float]) -> float:
        """Reading the prompt through ``steps``, what each stage and each crossing takes for one piece, in line
        order: the first piece through all of them, then a piece every slowest step."""
        pieces = -(-self.prompt // self.piece)
        return 0.0 if pieces == 0 else sum(steps) + (pieces - 1) * max(steps)


def plan_line(
    model: ModelFacts,
    devices: Sequence[DeviceFacts],
    links: Mapping[frozenset, Link],
    coordinator: str,
    *,
    context_tokens: int = 2048,
    concurrency: int = 1,
    kept: int = 0,
    headroom: float = 0.9,
    min_gain: float = 0.10,
    timing_error: float = TIMING_ERROR,
    min_layers: int = 1,
    alike: Callable[[str, str], bool] | None = None,
    most_devices: int | None = None,
    cut_every: int = 1,
    narrow_above: int | None = None,
    weigh: Request | None = None,
) -> Plan:
    """Choose how to lay ``model`` out.

    Every way of laying a line over k of n devices is weighed, which grows
    very fast with both. With ``narrow_above``, when that would be more
    ways than this for some k, the k devices are chosen first by a cheaper
    reckoning and only lines over those are weighed: the devices are taken
    fastest first, each given as many layers as it has room for, the last
    one the rest, and of all the ways of picking k devices like that the
    one with the least time in the layers is taken. That reckoning leaves
    out what crossing between devices costs (the same wherever the cut is,
    when every way leads through one place) and what the first and the last
    stage hold besides layers; lines over the chosen devices are then
    weighed in full. A better line over other devices can be missed.

    ``cut_every`` above 1 weighs only cuts at every so many layers, and then
    moves the cuts of the layout it chose by less than that to see whether a
    finer one is better: far fewer layouts to weigh on a model of many
    layers, at the price that a layout which fits only with cuts off that
    grid is not found, and that the device order is chosen from the coarse
    cuts.

    However many devices there are and whatever they say of themselves, the search ends: after ``MOST_LOOKED`` steps
    it goes on with the lines found until then. Where none was, one line is filled up for each way of choosing its
    first and last device, the roomiest between them (``roughly``), before the model is said not to fit. No pool of up
    to three computers with a card each comes near that.

    ``coordinator`` is the device the request is driven from; a token's trip
    to the first stage and back from the last is counted unless that stage is
    the coordinator's own device. ``links`` maps a pair of device names to
    the route between them.

    ``min_gain`` is how much faster than the best single device a cut layout
    must be predicted to be before it is preferred. ``timing_error`` is how
    far off the timings may be, used only to say whether the choice is
    fragile. Both are judgement calls, not measurements.

    ``alike`` says whether two devices compute the model closely enough for
    one to carry on from what the other computed. No line is cut between two
    that do not. Without it every pair is taken to.

    ``most_devices`` is the most devices a line may be laid over. With 1,
    the model goes whole on one device or nowhere, and no link is needed:
    that is for devices that cannot hand work to each other.

    ``kept`` is how many jobs the line goes on remembering besides the
    ``concurrency`` it writes at once (answered jobs kept for the next turn
    of a conversation): memory is weighed for both, seats for the first.

    ``weigh``: layouts, cut or whole, are weighed by how long such a request
    takes on them (``Request``), not by what a written token takes alone: for
    a short prompt that is mostly writing, for a long one mostly reading. What
    it leaves out: a whole model may write for several jobs a pass, a line cut
    over several devices for one. Only where every device's reading was
    measured: otherwise reading is left out of every layout alike, as it
    would be counted on some and not on others, and they are weighed by
    writing ``weigh.written`` tokens.
    """
    remembered = concurrency + kept  # jobs whose memory the line holds at once
    hops: dict[tuple[str, str, int], float] = {}

    def hop(a: str, b: str, payload: int) -> float:
        took = hops.get((a, b, payload))
        if took is None:
            link = None if a == b else links.get(frozenset((a, b)))
            if link is None and a != b:
                raise KeyError(f"no measured link between {a} and {b}")
            took = hops[a, b, payload] = 0.0 if link is None else link.one_way_ms(payload)
        return took

    free = {d.name: _usable(d, headroom) for d in devices}  # what may be filled on each
    reads = weigh is not None and all(d.read_ms_per_position is not None for d in devices)
    held_as = {d.name: d.model or model for d in devices}

    held: dict[tuple[str, int, int], Stage | None] = {}

    def stage_on(device: str, first: int, last: int) -> Stage | None:
        """Those layers on that device, None where it has no room for them. The same few are asked about by very many
        lines (six devices: a million lines of a few thousand stages), so each is worked out once."""
        key = (device, first, last)
        if key not in held:
            stage = Stage(device, first, last)
            held[key] = stage if _needs(held_as[device], stage, context_tokens, remembered) <= free[device] else None
        return held[key]

    @functools.cache
    def can_hand_on(here: str, there: str) -> bool:
        """A hidden state made on one device is of use to the next only if both
        hold the model in numbers of the same size."""
        return held_as[here].hidden_bytes == held_as[there].hidden_bytes and (alike is None or alike(here, there))

    def cost(stages: tuple[Stage, ...], by_name: Mapping[str, DeviceFacts]) -> float:
        busy = [by_name[stage.device].ms_per_pass + (stage.last_layer - stage.first_layer) * by_name[stage.device].ms_per_layer for stage in stages]
        busy[-1] += by_name[stages[-1].device].ms_to_score
        if len(stages) == 1:
            return busy[0]  # a whole model writes on its own device; nothing crosses per token
        total = sum(busy) + hop(coordinator, stages[0].device, TOKEN_BYTES) + hop(stages[-1].device, coordinator, TOKEN_BYTES)
        for here, there in zip(stages, stages[1:]):
            total += hop(here.device, there.device, held_as[here.device].hidden_bytes)
        # A device idle while the rest of the line works on a token may be slower when that token reaches it: counted
        # once, from the waits at its measured speed, for one job a pass (with several jobs passing through, it waits
        # less, so this is the most it comes to).
        return total + sum(part * (by_name[stage.device].slower_after(total - part) - 1.0)
                           for stage, part in zip(stages, busy) if by_name[stage.device].after_wait)

    def weighed(stages: tuple[Stage, ...], by_name: Mapping[str, DeviceFacts], writing: float) -> float | None:
        """What ``weigh`` makes of a layout whose written token takes ``writing``; None without ``weigh``."""
        if weigh is None:
            return None
        total = weigh.written * writing
        if not reads:
            return total
        steps = []
        for at, stage in enumerate(stages):
            if at:
                before = stages[at - 1].device
                steps.append(hop(before, stage.device, held_as[before].hidden_bytes * weigh.piece))
            device = by_name[stage.device]
            steps.append(device.read_ms_per_pass + (stage.last_layer - stage.first_layer) * device.read_ms_per_position * weigh.piece)
        return total + weigh.reading_ms(steps)

    def reads_its_table(first: Stage) -> bool:
        """A model that reads a table by its tokens: the layers up to and with the one before that step on the first
        stage (the one given the tokens), on a device whose engine computes it."""
        before = model.table_before
        return before is None or (first.last_layer > before and held_as[first.device].computes_table)

    def lines(order: Sequence[str], may_end: Sequence[Collection[int]], steps: _Steps) -> list[tuple[Stage, ...]]:
        """Every line over these devices in this order that can be, where stage n but the last ends at one of
        ``may_end[n]`` (ascending): by where the first ends, then the second, and so on. The ways to go on from a layer
        are worked out once, however many ways lead there, and a stage with no room is not gone on from."""
        steps.take()
        least = max(1, min_layers) if len(order) > 1 else 1
        if not all(can_hand_on(here, there) for here, there in zip(order, order[1:])):
            return []

        @functools.cache
        def onward(at: int, begin: int) -> list[tuple[Stage, ...]]:
            last = at == len(order) - 1
            found: list[tuple[Stage, ...]] = []
            for end in (model.layers,) if last else may_end[at]:
                steps.take()
                if end - begin < least:
                    continue
                stage = stage_on(order[at], begin, end)
                if stage is None or (at == 0 and not reads_its_table(stage)):
                    continue
                onwards = [()] if last else onward(at + 1, end)
                steps.take(len(onwards))
                found += [(stage, *rest) for rest in onwards]
            return found

        return onward(0, 0)

    def rooms() -> dict[str, int]:
        """About how many layers each device has room for."""
        return {name: min(model.layers, int(free[name] // max(
            held_as[name].layer_bytes + held_as[name].layers_hold(0, model.layers, context_tokens) / model.layers * remembered, 1))) for name in free}

    def roughly(longest: int) -> list[tuple[Stage, ...]]:
        """Lines over as few devices as will do, each stage filled up before the next begins: by the first and the last
        device, with the roomiest others between. For when the search ended before it found any."""
        room, steps, found = rooms(), _Steps(MOST_LOOKED), []
        roomiest = sorted(free, key=lambda name: (-room[name], name))
        try:
            holds = accumulate(room[name] for name in roomiest)
            fewest = next((count for count, layers in enumerate(holds, 1) if layers >= model.layers), longest)
            for count in range(max(2, fewest), longest + 1):
                for first, last in permutations(roomiest, 2):
                    order = [first, *[name for name in roomiest if name not in (first, last)][:count - 2], last]
                    steps.take(len(roomiest))
                    if not all(can_hand_on(here, there) for here, there in zip(order, order[1:])):
                        continue
                    stages: list[Stage] = []
                    for at, name in enumerate(order):
                        begin, after = stages[-1].last_layer if stages else 0, len(order) - at - 1
                        least = max(1, min_layers)
                        ends = range(model.layers - after * least, begin + least - 1, -1) if after else (model.layers,)
                        for end in ends:
                            steps.take()
                            stage = stage_on(name, begin, end) if end - begin >= least else None
                            if stage is not None and (at or reads_its_table(stage)):
                                stages.append(stage)
                                break
                        else:
                            break
                    if len(stages) == count:
                        found.append(tuple(stages))
                if found:
                    break
        except _Spent:
            pass
        return found

    def shortlist(count: int, steps: _Steps) -> list[str]:
        """The devices a line over ``count`` of them is weighed on, when weighing every choice would be too much."""
        by_name = {d.name: d for d in devices}
        room = rooms()
        least = max(1, min_layers) if count > 1 else 1
        best: dict[tuple[int, int], tuple[float, tuple[str, ...]]] = {(0, 0): (0.0, ())}  # (devices taken, layers placed) -> time, which
        def per_layer(d: DeviceFacts) -> float:
            if weigh is None:
                return d.ms_per_layer
            return weigh.written * d.ms_per_layer + (weigh.prompt * d.read_ms_per_position if reads else 0.0)

        for name in sorted(free, key=lambda n: (per_layer(by_name[n]), n)):  # fastest first: each is taken once, or not
            steps.take(len(best))
            for (taken, placed), (time_, which) in list(best.items()):
                layers = min(room[name], model.layers - placed)
                if taken == count or layers < least:
                    continue
                reached = (taken + 1, placed + layers)
                spent = time_ + by_name[name].ms_per_pass + layers * per_layer(by_name[name])
                if reached not in best or spent < best[reached][0]:
                    best[reached] = (spent, (*which, name))
        found = best.get((count, model.layers))
        return list(found[1]) if found else []

    feasible: list[tuple[Stage, ...]] = []
    narrowed: list[int] = []
    longest, steps = min(len(devices), most_devices or len(devices)), _Steps(MOST_LOOKED)
    try:
        for count in range(1, longest + 1):
            among = list(free)
            places = len(range(cut_every, model.layers, cut_every))
            if narrow_above is not None and perm(len(free), count) * comb(places, count - 1) > narrow_above:
                narrowed.append(count)
                among = shortlist(count, steps)
            for order in permutations(among, count):
                feasible += lines(order, [range(cut_every, model.layers, cut_every)] * (count - 1), steps)
    except _Spent:
        feasible = feasible or roughly(longest)
    if not feasible:
        if model.table_before is not None and not any(held_as[name].computes_table for name in free):
            raise NoPlacement(f"{model.weights} cannot begin on any of these devices: it reads a table by its tokens "
                              "after its first layers, so the line must begin on a device whose "
                              f"engine computes that step, and none of these does ({', '.join(sorted(free))}); "
                              "the whole engine on a processor does")
        raise NoPlacement(f"{model.weights} does not fit on these devices however it is cut; "
                          + _whole_needs(held_as, devices, context_tokens, concurrency, headroom, kept)
                          + _who_begins(model, held_as))

    def decide(facts: Sequence[DeviceFacts], among: Iterable[tuple[Stage, ...]],
               costs: list[float] | None = None) -> tuple[Layout, Layout | None, Layout | None]:
        """The choice these timings lead to, the best single device, and the best cut. ``costs``: filled with what each
        of ``among`` was weighed at. (Of those that cost the same, the one over fewer devices, then the first.)"""
        by_name = {d.name: d for d in facts}
        least: dict[bool, tuple[tuple[float, int], tuple]] = {}  # (whole or cut) -> the best of them so far
        for stages in among:
            writing = cost(stages, by_name)
            found = weighed(stages, by_name, writing)
            at = (writing if found is None else found, len(stages))
            if costs is not None:
                costs.append(at[0])
            whole = len(stages) == 1
            if whole not in least or at < least[whole][0]:
                least[whole] = at, (stages, writing, found, weigh, reads)
        single, cut = (Layout(*least[whole][1]) if whole in least else None for whole in (True, False))
        if single is None:
            return cut, None, cut
        if cut is None or cut.cost > (1 - min_gain) * single.cost:
            return single, single, cut
        return cut, single, cut

    costs: list[float] = []
    chosen, single, cut = decide(devices, feasible, costs)
    if cut_every > 1 and not chosen.whole:
        # The same devices in the same order, every cut moved by less than the grid's step.
        order, coarse = [s.device for s in chosen.stages], [s.last_layer for s in chosen.stages[:-1]]
        try:
            finer = decide(devices, lines(order, [range(at + 1 - cut_every, at + cut_every) for at in coarse], _Steps(MOST_LOOKED)))[0]
            if finer is not None and finer.cost < chosen.cost:
                chosen = finer
        except _Spent:
            pass  # (too many stages to move every cut: the coarse cuts stand)
    # Would the choice between cutting and not cutting change if each device's
    # timings were off by the stated error, in whichever direction hurts?
    # Only layouts that could come out best under some such error are weighed again, and only the
    # devices in them are varied: a layout whose time at its most favourable is still above the
    # best one's at its least cannot win. (Varying every device and weighing every layout doubles
    # the work with each device: minutes with twelve.)
    spread = (1 + timing_error) / (1 - timing_error)
    close = [stages for stages, at in zip(feasible, costs)
             if any(leader is not None and (len(stages) == 1) == leader.whole
                    and at <= spread * leader.cost for leader in (single, cut))]
    varied = sorted({stage.device for stages in close for stage in stages})
    fragile = len(close) * 2 ** len(varied) > MOST_WEIGHED  # too much to try: said to be fragile rather than assumed not to be
    if not fragile:
        for signs in product((1 - timing_error, 1 + timing_error), repeat=len(varied)):
            factor = dict(zip(varied, signs))
            shaken = [replace(d, ms_per_layer=d.ms_per_layer * factor[d.name], ms_per_pass=d.ms_per_pass * factor[d.name],
                              ms_to_score=d.ms_to_score * factor[d.name],
                              read_ms_per_position=None if d.read_ms_per_position is None else d.read_ms_per_position * factor[d.name],
                              read_ms_per_pass=d.read_ms_per_pass * factor[d.name]) if d.name in factor else d for d in devices]
            if decide(shaken, close)[0].whole != chosen.whole:
                fragile = True
                break

    table = {s.device: (Slot(model.weights, concurrency, None, frozenset({_chunk(model, s)})),) for s in chosen.stages}
    return Plan(chosen, single, fragile, len(feasible), table, tuple(narrowed))


def _who_begins(model: ModelFacts, held_as: Mapping[str, ModelFacts]) -> str:
    """For a model that reads a table by its tokens: which devices alone may begin its line, said after why it fits
    nowhere, since the others cannot whatever they lend."""
    if model.table_before is None:
        return ""
    able = sorted(name for name, held in held_as.items() if held.computes_table)
    return (f"; only {', '.join(able)} can begin the line, as the model reads a table by its tokens after its first "
            "layers")


def _whole_needs(held_as: Mapping[str, ModelFacts], devices: Sequence[DeviceFacts], context_tokens: int, concurrency: int,
                 headroom: float, kept: int = 0) -> str:
    """What the whole model would take on each device, against the room placement leaves itself there: why none
    fits, said in numbers."""
    gib = 2**30
    said = []
    for device in sorted(devices, key=lambda d: d.name):
        name, model = device.name, held_as[device.name]
        whole = Stage(name, 0, model.layers)
        weights = _needs(model, whole, 0, 0)
        remembered = _needs(model, whole, context_tokens, concurrency + kept) - weights
        said.append(f"{name}: whole, {weights / gib:.2f} GiB of weights and {remembered / gib:.2f} GiB remembered for "
                    f"{concurrency} at once" + (f" and {kept} kept" if kept else "") + f" at {context_tokens} positions, against {headroom:.0%} of "
                    f"{device.free_bytes / gib:.2f} GiB free"
                    + ("" if device.holds_bytes is None else f" and the {device.holds_bytes / gib:.2f} GiB it says it holds"))
    return "; ".join(said)


def _needs(model: ModelFacts, stage: Stage, context_tokens: int, concurrency: int) -> int:
    """Memory a stage takes: its weights, and what its layers remember for every job at once."""
    first, last = stage.first_layer == 0, stage.last_layer == model.layers
    weights = model.layers_bytes(stage.first_layer, stage.last_layer)
    if first or (last and model.tied):
        weights += model.table_bytes
    if last:
        weights += model.head_bytes
    drafting = (model.draft_state_bytes * context_tokens + model.draft_job_bytes) if last else 0
    return weights + (model.layers_hold(stage.first_layer, stage.last_layer, context_tokens) + drafting) * concurrency


def _chunk(model: ModelFacts, stage: Stage) -> ChunkRef:
    part = Part(
        stage.first_layer,
        None if stage.last_layer == model.layers else stage.last_layer,
        reads_tokens=stage.first_layer == 0,
        gives_scores=stage.last_layer == model.layers,
    )
    return ChunkRef(model.weights, part, model.quantization, model.compute_dtype, model.version)


def line_of(plan: Plan) -> list[tuple[str, ChunkRef]]:
    """The chosen layout as (device name, chunk) pairs, in the order a token travels."""
    return [(stage.device, next(iter(plan.table[stage.device][0].chunks))) for stage in plan.chosen.stages]


def whole_on(device: str, model: ChunkRef, layers: int, context_tokens: int) -> Serving:
    """A model laid whole on the one device there is, which runs whole models only: nothing to weigh, so nothing was
    timed. One seat, and no helper."""
    layout = Layout((Stage(device, 0, layers),), None)
    table = {device: (Slot(model.weights, 1, None, frozenset({model}), room=context_tokens),)}
    return Serving(Plan(layout, layout, False, 1, table), 1, {}, table)


MOST_DRAFTS = 4  # the most drafts a pass is measured and asked to check: a pass over more was not found to pay
SURE_ABOVE = 49152  # of 2^16: 0.75, the best of what was tried on the real model (three drafts at most, each so sure)


@dataclass(frozen=True)
class DraftCosts:
    """What drafting costs on a main line whose last stage has the model's own guessing layer, measured on that
    layout: a pass over one token and k guesses (``pass_ms``, only as many as every device of the line takes back),
    and what each draft adds to the pass that gives it (``draft_ms``). ``sure_above``: a draft less sure than this is
    not given (``Engine.run``)."""

    pass_ms: Mapping[int, float]
    draft_ms: float
    sure_above: int = SURE_ABOVE

    @property
    def most(self) -> int:
        return max(self.pass_ms)


@dataclass(frozen=True)
class Serving:
    """How one model is served to a queue of jobs.

    plan: the main line, which sets what "no later than without help" means.
    main_seats: how many jobs the main line takes at once.
    helpers: devices outside the main line that hold a whole copy of the
        model, and how many jobs each takes at once: read off its own curve
        where it has one, as the main line's seats are.
    table: every device's rows, the main line's and the helpers'.
    helper_slower: helper -> how many times longer than the main line it
        takes to write a token, by the timings the layout was made from (each
        as it writes with all its seats taken, where that was measured).
    drafts: the main line is over several devices and its last has the
        model's own guessing layer, which every pass on it then feeds
        (``coordinate.DraftingLine``). ``draft_most``: the most drafts a pass
        may check there, as every device of the line takes back that many
        (0: none, and nothing is measured). ``draft_costs``: measured on this
        layout; only with them are jobs written with drafts.
    """

    plan: Plan
    main_seats: int
    helpers: Mapping[str, int]
    table: Mapping[str, tuple[Slot, ...]]
    guesser: tuple[str, ChunkRef] | None = None  # the device and chunk of a smaller model that guesses ahead
    guesser_apart: bool = False  # it is not on the main line's one device: it writes ahead and is never waited for
    helper_slower: Mapping[str, float] = field(default_factory=dict)
    drafts: bool = False
    draft_most: int = 0
    draft_costs: DraftCosts | None = None


def plan_serving(
    model: ModelFacts,
    devices: Sequence[DeviceFacts],
    links: Mapping[frozenset, Link],
    coordinator: str,
    *,
    main_seats: int | None = None,
    kept: int = 0,
    helper_seats: int = 1,
    batch: bool = False,
    context_tokens: int = 2048,
    headroom: float = 0.9,
    guesser: ModelFacts | None = None,
    guesser_on: Mapping[str, ModelFacts] | None = None,
    guesser_room: Mapping[str, int] | None = None,
    no_help: Collection[str] = (),
    curve: Concurrency | None = None,
    helper_curves: Mapping[str, Concurrency] | None = None,
    min_share: float | None = None,
    seat_rule: SeatRule | None = None,
    alike: Callable[[str, str], bool] | None = None,
    **line_options,
) -> Serving:
    """Lay the model out as a main line (``plan_line``), then make a helper of
    every device the line does not use that can hold the whole model.

    The seat counts are given, not chosen. With ``batch``, a slot that holds
    the whole model and has more than one seat lets its jobs share passes; a
    line cut over several devices cannot, so its slots never batch. Without
    ``batch``, a whole model with several seats is written as that many
    slots of one seat, all holding the same chunk.

    ``curve`` is how the main line's device was measured to write with
    several jobs at once, sharing passes or not as ``batch`` says. Given it,
    a seat count beyond what was measured is refused, and when no seat count
    is given it is read off the curve by ``seat_rule``: the most jobs at once
    it allows (``most_jobs``). ``min_share`` is short for ``KeepShare`` with
    that share; with neither, each job keeps ``KEEP_SHARE``. Without a curve
    and without a seat count, the main line has one seat. A helper's seats
    are read off its own curve by the same rule (``helper_curves``).

    ``guesser`` is a smaller model that may guess ahead for the main line,
    with its sizes as the main line's device holds it. It
    gets a slot of its own on the main line's device, in the one layout that
    was measured: the main line whole on one device with one seat, and room
    there for both models.

    ``guesser_room`` is the free memory of devices that hold the smaller model
    and not this one (too small for it, say), which are therefore not among
    ``devices``: they can hold the guesser and nothing else.
    ``guesser_on`` is the same smaller model as other devices hold it. Where
    it cannot go beside the main line it is put on one of them, and then it
    writes ahead without being waited for (taking turns with a guesser on
    another device was measured slower than not guessing). For a line cut
    over several devices it goes on the device with the fewest of the
    model's layers that has room, which waits for most of every pass (the
    one layout of that kind that was measured); failing that, and for a
    whole line, on a device the line does not use. One seat on the main
    line, as beside it.

    ``kept`` is how many answered jobs the main line goes on remembering
    besides its seats (``plan_line``): its devices need memory for them too.
    A helper keeps none.

    Devices in ``no_help`` may be part of the main line but are not made
    helpers and are not given the guesser: they have other work (another
    model's main line), which helping here would slow down.

    ``helper_curves`` is how devices that may become helpers were measured
    writing several jobs at once, each with the whole model there. A helper
    with a curve measured the way these seats run (``batch``) takes as many
    jobs at once as the curve allows at the same share of its speed alone as
    the main line (and as its memory holds), instead of ``helper_seats``: a
    machine that helps with the jobs that are waiting writes many of them side
    by side, as it would serving alone. What it writes per job at that count
    is what it is set against the main line with (``helper_slower``).

    ``alike`` is as for ``plan_line``; a device is also made a helper only
    if it computes like every device of the main line, since its answers
    are used in place of theirs.
    """
    if min_share is not None and seat_rule is not None:
        raise ValueError("give a share of the speed alone or a rule, not both")
    rule = seat_rule if seat_rule is not None else KeepShare(KEEP_SHARE if min_share is None else min_share)
    if curve is not None:
        if curve.batch != batch:
            raise ValueError("the curve was measured " + ("sharing passes" if curve.batch else "with a slot per job")
                             + ", which is not how these seats would run")
        if main_seats is not None and min_share is not None:
            raise ValueError("give a seat count or a share of the speed alone, not both")
        if main_seats is None:
            main_seats = most_jobs(curve, rule)
        elif main_seats not in curve.ms_per_token:
            raise ValueError(f"{main_seats} jobs at once was not measured; measured: {sorted(curve.ms_per_token)}")
    elif min_share is not None:
        raise ValueError("a share of the speed alone can only be asked for with a measured curve")
    if main_seats is None:
        main_seats = 1
    plan = plan_line(
        model, devices, links, coordinator,
        context_tokens=context_tokens, concurrency=main_seats, kept=kept, headroom=headroom, alike=alike, **line_options,
    )
    whole = Stage("", 0, model.layers)

    def rows(seats: int) -> tuple[Slot, ...]:
        chunk = frozenset({_chunk(model, whole)})
        if batch or seats == 1:
            return (Slot(model.weights, seats, None, chunk, batch=batch and seats > 1),)
        # Seats that do not share passes get a slot each, so that their jobs compute side by
        # side; in one slot they would take turns. The weights are in memory once either way.
        return tuple(Slot(f"{model.weights} #{n}", 1, None, chunk) for n in range(1, seats + 1))

    table = dict(plan.table)
    if plan.chosen.whole:
        table[plan.chosen.stages[0].device] = rows(main_seats)
    used = {stage.device for stage in plan.chosen.stages}
    helper_ms: dict[str, float] = {}

    def seats_of(device: DeviceFacts) -> int | None:
        """How many jobs this device takes at once as a helper; None: it cannot hold even one."""
        fits = lambda seats: _needs(device.model or model, whole, context_tokens, seats) <= _usable(device, headroom)
        own = (helper_curves or {}).get(device.name)
        if own is not None and own.batch == batch:
            for seats in sorted((n for n in own.ms_per_token if n <= most_jobs(own, rule)), reverse=True):
                if fits(seats):
                    helper_ms[device.name] = own.ms_per_token[seats]
                    return seats
        return helper_seats if fits(helper_seats) else None

    helpers = {}
    for device in devices:
        if device.name in used or device.name in no_help or not (alike is None or all(alike(device.name, other) for other in used)):
            continue
        seats = seats_of(device)
        if seats is not None:
            helpers[device.name] = seats
    for name, seats in helpers.items():
        table[name] = rows(seats)
    if curve is not None and curve.device:
        measured = (curve.device, curve.chunk)
        chosen = (plan.chosen.stages[0].device, _chunk(model, whole)) if plan.chosen.whole else None
        if chosen != measured:
            raise ValueError(
                f"the curve was measured on {curve.device} with the whole model there; "
                "the main line placement chose is not that, so the curve says nothing about its seats"
            )
    placed = None
    if guesser is not None and plan.chosen.whole and main_seats == 1:
        home = plan.chosen.stages[0].device
        small = Stage("", 0, guesser.layers)
        there = next(d for d in devices if d.name == home)
        both = _needs(there.model or model, whole, context_tokens, main_seats + kept) + _needs(guesser, small, context_tokens, 1)
        if both <= _usable(there, headroom):
            placed = (home, _chunk(guesser, small))
            table[home] = (*table[home], Slot(f"{guesser.weights} (guesses)", 1, None, frozenset({placed[1]})))
    apart = False
    if placed is None and guesser_on and main_seats == 1:
        stage_of = {stage.device: stage for stage in plan.chosen.stages}
        on_the_line = [] if plan.chosen.whole else sorted(stage_of, key=lambda name: (stage_of[name].layers, name))
        for name in [*on_the_line, *sorted(set(guesser_on) - set(stage_of))]:
            if name not in guesser_on or name in no_help:
                continue
            there, small_model = next((d for d in devices if d.name == name), None), guesser_on[name]
            lent = (guesser_room or {}).get(name)
            room = _usable(there, headroom) if there is not None else None if lent is None else headroom * lent
            if room is None:
                continue  # nothing is known of its memory: it is not given anything to hold
            small = Stage("", 0, small_model.layers)
            taken = 0
            if name in stage_of:
                taken = _needs(there.model or model, stage_of[name], context_tokens, main_seats + kept)
            elif name in helpers:
                taken = _needs(there.model or model, whole, context_tokens, helpers[name])
            if taken + _needs(small_model, small, context_tokens, 1) <= room:
                placed, apart = (name, _chunk(small_model, small)), True
                table[name] = (*table.get(name, ()), Slot(f"{small_model.weights} (guesses)", 1, None, frozenset({placed[1]})))
                break
    # How fast each helper writes beside the main line: what a rule needs to tell a copy that can be whole in
    # time from one that cannot.
    main_ms = curve.ms_per_token[main_seats] if curve is not None and main_seats in curve.ms_per_token else plan.chosen.ms_per_token
    alone_ms = {device.name: device.ms_per_pass + (device.model or model).layers * device.ms_per_layer + device.ms_to_score for device in devices}
    helper_ms = {name: helper_ms.get(name, alone_ms[name]) for name in helpers}
    slower = {name: helper_ms[name] / main_ms for name in helpers if main_ms > 0 and helper_ms[name] > 0}
    # Every row says how long a job started there may grow: the context each seat was planned for. A device then
    # makes its jobs' memory that long, whatever it was started with.
    table = {name: tuple(replace(row, room=context_tokens) for row in rows) for name, rows in table.items()}
    return Serving(
        replace(plan, table={name: table[name][:1] for name in plan.table}), main_seats, helpers, table, placed, apart, slower
    )
