"""Measuring what placement needs to know about a device.

Timing goes through the device agent, like any other work, and the clock is
passed in. The method for time per layer: time a one-token pass through one
layer and through several, taking turns, keep the fastest of each, and divide
the difference by the extra layers. Taking turns keeps a burst of other work
from landing on one side only, and other work can only make a pass slower,
never faster, so the fastest sample is the least disturbed one. The
difference leaves out what every pass costs regardless of layers, which is
reported separately.

That does not remove something that occupies the device the whole time. So a
check of the machine's state can be passed in; it is run before and after and
its findings are returned with the numbers, along with every raw sample.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from .agent import AgentError, DeviceAgent
from .engine import EngineError
from .contract import ChunkRef, LayerState, MatrixState, Part, Slot
from .capability import Capabilities, Source, Timing, model_key
from .place import Concurrency, DeviceFacts, ModelFacts
from .tolerance import SUITE, Measured, Profile, Scores, compare, follow


@dataclass(frozen=True)
class LayerTiming:
    ms_per_layer: float
    ms_per_pass: float  # what any pass costs here, whatever it holds
    ms_to_score: float  # choosing a token from the last hidden state, beyond the cost of a pass
    state_bytes: int  # what one layer remembers per token read, per job
    hidden_bytes: int  # the hidden state for one token
    samples: dict = field(default_factory=dict)  # every raw time, in ms, by what was timed
    conditions: tuple = ()  # what the machine-state check found before and after
    job_bytes: int = 0  # what one layer remembers per job however long its text (a layer that keeps a matrix or only its last positions, and room to give positions back)
    takes_back: bool = True  # a job can be taken back part of the way, any number of tokens (no layer keeps a matrix, or its last positions only)
    given_back: int | None = None  # positions of a pass asked about several that the next pass may take back (``Engine.given_back``); None: any
    goes_back: int | None = None  # tokens a job at rest can be taken back (``Engine.goes_back``); None: any, or none where ``takes_back`` is not so
    positions: int | None = None  # the most a job can fill on this model here (its file's table); None: nothing fixes it
    pieces: bool = False  # a prompt read over several passes changes nothing here (``Engine.reads_in_pieces``)
    table_before: int | None = None  # the layer before which the model reads a table by its tokens (``Engine.table_before``)
    computes_table: bool = False  # this engine computes that step (``Engine.computes_table``)
    scored: int | None = None  # tokens the model gives a score to, where it chooses among allowed ones (``Engine.scored_tokens``)
    drafts: bool = False  # the chunk that gives scores has a guessing layer of its own (``Engine.guesses_itself``)
    draft_state_bytes: int = 0  # what that layer remembers per position read, per job (``Engine.guessing_bytes``)
    draft_job_bytes: int = 0  # and per job however long its text
    after_wait: tuple = ()  # (ms idle before a pass, how many times slower that pass is), as measured here (``time_layers``)
    read_ms_per_position: float | None = None  # one position of a prompt read ``READ_PIECE`` a pass, in one layer; None: not measured
    read_ms_per_pass: float = 0.0  # and what such a pass costs whatever the layers
    read_not_timed: str | None = None  # where reading was not measured: what the device said when it turned a piece away


# Idle gaps a pass is timed after, besides none: a device that slows down while it waits (a card whose driver lowers its
# clocks when it has been idle a while, docs/card-clocks.md) is slower on a line where it waits for others each token.
WAITS_MS = (20.0, 40.0, 60.0)
WAIT_REPEATS = 4


# Reading a prompt: the probes read this many positions a pass (the front's ``READ_IN``), from none read before, a few
# times. Reading deeper into a long prompt costs a little more a position (on the 2026-12-17 figures, 12% more on a
# card over the first 32K positions, and a processor's time a position nearly flat from 35K to 125K), which this
# leaves out: what it is for is weighing devices against each other, and both are short of it alike.
READ_PIECE = 512
# To time reading, a probe reads on so many pieces at least and at most (the first is not measured), and past the
# least no more once it has read for ``READ_FOR_S`` seconds. Four, since on a card a job's first passes set up what
# the later ones only use, each time what it remembers outgrows its memory, which doubles: of the first four
# pieces only the fourth reads as a prompt is read on (an RTX 4070 Ti, 20 layers: 3.2, 2.2, 2.3, 1.4 s; the fifth
# 2.5 s, then 1.45 s each). Eight where there is room and time: more than one piece then says what reading on takes.
READ_PIECES = (4, 8)
READ_FOR_S = 20.0

TRUSTED_PROBE_LAYERS = 12  # the shallowest probe whose timing was found to hold (``time_layers``)
# Shallower ones, for a device that would not load even that: a rougher timing, which errs to the slow side, and so to
# fewer layers for the device than it might hold, is better than turning away one that can hold a few.
SHALLOWER_PROBES = (8, 6, 4)


def shallower_than(layers: int) -> tuple[int, ...]:
    """How deep to time a device that would not load ``layers`` of a model, one after the other until it loads one."""
    return tuple(depth for depth in (TRUSTED_PROBE_LAYERS, *SHALLOWER_PROBES) if depth < layers)


def time_layers(
    agent: DeviceAgent,
    weights: str,
    total_layers: int,
    *,
    layers: int | None = None,
    repeats: int = 8,
    warmup: int = 2,
    clock: Callable[[], float] = time.perf_counter,
    machine_state: Callable[[], object] | None = None,
    quantization: str = "",
    compute_dtype: str = "",
    version: str = "base",
    waits_ms: Sequence[float] = WAITS_MS,
    sleep: Callable[[float], None] = time.sleep,
) -> LayerTiming:
    """Time one device on one model. The probe chunks are added to the
    device's table for the duration and removed afterwards.

    ``layers`` is how deep the deeper of the two probes goes; half the model
    unless given. The depth matters, for a reason not understood: on the one
    graphics chip this was looked at (``reference/probe_depth.py``), a 4-layer
    probe put every pass of the measurement in a slower state (the same
    scoring pass took 1.4 ms beside it and 0.6 ms beside a 12-layer probe)
    and predicted writing 40% to 190% too slow, each time it was run. From
    12 layers on, the prediction was within about 18% either way on four
    engine and model pairs. Shallower probes went either way from run to
    run. Whoever relies on a timing can check it against a measured
    concurrency curve, whose figure for one job is the device really
    writing; ``plan_from`` says so when the two disagree.

    The deeper probe is also timed after each of ``waits_ms`` idle, its
    input made before the wait so that nothing is computed here meanwhile:
    how many times slower it is then than at its fastest (``after_wait``).
    """
    if layers is None:
        layers = max(2, total_layers // 2)

    def ref(part: Part) -> ChunkRef:
        return ChunkRef(weights, part, quantization, compute_dtype, version)

    scorer = ref(Part(total_layers, None, reads_tokens=False, gives_scores=True))
    # A model that reads a table by its tokens, on a device whose engine does not compute that step (a floating point engine): the
    # layers up to and with the one before it are not held here, so the probes begin after it, fed what the token
    # table alone gives (a chunk of no layers).
    before_table = agent.table_before(scorer)
    start = 0 if before_table is None or agent.computes_table(scorer) else before_table + 1
    if start:
        layers = max(2, min(layers, total_layers - start))
        feed = ref(Part(0, 0, reads_tokens=True, gives_scores=False))
        one = ref(Part(start, start + 1, reads_tokens=False, gives_scores=False))
        many = ref(Part(start, start + layers, reads_tokens=False, gives_scores=False))
    else:
        feed = None
        one = ref(Part(0, 1, reads_tokens=True, gives_scores=False))
        many = ref(Part(0, layers, reads_tokens=True, gives_scores=False))
    before = agent.table
    names = {slot.name for slot in before}
    slot = next(name for name in (f"measure-{i}" for i in range(len(names) + 1)) if name not in names)
    job, counter = "measure", iter(range(10**9))

    def timed(chunk: ChunkRef, **kwargs) -> tuple[float, object]:
        start = clock()
        out = agent.run(f"{job}-{next(counter)}", chunk, job, **kwargs)
        return (clock() - start) * 1000, out

    conditions = [machine_state()] if machine_state else []
    try:
        agent.assign([*before, Slot(slot, 1, None, frozenset({one, many, scorer} | ({feed} if feed else set())))])
        # The tokens the probes read: a thousand ordinary ones, from the thousandth on; of a model that has not that
        # many (a small one made to try something on), its first ones. An engine refuses a token its model has not.
        has = agent.scored_tokens(scorer)
        first, some = (1000, 1000) if has is None or has >= 2000 else (0, max(has, 1))
        prompt = [first + i % some for i in range(16)]

        def given(tokens) -> dict:  # what a probe is given: the tokens, or what the token table makes of them
            if feed is None:
                return {"tokens": tokens}
            return {"hidden": agent.run(f"{job}-{next(counter)}", feed, f"{job}-feed", tokens=tokens).hidden}

        agent.run(f"{job}-{next(counter)}", one, job, **given(prompt))
        agent.run(f"{job}-{next(counter)}", many, job, **given(prompt))
        samples: dict = {"one_layer": [], "many_layers": [], "score": []}
        hidden = None
        for round_ in range(warmup + repeats):
            a, out = timed(one, **given([first]))
            b, _ = timed(many, **given([first]))
            c, _ = timed(scorer, hidden=out.hidden)
            hidden = out.hidden
            if round_ >= warmup:
                samples["one_layer"].append(a)
                samples["many_layers"].append(b)
                samples["score"].append(c)
        waited = {}
        for gap in waits_ms:
            times = []
            for _ in range(WAIT_REPEATS):
                kwargs = given([first])
                sleep(gap / 1000)
                times.append(timed(many, **kwargs)[0])
            samples[f"many_after_{gap:g}ms"] = times
            waited[gap] = sorted(times)[len(times) // 2]
        state = agent.export_state(many, job)
        # A layer that looks back remembers every token read; one that keeps a matrix, the same however many; one
        # that keeps only its last positions, no more than those, which it is counted as holding from the first (so
        # a short text is weighed as too much, never as too little). Each is counted as what it is, by the layer, over
        # all the layers probed (which may be of any sort: a probe that holds them in another mix than the model
        # weighs the model by that mix).
        last = agent.keeps_last(many)
        looking = {number: kept for number, kept in state.layers.items() if isinstance(kept, LayerState)}
        growing = sum(kept.nbytes for number, kept in looking.items() if number not in last)
        fixed = sum(kept.nbytes for kept in state.layers.values() if isinstance(kept, MatrixState))
        fixed += sum(kept.nbytes // min(state.tokens_read, last[number]) * last[number] for number, kept in looking.items() if number in last)
        # And what a job comes to spend at most on giving positions back (a pass that guesses ahead keeps them so):
        # the same however long its text, so it is counted with the matrices. Not in what is exported, which is only
        # how the job stands.
        fixed += agent.take_back_bytes(many, job)
        state_bytes = growing // (state.tokens_read * layers)
        positions, pieces, given_back = agent.positions(many), agent.reads_in_pieces(many), agent.given_back(many)
        goes_back = agent.goes_back(many)
        table_before, computes_table = agent.table_before(many), agent.computes_table(many)
        scored = agent.scored_tokens(scorer)
        drafts = agent.guesses_itself(scorer)
        draft_state_bytes, draft_job_bytes = agent.guessing_bytes(scorer) if drafts else (0, 0)
        # Reading: each probe forgets what it has read and reads pieces of a prompt one after another, as a prompt
        # is read. What is timed is reading on: the first piece is not measured, and of the ones after it the
        # quickest counts (what a job sets up as it grows only adds to a pass, and is in no figure: the first piece
        # is kept apart for whoever asks what beginning to read costs). A device whose jobs have no room to read
        # ``READ_PIECES[0]`` pieces on says so and is weighed by writing alone: read from nothing each time, a
        # piece took twice what reading on takes, and a layout weighed by that put too few layers on a card.
        piece = [first + i % some for i in range(READ_PIECE)]
        read_not_timed = None

        def from_nothing(chunk: ChunkRef) -> None:  # (a job is told how many tokens to forget: all it has read)
            agent.rewind(chunk, job, agent.tokens_read(chunk, job))
            if feed is not None:  # (what feeds it reads every piece too, and stands where it does)
                agent.rewind(feed, f"{job}-feed", agent.tokens_read(feed, f"{job}-feed"))

        try:
            least, most = READ_PIECES
            for name, chunk in (("read_one", one), ("read_many", many)):
                from_nothing(chunk)
                spent = 0.0
                for at in range(most):
                    if at >= least and spent >= READ_FOR_S * 1000:
                        break
                    try:
                        took, _ = timed(chunk, **given(piece))
                    except (EngineError, AgentError) as error:
                        if at >= least:
                            break  # no room for more: what was read on is what there is
                        if not at:
                            raise  # not one piece: the device's own words, whole
                        raise EngineError(f"{str(error) or type(error).__name__} (reading is timed over {least} pieces of {READ_PIECE} positions "
                                          f"read one after another: {at} were read)") from None
                    spent += took
                    samples.setdefault(name if at else f"{name}_first", []).append(took)
        except (EngineError, AgentError) as error:
            read_not_timed = str(error) or type(error).__name__  # whole: a card's refusal says the figures it weighed
            for name in ("read_one", "read_many", "read_one_first", "read_many_first"):
                samples.pop(name, None)
    finally:
        agent.assign(before)  # also forgets the probe job, whose chunks leave with the slot
    if machine_state:
        conditions.append(machine_state())
    fastest_one, fastest_many = min(samples["one_layer"]), min(samples["many_layers"])
    read_per_position = read_per_pass = None
    if samples.get("read_one") and samples.get("read_many"):
        read_one, read_many = min(samples["read_one"]), min(samples["read_many"])
        read_per_position = max(read_many - read_one, 0.0) / (layers - 1) / READ_PIECE
        read_per_pass = max(read_one - read_per_position * READ_PIECE, 0.0)
    per_layer = max(fastest_many - fastest_one, 0.0) / (layers - 1)
    per_pass = max(fastest_one - per_layer, 0.0)
    return LayerTiming(
        ms_per_layer=per_layer,
        ms_per_pass=per_pass,
        # The scoring probe is itself a pass (of no layers), so take that part out.
        ms_to_score=max(min(samples["score"]) - per_pass, 0.0),
        state_bytes=state_bytes,
        hidden_bytes=hidden.nbytes,
        samples=samples,
        conditions=tuple(conditions),
        job_bytes=-(-fixed // layers),
        # (any number of tokens at any time: what the device says of positions given back is None then, ``Engine.given_back``)
        takes_back=given_back is None and not any(isinstance(kept, MatrixState) for kept in state.layers.values()),
        given_back=given_back,
        goes_back=goes_back,
        positions=positions,
        pieces=pieces,
        table_before=table_before,
        computes_table=computes_table,
        scored=scored,
        drafts=drafts,
        draft_state_bytes=draft_state_bytes,
        draft_job_bytes=draft_job_bytes,
        after_wait=tuple((gap, round(max(ms / fastest_many, 1.0), 3)) for gap, ms in sorted(waited.items())) if fastest_many > 0 else (),
        read_ms_per_position=read_per_position,
        read_ms_per_pass=read_per_pass or 0.0,
        read_not_timed=read_not_timed,
    )


# Every count up to four, and eight: a line of four seats passes through three jobs at once, and
# a replay of it needs that speed too.
DEFAULT_COUNTS = (1, 2, 3, 4, 8)
GROW_UP_TO = 256  # with counts None: the most jobs at once a curve is taken to


@dataclass(frozen=True)
class ConcurrencyTiming:
    curve: Concurrency
    samples: dict = field(default_factory=dict)  # jobs at once -> ms per token of every run
    conditions: tuple = ()  # what the machine-state check found before and after


def grown(measured: Callable[[int], list[float]], most: int = GROW_UP_TO, gain: float = 1.02,
          at_least: int = 4, budget_ms: float | None = None) -> dict[int, list[float]]:
    """Samples (milliseconds per token for each job) at 1, 2, 4, ... jobs at once, doubled for as long as the jobs
    together write at least ``gain`` times as much as at the best count before, none is refused (``AgentError`` or
    ``EngineError``: no room for that many), and up to ``most``. The count that gained too little is kept: it says
    where the gain ends. Up to ``at_least`` a count that gains nothing does not end it: an engine whose shared pass
    is never narrower than 4 jobs computes 2 as it computes 4, so 2 gain nothing where 4 write twice as much (a 9B
    on a card: 28.2 ms a token alone, 28.2 each at 2, 13.7 each at 4).

    With ``budget_ms`` (the most each job may take per token where seats are read off the curve, ``WithinBudget``)
    it also ends, from ``at_least`` on, at the first count whose jobs each take longer: past ``at_least`` a job does
    not write faster for more beside it, so no larger count could be seated. That count is kept, as it says where the
    budget ends. A processor writing alone at 100 ms a token is so measured at 1, 2 and 4, not up to 32: on a PC's
    processor with a 35B model, a minute instead of five."""
    samples: dict[int, list[float]] = {}
    n, best = 1, 0.0
    while n <= most:
        try:
            samples[n] = measured(n)
        except (AgentError, EngineError):  # no room for that many: as far as it goes (one job alone failing is no such thing)
            if n == 1:
                raise
            break
        each = sorted(samples[n])[len(samples[n]) // 2]
        together = n * 1000 / each
        if n >= at_least and (together < best * gain or (budget_ms is not None and each > budget_ms)):
            break
        best, n = max(best, together), n * 2
    return samples


def time_concurrency(
    agent: DeviceAgent,
    ref: ChunkRef,
    prompts: Sequence[Sequence[int]],
    *,
    batch: bool,
    counts: Sequence[int] | None = DEFAULT_COUNTS,
    tokens: int = 64,
    repeats: int = 3,
    warmup: int = 1,
    clock: Callable[[], float] = time.perf_counter,
    machine_state: Callable[[], object] | None = None,
    most: int = GROW_UP_TO,
    budget_ms: float | None = None,
) -> ConcurrencyTiming:
    """Time how fast each job writes on a whole-model chunk when several
    write at once, sharing passes (``batch``) or each in a slot of its own.

    For each count the device is given a table of just this chunk, laid out
    for that many jobs, and gets its own table back afterwards: the device
    must have nothing else to do meanwhile. Each job reads its own prompt
    (they may differ in length), and nothing is timed until every job has
    its first token; from then each writes ``tokens`` more. The time for a
    count is from that moment until all of them are done, per token: what
    one job takes per token with that many writing the whole time.

    Refused while the device has work running or remembers any job: the
    other chunks leave memory while it measures, and what they remembered
    would be lost.

    With ``counts`` None the counts are 1, 2, 4, ... doubled for as long as
    the jobs together write more each time (by 2% at least), none of them is
    refused (a card with no memory left for that many), and no more than
    ``most``: as many as the device gains from, found on the device itself.
    The count where they wrote less together is kept in the curve (it says
    where the gain ends); one that was refused is not. The prompts are used
    in turn when there are fewer than jobs. With ``budget_ms`` too, no
    further than the first count from 4 on whose jobs each take longer
    (``grown``).
    """
    if counts is not None and max(counts) > len(prompts):
        raise ValueError(f"{max(counts)} jobs at once need that many prompts; {len(prompts)} given")
    live = agent.live()
    if live["running"] or any(live["job_memory_bytes"].values()):
        # The table is replaced while measuring: other chunks leave memory, and what they
        # remember about jobs goes with them and does not come back.
        raise AgentError("the device has work running or jobs it remembers; measure it when it has neither")
    before, numbers = agent.table, iter(range(10**9))
    conditions = [machine_state()] if machine_state else []
    samples: dict[int, list[float]] = {}

    def table(n: int) -> list[Slot]:
        if batch:
            return [Slot("measure", n, None, frozenset({ref}), batch=n > 1)]
        return [Slot(f"measure-{i}", 1, None, frozenset({ref})) for i in range(n)]

    def once(n: int) -> float:
        jobs = [f"measure-{next(numbers)}" for _ in range(n)]
        started, ended, errors = [], [], []
        together = threading.Barrier(n, action=lambda: started.append(clock()))

        def write(job: str, prompt: Sequence[int]) -> None:
            stream = None
            try:
                stream = agent.generate(job, ref, job, prompt, tokens + 1)
                next(stream)
                together.wait()
                for _ in stream:
                    pass
                ended.append(clock())
            except Exception as error:  # reported by the caller's thread, with the others let go
                errors.append(error)
                together.abort()
            finally:
                if stream is not None:
                    stream.close()

        threads = [threading.Thread(target=write, args=(job, prompts[i % len(prompts)])) for i, job in enumerate(jobs)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for job in jobs:
            agent.drop(job, stop=True)
        real = [error for error in errors if not isinstance(error, threading.BrokenBarrierError)]
        if real:
            raise real[0]
        return (max(ended) - started[0]) * 1000 / tokens

    def measured(n: int) -> list[float]:
        agent.assign(table(n))
        for _ in range(warmup):
            once(n)
        return [once(n) for _ in range(repeats)]

    try:
        if counts is not None:
            for n in counts:
                samples[n] = measured(n)
        else:
            samples.update(grown(measured, most, budget_ms=budget_ms))
    finally:
        agent.assign(before)
    if machine_state:
        conditions.append(machine_state())
    curve = Concurrency(batch, {n: sorted(times)[len(times) // 2] for n, times in samples.items()}, agent.name, ref)
    return ConcurrencyTiming(curve, samples, tuple(conditions))


def device_facts(name: str, free_bytes: int, timing: LayerTiming) -> DeviceFacts:
    """What placement needs to know about a device, from a timing of it."""
    return DeviceFacts(name, free_bytes, timing.ms_per_layer, timing.ms_per_pass, timing.ms_to_score, after_wait=timing.after_wait,
                       read_ms_per_position=timing.read_ms_per_position, read_ms_per_pass=timing.read_ms_per_pass)


def model_facts(
    agent: DeviceAgent,
    weights: str,
    total_layers: int,
    timing: LayerTiming,
    *,
    quantization: str = "",
    compute_dtype: str = "",
    version: str = "base",
) -> ModelFacts:
    """What placement needs to know about a model. Sizes come from the device
    itself, so placement adds up memory the way the device will."""

    def size(*parts: Part) -> int:
        return agent.size_of([ChunkRef(weights, part, quantization, compute_dtype, version) for part in parts])

    layers_only = Part(0, total_layers, reads_tokens=False, gives_scores=False)
    table_only = Part(0, 0, reads_tokens=True, gives_scores=False)
    scores_only = Part(total_layers, None, reads_tokens=False, gives_scores=True)
    table, scoring = size(table_only), size(scores_only)
    each = tuple(size(Part(n, n + 1, reads_tokens=False, gives_scores=False)) for n in range(total_layers))
    tied = size(table_only, scores_only) < table + scoring  # the two share weights
    asked = getattr(agent, "job_holds_by_layer", None)
    told = asked(ChunkRef(weights, layers_only, quantization, compute_dtype, version)) if asked else None
    holds = tuple(sorted((int(length), tuple(int(b) for b in each)) for length, each in (told or {}).items()))
    return ModelFacts(
        weights=weights,
        layers=total_layers,
        layer_bytes=-(-size(layers_only) // total_layers),  # rounded up
        layer_sizes=each if sum(each) == size(layers_only) else (),  # only where the layers add up to the whole
        table_bytes=table,
        head_bytes=scoring - table if tied else scoring,
        tied=tied,
        state_bytes=timing.state_bytes,
        hidden_bytes=timing.hidden_bytes,
        job_bytes=timing.job_bytes,
        takes_back=timing.takes_back,
        given_back=timing.given_back,
        goes_back=timing.goes_back,
        positions=timing.positions,
        pieces=timing.pieces,
        table_before=timing.table_before,
        computes_table=timing.computes_table,
        scored=timing.scored,
        drafts=timing.drafts,
        draft_state_bytes=timing.draft_state_bytes,
        draft_job_bytes=timing.draft_job_bytes,
        holds_by_layer=holds if all(len(each) == total_layers for _, each in holds) else (),  # only of every layer
        quantization=quantization,
        compute_dtype=compute_dtype,
        version=version,
    )


def survey(
    cap: Capabilities,
    agent: DeviceAgent,
    weights: str,
    total_layers: int,
    prompts: Sequence[Sequence[int]],
    *,
    when: str,
    curves: Sequence[bool] = (False, True),
    counts: Sequence[int] = DEFAULT_COUNTS,
    steady: Callable[[], bool | None] | None = None,
    time_curve: Callable[..., ConcurrencyTiming] | None = None,
    **layer_options,
) -> None:
    """Measure one device on one model and write what was found into ``cap``:
    its layer timing, the model's sizes, and a concurrency curve for each way
    asked for (``False``: a slot per job; ``True``: sharing passes).

    ``when`` is the time to record. ``steady`` is asked after each
    measurement whether the machine was steady during it; without it the
    entries say the machine was not checked. A curve is measured where the
    device is: a device reached over a connection is asked to measure
    itself, since tokens cross a connection as fast as they are written and
    a caller at the far end cannot line the jobs up. ``time_curve`` replaces
    that choice. The device must be idle and remember no job.
    """

    # A device behind a connection measures itself: timed from here, every pass would carry a
    # round trip, and the jobs of a curve could not be lined up.
    its_own_layers = getattr(agent, "time_layers", None)
    its_own_curve = getattr(agent, "time_concurrency", None)
    elsewhere = its_own_layers is not None or its_own_curve is not None

    def source() -> Source:
        # What ``steady`` sees is this machine. For a device measured somewhere else it says nothing.
        return Source(when, None if steady is None or elsewhere else steady())

    if time_curve is None:
        time_curve = (lambda _agent, *args, **kwargs: its_own_curve(*args, **kwargs)) if its_own_curve else time_concurrency

    if its_own_layers is not None:
        timing = its_own_layers(weights, total_layers, **layer_options)
    else:
        timing = time_layers(agent, weights, total_layers, **layer_options)
    model = model_facts(agent, weights, total_layers, timing, **{
        key: layer_options[key] for key in ("quantization", "compute_dtype", "version") if key in layer_options
    })
    cap.put_timing(agent.name, model, Timing(timing.ms_per_layer, timing.ms_per_pass, timing.ms_to_score, timing.after_wait,
                                                     timing.read_ms_per_position, timing.read_ms_per_pass, timing.read_not_timed), source())
    whole = ChunkRef(weights, Part.whole(), model.quantization, model.compute_dtype, model.version)
    known, now = cap.profiles.get((agent.name, model_key(whole))), tuple(agent.numerics(whole))
    # A tolerance test already recorded is kept, unless the device no longer computes as it did then.
    if known is None or (known[0].engine, known[0].precision) != now:
        cap.put_profile(agent.name, whole, Profile(*now), Source(when))
    for batch in curves:
        measured = time_curve(agent, whole, prompts, batch=batch, counts=counts)
        cap.put_curve(measured.curve, source())


def measure_sharing(cap: Capabilities, agent, weights: str, prompts: Sequence[Sequence[int]], *, when: str,
                    tokens: int = 32, repeats: int = 2, budget_ms: float | None = None) -> ConcurrencyTiming:
    """How many jobs this device serves at once sharing passes of the whole model, and how fast: the counts
    doubled until they gain nothing (``time_concurrency`` with counts None), measured by the device itself where it
    can, and kept in ``cap``. Its layer timing must be in ``cap`` (``survey``). Raises where the device cannot hold
    the whole model or cannot share passes: it is then served one job at a time, as without a curve. Returns the
    timing, every run's figure with the curve, so that whoever keeps a log can say how far apart they were.
    ``budget_ms``: no further than seats read by that budget could use (``grown``); a device of an older build
    that does not know it measures as far as it gains."""
    found = [facts for (name, key), (facts, _) in cap.models.items() if name == agent.name and key[0] == weights]
    if not found:
        raise ValueError(f"nothing is known of {weights} on {agent.name}: survey it first")
    model = found[0]
    whole = ChunkRef(weights, Part.whole(), model.quantization, model.compute_dtype, model.version)
    its_own = getattr(agent, "time_concurrency", None)
    within = {} if budget_ms is None else {"budget_ms": budget_ms}
    timing = (its_own(whole, prompts, batch=True, counts=None, tokens=tokens, repeats=repeats, **within) if its_own
              else time_concurrency(agent, whole, prompts, batch=True, counts=None, tokens=tokens, repeats=repeats, **within))
    if len(timing.curve.ms_per_token) < 2:
        raise ValueError(f"{agent.name} gains nothing from a second job sharing a pass")
    if budget_ms is not None and timing.curve.ms_per_token[max(timing.curve.ms_per_token)] > budget_ms:
        # Ended by the budget: a larger budget later could seat more than this curve shows, so it is measured again then.
        timing = replace(timing, curve=replace(timing.curve, cut_at_ms=budget_ms))
    cap.put_curve(timing.curve, Source(when, None))
    return timing


def time_drafting(
    line,
    prompt: Sequence[int],
    counts: Sequence[int] = (0, 1, 2, 3),
    repeats: int = 7,
    job: str = "time-drafting",
    clock: Callable[[], float] = time.perf_counter,
) -> float:
    """What one draft adds to the pass that gives it, on a line whose last chunk has the model's own guessing layer
    (``coordinate.DraftingLine``): milliseconds, the slope over ``counts`` of the median of ``repeats`` passes over
    one token asking for that many drafts, after two that are thrown away. Measured from where the line is driven,
    as ``time_checking`` is. The line must stand and be idle; nothing is left on it."""
    from .coordinate import one_pass, stop_and_forget

    medians = {}
    try:
        token = one_pass(line, job, list(prompt), draft=0).tokens[0]
        for count in counts:
            times = []
            for _ in range(repeats + 2):
                began = clock()
                token = one_pass(line, job, [token], draft=count).tokens[0]
                times.append((clock() - began) * 1000)
            medians[count] = sorted(times[2:])[len(times[2:]) // 2]
    finally:
        stop_and_forget(line, job)
    mean_count, mean_ms = sum(medians) / len(medians), sum(medians.values()) / len(medians)
    spread = sum((count - mean_count) ** 2 for count in medians)
    slope = sum((count - mean_count) * (ms - mean_ms) for count, ms in medians.items()) / spread if spread else 0.0
    return max(slope, 0.0)


def time_checking(
    line,
    prompt: Sequence[int],
    counts: Sequence[int] = (0, 1, 2, 3, 4),
    repeats: int = 7,
    job: str = "time-checking",
    clock: Callable[[], float] = time.perf_counter,
) -> dict[int, float]:
    """What one pass of a line costs over the token it is on and k guesses,
    for each k in ``counts``: milliseconds, the median of ``repeats`` after
    two that are thrown away. It is measured from where the line is driven,
    so it carries the way there and between its devices, which is what a
    job on that line pays too. The line must stand (its devices assigned)
    and be idle; nothing is left on it."""
    from .coordinate import one_pass, stop_and_forget

    costs = {}
    try:
        one_pass(line, job, list(prompt))
        for k in counts:
            times = []
            for turn in range(repeats + 2):
                began = clock()
                # The next pass takes back the k guesses of this one, not the token they followed: what a line that
                # guesses takes back, and all a layer that keeps a matrix keeps to be taken back (``Engine.given_back``).
                one_pass(line, job, [prompt[-1]] * (k + 1), rewind=k if turn else 0, last=k + 1)
                times.append((clock() - began) * 1000)
            costs[k] = sorted(times[2:])[len(times[2:]) // 2]
    finally:
        stop_and_forget(line, job)
    return costs


def time_guessing(
    line,
    guesser,
    prompts: Sequence[Sequence[int]],
    steps: int = 32,
    job: str = "time-guessing",
    clock: Callable[[], float] = time.perf_counter,
):
    """What decides whether a smaller model guessing in turns beside a line
    pays (``dispatch.GuessCosts``), measured where both stand: what a pass
    of the line costs over one token and over two and four guesses, how
    fast the guesser writes, and how often its guesses are kept, the last
    from writing ``steps`` tokens after each prompt with two guesses a
    round. Both must be idle; nothing is left on either."""
    from .coordinate import generate, guess_and_check, stop_and_forget
    from .dispatch import GuessCosts

    passes = time_checking(line, prompts[0], counts=(0, 2, 4), job=job + "-pass", clock=clock)
    try:
        began, first, count = clock(), None, 0
        for _ in generate([guesser], job + "-small", list(prompts[0]), steps):
            first = first if first is not None else clock()
            count += 1
        guess_ms = (clock() - first) * 1000 / max(count - 1, 1)
    finally:
        stop_and_forget([guesser], job + "-small")
    kept = rounds = 0
    for number, prompt in enumerate(prompts):
        name = f"{job}-{number}"
        try:
            for _, was_guess in guess_and_check(line, guesser, name, list(prompt), steps, 2):
                kept, rounds = kept + was_guess, rounds + (not was_guess)  # every round ends with a token of the line's own
        finally:
            stop_and_forget(line, name)
            stop_and_forget([guesser], name)
    # With a chance a of a guess being kept given that those before it were, a round of two keeps a + a*a on average.
    per_round = kept / max(rounds, 1)
    accept = min((-1 + (1 + 4 * per_round) ** 0.5) / 2, 0.99)
    return GuessCosts(write_ms=passes[0], pass_ms={k: ms for k, ms in passes.items() if k}, guess_ms=guess_ms, accept=accept)


def take_tolerance_test(
    cap: Capabilities,
    agent: DeviceAgent,
    whole: ChunkRef,
    prompts: Sequence[Sequence[int]],
    written: Sequence[Sequence[int]],
    reference: Scores,
    yardstick: Measured,
    described: str,
    *,
    when: str,
) -> Profile:
    """Have one device read the reference's text and write into ``cap`` how
    far its scores are from the reference's, with the yardstick they are to
    be judged by. ``described`` says what the reference was. The device must
    have the whole model assigned."""
    scores = follow([(agent, whole)], prompts, written)
    engine, precision = agent.numerics(whole)
    profile = Profile(engine, precision, SUITE, described, compare(scores, reference), yardstick)
    cap.put_profile(agent.name, whole, profile, Source(when))
    return profile
