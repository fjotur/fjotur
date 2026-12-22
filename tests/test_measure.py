"""Timing a device through its agent, on an engine whose clock we control."""

import threading

import pytest
from pytest import approx

from fake_engine import LAYERS, STATE_BYTES, FakeEngine

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Slot
from fjotur.coordinate import generate
from fjotur.measure import device_facts, time_concurrency, time_layers
from fjotur.place import Concurrency, DeviceFacts, Link, ModelFacts, plan_line, plan_serving

WHOLE = ChunkRef("m")


class Clock:
    def __init__(self):
        self.now, self._lock = 0.0, threading.Lock()

    def __call__(self):
        return self.now

    def advance(self, seconds):
        with self._lock:  # several jobs at once advance it from their own threads
            self.now += seconds


def device(cost):
    clock = Clock()
    engine = FakeEngine(clock=clock, cost=cost)
    return DeviceAgent("x", engine, 1000), engine, clock


def layers_of(ref):
    last = LAYERS if ref.part.last_layer is None else ref.part.last_layer
    return last - ref.part.first_layer


def plain(ref, call):
    """2 ms a layer, 5 ms a pass, 7 ms more to choose a token."""
    return (5 + 2 * layers_of(ref) + (7 if ref.part.gives_scores else 0)) / 1000


def test_time_per_layer_is_the_slope_and_the_rest_is_the_cost_of_a_pass():
    agent, _, clock = device(plain)
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    assert round(timing.ms_per_layer, 6) == 2.0
    assert round(timing.ms_per_pass, 6) == 5.0
    assert round(timing.ms_to_score, 6) == 7.0  # beyond the 5 ms any pass costs
    assert timing.state_bytes == STATE_BYTES and timing.hidden_bytes == 8
    assert len(timing.samples["one_layer"]) == 8


def test_a_layer_that_keeps_only_its_last_positions_is_weighed_as_the_most_it_holds_and_not_by_the_token():
    agent, engine, clock = device(plain)
    whole = time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    assert (whole.state_bytes, whole.job_bytes) == (STATE_BYTES, 0)
    engine.last_kept = {1: 50, 2: 7, LAYERS - 1: 9}  # (the last of them is not among the layers probed)
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    assert timing.state_bytes == STATE_BYTES // 3  # one of the three probed still grows with the text
    assert timing.job_bytes == -(-(50 + 7) * STATE_BYTES // 3)  # the other two: all they come to keep, though the probe read fewer than 50


def test_bursts_of_other_work_do_not_move_the_result():
    def bursty(ref, call):
        return plain(ref, call) + (0.050 if call % 4 == 0 else 0.0)  # every fourth pass is 50 ms late

    agent, _, clock = device(bursty)
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    assert round(timing.ms_per_layer, 6) == 2.0 and round(timing.ms_per_pass, 6) == 5.0
    assert max(timing.samples["many_layers"]) > 50  # the bursts are in the raw samples


def test_something_slowing_the_device_the_whole_time_is_not_removed_only_reported():
    agent, _, clock = device(lambda ref, call: 2 * plain(ref, call))
    states = iter(["GPU 100% used by another job", "GPU 100% used by another job"])
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock, machine_state=lambda: next(states))
    assert round(timing.ms_per_layer, 6) == 4.0  # twice the truth: the method cannot see this
    assert timing.conditions == ("GPU 100% used by another job",) * 2


def test_measuring_leaves_the_device_as_it_found_it():
    agent, engine, clock = device(plain)
    mine = (Slot("0", 2, None, frozenset({ChunkRef("m")})),)
    agent.assign(mine)
    agent.run("w", ChunkRef("m"), "keep", tokens=[1, 2, 3])
    time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    assert agent.table == mine and engine.loaded == {ChunkRef("m")}
    assert set(agent.live()["job_memory_bytes"][ChunkRef("m")]) == {"keep"}


def other(ref, call):
    """A second, slower device: 3 ms a layer, 4 ms a pass, 9 ms more to choose."""
    return (4 + 3 * layers_of(ref) + (9 if ref.part.gives_scores else 0)) / 1000


def test_what_placement_predicts_from_a_measurement_is_what_the_passes_take():
    """Measure two fake devices, plan from the measurements, run the plan,
    and compare the predicted time per token with the time on the clock."""
    clock = Clock()
    agents = {name: DeviceAgent(name, FakeEngine(clock=clock, cost=cost), 1000) for name, cost in (("a", plain), ("b", other))}
    timings = {name: time_layers(agent, "m", LAYERS, layers=3, clock=clock) for name, agent in agents.items()}
    model = ModelFacts("m", LAYERS, layer_bytes=10, table_bytes=0, head_bytes=0, tied=True, state_bytes=0, hidden_bytes=8)
    no_delay = {frozenset(("a", "b")): Link(gbps=1e9, round_trip_ms=0.0)}  # in one process a hop takes no clock time

    def seconds_per_token(plan, tokens=10):
        for name, rows in plan.table.items():
            agents[name].assign(rows)
        line = [(agents[stage.device], next(iter(plan.table[stage.device][0].chunks))) for stage in plan.chosen.stages]
        stream = generate(line, "job", [5, 6, 7], tokens + 1)
        next(stream)  # the first token also pays for reading the prompt
        start = clock()
        for _ in range(tokens):
            next(stream)
        for agent in agents.values():
            agent.assign([])
        return (clock() - start) / tokens

    # Whole on one device: a is faster, 5 + 4 x 2 + 7 = 20 ms.
    roomy = [device_facts(name, 1000, timings[name]) for name in agents]
    whole = plan_line(model, roomy, no_delay, coordinator="a")
    assert [s.device for s in whole.chosen.stages] == ["a"]
    assert round(whole.chosen.ms_per_token, 6) == 20.0 == round(1000 * seconds_per_token(whole), 6)

    # Neither holds it whole: two layers each, and the prediction still matches the clock.
    tight = [device_facts(name, 25 / 0.9, timings[name]) for name in agents]
    cut = plan_line(model, tight, no_delay, coordinator="a")
    assert sorted(s.layers for s in cut.chosen.stages) == [2, 2]
    assert round(cut.chosen.ms_per_token, 6) == round(1000 * seconds_per_token(cut), 6)


def test_a_probe_that_cannot_be_loaded_leaves_the_table_as_it_was():
    import pytest

    from fjotur.agent import AgentError

    class Refuses(FakeEngine):
        def load(self, ref):
            if ref.part.last_layer == 3:
                raise RuntimeError("no room")
            return super().load(ref)

    agent = DeviceAgent("x", Refuses(), 1000)
    mine = (Slot("0", 2, None, frozenset({ChunkRef("m")})),)
    agent.assign(mine)
    with pytest.raises(AgentError, match="no room"):
        time_layers(agent, "m", LAYERS, layers=3)
    assert agent.table == mine


# -- how fast each job writes with several at once


def test_the_curve_is_what_each_job_takes_per_token_while_all_of_them_write():
    # This engine does one pass at a time, so n jobs at once each take n times as long: the plainest curve there is.
    agent, engine, clock = device(lambda ref, n: 0.002)
    mine = (Slot("0", 2, None, frozenset({WHOLE})),)
    agent.assign(mine)
    prompts = [[5, 6, 7], [5, 6], [9] * 40, [1]]  # of different lengths: reading them is not in the time
    for batch in (False, True):
        timing = time_concurrency(agent, WHOLE, prompts, batch=batch, counts=(1, 2, 4), tokens=10, repeats=3, clock=clock)
        assert timing.curve.batch is batch
        assert timing.curve.ms_per_token == {1: approx(2.0), 2: approx(4.0), 4: approx(8.0)}
        assert timing.curve.share_of_alone(4) == approx(0.25) and timing.curve.total_per_second(4) == approx(500.0)
        assert timing.curve.speed_monotone and len(timing.samples[2]) == 3
        assert set(engine.shared.values()) == ({True, False} if batch else {False})  # only several in one slot share
        engine.shared.clear()
    assert agent.table == mine and not engine.history  # as it was found, and nothing remembered
    assert (timing.curve.device, timing.curve.chunk) == ("x", WHOLE)


def test_a_device_with_work_or_remembered_jobs_is_not_measured():
    from fjotur.agent import AgentError

    agent, engine, clock = device(lambda ref, n: 0.001)
    mine = (Slot("0", 2, None, frozenset({WHOLE})),)
    agent.assign(mine)
    agent.run("p", WHOLE, "someone's job", tokens=[1, 2, 3])
    with pytest.raises(AgentError, match="jobs it remembers"):
        time_concurrency(agent, WHOLE, [[1]], batch=False, counts=(1,), clock=clock)
    assert agent.table == mine and engine.tokens_read(WHOLE, "someone's job") == 3


def test_a_curve_where_more_jobs_made_each_one_faster_is_reported_as_it_is():
    odd = Concurrency(False, {1: 10.0, 2: 9.0, 4: 20.0})
    assert not odd.speed_monotone
    assert Concurrency(True, {1: 10.0, 2: 12.0, 4: 16.0}).most_jobs(0.8) == 2


def test_measuring_needs_a_prompt_for_every_job_and_puts_the_table_back_when_it_fails():
    from fjotur.engine import EngineError

    class Breaks(FakeEngine):
        def generate(self, *args, **kwargs):
            raise EngineError("cannot write")

    clock = Clock()
    agent = DeviceAgent("x", Breaks(clock=clock, cost=lambda ref, n: 0.001), 1000)
    mine = (Slot("0", 1, None, frozenset({WHOLE})),)
    agent.assign(mine)
    with pytest.raises(ValueError, match="need that many prompts"):
        time_concurrency(agent, WHOLE, [[1], [2]], batch=False, counts=(1, 4), clock=clock)
    with pytest.raises(EngineError):
        time_concurrency(agent, WHOLE, [[1], [2]], batch=False, counts=(1, 2), clock=clock)
    assert agent.table == mine and agent.live()["running"] == []


def test_placement_takes_its_seats_from_the_curve_only_when_asked_and_never_beyond_it():
    model = ModelFacts("m", 4, layer_bytes=10, table_bytes=0, head_bytes=0, tied=True, state_bytes=0, hidden_bytes=8)
    facts = [DeviceFacts("a", 1000, 1.0)]
    side_by_side = Concurrency(False, {1: 10.0, 2: 12.0, 4: 22.0, 8: 44.0})
    # Seats given: accepted if that many were measured.
    assert plan_serving(model, facts, {}, "a", main_seats=4, curve=side_by_side).main_seats == 4
    with pytest.raises(ValueError, match="was not measured"):
        plan_serving(model, facts, {}, "a", main_seats=3, curve=side_by_side)
    # Seats read off the curve: the most at which each job keeps the share asked for.
    assert plan_serving(model, facts, {}, "a", curve=side_by_side, min_share=0.8).main_seats == 2
    assert plan_serving(model, facts, {}, "a", curve=side_by_side, min_share=0.4).main_seats == 4
    assert plan_serving(model, facts, {}, "a", curve=side_by_side, min_share=1.0).main_seats == 1
    # Nothing said about seats: read off the curve at the share kept by default.
    assert plan_serving(model, facts, {}, "a", curve=side_by_side).main_seats == 2
    assert plan_serving(model, facts, {}, "a").main_seats == 1  # and with no curve, one seat as before
    with pytest.raises(ValueError, match="not both"):
        plan_serving(model, facts, {}, "a", main_seats=2, curve=side_by_side, min_share=0.5)
    # A curve measured one way says nothing about seats that would run the other way.
    with pytest.raises(ValueError, match="not how these seats would run"):
        plan_serving(model, facts, {}, "a", main_seats=2, batch=True, curve=side_by_side)
    with pytest.raises(ValueError, match="only be asked for with a measured curve"):
        plan_serving(model, facts, {}, "a", min_share=0.5)
    # A curve belongs to the device and chunk it was measured on.
    from dataclasses import replace

    two = [DeviceFacts("a", 1000, 1.0), DeviceFacts("b", 1000, 3.0)]
    links = {frozenset("ab"): Link(10.0, 0.2)}
    on_a = replace(side_by_side, device="a", chunk=ChunkRef("m"))
    on_b = replace(side_by_side, device="b", chunk=ChunkRef("m"))
    assert plan_serving(model, two, links, "a", curve=on_a, min_share=0.4, min_gain=0.99).main_seats == 4
    with pytest.raises(ValueError, match="measured on b"):
        plan_serving(model, two, links, "a", curve=on_b, min_share=0.4, min_gain=0.99)  # placement chose a
    with pytest.raises(ValueError, match="measured on a"):
        plan_serving(model, two, links, "a", curve=replace(on_a, chunk=ChunkRef("other")), main_seats=2, min_gain=0.99)


def test_the_share_kept_by_default_picks_the_knee_of_the_curves_that_were_measured():
    """The curves measured on one machine for three model sizes (ms per token for each job)."""
    from fjotur.place import KEEP_SHARE

    measured = {
        ("1.5B", True): {1: 5.40, 2: 6.00, 4: 7.75, 8: 13.67},
        ("14B", True): {1: 37.18, 2: 39.74, 4: 55.80, 8: 101.43},
        ("32B", True): {1: 80.71, 2: 83.64, 4: 117.74, 8: 226.18},
        ("1.5B", False): {1: 5.38, 2: 7.79, 4: 15.29, 8: 31.02},
        ("14B", False): {1: 36.02, 2: 67.45, 4: 137.69, 8: 272.85},
        ("32B", False): {1: 79.02, 2: 155.67, 4: 310.91, 8: 613.10},
    }
    chosen = {key: Concurrency(key[1], curve).most_jobs(KEEP_SHARE) for key, curve in measured.items()}
    assert chosen == {("1.5B", True): 4, ("14B", True): 4, ("32B", True): 4,
                      ("1.5B", False): 2, ("14B", False): 1, ("32B", False): 1}


def test_the_counts_double_while_the_jobs_together_write_more():
    from fjotur.measure import grown

    def card(n):  # together they write 100 tokens a second for each job up to 16, then less: as on a card that is full
        total = 100 * n if n <= 16 else 1600 * 16 / n
        return [n * 1000 / total] * 3

    assert sorted(grown(card)) == [1, 2, 4, 8, 16, 32]  # 32 wrote less together: kept, and no further

    def processor(n):  # no gain at all from a second job
        return [n * 10.0] * 3

    assert sorted(grown(processor)) == [1, 2, 4]  # 2 and 4 both gained nothing: 4 ends it

    def pass_of_four(n):  # a shared pass is never narrower than 4: 2 cost as 4 (a 9B on a card, 28.2 ms a token alone)
        each = {1: 28.2, 2: 28.2, 4: 13.7, 8: 12.4, 16: 12.4}[n]
        return [each * n] * 3

    assert sorted(grown(pass_of_four)) == [1, 2, 4, 8, 16]  # 2 gained nothing and did not end it


def test_with_a_budget_per_token_the_counts_stop_where_no_more_jobs_could_be_seated_but_not_before_four():
    from fjotur.measure import grown

    pc_processor = {1: 97.5, 2: 111.5, 4: 139.9, 8: 203.7, 16: 372.9, 32: 818.1}  # each job, ms a token (Qwen4, 2026-12-09)
    asked = []

    def measured(n):
        asked.append(n)
        return [pc_processor[n]] * 2

    assert sorted(grown(measured)) == [1, 2, 4, 8, 16, 32]  # as far as they gain
    asked.clear()
    assert sorted(grown(measured, budget_ms=50.0)) == [1, 2, 4] and asked == [1, 2, 4]  # 4 is over: kept, no further
    assert sorted(grown(measured, budget_ms=150.0)) == [1, 2, 4, 8]  # 8 is the first over 150

    card = {1: 28.2, 2: 28.2, 4: 13.7, 8: 12.4, 16: 12.4, 32: 30.0}  # alone slower than four sharing a pass
    assert sorted(grown(lambda n: [card[n]] * 2, budget_ms=20.0)) == [1, 2, 4, 8, 16, 32]  # over at 1 and 2 ends nothing


def test_the_budget_reaches_a_device_that_measures_itself_and_none_is_said_to_one_without():
    from fjotur.capability import Capabilities, Source, model_key
    from fjotur.measure import ConcurrencyTiming, measure_sharing
    from fjotur.place import Concurrency

    cap = Capabilities()
    model = ModelFacts("m", 4, layer_bytes=10, table_bytes=0, head_bytes=0, tied=True, state_bytes=1, hidden_bytes=8)
    cap.models[("a", model_key(model))] = (model, Source("now", None))

    class Measuring:
        name = "a"

        def __init__(self):
            self.said = None

        def time_concurrency(self, ref, prompts, *, batch, counts, tokens, repeats, **more):
            self.said = more
            return ConcurrencyTiming(Concurrency(True, {1: 100.0, 2: 110.0, 4: 140.0}, "a", ref), {})

    within, without = Measuring(), Measuring()
    measure_sharing(cap, within, "m", [[1]], when="now", budget_ms=50.0)
    measure_sharing(cap, without, "m", [[1]], when="now")
    assert within.said == {"budget_ms": 50.0} and without.said == {}
    # Ended by the budget (140 ms at 4 is over 50): said, and kept, so a larger budget later measures it again.
    from fjotur.capability import dumps, loads

    (curve, _), = cap.curves.values()
    assert curve.cut_at_ms is None  # the last measured without a budget
    measure_sharing(cap, within, "m", [[1]], when="now", budget_ms=50.0)
    (curve, _), = loads(dumps(cap)).curves.values()
    assert curve.cut_at_ms == 50.0
    measure_sharing(cap, within, "m", [[1]], when="now", budget_ms=500.0)  # gained to the end, under the budget
    (curve, _), = cap.curves.values()
    assert curve.cut_at_ms is None


def test_the_counts_stop_where_a_count_is_refused_and_at_the_most():
    from fjotur.engine import EngineError
    from fjotur.measure import grown

    def refuses_at_64(n):
        if n >= 64:
            raise EngineError("the card has no memory of its own left for a pass of 64 jobs")
        return [10.0] * 3  # each as fast as alone: every count gains

    assert sorted(grown(refuses_at_64)) == [1, 2, 4, 8, 16, 32]  # 64 was refused: not in the curve
    assert sorted(grown(refuses_at_64, most=8)) == [1, 2, 4, 8]


def test_a_helper_takes_as_many_jobs_at_once_as_its_own_curve_allows_and_is_set_against_the_main_line_so():
    model = ModelFacts("m", 4, layer_bytes=10, table_bytes=0, head_bytes=0, tied=True, state_bytes=1, hidden_bytes=8)
    facts = [DeviceFacts("a", 100_000, 1.0), DeviceFacts("b", 100_000, 2.0), DeviceFacts("c", 100_000, 2.0)]
    links = {frozenset(pair): Link(10.0, 0.2) for pair in (("a", "b"), ("a", "c"), ("b", "c"))}
    mine = Concurrency(True, {1: 4.0, 4: 5.0, 16: 16.0}, device="a", chunk=ChunkRef("m"))
    theirs = Concurrency(True, {1: 8.0, 4: 9.0, 16: 20.0})  # each job at 4 keeps 89% of its speed alone; at 16, 40%
    serving = plan_serving(model, facts, links, "a", batch=True, curve=mine, helper_curves={"b": theirs}, min_gain=0.99)
    assert serving.main_seats == 4
    assert serving.helpers == {"b": 4, "c": 1}  # c has no curve of its own: one job at a time, as before
    assert serving.table["b"][0].max_concurrency == 4 and serving.table["b"][0].batch
    assert serving.helper_slower["b"] == pytest.approx(9.0 / 5.0)  # each with its seats taken
    assert serving.helper_slower["c"] == pytest.approx(8.0 / 5.0)  # one job alone (by layer timings), against the main line's seats
    # A curve measured the other way says nothing about these seats.
    other_way = Concurrency(False, {1: 8.0, 4: 9.0})
    assert plan_serving(model, facts, links, "a", batch=True, curve=mine, helper_curves={"b": other_way}, min_gain=0.99).helpers["b"] == 1
    # Seats whose memory does not fit are not taken: the most that fit, among those measured.
    tight = [facts[0], DeviceFacts("b", (40 + 4 * 2048 * 2) / 0.9, 2.0)]  # room for two jobs: not four
    assert plan_serving(model, tight, links, "a", batch=True, curve=mine, helper_curves={"b": theirs}, context_tokens=2048,
                        min_gain=0.99).helpers["b"] == 1



def test_a_helper_takes_one_job_at_a_time_unless_its_curve_is_asked_for():
    from fjotur.assemble import plan_from
    import inspect
    assert inspect.signature(plan_from).parameters["helpers_by_curve"].default is False


def test_seats_are_read_off_a_curve_by_a_budget_per_token_or_by_a_share_of_the_speed_alone():
    """The PC card's curve for 1.5B as the pool measured it: one job takes a kernel of its own and is far faster than
    any job sharing a pass. Kept to 65% of that, the card takes one job; within 50 ms a token, as many as 64."""
    from fjotur.place import KeepShare, WithinBudget, most_jobs

    card = Concurrency(True, {1: 9.5, 2: 18.3, 4: 19.0, 8: 20.7, 16: 26.1, 32: 26.4, 64: 36.3, 128: 56.0, 256: 94.5},
                       device="a", chunk=ChunkRef("m"))
    assert most_jobs(card, KeepShare(0.65)) == 1
    assert most_jobs(card, WithinBudget(50)) == 64
    assert most_jobs(card, WithinBudget(30)) == 32
    assert most_jobs(card, WithinBudget(5)) == 1  # even one job over the budget: it still takes one
    model = ModelFacts("m", 4, layer_bytes=10, table_bytes=0, head_bytes=0, tied=True, state_bytes=0, hidden_bytes=8)
    facts = [DeviceFacts("a", 1000, 1.0), DeviceFacts("b", 1000, 3.0)]
    links = {frozenset(("a", "b")): Link(10.0, 0.2)}
    cpu = Concurrency(True, {1: 39.1, 2: 40.0, 4: 41.5, 8: 42.9, 16: 47.9, 32: 93.9})
    serving = plan_serving(model, facts, links, "a", batch=True, curve=card, helper_curves={"b": cpu},
                           seat_rule=WithinBudget(50), min_gain=0.99)
    assert serving.main_seats == 64 and serving.helpers == {"b": 16}  # the helper by the same rule
    assert plan_serving(model, facts, links, "a", batch=True, curve=card, min_gain=0.99).main_seats == 1  # as before
    with pytest.raises(ValueError, match="not both"):
        plan_serving(model, facts, links, "a", batch=True, curve=card, min_share=0.5, seat_rule=WithinBudget(50))


def test_how_far_a_job_can_grow_on_the_model_here_is_said_with_its_timing_and_kept_in_its_facts():
    from fjotur.measure import model_facts

    agent, engine, clock = device(plain)
    assert time_layers(agent, "m", LAYERS, layers=3, clock=clock).positions is None  # nothing fixes it here
    engine.most_positions = 2048  # a file of whole numbers with a table of 2048 positions
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    assert timing.positions == 2048 and model_facts(agent, "m", LAYERS, timing).positions == 2048


def test_whether_a_device_reads_a_prompt_in_pieces_exactly_is_said_with_its_timing_and_kept_in_its_facts():
    from fjotur.measure import model_facts

    agent, engine, clock = device(plain)
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    assert timing.pieces and model_facts(agent, "m", LAYERS, timing).pieces
    engine.pieces = False
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    assert not timing.pieces and not model_facts(agent, "m", LAYERS, timing).pieces


def test_on_a_device_that_does_not_compute_a_table_step_the_probes_begin_after_it():
    """A device whose engine does not compute a table step holds no layer up to and with the one before it: it is timed on the layers after it,
    fed what the token table gives, and says the same per layer and per pass."""
    agent, engine, clock = device(plain)
    engine.table, engine.tables = 1, False
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    held = [ref for ref in engine.loads if ref.part.first_layer <= 1 and (ref.part.last_layer or LAYERS) > 0 and layers_of(ref) > 0]
    assert held == []  # no probe held layer 0 or 1
    assert round(timing.ms_per_layer, 6) == 2.0 and round(timing.ms_to_score, 6) == 7.0
    assert timing.table_before == 1 and not timing.computes_table
    computes, engine2, clock2 = device(plain)
    engine2.table, engine2.tables = 1, True
    time_layers(computes, "m", LAYERS, layers=3, clock=clock2)
    assert any(ref.part.first_layer == 0 and layers_of(ref) == 3 for ref in engine2.loads)  # where it is computed: from 0


def test_each_layers_own_size_is_kept_where_the_layers_add_up_to_the_whole():
    from fjotur.contract import Part
    from fjotur.measure import model_facts

    agent, engine, clock = device(plain)
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    assert model_facts(agent, "m", LAYERS, timing).layer_sizes == ()  # the fake's parts do not add up: the average is all
    each = [100 + n for n in range(LAYERS)]
    for n, size in enumerate(each):
        engine.sizes[ChunkRef("m", Part(n, n + 1, reads_tokens=False, gives_scores=False))] = size
    engine.sizes[ChunkRef("m", Part(0, LAYERS, reads_tokens=False, gives_scores=False))] = sum(each)
    facts = model_facts(agent, "m", LAYERS, timing)
    assert facts.layer_sizes == tuple(each) and facts.layers_bytes(0, 2) == 201 and facts.layer_bytes == -(-sum(each) // LAYERS)


def test_what_a_job_holds_of_each_layer_is_kept_as_the_device_tells_it_and_only_of_every_layer():
    from fjotur.measure import model_facts

    agent, engine, clock = device(plain)
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    assert model_facts(agent, "m", LAYERS, timing).holds_by_layer == ()  # the device does not say: the averages are all
    engine.holds_by_layer = {4096: tuple(range(2, LAYERS + 2)), 2048: tuple(range(1, LAYERS + 1))}
    facts = model_facts(agent, "m", LAYERS, timing)
    assert facts.holds_by_layer == ((2048, tuple(range(1, LAYERS + 1))), (4096, tuple(range(2, LAYERS + 2))))  # shortest first
    assert facts.layers_hold(0, 2, 3000) == 2 + 3
    engine.holds_by_layer = {2048: (1,) * (LAYERS - 1)}  # not of every layer: not taken for a stage's
    assert model_facts(agent, "m", LAYERS, timing).holds_by_layer == ()


def test_a_pass_after_idle_is_timed_too_and_how_many_times_slower_it_is_said():
    clock, ended = Clock(), [0.0]

    def slows_when_left_idle(ref, call):  # three times slower after 40 ms or more with nothing to do, as a card may be
        seconds = plain(ref, call) * (3.0 if clock.now - ended[0] >= 0.040 else 1.0)
        ended[0] = clock.now + seconds
        return seconds

    agent = DeviceAgent("x", FakeEngine(clock=clock, cost=slows_when_left_idle), 1000)
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock, sleep=clock.advance)
    assert dict(timing.after_wait) == {20.0: 1.0, 40.0: 3.0, 60.0: 3.0}
    assert round(timing.ms_per_layer, 6) == 2.0  # what it costs while kept busy is not moved by it
    assert device_facts("x", 1000, timing).slower_after(50.0) == 3.0


def test_reading_a_piece_of_a_prompt_is_timed_too_a_position_in_a_layer_and_a_pass():
    clock, seen = Clock(), {}

    def by_positions(ref, call):  # 2 ms a layer for a token written; read many at once, 0.05 ms a position in a layer
        key = next((k for k in engine.history if k[0] == ref and k[1] == "measure"), None)
        now = len(engine.history[key]) if key else 0
        before = seen.get(ref, 0)
        positions = (now - before if now > before else now) if key else 1  # (a job taken back to none starts again)
        seen[ref] = now
        if positions > 1:
            return (5 + 0.05 * positions * layers_of(ref)) / 1000
        return plain(ref, call)

    engine = FakeEngine(clock=clock, cost=by_positions)
    agent = DeviceAgent("x", engine, 1000)
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    assert timing.read_ms_per_position == approx(0.05) and timing.read_ms_per_pass == approx(5.0)
    assert round(timing.ms_per_layer, 6) == 2.0  # writing is timed as before
    facts = device_facts("x", 1000, timing)
    assert facts.read_ms_per_position == approx(0.05)


def _reading(most: int, feeds: bool = False):
    """The reading of a stand-in device timed, whose jobs have room for ``most`` positions: the timing, and where
    each job stood (how many positions it had read) when it was given a piece to read."""
    from fjotur.engine import NoRoom
    from fjotur.measure import READ_PIECE

    agent, engine, clock = device(plain)
    if feeds:
        engine.table, engine.tables = 1, False
    real_run, read_at = engine.run, {}

    def run(ref, job, **kwargs):
        tokens, hidden = kwargs.get("tokens"), kwargs.get("hidden")
        coming = len(tokens) if tokens is not None else hidden.shape[0] if getattr(hidden, "ndim", 1) >= 2 or feeds else 1
        stands = len(engine.history.get((ref, job), ()))
        if stands + coming > most:
            raise NoRoom(f"no room left for these positions (it has read {stands} of the {most} it has room for)")
        if coming == READ_PIECE:
            read_at.setdefault(job, []).append(stands)
        return real_run(ref, job, **kwargs)

    engine.run = run
    return time_layers(agent, "m", LAYERS, layers=3, clock=clock), read_at


def test_the_pieces_read_to_time_reading_are_read_on_from_nothing_and_the_first_is_in_no_figure():
    """Reading is timed as a prompt is read: each probe forgets all it has read, then reads its pieces one after
    another, the first unmeasured. A device whose jobs have room for 2,048 positions, as one started with no
    context given has, reads four so; one with more room reads eight, so that more than one piece says what reading
    on takes. (The jobs were not told to forget what the probes before had read, and a device with room for 2,048
    turned the fourth piece away: reading was not timed at all. Then every piece was read from nothing, and what
    was timed was beginning to read, which on a card took twice as long as reading on: a layout weighed by it put
    too few layers on the card.)"""
    timing, read_at = _reading(2048)
    assert timing.read_not_timed is None and timing.read_ms_per_position is not None
    assert read_at == {"measure": [0, 512, 1024, 1536] * 2}  # two probes, each from nothing and on
    assert len(timing.samples["read_one"]) == len(timing.samples["read_many"]) == 3
    assert len(timing.samples["read_one_first"]) == len(timing.samples["read_many_first"]) == 1  # kept apart
    timing, read_at = _reading(1 << 20)
    assert read_at == {"measure": [512 * at for at in range(8)] * 2} and len(timing.samples["read_many"]) == 7
    timing, read_at = _reading(3000)  # room for five and not six: those five
    assert read_at == {"measure": [512 * at for at in range(5)] * 2} and len(timing.samples["read_many"]) == 4


def test_a_probe_that_has_read_for_long_reads_no_more_pieces_than_the_least(monkeypatch):
    """Eight pieces on a slow device are minutes in which whoever looks at the devices hears nothing: past the
    least, a probe reads on only while it has not read for ``READ_FOR_S`` seconds."""
    monkeypatch.setattr("fjotur.measure.READ_FOR_S", 0.0)
    timing, read_at = _reading(1 << 20)
    assert read_at == {"measure": [0, 512, 1024, 1536] * 2} and timing.read_ms_per_position is not None


@pytest.mark.parametrize("most, read", [(1536, 3), (1024, 2), (1000, 1), (500, 0)])
def test_a_device_with_no_room_to_read_four_pieces_on_says_so_and_none_of_its_reading_is_kept(most, read):
    """What is timed is reading on. A job with room for fewer pieces than that takes would have to forget what it
    read and begin again, and a piece read from nothing takes on a card twice what reading on does: a figure made of
    such pieces was said as if it were the device's reading. It is not timed, and says why."""
    timing, read_at = _reading(most)
    assert "no room left" in timing.read_not_timed and timing.read_ms_per_position is None
    said = f"(reading is timed over 4 pieces of 512 positions read one after another: {read} were read)"
    assert timing.read_not_timed.endswith(said) == (read > 0)  # (not one piece: the device's own words, whole)
    assert not any(name.startswith("read") for name in timing.samples)
    assert read_at.get("measure", []) == [512 * at for at in range(read)]  # the first probe, as far as it came; the second not at all


def test_what_feeds_the_probes_reads_on_with_them_where_the_device_does_not_compute_the_table():
    """A device that does not compute a model's table step (a card, in a pool) has its probes begin after it, fed by
    a job of their own that reads the tokens through the token table. That job stands where the probe it feeds
    does: it forgets all it has read when the probe does, and reads each piece on with it, or it would be the one
    to run out of room, and what it hands on would not be what a job that has read so far is to be given."""
    timing, read_at = _reading(2048, feeds=True)
    assert not timing.computes_table and timing.read_not_timed is None and timing.read_ms_per_position is not None
    assert read_at == {"measure": [0, 512, 1024, 1536] * 2, "measure-feed": [0, 512, 1024, 1536] * 2}


def test_a_device_with_no_room_to_read_a_piece_is_timed_for_writing_and_says_why_reading_was_not():
    from fjotur.engine import NoRoom

    def no_room_for_many(ref, call):
        return plain(ref, call)

    agent, engine, clock = device(no_room_for_many)
    real_run = engine.run

    def run(ref, job, **kwargs):
        tokens = kwargs.get("tokens")
        if tokens is not None and len(tokens) > 16:
            raise NoRoom("no room to read so many at once")
        return real_run(ref, job, **kwargs)

    engine.run = run
    timing = time_layers(agent, "m", LAYERS, layers=3, clock=clock)
    assert timing.read_ms_per_position is None and timing.read_not_timed == "no room to read so many at once"
    assert round(timing.ms_per_layer, 6) == 2.0
