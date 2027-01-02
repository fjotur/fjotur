"""Placement of one model as one line of devices: pure arithmetic."""

import dataclasses
import hashlib
import random

import pytest
from fake_engine import FakeEngine

from fjotur import place
from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef
from fjotur.coordinate import generate
from fjotur.place import DeviceFacts, Link, ModelFacts, NoPlacement, Request, line_of, plan_line, plan_serving

GB = 10**9


def model(layers=40, layer_gb=0.5, table_gb=1.0, tied=True):
    return ModelFacts(
        weights="m",
        layers=layers,
        layer_bytes=int(layer_gb * GB),
        table_bytes=int(table_gb * GB),
        head_bytes=0,
        tied=tied,
        state_bytes=4096,
        hidden_bytes=8192,
    )


FAST_LINK = {frozenset(("a", "b")): Link(gbps=10.0, round_trip_ms=0.2)}
SLOW_LINK = {frozenset(("a", "b")): Link(gbps=0.1, round_trip_ms=80.0)}


def shape(plan):
    return [(s.device, s.layers) for s in plan.chosen.stages]


def test_a_model_that_fits_the_fastest_device_stays_whole_there():
    devices = [DeviceFacts("a", 64 * GB, ms_per_layer=1.0), DeviceFacts("b", 64 * GB, ms_per_layer=3.0)]
    plan = plan_line(model(), devices, FAST_LINK, coordinator="a")
    assert shape(plan) == [("a", 40)]
    assert plan.single == plan.chosen and plan.speedup_over_single == 1.0 and not plan.fragile


def test_a_faster_device_too_small_for_the_model_takes_the_layers_it_can_hold():
    # b is three times faster per layer but has room for only part of the model.
    devices = [DeviceFacts("a", 64 * GB, ms_per_layer=3.0), DeviceFacts("b", 12 * GB, ms_per_layer=1.0)]
    plan = plan_line(model(), devices, FAST_LINK, coordinator="a")
    assert plan.single.stages[0].device == "a"  # only a can hold it whole
    on_b = dict(shape(plan))["b"]
    assert on_b == 19  # 0.9 x 12 GB, less the token table, at 0.5 GB a layer plus what each layer remembers
    assert plan.speedup_over_single > 1.3
    assert plan.considered > 20


def test_a_slow_link_keeps_the_model_whole():
    devices = [DeviceFacts("a", 64 * GB, ms_per_layer=3.0), DeviceFacts("b", 12 * GB, ms_per_layer=1.0)]
    plan = plan_line(model(), devices, SLOW_LINK, coordinator="a")
    assert shape(plan) == [("a", 40)]


def test_a_small_predicted_gain_is_not_worth_cutting_for():
    devices = [DeviceFacts("a", 64 * GB, ms_per_layer=1.00), DeviceFacts("b", 12 * GB, ms_per_layer=0.90)]
    plan = plan_line(model(), devices, FAST_LINK, coordinator="a")
    assert shape(plan) == [("a", 40)]  # about 4% faster when cut: under the margin
    eager = plan_line(model(), devices, FAST_LINK, coordinator="a", min_gain=0.0)
    assert len(eager.chosen.stages) == 2


def test_when_no_device_holds_the_model_the_slower_one_gets_as_few_layers_as_possible():
    devices = [DeviceFacts("a", 16 * GB, ms_per_layer=1.0), DeviceFacts("b", 16 * GB, ms_per_layer=5.0)]
    plan = plan_line(model(), devices, FAST_LINK, coordinator="a")
    assert plan.single is None and plan.speedup_over_single is None
    counts = dict(shape(plan))
    assert counts["a"] + counts["b"] == 40 and counts["a"] == 26  # all that fits on the faster one


def test_a_shared_token_table_is_needed_at_both_ends_of_a_cut():
    # 20 layers of 0.5 GB and a 4 GB table. Each device has 9.5 GB usable: with
    # the table at both ends a half needs at least 9 GB, so only 10 + 10 fits.
    devices = [DeviceFacts("a", 9.5 * GB / 0.9, 1.0), DeviceFacts("b", 9.5 * GB / 0.9, 1.0)]
    tied = model(layers=20, table_gb=4.0)
    assert sorted(dict(shape(plan_line(tied, devices, FAST_LINK, "a"))).values()) == [10, 10]
    # If the table were needed at one end only, the other end could take more layers.
    untied = ModelFacts("m", 20, tied.layer_bytes, tied.table_bytes, 0, False, tied.state_bytes, tied.hidden_bytes)
    plan = plan_line(untied, devices, {frozenset(("a", "b")): Link(10.0, 0.2)}, "a")
    assert max(dict(shape(plan)).values()) > 10


def test_more_jobs_at_once_need_more_memory_for_what_they_remember():
    devices = [DeviceFacts("a", 16 * GB, 1.0), DeviceFacts("b", 64 * GB, 5.0)]
    heavy = ModelFacts("m", 40, int(0.5 * GB), GB, 0, True, state_bytes=50_000, hidden_bytes=8192)
    alone = dict(shape(plan_line(heavy, devices, FAST_LINK, "a", concurrency=1)))
    four = dict(shape(plan_line(heavy, devices, FAST_LINK, "a", concurrency=4)))
    assert four["a"] < alone["a"]
    assert plan_line(heavy, devices, FAST_LINK, "a", concurrency=4).table["a"][0].max_concurrency == 4


def test_it_matters_where_the_request_is_driven_from():
    devices = [DeviceFacts("a", 16 * GB, 1.0), DeviceFacts("b", 16 * GB, 1.0), DeviceFacts("c", 64 * GB, 9.0)]
    links = {
        frozenset(("a", "b")): Link(10.0, 0.2),
        frozenset(("a", "c")): Link(10.0, 0.2),
        frozenset(("b", "c")): Link(10.0, 0.2),
    }
    here = plan_line(model(), devices, links, coordinator="a", min_gain=0.0)
    elsewhere = plan_line(model(), devices, links, coordinator="c", min_gain=0.0)
    assert {s.device for s in here.chosen.stages} == {"a", "b"}
    assert elsewhere.chosen.ms_per_token > here.chosen.ms_per_token  # two more trips per token


def test_a_choice_that_timing_error_could_flip_is_marked_fragile():
    devices = [DeviceFacts("a", 64 * GB, ms_per_layer=1.00), DeviceFacts("b", 12 * GB, ms_per_layer=0.70)]
    plan = plan_line(model(), devices, FAST_LINK, coordinator="a")
    assert plan.fragile  # b a fifth faster and a a fifth slower than measured would change the answer
    clear = [DeviceFacts("a", 64 * GB, 1.0), DeviceFacts("b", 64 * GB, 9.0)]
    assert not plan_line(model(), clear, FAST_LINK, coordinator="a").fragile


def test_a_model_no_combination_can_hold_is_refused():
    devices = [DeviceFacts("a", 4 * GB, 1.0), DeviceFacts("b", 4 * GB, 1.0)]
    with pytest.raises(NoPlacement) as refused:
        plan_line(model(), devices, FAST_LINK, coordinator="a")
    said = str(refused.value)  # why, in numbers: what the whole would take on each, against its room
    assert "a: whole, " in said and "b: whole, " in said and "against 90% of 3.73 GiB free" in said
    assert "remembered for 1 at once at 2048 positions" in said


def test_the_table_it_writes_is_one_the_devices_accept_and_can_run():
    """Plan a four-layer model over two devices, give each device its rows,
    and write through the resulting line: same text as one device."""
    small = ModelFacts("m", 4, layer_bytes=10, table_bytes=0, head_bytes=0, tied=True, state_bytes=0, hidden_bytes=8)
    facts = [DeviceFacts("a", 25 / 0.9, 1.0), DeviceFacts("b", 25 / 0.9, 2.0)]
    plan = plan_line(small, facts, FAST_LINK, coordinator="a")
    assert shape(plan) == [("a", 2), ("b", 2)] or shape(plan) == [("b", 2), ("a", 2)]
    agents = {}
    for name in ("a", "b", "z"):
        agents[name] = DeviceAgent(name, FakeEngine(), 1000)
    for name, rows in plan.table.items():
        agents[name].assign(rows)
    from fjotur.contract import Slot

    agents["z"].assign([Slot("0", 1, None, frozenset({ChunkRef("m")}))])
    line = [(agents[name], ref) for name, ref in line_of(plan)]
    assert list(generate(line, "job", [5, 6, 7], 8)) == list(generate([(agents["z"], ChunkRef("m"))], "ref", [5, 6, 7], 8))


# -- around the line: seats, and devices that help

THREE = {frozenset(pair): Link(gbps=10.0, round_trip_ms=0.2) for pair in (("a", "b"), ("a", "c"), ("b", "c"))}


def test_devices_the_line_does_not_use_help_if_they_can_hold_the_whole_model():
    facts = [DeviceFacts("a", 64 * GB, 1.0), DeviceFacts("b", 32 * GB, 3.0), DeviceFacts("c", 12 * GB, 0.5)]
    serving = plan_serving(model(), facts, THREE, coordinator="a", min_gain=0.99)  # 21 GB of weights; never worth cutting
    assert shape(serving.plan) == [("a", 40)]
    assert serving.helpers == {"b": 1}  # c is the fastest but cannot hold the model
    assert serving.helper_slower == {"b": pytest.approx(3.0)}  # and how much longer b takes a token than the main line: a rule may hold it back by that
    assert set(serving.table) == {"a", "b"}
    whole = ChunkRef("m")
    assert all(rows[0].chunks == frozenset({whole}) for rows in serving.table.values())


def test_a_line_cut_over_every_device_that_can_take_part_leaves_nobody_to_help():
    facts = [DeviceFacts("a", 16 * GB, 1.0), DeviceFacts("b", 16 * GB, 1.0)]
    serving = plan_serving(model(), facts, FAST_LINK, coordinator="a")
    assert len(serving.plan.chosen.stages) == 2 and serving.helpers == {}
    assert not any(slot.batch for rows in serving.table.values() for slot in rows)


def test_seats_are_what_was_asked_for_and_only_a_whole_model_with_several_seats_batches():
    facts = [DeviceFacts("a", 64 * GB, 1.0), DeviceFacts("b", 64 * GB, 3.0)]
    serving = plan_serving(model(), facts, FAST_LINK, coordinator="a", main_seats=4, batch=True, min_gain=0.99)
    main, helper = serving.table["a"][0], serving.table["b"][0]
    assert (serving.main_seats, main.max_concurrency, main.batch) == (4, 4, True)
    assert (serving.helpers, helper.max_concurrency, helper.batch) == ({"b": 1}, 1, False)
    apart = plan_serving(model(), facts, FAST_LINK, coordinator="a", main_seats=4, min_gain=0.99)
    # Four seats that keep their jobs apart: four slots of one seat on the same chunk, so the jobs compute side by side.
    assert [(slot.max_concurrency, slot.batch) for slot in apart.table["a"]] == [(1, False)] * 4
    assert len({slot.name for slot in apart.table["a"]}) == 4 and len({slot.chunks for slot in apart.table["a"]}) == 1
    assert apart.main_seats == 4


def test_more_seats_need_more_memory_so_a_helper_can_drop_out():
    tight = [DeviceFacts("a", 64 * GB, 1.0), DeviceFacts("b", 24 * GB, 3.0)]
    one = plan_serving(model(), tight, FAST_LINK, coordinator="a", min_gain=0.99)
    many = plan_serving(model(), tight, FAST_LINK, coordinator="a", helper_seats=4, min_gain=0.99, context_tokens=4096)
    assert one.helpers == {"b": 1} and many.helpers == {}


# -- many devices: the devices of a line are chosen first, and only lines over those are weighed

def some_devices(count, seed=3):
    import random

    rng = random.Random(seed)
    devices = [DeviceFacts(f"d{i}", int(rng.uniform(4, 12) * GB), ms_per_layer=rng.uniform(0.5, 6.0), ms_per_pass=rng.uniform(0.0, 2.0),
                           ms_to_score=rng.uniform(0.0, 1.0)) for i in range(count)]
    places = [*(d.name for d in devices), "front"]
    links = {frozenset((a, b)): Link(1.0, 6.0) for i, a in enumerate(places) for b in places[i + 1:]}  # every way leads through one place
    return devices, links


def test_choosing_the_devices_first_finds_the_line_that_weighing_every_way_finds():
    devices, links = some_devices(6)
    big = model(layers=16, layer_gb=1.4, table_gb=0.5)  # about 23 GB over devices of 4 to 12 GB
    every = plan_line(big, devices, links, coordinator="front", most_devices=4)
    chosen_first = plan_line(big, devices, links, coordinator="front", most_devices=4, narrow_above=0)
    assert len(every.chosen.stages) >= 3 and not every.narrowed and set(chosen_first.narrowed) == {1, 2, 3, 4}
    assert chosen_first.chosen.ms_per_token == pytest.approx(every.chosen.ms_per_token)
    assert chosen_first.considered < every.considered / 10  # with far fewer layouts weighed
    # Below the bound nothing is narrowed and the result is the same object of thought as before.
    assert plan_line(big, devices, links, coordinator="front", most_devices=4, narrow_above=10**9) == every


def test_two_hundred_devices_are_laid_out_in_a_moment_and_no_device_twice():
    import time

    devices, links = some_devices(200, seed=1)
    devices = [DeviceFacts(d.name, 12 * GB + d.free_bytes % (2 * GB), d.ms_per_layer, d.ms_per_pass, d.ms_to_score) for d in devices]
    big = model(layers=48, layer_gb=9.5 * 6 / 48, table_gb=0.5)  # needs six of them
    began = time.perf_counter()
    plan = plan_line(big, devices, links, coordinator="front", most_devices=7, narrow_above=300_000, cut_every=4)
    assert time.perf_counter() - began < 20
    used = [stage.device for stage in plan.chosen.stages]
    assert len(used) == len(set(used)) >= 6 and sum(stage.layers for stage in plan.chosen.stages) == 48
    assert 6 in plan.narrowed
    # The fastest devices are the ones a line is laid over.
    fastest = sorted(devices, key=lambda d: d.ms_per_layer)[:12]
    assert len(set(used) & {d.name for d in fastest}) >= 5


def test_what_layers_that_keep_a_matrix_remember_is_counted_once_a_job_however_long_its_text():
    from fjotur.place import Stage, _needs

    looking = ModelFacts("m", 8, layer_bytes=100, table_bytes=0, head_bytes=0, tied=True, state_bytes=2, hidden_bytes=8)
    keeping = ModelFacts("m", 8, layer_bytes=100, table_bytes=0, head_bytes=0, tied=True, state_bytes=1, hidden_bytes=8, job_bytes=500)
    stage = Stage("d", 2, 6)  # four layers, neither end of the model
    assert _needs(looking, stage, 1000, 3) == 4 * 100 + 4 * 2 * 1000 * 3
    assert _needs(keeping, stage, 1000, 3) == 4 * 100 + 4 * (1 * 1000 + 500) * 3
    assert _needs(keeping, stage, 10, 3) - _needs(keeping, stage, 0, 3) == 4 * 10 * 3  # longer text: only the layers that look back grow


def test_what_a_job_holds_is_counted_by_the_layers_a_stage_has_where_the_device_tells_it():
    """Every fourth layer remembers every position, the others a matrix: by the average a stage of the later layers,
    with more than its share of the layers that grow, was counted short (65 MiB, for one job at 65,536 positions on a
    card). The device's own figure, for the shortest length it tells that is no shorter, is what counts."""
    from fjotur.place import Stage, _needs

    def row(length):
        return tuple(length * 8 if n % 4 == 3 else 300 for n in range(8))  # layers 3 and 7 keep every position

    average = ModelFacts("m", 8, layer_bytes=100, table_bytes=0, head_bytes=0, tied=True, state_bytes=2, hidden_bytes=8,
                         job_bytes=225)
    told = dataclasses.replace(average, holds_by_layer=((1024, row(1024)), (2048, row(2048))))
    late, early = Stage("d", 3, 8), Stage("d", 0, 3)  # the late stage has both layers that grow; the early one none
    assert _needs(told, late, 2048, 3) == 5 * 100 + (3 * 300 + 2 * 2048 * 8) * 3
    assert _needs(average, late, 2048, 3) == 5 * 100 + 5 * (2 * 2048 + 225) * 3  # each layer at the model's average
    assert _needs(told, late, 2048, 3) > _needs(average, late, 2048, 3) and _needs(told, early, 2048, 3) < _needs(average, early, 2048, 3)
    assert _needs(told, early, 2048, 3) == 3 * 100 + 3 * 300 * 3
    assert _needs(told, late, 1500, 3) == _needs(told, late, 2048, 3)  # between two lengths: at the longer, never short
    assert _needs(told, late, 1024, 1) == 5 * 100 + 3 * 300 + 2 * 1024 * 8
    assert _needs(told, late, 4096, 3) == _needs(average, late, 4096, 3)  # longer than it tells: the averages, as before
    # A device that holds the last five layers by the average holds fewer once it is counted by what they hold.
    devices = [DeviceFacts("a", 64 * GB, ms_per_layer=3.0), DeviceFacts("b", _needs(average, late, 2048, 1), ms_per_layer=1.0)]
    assert shape(plan_line(average, devices, FAST_LINK, coordinator="a", context_tokens=2048, headroom=1.0))[-1] == ("b", 5)
    assert shape(plan_line(told, devices, FAST_LINK, coordinator="a", context_tokens=2048, headroom=1.0))[-1][1] < 5


def test_every_row_says_the_context_its_seats_were_planned_for_as_how_long_a_job_there_may_grow():
    facts = [DeviceFacts("a", 64 * GB, 1.0), DeviceFacts("b", 64 * GB, 3.0)]
    serving = plan_serving(model(), facts, FAST_LINK, coordinator="a", main_seats=2, context_tokens=8192, min_gain=0.99)
    rows = [row for rows in serving.table.values() for row in rows]
    assert rows and {row.room for row in rows} == {8192}
    assert {row.room for rows in serving.plan.table.values() for row in rows} == {8192}


def test_a_model_that_reads_a_table_by_its_tokens_begins_on_a_device_that_computes_that_step():
    """The layers up to and with the one before the table step go on the first stage, and only on a device whose
    engine computes the step: a card that does not may hold the rest, however fast it is, but not the start."""
    from dataclasses import replace

    tabled = replace(model(), table_before=1)
    devices = [DeviceFacts("a", 64 * GB, ms_per_layer=3.0, model=replace(tabled, computes_table=True)),
               DeviceFacts("b", 64 * GB, ms_per_layer=1.0, model=tabled)]  # b: faster, a card's core
    plan = plan_line(tabled, devices, FAST_LINK, coordinator="a")
    first = plan.chosen.stages[0]
    assert first.device == "a" and first.last_layer >= 2  # layers 0 and 1, at least, where the step is computed
    assert all(stage.device == "a" or stage.first_layer >= 2 for stage in plan.chosen.stages)
    assert shape(plan)[-1][0] == "b"  # the card still takes what it can: the layers after
    with pytest.raises(NoPlacement, match="cannot begin on any of these devices.*computes that step.*\\(b\\)"):
        plan_line(tabled, [DeviceFacts("b", 64 * GB, ms_per_layer=1.0, model=tabled)], FAST_LINK, coordinator="b")
    small = DeviceFacts("a", 1 * GB, ms_per_layer=3.0, model=replace(tabled, computes_table=True))  # it could begin, but holds too little
    with pytest.raises(NoPlacement, match="however it is cut.*only a can begin the line"):
        plan_line(tabled, [small, DeviceFacts("b", 64 * GB, ms_per_layer=1.0, model=tabled)], FAST_LINK, coordinator="b")
    assert shape(plan_line(model(), [DeviceFacts("b", 64 * GB, ms_per_layer=1.0)], FAST_LINK, coordinator="b")) == [("b", 40)]


def test_a_card_that_says_what_it_holds_is_filled_to_that_and_the_headroom_is_left_only_on_what_is_lent():
    # A card that kept back for its passes already says 7.3 GiB; its owner lends 11. Each layer takes 0.4 GiB.
    small = model(layers=40, layer_gb=0.4, table_gb=0.0)
    mac = DeviceFacts("b", 64 * GB, 3.0)

    def on_card(card):
        plan = plan_line(small, [card, mac], FAST_LINK, "b", context_tokens=0)
        return sum(s.layers for s in plan.chosen.stages if s.device == "a")

    assert on_card(DeviceFacts("a", 11 * GB, 1.0, holds_bytes=int(7.3 * GB))) == 18  # 7.3 // 0.4, not 0.9 of it
    assert on_card(DeviceFacts("a", int(7.3 * GB), 1.0)) == 16  # the same figure lent by the owner: a tenth is left
    assert on_card(DeviceFacts("a", 6 * GB, 1.0, holds_bytes=int(7.3 * GB))) == 13  # the owner lends less: 0.9 of that


def test_layers_of_different_sizes_are_counted_each_at_its_own():
    """A mixture of experts whose first layers are larger: counted at the average, the device that takes the early
    layers is promised room it does not have (a Mac was found 0.16 GiB short so)."""
    import dataclasses

    sizes = (2 * GB,) * 5 + (GB // 2,) * 5
    even = ModelFacts("m", 10, layer_bytes=sum(sizes) // 10, table_bytes=GB, head_bytes=0, tied=False, state_bytes=0,
                      hidden_bytes=8192)
    devices = [DeviceFacts("a", int(12.5 * GB), ms_per_layer=1.0), DeviceFacts("b", 3 * GB, ms_per_layer=1.0)]
    assert shape(plan_line(dataclasses.replace(even, layer_sizes=sizes), devices, FAST_LINK, coordinator="a")) == [("a", 5), ("b", 5)]
    assert shape(plan_line(even, devices, FAST_LINK, coordinator="a")) == [("a", 8), ("b", 2)]  # 15 GB on a, at the average 11


def test_what_would_make_a_model_fit_is_worked_out_by_the_placement_itself():
    from fjotur.place import ANOTHER, missing_room

    def fits(devices, links):
        try:
            plan_line(model(), devices, links, coordinator="a")
        except NoPlacement:
            return False
        return True

    # 21 GB of model (a shared table at both ends of a cut); a lends 10, b is a card that says it holds 8 of 12 lent.
    devices = [DeviceFacts("a", 10 * GB, ms_per_layer=1.0), DeviceFacts("b", 12 * GB, ms_per_layer=2.0, holds_bytes=8 * GB)]
    assert not fits(devices, FAST_LINK)
    said = missing_room(devices, FAST_LINK, fits, step=10**6)
    assert list(said["lend_more"]) == ["a"]  # b is held back by what it says it holds: lending more changes nothing
    more = said["lend_more"]["a"]
    a_with = lambda extra: [DeviceFacts("a", 10 * GB + extra, ms_per_layer=1.0), devices[1]]  # noqa: E731
    assert fits(a_with(more), FAST_LINK) and not fits(a_with(more - 10**6), FAST_LINK)  # the least, to a step
    assert shape(plan_line(model(), a_with(more), FAST_LINK, coordinator="a")) == [("a", 27), ("b", 13)]  # b's 8 hold 13 and the table
    another = said["another_machine"]  # as slow as b, reached as b is
    assert another > 0 and ANOTHER not in FAST_LINK.__repr__()


def test_the_jobs_a_main_line_keeps_for_the_next_turn_take_memory_as_its_seats_do_without_being_seats():
    # 21 GB of weights and 1.34 GB a job at 8,192 positions: 27.5 GB free (90% usable) holds two jobs, not four.
    alone = [DeviceFacts("a", int(27.5 * GB), ms_per_layer=1.0)]
    assert plan_serving(model(), alone, {}, coordinator="a", main_seats=2, context_tokens=8192).main_seats == 2
    with pytest.raises(NoPlacement, match="2 at once and 2 kept"):
        plan_serving(model(), alone, {}, coordinator="a", main_seats=2, kept=2, context_tokens=8192)
    # With a second device the line is cut so that both hold their share of the four; it still writes two at once.
    both = [*alone, DeviceFacts("b", int(27.5 * GB), ms_per_layer=1.0)]
    serving = plan_serving(model(), both, FAST_LINK, coordinator="a", main_seats=2, kept=2, context_tokens=8192)
    assert len(serving.plan.chosen.stages) == 2 and serving.main_seats == 2
    assert {row.max_concurrency for rows in serving.plan.table.values() for row in rows} == {2}


def test_a_device_slower_after_waiting_is_counted_so_where_it_waits_for_the_rest_of_the_line():
    # The same pair that cuts above (b faster but small); b's passes come 6 times slower after 40 ms idle, as a card's do
    # whose driver lowers its clocks (docs/card-clocks.md). On the cut b waits about 60 ms for a each token: no gain.
    fast_while_busy = DeviceFacts("b", 12 * GB, ms_per_layer=1.0)
    slows_down = DeviceFacts("b", 12 * GB, ms_per_layer=1.0, after_wait=((20.0, 1.0), (40.0, 6.0)))
    a = DeviceFacts("a", 64 * GB, ms_per_layer=3.0)
    assert dict(shape(plan_line(model(), [a, fast_while_busy], FAST_LINK, coordinator="a"))).get("b")
    assert shape(plan_line(model(), [a, slows_down], FAST_LINK, coordinator="a")) == [("a", 40)]


def test_how_much_slower_after_a_wait_runs_straight_between_the_points_measured():
    device = DeviceFacts("b", GB, ms_per_layer=1.0, after_wait=((20.0, 1.0), (40.0, 2.0), (60.0, 6.0)))
    assert device.slower_after(0.0) == 1.0 and device.slower_after(10.0) == 1.0
    assert device.slower_after(30.0) == pytest.approx(1.5) and device.slower_after(50.0) == pytest.approx(4.0)
    assert device.slower_after(500.0) == 6.0
    assert DeviceFacts("c", GB, ms_per_layer=1.0).slower_after(500.0) == 1.0


def test_a_long_prompt_is_read_sooner_split_evenly_though_writing_wants_the_layers_on_the_faster_writer():
    # As on 2026-12-17: the Mac mini writes faster a layer than the card and reads about as fast, and it has room for
    # more than half the layers. Weighed by writing, the card gets what the mini has no room for; weighed by a long
    # prompt read in overlapping pieces, the layers are split about evenly.
    devices = [DeviceFacts("a", 18 * GB, ms_per_layer=0.6, read_ms_per_position=0.30),
               DeviceFacts("b", 12 * GB, ms_per_layer=1.0, read_ms_per_position=0.27)]
    by_writing = plan_line(model(layer_gb=0.4), devices, FAST_LINK, coordinator="a")
    by_reading = plan_line(model(layer_gb=0.4), devices, FAST_LINK, coordinator="a",
                           weigh=Request(prompt=65536, written=1024))
    assert shape(by_writing)[0][0] == "a" and shape(by_writing)[0][1] > 30
    a_layers = dict(shape(by_reading))["a"]
    assert 18 <= a_layers <= 22
    assert by_reading.chosen.ms_per_token > by_writing.chosen.ms_per_token  # writing pays for it


def test_reading_is_left_out_of_every_layout_where_a_device_has_not_measured_it():
    devices = [DeviceFacts("a", 18 * GB, ms_per_layer=0.6, read_ms_per_position=0.30),
               DeviceFacts("b", 9 * GB, ms_per_layer=1.0)]
    plain = plan_line(model(layer_gb=0.4), devices, FAST_LINK, coordinator="a")
    weighed = plan_line(model(layer_gb=0.4), devices, FAST_LINK, coordinator="a", weigh=Request(prompt=65536, written=1024))
    assert shape(weighed) == shape(plain)
    assert weighed.chosen.weighed == pytest.approx(1024 * weighed.chosen.ms_per_token)


def test_pieces_read_down_a_line_take_the_first_through_every_stage_then_one_every_slowest_stage():
    request = Request(prompt=4096, written=0, piece=512)  # 8 pieces
    assert request.reading_ms([10.0, 1.0, 30.0]) == pytest.approx(41.0 + 7 * 30.0)
    assert Request(prompt=0, written=5).reading_ms([10.0]) == 0.0
    assert Request(prompt=513, written=0).reading_ms([10.0]) == pytest.approx(20.0)


def test_without_a_weighing_every_plan_is_chosen_by_writing_as_before():
    devices = [DeviceFacts("a", 18 * GB, ms_per_layer=0.6, read_ms_per_position=0.30),
               DeviceFacts("b", 9 * GB, ms_per_layer=1.0, read_ms_per_position=0.27)]
    plan = plan_line(model(layer_gb=0.4), devices, FAST_LINK, coordinator="a")
    assert plan.chosen.weighed is None and plan.chosen.cost == plan.chosen.ms_per_token


def test_whether_to_cut_at_all_is_weighed_by_the_request_too_a_short_prompt_by_writing_a_long_one_by_reading():
    # The faster writer holds the whole model. For a short prompt it stays whole there; for a long one the model is
    # cut over both, which read it at once.
    devices = [DeviceFacts("a", 40 * GB, ms_per_layer=0.6, read_ms_per_position=0.30),
               DeviceFacts("b", 12 * GB, ms_per_layer=1.0, read_ms_per_position=0.27)]
    short = plan_line(model(layer_gb=0.4), devices, FAST_LINK, coordinator="a", weigh=Request(prompt=1024, written=500))
    long = plan_line(model(layer_gb=0.4), devices, FAST_LINK, coordinator="a", weigh=Request(prompt=65536, written=500))
    assert shape(short) == [("a", 40)]
    assert len(shape(long)) == 2 and long.chosen.cost < long.single.cost


def several_with_cards(rng):
    """One to three computers, some with a card, and a model for them: made up, the same on every run."""
    names = [name for box in "abc"[:rng.choice((1, 2, 2, 3))] for name in (f"{box}.cpu", f"{box}.card")[:rng.choice((1, 2))]]
    layers = rng.choice((4, 9, 16)) if len(names) < 5 else 9
    whole = ModelFacts("m", layers, 100, table_bytes=rng.choice((0, 60)), head_bytes=20, tied=rng.random() < 0.5, state_bytes=0,
                       hidden_bytes=1000, job_bytes=rng.choice((0, 5)), table_before=rng.choice((None, None, 1)),
                       layer_sizes=tuple(rng.randint(90, 110) for _ in range(layers)))
    devices = [DeviceFacts(name, int(layers * 100 * rng.uniform(0.2, 1.4)), ms_per_layer=rng.choice((1.0, 2.0, 3.5)), ms_per_pass=0.25,
                           model=dataclasses.replace(whole, computes_table=name.endswith("cpu")), read_ms_per_position=0.125,
                           after_wait=rng.choice(((), ((8.0, 1.25), (64.0, 1.5))))) for name in names]
    ends = [*names, "front"]
    links = {frozenset((a, b)): Link(gbps=rng.choice((1.0, 8.0)), round_trip_ms=rng.choice((0.25, 4.0))) for a in ends for b in ends if a < b}
    return whole, devices, links, dict(context_tokens=2048, kept=rng.choice((0, 2)), most_devices=rng.choice((None, 2, 3)), cut_every=rng.choice((1, 1, 2)),
                                       narrow_above=rng.choice((None, 500)), weigh=rng.choice((None, Request(prompt=1024, written=100))))


def test_what_is_chosen_is_what_weighing_every_line_by_itself_chose():
    """All that is said of 400 made-up pools (the lines, their times to the last digit, how sure, how many were weighed),
    as a hash of what the search said when it still worked every line out from the start."""
    rng, said, cut = random.Random(5), hashlib.sha256(), 0
    for _ in range(400):
        whole, devices, links, options = several_with_cards(rng)
        try:
            plan = plan_line(whole, devices, links, "front", **options)
            cut += len(plan.chosen.stages) > 1
            said.update(repr((plan.chosen, plan.single, plan.fragile, plan.considered, plan.narrowed)).encode())
        except NoPlacement as error:
            said.update(str(error).encode())
    assert cut > 100 and said.hexdigest() == "971ebb4aa299331af410a7572f26f5e14e2a9ac8a4d295d844c60bde897ead18"


def many(count, room, layers=40, **more):
    whole = ModelFacts("m", layers, 1000, table_bytes=0, head_bytes=0, tied=False, state_bytes=0, hidden_bytes=1000)
    devices = [DeviceFacts(f"d{n}", int(room * 1000 / 0.9) + 1, ms_per_layer=1.0 + n % 3 + n / 1000, read_ms_per_position=0.1, **more) for n in range(count)]
    link = Link(gbps=1.0, round_trip_ms=1.0)
    return whole, devices, {frozenset((a, b)): link for a in [d.name for d in devices] + ["front"] for b in [d.name for d in devices] if a != b}


@pytest.mark.parametrize("count, room, cut_every, more", [
    (8, 7, 3, {"after_wait": ((5.0, 1.1), (50.0, 1.5))}), (12, 5, 3, {}), (12, 5, 1, {}), (200, 2, 3, {}), (200, 0.5, 3, {})])
def test_however_many_devices_join_the_search_ends(monkeypatch, count, room, cut_every, more):
    taken = []

    class Counted(place._Steps):
        def __init__(self, most):
            super().__init__(most)
            taken.append(0)

        def take(self, steps=1):
            taken[-1] += 1  # (each time it is asked: a step, or what follows one)
            super().take(steps)

    monkeypatch.setattr(place, "_Steps", Counted)
    monkeypatch.setattr(place, "MOST_LOOKED", 30_000)
    whole, devices, links = many(count, room, **more)
    try:
        plan_line(whole, devices, links, "front", cut_every=cut_every, narrow_above=300_000, weigh=Request(prompt=4096, written=500))
    except NoPlacement:
        assert room * count < whole.layers + count * cut_every  # (nearly as much as all of them hold)
    assert len(taken) <= 3 and max(taken) <= 2 * 30_000 + 1


def test_a_search_that_ends_before_it_found_a_line_still_finds_one_that_fits(monkeypatch):
    whole, devices, links = many(6, 9, layers=40)
    assert len(plan_line(whole, devices, links, "front").chosen.stages) == 5
    monkeypatch.setattr(place, "MOST_LOOKED", 2_000)  # spent on lines over two devices and three, of which none fits
    chosen = plan_line(whole, devices, links, "front").chosen
    assert len(chosen.stages) == 5 and chosen.stages[0].first_layer == 0 and chosen.stages[-1].last_layer == 40
    assert all(here.last_layer == there.first_layer for here, there in zip(chosen.stages, chosen.stages[1:]))
    assert all(stage.layers <= 9 for stage in chosen.stages)


def test_what_would_make_a_model_fit_is_worked_out_when_it_is_asked_and_once():
    asked = []
    error = NoPlacement("no room", missing=lambda: asked.append(1) or {"lend_more": {"a": 5}})
    assert str(error) == "no room" and not asked
    assert error.missing == error.missing == {"lend_more": {"a": 5}} and asked == [1]
    assert NoPlacement("no room").missing is None
