"""The capability description: kept, written to text and read back, and used to make a placement."""

import pytest
from fake_engine import FakeEngine

from fjotur.agent import DeviceAgent
from fjotur.assemble import NotAssembled, open_queue, plan_from
from fjotur.capability import Capabilities, Source, Timing, UnknownFormat, dumps, loads
from fjotur.contract import ChunkRef, Part, Slot
from fjotur.dispatch import GuessCosts, GuessForBatch, HelpTheWaiting
from fjotur.measure import survey
from fjotur.place import Concurrency, Link, ModelFacts, NoPlacement
from fjotur.tolerance import Profile

WHOLE, SMALL = ChunkRef("m"), ChunkRef("small")
MODEL = ModelFacts("m", 4, layer_bytes=10, table_bytes=0, head_bytes=0, tied=True, state_bytes=0, hidden_bytes=8)
GUESSER = ModelFacts("small", 2, layer_bytes=5, table_bytes=0, head_bytes=0, tied=True, state_bytes=0, hidden_bytes=8)
MEASURED = Source("2026-11-25 20:00", steady=True)
BATCHED = Concurrency(True, {1: 10.0, 2: 10.6, 4: 14.9, 8: 27.0}, "a", WHOLE)
APART = Concurrency(False, {1: 10.0, 2: 19.0, 4: 38.0, 8: 77.0}, "a", WHOLE)


def described():
    cap = Capabilities()
    cap.put_timing("a", MODEL, Timing(1.0, 0.3, 0.1), MEASURED)
    cap.put_timing("b", MODEL, Timing(3.0, 0.3, 0.1), Source("2026-11-25 20:05", steady=False))
    cap.put_timing("a", GUESSER, Timing(0.2), MEASURED)
    for device in "ab":
        cap.put_profile(device, MODEL, Profile("fake", "exact"), MEASURED)
    cap.put_curve(BATCHED, MEASURED)
    cap.put_curve(APART, MEASURED)
    cap.put_link("a", "b", Link(10.0, 0.2), Source("2026-11-25", given=True))
    cap.put_guess("a", WHOLE, SMALL, GuessCosts(40.0, {2: 50.0, 4: 72.0}, 6.0, 0.65), Source("2026-11-25 21:00"))
    return cap


def devices():
    return {name: DeviceAgent(name, FakeEngine(), 1000) for name in "ab"}


def test_a_description_written_to_text_reads_back_the_same_and_always_gives_the_same_text():
    cap = described()
    text = dumps(cap)
    again = loads(text)
    assert again == cap and dumps(again) == text
    assert again.curves[("a", WHOLE, True)][0].share_of_alone(4) == pytest.approx(10.0 / 14.9)
    assert "Users" not in text and "busiest" not in text


def test_why_a_device_s_reading_was_not_timed_is_kept_with_its_timing_and_one_from_before_reads_as_not_said():
    """A device whose reading was not timed is weighed by writing alone, and every layout with it: why it was not
    is kept with the timing, so that it can still be said after the front has started again."""
    from dataclasses import replace

    cap = described()
    key = next(iter(cap.timings))
    timing, source = cap.timings[key]
    cap.timings[key] = (replace(timing, read_ms_per_position=None, read_ms_per_pass=0.0, read_not_timed="no room to read so many at once"), source)
    again = loads(dumps(cap))
    assert again == cap and again.timings[key][0].read_not_timed == "no room to read so many at once"
    assert '"read_not_timed"' not in dumps(described())  # said only where there is something to say
    from fjotur.pace import scaled  # a device taken as slower for a while keeps what was said of its reading

    assert scaled(cap, {key[0]: 2.0}).timings[key][0] == replace(cap.timings[key][0], ms_per_layer=timing.ms_per_layer * 2,
                                                                 ms_to_score=timing.ms_to_score * 2)
    assert loads(dumps(described())).timings[key][0].read_not_timed is None


def test_text_of_another_format_is_refused_not_guessed_at():
    old = '{"format": 2, "models": [], "timings": [], "curves": [], "links": [], "guesses": []}'  # no numerics
    for text in (old, '{"format": 4, "models": []}', '{"models": []}', "[]", '{"format": 3}', "not json"):
        with pytest.raises(UnknownFormat):
            loads(text)


def test_a_curve_that_does_not_say_where_it_was_measured_is_not_kept():
    with pytest.raises(ValueError, match="names neither"):
        Capabilities().put_curve(Concurrency(True, {1: 1.0}), MEASURED)


def test_a_placement_is_made_from_what_is_kept_and_says_what_it_rests_on():
    made = plan_from(described(), WHOLE, devices(), "a", HelpTheWaiting(), batch=True, min_gain=0.99)
    assert made.serving.main_seats == 4 and made.serving.helpers == {"b": 1}  # four seats, unprompted, from the curve
    assert made.serving.table["a"][0].batch and isinstance(made.rule, HelpTheWaiting)
    told = "\n".join(made.rests_on)
    assert "layer timing of b (2026-11-25 20:05; measured on a disturbed machine)" in told
    assert "link between a and b (2026-11-25; given by hand, not measured)" in told
    assert "concurrency curve of a, sharing passes (2026-11-25 20:00)" in told
    assert "seats read off that curve: 4" in told
    # The same description, written out and read back in, gives the same placement.
    again = plan_from(loads(dumps(described())), WHOLE, devices(), "a", HelpTheWaiting(), batch=True, min_gain=0.99)
    assert again.serving == made.serving and again.rests_on == made.rests_on


def test_what_is_missing_is_said_and_the_plain_choice_is_made():
    cap = described()
    del cap.curves[("a", WHOLE, False)]
    made = plan_from(cap, WHOLE, devices(), "a", HelpTheWaiting(), min_gain=0.99)
    assert made.serving.main_seats == 1 and "no concurrency curve for the main line (a slot per job): one seat" in made.rests_on
    given = plan_from(cap, WHOLE, devices(), "a", HelpTheWaiting(), main_seats=2, min_gain=0.99)
    assert given.serving.main_seats == 2 and any("2 seats as given, unchecked" in line for line in given.rests_on)
    # Seats given are checked against the curve when there is one.
    with_curve = described()
    assert plan_from(with_curve, WHOLE, devices(), "a", HelpTheWaiting(), main_seats=2, min_gain=0.99).serving.main_seats == 2
    odd = plan_from(with_curve, WHOLE, devices(), "a", HelpTheWaiting(), main_seats=3, min_gain=0.99)
    assert odd.serving.main_seats == 3 and any("could not be used" in line for line in odd.rests_on)


def test_what_a_placement_cannot_be_made_without_is_an_error():
    cap = described()
    with pytest.raises(NotAssembled, match="none of these devices was timed on other"):
        plan_from(cap, ChunkRef("other"), devices(), "a", HelpTheWaiting())
    del cap.links[frozenset("ab")]
    with pytest.raises(NotAssembled, match="no link between a and b"):
        plan_from(cap, WHOLE, devices(), "a", HelpTheWaiting())
    only_c = {"c": DeviceAgent("c", FakeEngine(), 1000)}
    with pytest.raises(NotAssembled, match="none of these devices was timed"):
        plan_from(described(), WHOLE, only_c, "c", HelpTheWaiting())


def test_guessing_is_set_up_only_with_measured_costs_and_a_placed_guesser():
    made = plan_from(described(), WHOLE, devices(), "a", HelpTheWaiting(), guesser=SMALL, main_seats=1, min_gain=0.99)
    assert isinstance(made.rule, GuessForBatch) and made.rule.guesses == 2 and made.serving.guesser == ("a", SMALL)
    assert any("measured without checking the machine" in line and "guessing for m" in line for line in made.rests_on)
    assert "batch jobs are written with 2 guesses a round" in made.rests_on
    cap = described()
    cap.guesses.clear()
    plain = plan_from(cap, WHOLE, devices(), "a", HelpTheWaiting(), guesser=SMALL, main_seats=1, min_gain=0.99)
    assert isinstance(plain.rule, HelpTheWaiting) and any("no measured costs" in line for line in plain.rests_on)
    # With the seats the curve picks, the guesser has no place (it is only placed beside a single seat).
    crowded = plan_from(described(), WHOLE, devices(), "a", HelpTheWaiting(), guesser=SMALL, batch=True, min_gain=0.99)
    assert isinstance(crowded.rule, HelpTheWaiting) and any("was not placed" in line for line in crowded.rests_on)


def test_a_pass_checks_no_more_guesses_than_the_main_line_takes_back_and_none_where_it_takes_back_none():
    from dataclasses import replace

    def giving_back(**said):
        cap = described()
        # Passes over more guesses cost hardly more and most guesses hold: four a round pays best.
        cap.put_guess("a", WHOLE, SMALL, GuessCosts(40.0, {1: 41.0, 2: 42.0, 4: 44.0}, 1.0, 0.9), Source("2026-11-25 21:00"))
        for key, (facts, source) in list(cap.models.items()):
            if key[1][0] == "m":
                cap.models[key] = (replace(facts, **said), source)
        return cap

    def made(cap):
        return plan_from(cap, WHOLE, devices(), "a", HelpTheWaiting(), guesser=SMALL, main_seats=1, min_gain=0.0)

    assert made(giving_back()).rule.guesses == 4
    assert made(giving_back(takes_back=False, given_back=64)).rule.guesses == 4
    two = giving_back(takes_back=False, given_back=2)
    assert isinstance(made(two).rule, GuessForBatch) and made(two).rule.guesses == 2
    assert made(loads(dumps(two))).rule.guesses == 2  # said when written out and read back in
    plain = made(giving_back(takes_back=False, given_back=0))
    assert isinstance(plain.rule, HelpTheWaiting) and plain.serving.guesser is None
    assert "nothing is guessed: a takes back none of the guesses a pass read, and those that did not hold would have to be" in plain.rests_on
    # Measured before devices said it: a model whose jobs cannot be taken back part of the way gives back none.
    assert isinstance(made(giving_back(takes_back=False)).rule, HelpTheWaiting)


def test_what_devices_measure_of_jobs_at_rest_reaches_the_facts_and_the_queue_keeps_jobs_by_what_it_is_told():
    agents = {name: DeviceAgent(name, FakeEngine(), 10**7) for name in "ab"}  # (room for a prompt worth keeping)
    for agent in agents.values():
        agent._engine.gives_back = agent._engine.rests_back = 3  # as a core whose layers keep their last positions
    cap = Capabilities()
    for agent in agents.values():
        survey(cap, agent, "m", 4, [[5, 6, 7]] * 4, when="2026-12-14 12:00", counts=(1, 2), steady=lambda: True)
    assert {(facts.takes_back, facts.back_at_rest()) for facts, _ in cap.models.values()} == {(False, 3)}
    cap.put_link("a", "b", Link(10.0, 0.2), Source("2026-12-14", given=True))
    made = plan_from(cap, WHOLE, agents, "a", HelpTheWaiting(), main_seats=1, min_gain=0.99, context_tokens=400)
    prompt = [5 + n % 50 for n in range(300)]  # (long enough to be worth keeping)
    for back, kept in ((None, ["one"]), (3, ["one", "one@read"])):
        for agent in agents.values():
            agent._engine.history.clear()
        queue = open_queue(made.serving, agents, made.rule, keep=2, goes_back=back)
        assert len([token for token in queue.submit("one", prompt, 3) if isinstance(token, tuple)]) == 3
        assert sorted({job for agent in agents.values() for _, job in agent._engine.history}) == kept


def test_how_far_a_job_at_rest_goes_back_is_any_number_none_or_what_its_device_said():
    import json
    from dataclasses import replace

    assert MODEL.back_at_rest() is None  # every position's memory is its own
    assert replace(MODEL, takes_back=False).back_at_rest() == 0  # a layer keeps a matrix; or measured before devices said
    assert replace(MODEL, takes_back=False, goes_back=0).back_at_rest() == 0
    assert replace(MODEL, takes_back=False, given_back=64).back_at_rest() == 0  # (what a pass gives back is not it)
    cap = described()
    for key, (facts, source) in list(cap.models.items()):
        if key[1][0] == "m":
            cap.models[key] = (replace(facts, takes_back=False, given_back=64, goes_back=64), source)
    again = loads(dumps(cap))
    assert again == cap and {facts.back_at_rest() for (_, key), (facts, _) in again.models.items() if key[0] == "m"} == {64}
    older = json.loads(dumps(cap))
    assert sum(entry.pop("goes_back", 0) for entry in older["models"]) == 2 * 64  # (said of the model on both devices)
    read = loads(json.dumps(older))
    assert {facts.back_at_rest() for (_, key), (facts, _) in read.models.items() if key[0] == "m"} == {0}


def test_a_survey_writes_what_it_measured_and_the_result_assembles_and_runs():
    agents = devices()
    cap = Capabilities()
    for agent in agents.values():
        survey(cap, agent, "m", 4, [[5, 6, 7]] * 4, when="2026-11-25 22:00", counts=(1, 2), steady=lambda: True)
    assert {device for device, _ in cap.timings} == {"a", "b"} and len(cap.curves) == 4
    assert {profile for profile, _ in cap.profiles.values()} == {Profile("fake", "exact")}  # what each device says of itself
    assert all(source == Source("2026-11-25 22:00", True) for _, source in cap.curves.values())
    assert all(agent.table == () and not agent.live()["running"] for agent in agents.values())
    cap.put_link("a", "b", Link(10.0, 0.2), Source("2026-11-25", given=True))
    made = plan_from(loads(dumps(cap)), WHOLE, agents, "a", HelpTheWaiting(), main_seats=1, min_gain=0.99, context_tokens=8)
    queue = open_queue(made.serving, agents, made.rule)
    reference = DeviceAgent("ref", FakeEngine(), 1000)
    reference.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    assert [t for t, _ in queue.submit("job", [5, 6, 7], 6)] == list(reference.generate("r", WHOLE, "ref", [5, 6, 7], 6))


def test_seats_the_curve_allows_but_memory_does_not_are_stepped_down_and_said():
    # The model takes 40 bytes; each job at once needs 4 layers x 10 bytes of state for 1 token of context.
    remembering = ModelFacts("m", 4, layer_bytes=10, table_bytes=0, head_bytes=0, tied=True, state_bytes=10, hidden_bytes=8)
    cap = Capabilities()
    cap.put_timing("a", remembering, Timing(1.0), MEASURED)
    cap.put_curve(BATCHED, MEASURED)
    tight = {"a": DeviceAgent("a", FakeEngine(), 150)}  # 0.9 x 150 = 135: the model and 2 jobs (120), not 4 (200)
    made = plan_from(cap, WHOLE, tight, "a", HelpTheWaiting(), batch=True, context_tokens=1)
    assert made.serving.main_seats == 2
    assert any("the curve allows more, but they did not fit: 4 seats" in line for line in made.rests_on)
    tiny = {"a": DeviceAgent("a", FakeEngine(), 100)}  # 90: the model and one job (80), not two
    one = plan_from(cap, WHOLE, tiny, "a", HelpTheWaiting(), batch=True, context_tokens=1)
    assert one.serving.main_seats == 1


# -- two devices holding the same model in numbers of different sizes

from dataclasses import replace  # noqa: E402

WIDE = replace(MODEL, layer_bytes=20, hidden_bytes=16)  # the same model in numbers twice as wide


def held_two_ways(narrow_last: bool) -> Capabilities:
    cap = Capabilities()
    order = [("a", WIDE), ("b", MODEL)] if narrow_last else [("b", MODEL), ("a", WIDE)]
    for device, model in order:
        cap.put_timing(device, model, Timing(1.0 if device == "a" else 3.0, 0.3, 0.1), MEASURED)
        cap.put_profile(device, model, Profile("fake", "wide" if model is WIDE else "narrow"), MEASURED)
    cap.put_link("a", "b", Link(10.0, 0.2), Source("2026-11-26", given=True))
    return cap


@pytest.mark.parametrize("narrow_last", [True, False])
def test_each_device_is_fitted_with_the_sizes_it_holds_the_model_at(narrow_last):
    """Device a is the faster one and holds the model twice as large as b
    does. Both have room for the small size only (80 with every layer, 40
    without the headroom to spare for 80). Whichever was measured last, a
    must not be given the whole model, and nothing may be cut between them."""
    cap = held_two_ways(narrow_last)
    agents = {name: DeviceAgent(name, FakeEngine(), 60) for name in "ab"}
    made = plan_from(cap, WHOLE, agents, "a", HelpTheWaiting())
    assert [(s.device, s.layers) for s in made.serving.plan.chosen.stages] == [("b", 4)]
    assert made.serving.helpers == {}
    assert any("different sizes" in line for line in made.rests_on)
    assert loads(dumps(cap)) == cap  # both sizes are kept in the file


def test_no_line_is_cut_between_devices_that_hold_the_model_in_different_sizes():
    from fjotur.place import DeviceFacts, NoPlacement, plan_line

    links = {frozenset("ab"): Link(10.0, 0.2)}
    alike = [DeviceFacts("a", 30, 1.0, model=MODEL), DeviceFacts("b", 30, 1.0, model=MODEL)]
    assert len(plan_line(MODEL, alike, links, "a").chosen.stages) == 2  # neither holds it whole; cut in two
    unlike = [DeviceFacts("a", 60, 1.0, model=WIDE), DeviceFacts("b", 30, 1.0, model=MODEL)]
    with pytest.raises(NoPlacement):
        plan_line(MODEL, unlike, links, "a")


def test_a_layer_timing_that_disagrees_with_measured_writing_is_said():
    # Device a: 0.3 per pass, 4 layers at 1.0, 0.1 to choose: 4.4 ms predicted. Its curve measured 10.0 alone.
    made = plan_from(described(), WHOLE, devices(), "a", HelpTheWaiting(), batch=True, min_gain=0.99)
    said = [line for line in made.rests_on if "predicts" in line]
    assert said == ["layer timing of a predicts 4.40 ms per token written alone; measured 10.00 (-56%); "
                    "beyond what placement allows for"]  # b has no curve, so nothing is said of it


def test_a_guesser_on_another_device_guesses_only_once_the_cost_of_checking_was_measured_on_that_layout():
    from fjotur.dispatch import GuessAheadForBatch

    cap = described()
    cap.guesses.clear()  # nothing measured for guessing beside the main line
    cap.put_timing("b", GUESSER, Timing(0.6), MEASURED)
    placed = plan_from(cap, WHOLE, devices(), "a", HelpTheWaiting(), guesser=SMALL, main_seats=1, min_gain=0.99)
    assert placed.serving.guesser == ("b", SMALL) and placed.serving.guesser_apart
    assert isinstance(placed.rule, HelpTheWaiting) and any("nothing is guessed yet" in line for line in placed.rests_on)
    made = plan_from(cap, WHOLE, devices(), "a", HelpTheWaiting(), guesser=SMALL, main_seats=1, min_gain=0.99,
                     pass_ms={0: 40.0, 1: 42.0, 2: 47.0})
    assert isinstance(made.rule, GuessAheadForBatch) and made.rule.guesses == 2 and made.serving.guesser == ("b", SMALL)
    assert any("never waited for" in line for line in made.rests_on)
    with pytest.raises(ValueError, match="with no guess and with at least one"):
        GuessAheadForBatch(HelpTheWaiting(), {2: 47.0})


def test_each_device_s_build_is_kept_with_what_was_measured_and_a_description_before_builds_is_read_with_none():
    import json

    from fjotur.capability import Capabilities, dumps, loads

    cap = Capabilities()
    cap.builds["pc.card"] = "0123456789abcdef"
    assert loads(dumps(cap)).builds == {"pc.card": "0123456789abcdef"}
    older = json.loads(dumps(cap))
    older["format"] = 3
    del older["builds"]
    assert loads(json.dumps(older)).builds == {}
    cap.forget("pc.card")
    assert cap.builds == {}


def test_a_device_that_holds_less_of_its_own_than_is_lent_is_given_only_what_it_holds():
    # A card shared with the desktop: the owner lends 1000 bytes, the card itself has room for 25 (two layers of 10
    # with the margin placement keeps). The faster device then holds only what fits, and the line goes on to b.
    lent_only = plan_from(described(), WHOLE, devices(), "a", HelpTheWaiting(), min_gain=0.99)
    assert [(s.device, s.layers) for s in lent_only.serving.plan.chosen.stages] == [("a", 4)]
    agents = devices()
    agents["a"]._engine.room = 25
    held = plan_from(described(), WHOLE, agents, "a", HelpTheWaiting(), min_gain=0.99)
    stages = [(s.device, s.layers) for s in held.serving.plan.chosen.stages]
    assert sum(layers for _, layers in stages) == 4 and dict(stages).get("a", 0) <= 2
    # What the device says it holds keeps back for its own needs already: it is filled to that, no margin again.
    agents["a"]._engine.room = 20
    full = plan_from(described(), WHOLE, agents, "a", HelpTheWaiting(), min_gain=0.0)
    assert dict((s.device, s.layers) for s in full.serving.plan.chosen.stages)["a"] == 2


def test_a_device_room_of_its_own_only_lowers_what_is_lent_never_raises_it():
    from fjotur.assemble import room_of

    live = {"free_memory_bytes": 60, "loaded": {WHOLE: 40}}
    assert room_of(live) == 100  # a unit from before the device said its own room
    assert room_of({**live, "device_room_bytes": None}) == 100
    assert room_of({**live, "device_room_bytes": 70}) == 70
    assert room_of({**live, "device_room_bytes": 500}) == 100


def test_a_device_whose_file_holds_fewer_positions_than_a_request_may_fill_is_left_out_and_said_why():
    from dataclasses import replace

    from fjotur.capability import Timing

    cap = described()
    cap.put_timing("a", replace(MODEL, positions=2048), Timing(1.0, 0.3, 0.1), MEASURED)  # the fast one: a short file
    kept = loads(dumps(cap))
    assert [m.positions for (device, _), (m, _) in sorted(kept.models.items()) if device == "a" and m.weights == "m"] == [2048]
    fits = plan_from(cap, WHOLE, devices(), "a", HelpTheWaiting(), min_gain=0.99, context_tokens=2048)
    assert "a" in {s.device for s in fits.serving.plan.chosen.stages}
    longer = plan_from(cap, WHOLE, devices(), "a", HelpTheWaiting(), min_gain=0.99, context_tokens=8192)
    assert {s.device for s in longer.serving.plan.chosen.stages} == {"b"}
    assert any("a holds m for 2048 positions, fewer than the 8192" in note for note in longer.rests_on)
    cap.put_timing("b", replace(MODEL, positions=4096), Timing(3.0, 0.3, 0.1), MEASURED)
    with pytest.raises(NotAssembled, match="lengthen the model's file") as refused:
        plan_from(cap, WHOLE, devices(), "a", HelpTheWaiting(), min_gain=0.99, context_tokens=8192)
    assert refused.value.file_positions == 4096  # the longest file here: the page says the model goes no further


def test_a_main_line_reads_a_prompt_in_pieces_only_where_every_device_on_it_does_so_exactly():
    from dataclasses import replace

    from fjotur.capability import Timing

    cap = described()
    assert not plan_from(cap, WHOLE, devices(), "a", HelpTheWaiting(), min_gain=0.99).reads_in_pieces  # never said: not
    for name, ms in (("a", 1.0), ("b", 3.0)):
        cap.put_timing(name, replace(MODEL, pieces=True), Timing(ms, 0.3, 0.1), MEASURED)
    kept = loads(dumps(cap))
    assert all(m.pieces for (_, _), (m, _) in kept.models.items() if m.weights == "m")
    made = plan_from(kept, WHOLE, devices(), "a", HelpTheWaiting(), min_gain=0.99)
    on_line = {s.device for s in made.serving.plan.chosen.stages}
    assert made.reads_in_pieces
    cap.put_timing(sorted(on_line)[0], replace(MODEL, pieces=False), Timing(1.0 if sorted(on_line)[0] == "a" else 3.0, 0.3, 0.1), MEASURED)
    assert not plan_from(cap, WHOLE, devices(), "a", HelpTheWaiting(), min_gain=0.99).reads_in_pieces


def test_where_a_model_reads_a_table_and_whether_a_device_computes_it_are_kept_in_the_file():
    from dataclasses import replace

    cap = held_two_ways(True)
    (device, key), (facts, source) = next(iter(cap.models.items()))
    cap.models[(device, key)] = (replace(facts, table_before=1, computes_table=True), source)
    again = loads(dumps(cap))
    assert again == cap and again.models[(device, key)][0].table_before == 1 and again.models[(device, key)][0].computes_table
    assert '"table_before"' not in dumps(held_two_ways(True))  # said only where there is a table


def test_each_layers_size_is_written_and_read_back():
    import dataclasses

    cap = Capabilities()
    cap.put_timing("a", dataclasses.replace(MODEL, layer_sizes=(13, 12, 8, 7)), Timing(1.0), MEASURED)
    again = loads(dumps(cap))
    assert again == cap and next(iter(again.models.values()))[0].layers_bytes(1, 3) == 20


def test_what_a_job_holds_of_each_layer_is_written_and_read_back():
    import dataclasses

    cap = Capabilities()
    held = dataclasses.replace(MODEL, holds_by_layer=((2048, (5, 6, 7, 8)), (4096, (9, 10, 11, 12))))
    cap.put_timing("a", held, Timing(1.0), MEASURED)
    again = loads(dumps(cap))
    assert again == cap and next(iter(again.models.values()))[0].layers_hold(1, 3, 3000) == 21
    assert '"holds_by_layer"' not in dumps(described())  # said only where a device told it


def test_a_model_that_does_not_fit_says_what_would_make_it_fit():
    from fjotur.place import NoPlacement

    small = {name: DeviceAgent(name, FakeEngine(), 15) for name in "ab"}  # 13.5 to fill on each: a layer of 10 apiece
    with pytest.raises(NoPlacement) as raised:
        plan_from(described(), WHOLE, small, "a", HelpTheWaiting(), min_gain=0.99)
    assert set(raised.value.missing["lend_more"]) == {"a", "b"} and raised.value.missing["another_machine"] > 0


def test_how_much_slower_a_device_is_after_waiting_is_kept_and_read_back():
    cap = Capabilities()
    cap.put_timing("card", MODEL, Timing(1.0, 0.5, 0.2, ((20.0, 1.0), (40.0, 6.2))), MEASURED)
    cap.put_timing("cpu", MODEL, Timing(3.0), MEASURED)
    again = loads(dumps(cap))
    timing = {device: t for (device, _), (t, _) in again.timings.items()}
    assert timing["card"].after_wait == ((20.0, 1.0), (40.0, 6.2)) and timing["cpu"].after_wait == ()
    assert "after_wait" not in dumps(Capabilities(timings={k: v for k, v in cap.timings.items() if k[0] == "cpu"}))


def test_a_device_that_says_its_room_by_length_is_given_the_room_for_the_context_a_request_may_fill():
    from fjotur.assemble import own_room

    live = {"free_memory_bytes": 60, "loaded": {WHOLE: 40}, "device_room_bytes": 70,
            "device_room_by_context": {"m": {"2048": 90, "4096": 50, "8192": 0}}}
    assert own_room(live, "m", 2048) == 90 and own_room(live, "m", 3000) == 50 and own_room(live, "m", 8192) == 0
    assert own_room(live, "m", 16384) == 0  # longer than any length it names: no room
    assert own_room(live, "other", 2048) == 70  # a model it was never opened with: its room for any
    assert own_room({**live, "device_room_by_context": None}, "m", 2048) == 70  # a unit from before 2026-12-16
    agents = devices()
    agents["a"]._engine.rooms_by_length = {"m": {2048: 10**6, 8192: 0}}
    short = plan_from(described(), WHOLE, agents, "a", HelpTheWaiting(), min_gain=0.99, context_tokens=2048)
    assert "a" in {s.device for s in short.serving.plan.chosen.stages}
    longer = plan_from(described(), WHOLE, agents, "a", HelpTheWaiting(), min_gain=0.99, context_tokens=8192)
    assert {s.device for s in longer.serving.plan.chosen.stages} == {"b"}  # no room on a for a request this long


def test_every_search_for_a_layout_is_told_and_those_for_what_would_make_it_fit():
    told = []
    plan_from(described(), WHOLE, devices(), "a", HelpTheWaiting(), min_gain=0.99, searched=lambda: told.append(1))
    assert told
    told.clear()
    with pytest.raises(NoPlacement) as refused:
        plan_from(described(), WHOLE, devices(), "a", HelpTheWaiting(), headroom=1e-9, searched=lambda: told.append(1))
    before = len(told)
    assert before and refused.value.missing is not None and len(told) > before
