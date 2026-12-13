"""When one device's work may be used for another's unchecked, and the test
that decides it for devices with different engines."""

import struct

import pytest
from fake_engine import FakeEngine

from fjotur.agent import DeviceAgent
from fjotur.assemble import open_queue, plan_from
from fjotur.capability import Capabilities, Source, Timing, dumps, loads
from fjotur.contract import Array, ChunkRef, Output, Slot
from fjotur.dispatch import HelpTheWaiting
from fjotur.jobs import JobQueue
from fjotur.measure import take_tolerance_test
from fjotur.place import Link, ModelFacts
from fjotur.tolerance import SUITE, Measured, Profile, Within, compare, follow, lead, why_not

WHOLE = ChunkRef("m")
MODEL = ModelFacts("m", 4, layer_bytes=10, table_bytes=0, head_bytes=0, tied=True, state_bytes=0, hidden_bytes=8)
WHEN = Source("2026-11-26 12:00", steady=True)
PROMPTS = [[5, 6, 7], [8, 9, 10, 11, 12]]
VOCAB = 12


class Scoring(FakeEngine):
    """Gives a score for every token, a fixed function of everything read,
    and chooses the best. ``off`` moves every score by up to that much, the
    way another engine's arithmetic would."""

    def __init__(self, numbers=("fake", "exact"), off=0.0):
        super().__init__()
        self.numbers, self.off = numbers, off

    def run(self, ref, job, *, tokens=None, with_scores=False, **kwargs):
        out = super().run(ref, job, tokens=tokens, **kwargs)
        history = self.history[(ref, job)]
        scores = [((sum(history) * 31 + token * 17 + len(history) * 7) % 97) / 10 for token in range(VOCAB)]
        scores = [score + self.off * (1 if (token + len(history)) % 2 else -1) for token, score in enumerate(scores)]
        best = max(range(VOCAB), key=scores.__getitem__)
        given = Array((1, VOCAB), "float32", struct.pack(f"{VOCAB}f", *scores)) if with_scores else None
        return Output(tokens=(best,), scores=given, read=out.read)


def device(name, engine):
    agent = DeviceAgent(name, engine, 1000)
    agent.assign([Slot("0", 2, None, frozenset({WHOLE}))])
    return agent


def test_comparing_scores_gives_the_gap_how_far_apart_the_distributions_are_and_where_the_choice_differs():
    reference = [[[0.0, 1.0, 3.0], [2.0, 1.9, 0.0]]]
    same = compare(reference, reference)
    assert (same.gap_max, same.apart_max, same.differ, same.widest_margin) == (0.0, 0.0, 0, 0.0)
    subject = [[[0.0, 1.0, 3.5], [1.8, 2.0, 0.0]]]  # the second position goes the other way, at a near tie
    off = compare(subject, reference)
    assert off.positions == 2 and off.gap_max == pytest.approx(0.5) and off.gap_median == pytest.approx(0.35)
    assert off.differ == 1 and off.widest_margin == pytest.approx(0.1)
    assert 0 < off.apart_median <= off.apart_max < 0.2
    shifted = compare([[[5.0, 6.0, 8.0], [7.0, 6.9, 5.0]]], reference)  # every score moved alike: the same distribution
    assert shifted.gap_max == pytest.approx(5.0) and shifted.apart_max == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        compare([[[0.0, 1.0]]], reference)


def test_a_device_follows_the_references_text_and_is_measured_at_every_position():
    reference = device("ref", Scoring())
    written, scores = lead([(reference, WHOLE)], PROMPTS, 4)
    assert [len(tokens) for tokens in written] == [4, 4] and [len(s) for s in scores] == [4, 4]
    exact = follow([(device("same", Scoring()), WHOLE)], PROMPTS, written)
    assert compare(exact, scores).gap_max == 0.0
    near = device("near", Scoring(off=0.02))
    measured = compare(follow([(near, WHOLE)], PROMPTS, written), scores)
    assert measured.positions == 8 and measured.gap_max == pytest.approx(0.02, abs=1e-6) and measured.apart_max > 0
    assert not near.live()["job_memory_bytes"].get(WHOLE) and not reference.live()["job_memory_bytes"].get(WHOLE)


def measured(gap, apart=None):
    apart = gap / 10 if apart is None else apart
    return Measured(8, gap, gap * 1.2, apart, apart * 1.2, 0, 0.0)


def took(engine, gap, precision="16"):
    return Profile(engine, precision, SUITE, "another implementation in 64 bits", measured(gap), measured(0.3))


def test_a_device_passes_when_it_is_no_further_off_than_a_multiple_of_the_yardstick():
    passes = Within(1.5)
    assert passes(took("x", 0.3)) and passes(took("x", 0.44)) and not passes(took("x", 0.5))
    worst_only = Profile("x", "16", SUITE, "r", Measured(8, 0.3, 0.9, 0.03, 0.036, 0, 0.0), measured(0.3))
    assert not passes(worst_only)  # typical position fine, worst position too far
    assert not passes(Profile("x", "16"))  # never tested


def test_work_is_used_for_another_devices_only_across_the_same_precision_and_tested_engines():
    passes = Within(1.5)
    assert why_not(Profile("x", "16"), Profile("x", "16"), passes) == ""  # the same engine and precision: untested
    assert "not known" in why_not(None, Profile("x", "16"), passes)
    # Another precision is another model chunk, however close: a test passed does not change that.
    assert "different precisions" in why_not(took("x", 0.0, "32"), took("y", 0.3, "16"), passes)
    assert "different precisions" in why_not(Profile("x", "32"), Profile("x", "16"), passes)
    assert "has not taken" in why_not(Profile("x", "16"), took("y", 0.3), passes)
    assert "did not pass" in why_not(took("x", 0.3), took("y", 0.9), passes)
    assert why_not(took("x", 0.3), took("y", 0.4), passes) == ""
    stale = Profile("y", "16", "an older suite", "r", measured(0.1), measured(0.3))
    assert "has not taken" in why_not(took("x", 0.3), stale, passes)


def described(a: Profile, b: Profile) -> Capabilities:
    cap = Capabilities()
    for name, speed, profile in (("a", 1.0, a), ("b", 3.0, b)):
        cap.put_timing(name, MODEL, Timing(speed, 0.3, 0.1), WHEN)
        cap.put_profile(name, MODEL, profile, WHEN)
    cap.put_link("a", "b", Link(10.0, 0.2), WHEN)
    return cap


def agents(room=1000, a=("x", "16"), b=("y", "16")):
    """Devices that say they compute as given."""
    made = {}
    for name, numbers in (("a", a), ("b", b)):
        engine = FakeEngine()
        engine.numbers = numbers
        made[name] = DeviceAgent(name, engine, room)
    return made


def test_a_device_with_another_engine_is_made_a_helper_only_once_both_have_passed():
    untested = plan_from(described(Profile("x", "16"), Profile("y", "16")), WHOLE, agents(), "a", HelpTheWaiting())
    assert untested.serving.helpers == {} and untested.admitted == frozenset()
    assert any("not used for each other" in line and "has not taken" in line for line in untested.rests_on)
    failed = plan_from(described(took("x", 0.3), took("y", 0.9)), WHOLE, agents(), "a", HelpTheWaiting())
    assert failed.serving.helpers == {} and any("did not pass" in line for line in failed.rests_on)
    passed = plan_from(described(took("x", 0.3), took("y", 0.4)), WHOLE, agents(), "a", HelpTheWaiting())
    assert passed.serving.helpers == {"b": 1} and passed.admitted == {frozenset("ab")}
    assert any("proposed threshold" in line for line in passed.rests_on)
    stricter = plan_from(described(took("x", 0.3), took("y", 0.4)), WHOLE, agents(), "a", HelpTheWaiting(), passes=Within(1.1))
    assert stricter.serving.helpers == {}
    other_precision = plan_from(described(took("x", 0.0, "32"), took("y", 0.3)), WHOLE, agents(a=("x", "32")), "a",
                                HelpTheWaiting())
    assert other_precision.serving.helpers == {} and any("different precisions" in l for l in other_precision.rests_on)


def test_no_line_is_cut_between_devices_whose_work_is_not_used_for_each_others():
    from fjotur.place import NoPlacement

    # Neither device holds the model whole (room for half of its 40 bytes and a little).
    cut = plan_from(described(Profile("x", "16"), Profile("x", "16")), WHOLE, agents(30, b=("x", "16")), "a", HelpTheWaiting())
    assert len(cut.serving.plan.chosen.stages) == 2
    with pytest.raises(NoPlacement):
        plan_from(described(Profile("x", "16"), Profile("y", "16")), WHOLE, agents(30), "a", HelpTheWaiting())


def test_the_queue_refuses_a_helper_that_computes_differently_unless_the_pair_was_admitted():
    main, helper = device("a", Scoring(("x", "16"))), device("b", Scoring(("y", "16")))
    with pytest.raises(ValueError, match="cannot be used for the other's unchecked"):
        JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, {"b": ([(helper, WHOLE)], 1)})
    JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, {"b": ([(helper, WHOLE)], 1)}, admitted={frozenset("ab")})
    JobQueue(HelpTheWaiting(), [(main, WHOLE)], 1, {"b": ([(device("b", Scoring(("x", "16"))), WHOLE)], 1)})


def test_taking_the_test_writes_a_profile_that_is_kept_in_the_file_and_opens_a_queue_with_the_helper():
    reference = device("ref", Scoring())
    written, scores = lead([(reference, WHOLE)], PROMPTS, 4)
    yardstick = compare(follow([(device("yard", Scoring(off=0.02)), WHOLE)], PROMPTS, written), scores)
    devices = {"a": device("a", Scoring(("x", "16"), off=0.02)), "b": device("b", Scoring(("y", "16"), off=0.025))}
    cap = Capabilities()
    for name, agent in devices.items():
        cap.put_timing(name, MODEL, Timing(1.0 if name == "a" else 3.0, 0.3, 0.1), WHEN)
        profile = take_tolerance_test(cap, agent, WHOLE, PROMPTS, written, scores, yardstick, "the fake, exact", when="now")
        assert profile.suite == SUITE and profile.engine == agent.numerics(WHOLE)[0] and Within()(profile)
    cap.put_link("a", "b", Link(10.0, 0.2), WHEN)
    again = loads(dumps(cap))
    assert again == cap
    made = plan_from(again, WHOLE, devices, "a", HelpTheWaiting(), context_tokens=8)
    assert made.serving.helpers == {"b": 1}
    queue = open_queue(made.serving, devices, made.rule, admitted=made.admitted)
    assert len(list(queue.submit("job", PROMPTS[0], 3))) == 3
    with pytest.raises(ValueError, match="unchecked"):
        open_queue(made.serving, devices, made.rule)  # the admission is not passed on: refused


def test_a_recorded_test_does_not_count_for_a_device_that_now_computes_differently():
    cap = described(took("x", 0.3), took("y", 0.4))
    assert plan_from(cap, WHOLE, agents(), "a", HelpTheWaiting()).serving.helpers == {"b": 1}
    # b was restarted in 32 bits: it passed at 16, which says nothing about what it computes now.
    made = plan_from(cap, WHOLE, agents(b=("y", "32")), "a", HelpTheWaiting())
    assert made.serving.helpers == {} and made.admitted == frozenset()
    assert any("now says y in 32" in line for line in made.rests_on)
    from fjotur.measure import survey

    restarted = agents(b=("y", "32"))["b"]
    survey(cap, restarted, "m", 4, [[5, 6, 7]] * 2, when="later", curves=(), counts=(1,))
    assert cap.profiles[("b", ("m", "", "", "base"))][0] == Profile("y", "32")  # the old test is not kept for it
