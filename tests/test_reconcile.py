"""Reconciliation: arithmetic over records, then the records themselves."""

import pytest
from fake_engine import FakeEngine
from test_transport import Network

from fjotur.agent import DeviceAgent
from fjotur.assemble import open_queue, read_settlements
from fjotur.contract import ChunkRef, Settlement, Slot
from fjotur.dispatch import HelpTheWaiting
from fjotur.entry import Entry, Model, Record
from fjotur.place import DeviceFacts, Link, ModelFacts, plan_serving
from fjotur.reconcile import BROKEN, KEPT, UNKNOWN, reconcile

MODEL = ModelFacts("m", 4, layer_bytes=10, table_bytes=0, head_bytes=0, tied=True, state_bytes=0, hidden_bytes=8)
LINKS = {frozenset(("a", "b")): Link(gbps=10.0, round_trip_ms=0.2)}
FACTS = [DeviceFacts("a", 1000, 1.0), DeviceFacts("b", 1000, 3.0)]  # a: 4 ms per token predicted
READ, WRITE = 0.005, 0.004  # seconds per prompt token and per token written, as device a really is here
OFFSET = 1000.0  # device clocks do not agree with the entry's


def serving(**options):
    return plan_serving(MODEL, FACTS, LINKS, "a", min_gain=0.99, **options)


def request(job, arrived, ended, *, tokens=11, prompt=10, by_helper=False, first_text=None, outcome="done"):
    first_text = arrived + prompt * READ if first_text is None else first_text
    return Record(job, "m", "interactive", "distribution", prompt, arrived, first_text, ended, tokens, by_helper, outcome)


numbers = iter(range(10**6))


def wrote(job, started, *, tokens=11, prompt=10, write=WRITE, outcome="done"):
    """A writing work chunk that had its device to itself."""
    first = started + prompt * READ
    return Settlement(f"w-{job}", job, "generate", started, first + (tokens - 1) * write, outcome, tokens, prompt, first,
                      next(numbers))


def alone(job, arrived, write=WRITE):
    """A request answered by the main line with nothing else going on."""
    return (
        request(job, arrived, arrived + 10 * READ + 10 * write),
        wrote(job, OFFSET + arrived, write=write),
    )


def test_a_main_line_as_fast_as_predicted_raises_nothing_and_one_twice_as_slow_is_reported():
    asked, did = alone("r1", 0.0)
    report = reconcile([asked], {"a": [did], "b": []}, serving())
    assert report.speed.factor == pytest.approx(1.0) and not report.speed.off and report.warnings == ()
    assert report.devices["a"].write_ms == {1: (pytest.approx(4.0), 1)}
    assert report.devices["a"].read_ms == (pytest.approx(5.0), 1)

    asked, did = alone("r1", 0.0, write=2 * WRITE)
    report = reconcile([asked], {"a": [did], "b": []}, serving())
    assert report.speed.factor == pytest.approx(2.0) and report.speed.off and report.speed.samples == 1
    assert "2.00 times" in report.warnings[0]


def test_what_each_copy_cost_is_counted_and_the_thrown_away_ones_are_named():
    first, first_did = alone("r1", 0.0)
    # r2 and r3 arrive together: r2 takes the main line; the helper answers r3, slower but sooner than waiting.
    r2 = request("r2", 10.0, 10.090)
    r3 = request("r3", 10.0, 10.150, by_helper=True)
    main_r2 = wrote("r2", OFFSET + 10.0)
    helper_r3 = wrote("r3/helper", 500.0, write=0.010)
    # r4 waited behind r5; its helper copy had written 3 tokens when the main line overtook it.
    r5 = request("r5", 20.0, 20.090)
    r4 = request("r4", 20.0, 20.180)
    main_r5, main_r4 = wrote("r5", OFFSET + 20.0), wrote("r4", OFFSET + 20.090)
    lost = wrote("r4/helper", 600.0, tokens=3, write=0.010, outcome="cancelled")
    report = reconcile(
        [first, r2, r3, r5, r4],
        {"a": [first_did, main_r2, main_r5, main_r4], "b": [helper_r3, lost]},
        serving(),
    )
    by_job = {job.job: job for job in report.jobs}
    assert by_job["r3"].device_seconds == {"b": pytest.approx(0.150)} and by_job["r3"].discarded_seconds == 0
    assert by_job["r4"].discarded_tokens == 3 and by_job["r4"].discarded_seconds == pytest.approx(0.070)
    assert by_job["r4"].used_seconds == pytest.approx(0.090)
    b = report.devices["b"]
    assert (b.wasted_tokens, b.wasted_seconds, b.useful_seconds) == (3, pytest.approx(0.070), pytest.approx(0.150))
    assert b.discarded_share == pytest.approx(0.070 / 0.220)
    assert report.devices["a"].busy_time == pytest.approx(4 * 0.090)
    assert report.unmatched == () and report.warnings == ()


def test_the_guarantee_is_judged_against_a_replay_of_the_main_line_alone():
    first, first_did = alone("r1", 0.0)
    r2 = request("r2", 10.0, 10.090)
    early = request("r3", 10.0, 10.150, by_helper=True)  # alone it would have ended at 10.180
    late = request("r3", 10.0, 10.500, by_helper=True)
    devices = {"a": [first_did, wrote("r2", OFFSET + 10.0)], "b": []}

    report = reconcile([first, r2, early], devices, serving())
    verdicts = {job.job: (job.guarantee, job.seconds_after_alone) for job in report.jobs}
    assert verdicts["r3"] == (KEPT, pytest.approx(-0.030)) and verdicts["r2"][0] == KEPT
    assert "one seat" in report.guarantee_basis

    report = reconcile([first, r2, late], devices, serving())
    verdicts = {job.job: (job.guarantee, job.seconds_after_alone) for job in report.jobs}
    assert verdicts["r3"] == (BROKEN, pytest.approx(0.320))
    assert any("r3 ended 0.320 s later" in warning for warning in report.warnings)


def test_it_says_it_cannot_tell_rather_than_guess():
    first, first_did = alone("r1", 0.0)
    # Several seats: no measured speed for the main line at each number of jobs.
    report = reconcile([first], {"a": [first_did]}, serving(main_seats=2))
    assert report.jobs[0].guarantee == UNKNOWN and "several seats" in report.guarantee_basis
    # No request had the system to itself: nothing to replay with.
    r2, r3 = request("r2", 10.0, 10.090), request("r3", 10.0, 10.150, by_helper=True)
    report = reconcile([r2, r3], {"a": [wrote("r2", OFFSET + 10.0)], "b": []}, serving())
    assert {job.guarantee for job in report.jobs} == {UNKNOWN} and report.speed.factor is None
    # A name used twice, and work no request accounts for.
    again, again_did = alone("r1", 5.0)
    stray = wrote("measure", 50.0)
    report = reconcile([first, again], {"a": [first_did, again_did, stray]}, serving())
    assert report.repeated == ("r1",) and report.unmatched == (("a", "measure"),)
    assert {job.guarantee for job in report.jobs} == {UNKNOWN} and len(report.warnings) == 2


def test_writing_speed_is_sorted_by_how_many_jobs_the_device_had_at_once():
    # Two jobs that wrote side by side the whole time, and one that had company for only part of its writing.
    side = [wrote("r1", 100.0, write=0.006), wrote("r2", 100.0, write=0.006)]
    partly = [wrote("r3", 200.0), wrote("r4", 200.07)]  # r4 arrives while r3 writes, then writes alone
    asked = [request(f"r{i}", float(i), float(i) + 0.1) for i in (1, 2, 3, 4)]
    report = reconcile(asked, {"a": side + partly}, serving(main_seats=2))
    assert report.devices["a"].write_ms == {1: (pytest.approx(4.0), 1), 2: (pytest.approx(6.0), 2)}  # r3 is in neither
    assert report.devices["a"].read_ms == (pytest.approx(5.0), 1)  # only r3 read its prompt with the device to itself


# -- the records themselves


class Ticks:
    """A clock that moves only when work is done: a millisecond per engine pass."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Letters:
    end_tokens = frozenset()

    def encode(self, prompt):
        return [ord(c) for c in prompt]

    def decode(self, tokens):
        return "".join(chr(ord("a") + token % 26) for token in tokens)


def test_a_device_says_how_much_it_read_and_when_the_first_token_came():
    clock = Ticks()
    agent = DeviceAgent("d", FakeEngine(clock=clock, cost=lambda ref, n: 0.001), 1000, clock=clock)
    agent.assign([Slot("0", 1, None, frozenset({ChunkRef("m")}))])
    assert len(list(agent.generate("w", ChunkRef("m"), "job", [1, 2, 3, 4, 5], 4))) == 4
    agent.run("p", ChunkRef("m"), "other", tokens=[7, 8])
    wrote_, passed = agent.settled
    assert (wrote_.read, wrote_.tokens, wrote_.first_token - wrote_.started) == (5, 4, pytest.approx(0.001))
    assert wrote_.finished - wrote_.first_token == pytest.approx(0.003)
    assert (passed.kind, passed.read, passed.first_token, passed.seq) == ("run", 2, None, 1)


def test_reading_settlements_removes_nothing_and_says_what_is_no_longer_kept():
    agent = DeviceAgent("d", FakeEngine(), 1000, keep_settled=3)
    agent.assign([Slot("0", 1, None, frozenset({ChunkRef("m")}))])
    for i in range(2):
        agent.run(f"p{i}", ChunkRef("m"), "job", tokens=[1])
    first = agent.settled_since(0)
    assert [r.seq for r in first["records"]] == [0, 1] and (first["next"], first["total"], first["missed"]) == (2, 2, 0)
    assert agent.settled_since(0) == first  # the reply was lost: asking again gives the same
    for i in range(2, 6):
        agent.run(f"p{i}", ChunkRef("m"), "job", tokens=[1])
    later = agent.settled_since(first["next"])
    assert [r.seq for r in later["records"]] == [3, 4, 5] and (later["next"], later["missed"]) == (6, 1)
    page = agent.settled_since(3, limit=2)
    assert [r.seq for r in page["records"]] == [3, 4] and (page["next"], page["total"]) == (5, 6)


def test_a_device_with_more_settlements_than_fit_in_one_answer_is_read_in_pages():
    class Paged(DeviceAgent):
        def settled_since(self, seq=0, limit=5000):
            return super().settled_since(seq, limit=3)

    agent = Paged("d", FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({ChunkRef("m")}))])
    for i in range(8):
        agent.run(f"p{i}", ChunkRef("m"), "job", tokens=[1])
    records, following, missed = read_settlements({"d": agent})
    assert [r.seq for r in records["d"]] == list(range(8)) and following == {"d": 8} and missed == {"d": 0}
    assert read_settlements({"d": agent}, following)[0] == {"d": []}


def test_a_main_line_cut_over_two_devices_is_judged_by_what_the_entry_saw():
    cut = plan_serving(MODEL, [DeviceFacts("a", 25 / 0.9, 1.0), DeviceFacts("b", 25 / 0.9, 2.0)], LINKS, "a")
    assert len(cut.plan.chosen.stages) == 2 and cut.helpers == {}
    predicted = cut.plan.chosen.ms_per_token
    asked = request("r1", 0.0, 0.05 + 10 * 2 * predicted / 1000)  # ten tokens after the first, at twice the prediction
    passes = {
        device: [Settlement(f"p{i}", "r1", "run", 100 + i, 100 + i + 0.002, "done", int(device == "b"), 1, None, i)
                 for i in range(11)]
        for device in "ab"
    }
    report = reconcile([asked], passes, cut)
    assert report.speed.factor == pytest.approx(2.0) and report.speed.off
    assert report.jobs[0].device_seconds == {"a": pytest.approx(0.022), "b": pytest.approx(0.022)}
    assert report.jobs[0].guarantee == UNKNOWN and report.unmatched == ()


def test_settlements_come_back_over_a_connection_as_they_are():
    net = Network()
    try:
        remote = net.device("d", ChunkRef("m"))
        list(remote.generate("w", ChunkRef("m"), "job", [1, 2, 3], 4))
        assert remote.idle("job")
        records, following, missed = read_settlements({"d": remote})
        assert records["d"] == net.agents["d"].settled and following == {"d": 1} and missed == {"d": 0}
        assert records["d"][0].read == 3 and records["d"][0].first_token is not None
    finally:
        net.close()


def test_a_real_run_through_entry_and_queue_reconciles_with_nothing_left_over():
    clock = Ticks()
    engines = {name: FakeEngine(clock=clock, cost=lambda ref, n: 0.004) for name in "ab"}
    agents = {name: DeviceAgent(name, engine, 1000, clock=clock) for name, engine in engines.items()}
    plan = serving()
    queue = open_queue(plan, agents, HelpTheWaiting())
    ids = iter(range(100))
    entry = Entry({"m": Model(queue, Letters(), 2048)}, lambda: f"job-{next(ids)}", clock)
    for prompt in ("hello there", "and again"):
        "".join(entry.submit("m", prompt, kind="interactive", equivalence="distribution", max_tokens=6))
        assert agents["a"].idle(entry.records[-1].job)
    records, _, missed = read_settlements(agents)
    report = reconcile(entry.records, records, plan)
    assert missed == {"a": 0, "b": 0} and report.unmatched == () and report.repeated == ()
    assert [job.device_seconds.keys() for job in report.jobs] == [{"a"}, {"a"}]
    assert report.speed.samples == 2 and report.speed.factor == pytest.approx(1.0) and report.warnings == ()
    assert [job.guarantee for job in report.jobs] == [KEPT, KEPT]


def test_a_job_written_with_guesses_is_accounted_but_kept_out_of_the_speed_sample():
    first, first_did = alone("r1", 0.0)
    guessed = request("r2", 10.0, 10.060)  # faster than plain writing would have been
    passes = [Settlement(f"g{i}", "r2", "run", OFFSET + 10 + i * 0.005, OFFSET + 10 + i * 0.005 + 0.004, "done", 1, 1,
                         None, next(numbers)) for i in range(12)]
    report = reconcile([first, guessed], {"a": [first_did, *passes], "b": []}, serving())
    assert report.unmatched == () and report.speed.samples == 1  # only r1 says how fast the main line writes
    account = {job.job: job for job in report.jobs}["r2"]
    assert account.device_seconds == {"a": pytest.approx(12 * 0.004)} and account.discarded_seconds == 0
    assert account.guarantee == KEPT and account.seconds_after_alone == pytest.approx(-0.030)


# -- a main line with several seats, replayed with its measured curve

from fjotur.place import Concurrency  # noqa: E402
from fjotur.reconcile import NotMeasured, replay_alone  # noqa: E402

SHARING = Concurrency(True, {1: 10.0, 2: 12.0, 3: 15.0, 4: 20.0})
SIDE_BY_SIDE = Concurrency(False, {1: 10.0, 2: 18.0})


def test_one_seat_is_one_job_after_another():
    # 10 prompt tokens at 2 ms, then 20 more tokens at 10 ms: 0.22 s each.
    ends = replay_alone([(0.0, 10, 21), (0.0, 10, 21), (5.0, 10, 21)], 1, 2.0, SHARING)
    assert ends == [pytest.approx(0.22), pytest.approx(0.44), pytest.approx(5.22)]


def test_sharing_passes_a_prompt_being_read_holds_the_writers_up():
    # Both arrive together. Prompts are read one after the other (0.02 s each), then both write 20 tokens at 12 ms.
    assert replay_alone([(0.0, 10, 21), (0.0, 10, 21)], 2, 2.0, SHARING) == [pytest.approx(0.28), pytest.approx(0.28)]
    # A latecomer: the first has written for 0.1 s (10 tokens at 10 ms) when the second arrives. The second's
    # prompt is read for 0.02 s, during which the first writes nothing; then both write at 12 ms a token.
    ends = replay_alone([(0.0, 10, 21), (0.12, 10, 11)], 2, 2.0, SHARING)
    # first: read to 0.02, 10 tokens to 0.12, held to 0.14, then 10 more at 12 ms -> 0.26. second: same moment.
    assert ends == [pytest.approx(0.26), pytest.approx(0.26)]
    # One finishes early and the other speeds up again.
    ends = replay_alone([(0.0, 10, 11), (0.0, 10, 21)], 2, 2.0, SHARING)
    assert ends == [pytest.approx(0.04 + 10 * 0.012), pytest.approx(0.04 + 10 * 0.012 + 10 * 0.010)]


def test_a_third_job_waits_for_a_seat_and_a_level_that_was_not_measured_is_not_made_up():
    ends = replay_alone([(0.0, 10, 21)] * 3, 2, 2.0, SHARING)
    assert ends[:2] == [pytest.approx(0.28)] * 2 and ends[2] == pytest.approx(0.28 + 0.02 + 0.20)
    with pytest.raises(NotMeasured, match="3 jobs at once"):
        replay_alone([(0.0, 10, 21)] * 3, 3, 2.0, Concurrency(True, {1: 10.0, 2: 12.0, 4: 20.0}))


def test_with_a_slot_per_job_reading_goes_on_beside_the_writing():
    # Two at once: everything takes 1.8 times as long while both are there.
    ends = replay_alone([(0.0, 10, 21), (0.0, 10, 21)], 2, 2.0, SIDE_BY_SIDE)
    assert ends == [pytest.approx(0.02 * 1.8 + 20 * 0.018)] * 2


def test_a_main_line_with_several_seats_is_judged_with_its_curve_or_not_at_all():
    plan = serving(main_seats=2, batch=True)
    curve = Concurrency(True, {1: 4.0, 2: 5.0}, "a", ChunkRef("m"))
    first, first_did = alone("r1", 0.0)  # says how fast prompts are read here: 5 ms a token
    # Two arrive together and share passes: prompts read in turn (0.05 s each), then 10 tokens each at 5 ms.
    both_end = 10.0 + 0.10 + 10 * 0.005
    r2, r3 = request("r2", 10.0, both_end), request("r3", 10.0, both_end + 0.2)
    works = [first_did, wrote("r2", OFFSET + 10.0), wrote("r3", OFFSET + 10.0)]
    report = reconcile([first, r2, r3], {"a": works, "b": []}, plan, curve=curve)
    verdicts = {job.job: (job.guarantee, job.seconds_after_alone) for job in report.jobs}
    assert verdicts["r2"] == (KEPT, pytest.approx(0.0)) and verdicts["r3"] == (BROKEN, pytest.approx(0.2))
    assert "2 seats (sharing passes)" in report.guarantee_basis
    # Without the curve, or with one that lacks a level the replay needs, it does not guess.
    assert {job.guarantee for job in reconcile([first, r2, r3], {"a": works, "b": []}, plan).jobs} == {UNKNOWN}
    lacking = Concurrency(True, {1: 4.0}, "a", ChunkRef("m"))
    report = reconcile([first, r2, r3], {"a": works, "b": []}, plan, curve=lacking)
    assert {job.guarantee for job in report.jobs} == {UNKNOWN} and "2 jobs at once" in report.guarantee_basis


def test_a_curve_measured_another_way_or_somewhere_else_judges_nothing():
    plan = serving(main_seats=2, batch=True)
    first, first_did = alone("r1", 0.0)
    r2 = request("r2", 10.0, 10.2)
    works = {"a": [first_did, wrote("r2", OFFSET + 10.0)], "b": []}
    for wrong, said in [
        (Concurrency(False, {1: 4.0, 2: 5.0}, "a", ChunkRef("m")), "not how the main line's seats run"),
        (Concurrency(True, {1: 4.0, 2: 5.0}, "b", ChunkRef("m")), "measured on b"),
        (Concurrency(True, {1: 4.0, 2: 5.0}, "a", ChunkRef("other")), "not on the main line's chunk"),
    ]:
        report = reconcile([first, r2], works, plan, curve=wrong)
        assert {job.guarantee for job in report.jobs} == {UNKNOWN} and said in report.guarantee_basis
