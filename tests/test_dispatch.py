"""The dispatch rule, held against the simulator's policy it restates."""

from random import Random

import pytest

from fjotur.dispatch import Helper, HelpTheWaiting, Queued, StartCopy, StartMain, StartOnHelper, View
from fjotur_sim.model import ACTIVE, RunningJob, ServerView, Start, SystemView, WaitingJob
from fjotur_sim.policies import Hedge

HELPERS = ("h1", "h2")


def a_moment(rng):
    """Some jobs, each waiting, copied on a helper, on the main line, or both of the last two."""
    seats = {"main": rng.randint(1, 3), **{name: rng.randint(1, 2) for name in HELPERS}}
    waiting, running = [], {name: [] for name in seats}
    for job in range(rng.randint(0, 9)):
        places = rng.choice([[], [], ["main"], [rng.choice(HELPERS)], ["main", rng.choice(HELPERS)]])
        places = [name for name in places if len(running[name]) < seats[name]]
        for name in places:
            running[name].append(job)
        if not places:
            waiting.append(job)
    slower = {name: rng.choice([1.0, 1.5, 2.0, 3.0, 4.0, 8.0]) for name in HELPERS}  # how much longer each helper takes than the main line
    kinds = {job: rng.choice(["interactive", "batch"]) for job in range(10)}
    return seats, waiting, running, slower, kinds


def as_the_simulator_sees_it(seats, waiting, running, slower, kinds):
    def server(name):
        jobs = tuple(RunningJob(job, kinds[job], 1.0, 0.0, arrival=float(job), chunk="m") for job in running[name])
        return ServerView(name, ACTIVE, None, jobs, seats[name], {"m": 1.0 / slower.get(name, 1.0)}, lambda n: 1.0)

    return SystemView(
        0.0, tuple(WaitingJob(job, float(job), kinds[job], 1.0, "m") for job in waiting), {name: server(name) for name in seats}
    )


def as_dispatch_sees_it(seats, waiting, running, slower, kinds):
    copied = {job for name in HELPERS for job in running[name]} - set(running["main"])
    queue = tuple(Queued(str(job), job in copied, kinds[job]) for job in sorted(set(waiting) | copied))
    helpers = tuple(Helper(name, seats[name] - len(running[name]), slower[name]) for name in HELPERS)
    return View(queue, seats["main"] - len(running["main"]), helpers, seats["main"])


@pytest.mark.parametrize("pick", ["first", "last"])
@pytest.mark.parametrize("min_waiting", [1, 2])
@pytest.mark.parametrize("patience", [None, 1.0, 2.0])
@pytest.mark.parametrize("give_margin", [None, 1.0, 1.5])
def test_it_decides_what_the_simulators_hedging_policy_decides(pick, min_waiting, patience, give_margin):
    rng = Random(7)
    ours = HelpTheWaiting(pick=pick, min_waiting=min_waiting, patience=patience, give_margin=give_margin,
                          interactive_first=False)  # the simulator's policy serves in arrival order
    seen = set()
    for _ in range(3000):
        moment = a_moment(rng)
        kinds = moment[4]

        def theirs():  # made anew each time it is asked: it remembers what it gave away
            return Hedge("main", HELPERS, pick=pick, min_waiting=min_waiting, concurrency=moment[0], patience=patience,
                         **({"give": ["batch"], "give_margin": give_margin} if give_margin else {}))

        policy = theirs()
        said = policy.decide(as_the_simulator_sees_it(*moment))
        assert all(isinstance(a, Start) for a in said)
        expected = [
            StartMain(str(a.job_id)) if a.server == "main"
            else StartOnHelper(str(a.job_id), a.server) if a.job_id in policy._given else StartCopy(str(a.job_id), a.server)
            for a in said
        ]
        assert list(ours.decide(as_dispatch_sees_it(*moment))) == expected
        assert all(kinds[int(a.job)] == "batch" for a in expected if isinstance(a, StartOnHelper))
        seen |= {type(a) for a in expected} | ({None} if not expected else set())
    assert seen == {StartMain, StartCopy, None} | ({StartOnHelper} if give_margin else set())  # every kind of answer came up


def test_a_job_is_copied_once_and_the_main_line_takes_jobs_in_arrival_order():
    rule = HelpTheWaiting()
    queue = (Queued("a", copied=True), Queued("b"), Queued("c"))
    assert rule.decide(View(queue, 2, (Helper("h", 1),))) == [StartMain("a"), StartMain("b")]
    assert rule.decide(View(queue, 0, (Helper("h", 5),))) == [StartCopy("c", "h"), StartCopy("b", "h")]
    assert rule.decide(View((Queued("a", copied=True),), 0, (Helper("h", 5),))) == []


def test_a_slow_helper_copies_only_a_job_with_enough_ahead_of_it_to_be_whole_in_time():
    """A copy is used only if it is whole before the job's turn comes; one that could not be is not started."""
    line = tuple(Queued(name) for name in "abcdef")
    patient = HelpTheWaiting(patience=2.0)
    # as fast, or up to twice slower: any waiting job, as without patience
    for slower in (1.0, 2.0):
        assert patient.decide(View(line[:1], 0, (Helper("h", 1, slower),))) == [StartCopy("a", "h")] == HelpTheWaiting().decide(View(line[:1], 0, (Helper("h", 1, slower),)))
    # eight times slower: only a job with three ahead of it, and the newest of those
    phone = (Helper("phone", 1, 8.0),)
    assert patient.decide(View(line[:3], 0, phone)) == []
    assert patient.decide(View(line[:4], 0, phone)) == [StartCopy("d", "phone")]
    assert patient.decide(View(line, 0, phone)) == [StartCopy("f", "phone")]
    assert HelpTheWaiting().decide(View(line[:1], 0, phone)) == [StartCopy("a", "phone")]  # without patience it writes for nothing
    # the next in line is never within its reach; the first that is, is taken when that is the pick
    assert HelpTheWaiting(pick="first", patience=2.0).decide(View(line, 0, phone)) == [StartCopy("d", "phone")]
    # more seats on the main line pass the same line sooner: more must be ahead
    assert patient.decide(View(line, 0, phone, main_seats=2)) == []
    assert patient.ahead_needed(8.0, 2) == 6 and patient.ahead_needed(8.0, 1) == 3 and patient.ahead_needed(1.5, 1) == 0
    # a job already copied still stands in the line, and counts as ahead
    copied = (Queued("a", copied=True), Queued("b", copied=True), Queued("c", copied=True), Queued("d"))
    assert patient.decide(View(copied, 0, phone)) == [StartCopy("d", "phone")]
    # a faster helper beside it copies what the slow one cannot
    both = (Helper("phone", 1, 8.0), Helper("desk", 1, 1.0))
    assert patient.decide(View(line[:2], 0, both)) == [StartCopy("b", "desk")]
    assert patient.decide(View(line, 0, both)) == [StartCopy("f", "phone"), StartCopy("e", "desk")]
    with pytest.raises(ValueError):
        HelpTheWaiting(patience=0)


def test_a_batch_job_is_given_to_a_helper_when_it_should_end_no_later_there_and_an_interactive_one_never():
    line = tuple(Queued(name, kind="batch") for name in "abcdefghijkl")
    rule = HelpTheWaiting(patience=2.0, give_margin=1.5)
    # a helper as fast as the main line takes any waiting batch job: two devices then write side by side
    assert rule.decide(View(line[:1], 0, (Helper("twin", 1, 1.0),))) == [StartOnHelper("a", "twin")]
    # twice slower: one must be ahead; four times slower: four; eight times slower: ten
    assert rule.decide(View(line[:1], 0, (Helper("h", 1, 2.0),))) == [StartCopy("a", "h")]  # not given, but still copied
    assert rule.decide(View(line[:2], 0, (Helper("h", 1, 2.0),))) == [StartOnHelper("b", "h")]
    assert rule.decide(View(line[:4], 0, (Helper("h", 1, 4.0),))) == [StartCopy("d", "h")]
    assert rule.decide(View(line[:5], 0, (Helper("h", 1, 4.0),))) == [StartOnHelper("e", "h")]
    assert rule.decide(View(line[:10], 0, (Helper("phone", 1, 8.0),))) == [StartCopy("j", "phone")]
    assert rule.decide(View(line[:11], 0, (Helper("phone", 1, 8.0),))) == [StartOnHelper("k", "phone")]
    assert (rule.ahead_needed_to_give(1.0, 1), rule.ahead_needed_to_give(2.0, 1), rule.ahead_needed_to_give(8.0, 1), rule.ahead_needed_to_give(8.0, 2)) == (0, 1, 10, 20)
    # interactive jobs are never given away, however long the line: each is promised no delay
    waiting = tuple(Queued(name) for name in "abcdefghijkl")
    assert rule.decide(View(waiting, 0, (Helper("twin", 1, 1.0),))) == [StartCopy("l", "twin")]
    mixed = (Queued("a"), Queued("b", kind="batch"), Queued("c"))
    assert rule.decide(View(mixed, 0, (Helper("twin", 2, 1.0),))) == [StartOnHelper("b", "twin"), StartCopy("c", "twin")]
    # a job that already has a copy is not given away as well, and without the margin nothing is
    assert rule.decide(View((Queued("a", copied=True, kind="batch"),), 0, (Helper("twin", 1, 1.0),))) == []
    assert HelpTheWaiting(patience=2.0).decide(View(line[:3], 0, (Helper("twin", 1, 1.0),))) == [StartCopy("c", "twin")]
    assert HelpTheWaiting().ahead_needed_to_give(1.0, 1) is None
    # the main line still takes what it has seats for first
    assert rule.decide(View(line[:3], 1, (Helper("twin", 1, 1.0),))) == [StartMain("a")]
    with pytest.raises(ValueError):
        HelpTheWaiting(give_margin=0)


# -- guessing ahead

from fjotur.dispatch import GuessCosts, GuessForBatch, Queued, StartMain, choose_guesses  # noqa: E402

# Measured on one machine: a 1.5B model guessing for a 14B one.
MEASURED = dict(write_ms=40.0, pass_ms={2: 49.5, 4: 72.2, 8: 134.7}, guess_ms=6.41)


def test_few_guesses_pay_and_many_do_not_at_the_acceptance_that_was_measured():
    costs = GuessCosts(**MEASURED, accept=0.62)
    assert costs.gain(2) == pytest.approx(1.29, abs=0.02)
    assert costs.gain(8) < 1
    assert choose_guesses(costs) == (2, costs.gain(2))
    # Kept guesses a round must cover what the round costs beyond one plain token.
    assert costs.break_even(2) == pytest.approx((2 * 6.41 + 49.5) / 40.0 - 1)


def test_a_guesser_that_is_rarely_right_or_far_away_is_not_used():
    assert choose_guesses(GuessCosts(**MEASURED, accept=0.2)) == (0, 1.0)
    assert choose_guesses(GuessCosts(**MEASURED, accept=0.62, trip_ms=10.0)) == (0, 1.0)
    assert choose_guesses(GuessCosts(**MEASURED, accept=0.97))[0] == 4  # only a near-perfect guesser earns longer rounds


def test_only_batch_jobs_without_a_copy_are_started_with_guesses():
    rule = GuessForBatch(HelpTheWaiting(), GuessCosts(**MEASURED, accept=0.62))
    view = View((Queued("a", kind="batch"), Queued("b"), Queued("c", copied=True, kind="batch")), main_free_seats=3)
    started = {action.job: action for action in rule.decide(view)}
    assert started["a"].guesses == 2 and started["a"].give_up_below == pytest.approx(0.558, abs=0.01)
    assert started["b"] == StartMain("b") and started["c"] == StartMain("c")


def test_with_nothing_to_gain_the_rule_is_the_rule_it_wraps():
    off = GuessForBatch(HelpTheWaiting(), GuessCosts(**MEASURED, accept=0.2))
    view = View((Queued("a", kind="batch"), Queued("b", kind="batch")), 1, (Helper("h", 1),))
    assert off.guesses == 0 and off.decide(view) == HelpTheWaiting().decide(view)


def test_interactive_jobs_go_first_and_a_batch_job_steps_aside_for_one_when_the_main_line_is_full():
    from fjotur.dispatch import Running, YieldMain

    rule = HelpTheWaiting()
    queue = (Queued("b1", kind="batch"), Queued("b2", kind="batch"), Queued("i1"))
    assert rule.decide(View(queue, 2)) == [StartMain("i1"), StartMain("b1")]  # the interactive one before batch jobs that came first
    running = (Running("old", "batch", True), Running("new", "batch", True), Running("chat", "interactive"))
    assert rule.decide(View(queue, 0, running=running)) == [YieldMain("new")]  # the batch job that started last
    assert rule.decide(View(queue, 0, running=running, yielding=1)) == []  # one is stepping aside for it already
    two = (*queue, Queued("i2"))
    assert rule.decide(View(two, 0, running=running)) == [YieldMain("new"), YieldMain("old")]
    assert rule.decide(View(queue[:2], 0, running=running)) == []  # only batch jobs wait: nobody steps aside
    assert rule.decide(View(queue, 0, running=(Running("x", "batch", False),))) == []  # none can
    fifo = HelpTheWaiting(interactive_first=False)
    assert fifo.decide(View(queue, 2)) == [StartMain("b1"), StartMain("b2")]
    assert fifo.decide(View(queue, 0, running=running)) == []


def test_a_batch_whose_jobs_are_mostly_still_behind_gives_one_to_a_slow_helper_and_its_last_ones_to_none():
    rule = HelpTheWaiting(give_margin=1.5)
    cpu = Helper("pc.cpu", 1, 10.0)  # ten times slower than a card of 64 seats: 13 x 64 = 832 must stand ahead
    assert rule.ahead_needed_to_give(10.0, 64) == 832
    few = tuple(Queued(f"j{n}", kind="batch") for n in range(66))  # all a caller sends at once: two more than seats
    assert not any(isinstance(a, StartOnHelper) for a in rule.decide(View(few, 0, (cpu,), main_seats=64)))
    # The same jobs, with the rest of the batch said to be behind them: the whole batch ends sooner with the helper's share.
    long_batch = tuple(Queued(f"j{n}", kind="batch", behind=2000 - n) for n in range(66))
    assert rule.decide(View(long_batch, 0, (cpu,), main_seats=64)) == [StartOnHelper("j65", "pc.cpu")]
    # Its last jobs: nothing behind them, and a slow helper would end after the main line has finished the rest.
    tail = tuple(Queued(f"j{n}", kind="batch", behind=0) for n in range(66))
    assert not any(isinstance(a, StartOnHelper) for a in rule.decide(View(tail, 0, (cpu,), main_seats=64)))
    # Behind is a batch job's: an interactive job said to have work behind it is still never given away.
    asked = tuple(Queued(f"i{n}", behind=5000) for n in range(66))
    assert not any(isinstance(a, StartOnHelper) for a in rule.decide(View(asked, 0, (cpu,), main_seats=64)))


def test_a_job_is_neither_given_nor_copied_to_a_helper_its_content_may_not_go_to():
    rule = HelpTheWaiting(patience=2.0, give_margin=1.5)
    twin = Helper("mbp.cpu", 1, 1.0)  # as fast as the main line: it would take any batch job, or copy any
    kept = (Queued("a", kind="batch", may=frozenset({"pc.cpu"})),)
    assert rule.decide(View(kept, 0, (twin,))) == []
    assert rule.decide(View(kept, 0, (Helper("pc.cpu", 1, 1.0),))) == [StartOnHelper("a", "pc.cpu")]
    either = (Queued("a", may=frozenset({"pc.cpu"})), Queued("b"))  # the helper copies the one it may
    assert rule.decide(View(either, 0, (twin,))) == [StartCopy("b", "mbp.cpu")]
