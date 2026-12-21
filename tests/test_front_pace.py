"""A pool whose main line becomes slower while it serves: the device that made it so is counted slower, the model is laid
out again without it while that lasts, and as measured once it is forgiven."""

import threading
import time

import pytest
from fake_engine import FakeEngine

from fjotur.agent import DeviceAgent
from fjotur.capability import Source, Timing
from fjotur.dispatch import HelpTheWaiting
from fjotur.front import Pool
from fjotur.pace import Slowdowns
from fjotur.place import line_of


def ended(pool):
    """Waits until the line has no job: an answer is read to its end before its job has left its seat."""
    for _ in range(500):
        if pool.queue.idle():
            return
        time.sleep(0.01)
    raise AssertionError("the line's last job did not end")


PROMPT = [5, 6, 7]


class Clock:
    """The pool's clock and every device's: it moves only when a device computes."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def test_a_device_that_becomes_slower_while_it_serves_has_the_model_moved_off_it_and_back_once_forgiven():
    clock, slower = Clock(), {"a": 1.0, "b": 1.0}

    def device(name):  # half a second a pass, times however much slower it has become
        return DeviceAgent(name, FakeEngine(clock=clock, cost=lambda ref, n: 0.5 * slower[name]), 100_000, clock=clock)

    devices = {name: device(name) for name in "ab"}
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=64,
                clock=clock, slowdowns=Slowdowns(forgive_after_s=600))
    looked = lambda: pool.look(lambda name: devices.get(name), "ab")  # noqa: E731

    assert [line.split()[0] for line in pool.look(lambda name: devices.get(name), "ab", settle=False)] == ["CAME", "CAME"]
    for key in list(pool._cap.timings):  # both measured alike: 600 ms a token predicted, a little over what they do
        pool._cap.timings[key] = (Timing(150.0), Source("then"))
    assert pool.settle()[0].startswith("PLACED 4 layers on ")
    home = pool.made.serving.plan.chosen.stages[0].device
    other = "b" if home == "a" else "a"

    def serve(seconds):
        until, n = clock.now + seconds, 0
        while clock.now < until:
            n += 1
            assert len(list(pool.submit(f"job-{clock.now}-{n}", PROMPT, 40))) == 40
            ended(pool)

    serve(150)
    assert looked() == []  # as fast as it was
    slower[home] = 3.0  # something else on its machine takes most of it
    serve(200)
    happened = looked()
    assert happened[0].startswith(f"SLOWER {home}: the line wrote a token in 1500 ms where it wrote one in 500 (3.0x)")
    assert "computes 3.0x slower than it did, and is counted so for 10 minutes" in happened[0]
    assert happened[1].startswith(f"PLACED 4 layers on {other}")

    serve(100)
    assert looked() == []  # the line is as fast as before: the other device is
    clock.advance(600)
    happened = looked()
    assert happened[0] == f"FORGIVEN {home}: counted as it was measured again" and happened[1].startswith("PLACED 4 layers on ")


def test_on_a_cut_line_the_device_whose_own_passes_grew_is_the_one_counted_slower():
    clock, slower = Clock(), {"a": 1.0, "b": 1.0}

    def device(name):  # neither holds the whole model: it is cut over both
        return DeviceAgent(name, FakeEngine(clock=clock, cost=lambda ref, n: 0.25 * slower[name]), 200, clock=clock)

    devices = {name: device(name) for name in "ab"}
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8,
                clock=clock, peers=True, probe=2)
    looked = lambda: pool.look(lambda name: devices.get(name), "ab")  # noqa: E731

    pool.look(lambda name: devices.get(name), "ab", settle=False)
    for key in list(pool._cap.timings):  # 150 ms a layer: 600 ms a token predicted, a little over what they do
        pool._cap.timings[key] = (Timing(150.0), Source("then"))
    assert pool.settle()[0].startswith("PLACED 2 layers on ")
    first, second = (stage.device for stage in pool.made.serving.plan.chosen.stages)

    def serve(seconds):
        until, n = clock.now + seconds, 0
        while clock.now < until:
            n += 1
            assert len(list(pool.submit(f"job-{clock.now}-{n}", PROMPT, 4))) == 4
            ended(pool)

    serve(150)
    assert looked() == []
    slower[second] = 4.0
    serve(200)
    happened = looked()
    assert happened[0].startswith(f"SLOWER {second}: the line wrote a token in 1250 ms where it wrote one in 500 (2.5x)")
    assert "it computes 4.0x slower than it did" in happened[0]
    assert pool.slowdowns.factors(clock.now) == {second: 4.0}


def slowing_pool(hold=None):
    """Two devices that write half a second a token, times ``slower[name]``; the model whole on one, the other its helper.
    Both measured alike (600 ms a token predicted, a little over what they do). With ``hold``, a device's pass waits
    for ``hold[name]`` (an event) once ``hold["after"]`` more passes have gone."""
    clock, slower = Clock(), {"a": 1.0, "b": 1.0}

    def cost(name):
        def took(ref, n):
            if hold is not None and hold.get(name) is not None:
                hold["after"] -= 1
                if hold["after"] == 0:
                    assert hold[name].wait(10)
            return 0.5 * slower[name]
        return took

    devices = {name: DeviceAgent(name, FakeEngine(clock=clock, cost=cost(name)), 100_000, clock=clock) for name in "ab"}
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=64,
                clock=clock)
    pool.look(lambda name: devices.get(name), "ab", settle=False)
    for key in list(pool._cap.timings):
        pool._cap.timings[key] = (Timing(150.0), Source("then"))
    pool.settle()
    return clock, slower, devices, pool


def serve(pool, clock, seconds, between=lambda: None):
    until, n, answers = clock.now + seconds, 0, []
    while clock.now < until:
        n += 1
        answers.append([token for token, _ in pool.submit(f"job-{clock.now}-{n}", PROMPT, 40)])
        ended(pool)
        between()
    return answers


def test_a_device_found_slow_while_a_job_is_being_written_is_moved_off_only_once_no_job_is():
    import threading

    hold = {}
    clock, slower, devices, pool = slowing_pool(hold)
    looked = lambda: pool.look(lambda name: devices.get(name), "ab")  # noqa: E731
    home = pool.made.serving.plan.chosen.stages[0].device
    other = "b" if home == "a" else "a"
    written = serve(pool, clock, 150)[0]
    assert looked() == []
    slower[home] = 3.0
    serve(pool, clock, 200)
    hold.update({home: threading.Event(), "after": 20})  # the next job stops halfway, still being written
    answer = pool.submit("halfway", PROMPT, 40)
    first = [next(answer)[0] for _ in range(10)]
    happened = looked()
    assert happened[0].startswith(f"SLOWER {home}: ") and happened[1] == "  - laid out again once no job is being written"
    assert pool.made.serving.plan.chosen.stages[0].device == home  # left where it is, under the job
    hold[home].set()
    assert first + [token for token, _ in answer] == written  # the job ends as it would have
    ended(pool)
    clock.advance(16)
    happened = looked()
    assert happened == [f"PLACED 4 layers on {other}; helpers ['{home}']"]


def test_a_device_that_was_busy_with_other_work_of_ours_is_not_counted_slower():
    clock, slower, devices, pool = slowing_pool()
    looked = lambda: pool.look(lambda name: devices.get(name), "ab")  # noqa: E731
    (home, ref), = line_of(pool.made.serving.plan)
    serve(pool, clock, 150)
    assert looked() == []
    slower[home] = 3.0
    others = iter(range(10**6))
    # Between the line's jobs the device writes something of ours that is not the line's: another model's job, say.
    serve(pool, clock, 200, between=lambda: list(devices[home].generate(f"other-{next(others)}", ref, "elsewhere", PROMPT, 10)))
    happened = looked()
    assert len(happened) == 1 and happened[0].startswith(f"SLOWER {home}: ") and "other work of ours" in happened[0]
    assert pool.slowdowns.factors(clock.now) == {}


def _guessing_pool():
    clock = Clock()
    devices = {"a": DeviceAgent("a", FakeEngine(clock=clock, cost=lambda ref, n: 0.1), 100_000, clock=clock)}
    pool = Pool("m", 4, [PROMPT] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=64,
                clock=clock, guesser=("small", 2))
    pool.look(lambda name: devices.get(name), "a", settle=False)
    return pool


def _as_if(pool, weights, **said):
    from dataclasses import replace

    for key, (facts, source) in list(pool._cap.models.items()):
        if key[1][0] == weights:
            pool._cap.models[key] = (replace(facts, **said), source)


def test_nothing_is_guessed_with_a_guesser_whose_jobs_cannot_be_taken_back_part_of_the_way():
    pool = _guessing_pool()
    assert pool._cannot_guess() == ""
    _as_if(pool, "small", takes_back=False, given_back=64)  # it is taken back over several of its own passes: that is not enough
    assert pool._cannot_guess().startswith("nothing is guessed: a job of the guesser small cannot be taken back any number of tokens")
    pool.settle()
    assert pool.made.serving.guesser is None and any(line.startswith("nothing is guessed") for line in pool.made.rests_on)


def test_a_kept_job_is_taken_back_the_least_the_models_devices_say_and_the_prompt_as_read_is_kept_where_that_is_a_number():
    from dataclasses import replace

    pool = _guessing_pool()
    assert pool._goes_back() is None  # nothing is kept
    pool._keep = 3
    assert pool._goes_back() is None and pool._kept() == 3  # any number: only the answered jobs
    _as_if(pool, "m", takes_back=False, given_back=64, goes_back=64)
    assert pool._goes_back() == 64 and pool._kept() == 8  # ... and each as its prompt was read, and two beginnings in common
    assert pool._common() == 2 and pool._common(0) == 0
    pool._keep_common = 0
    assert pool._kept() == 6 and pool._common() == 0  # told to keep none in common
    pool._keep_common = 2
    pool._keep = 0
    assert pool._goes_back() is None and pool._kept() == 0  # (nothing kept: nothing to say of it)
    pool._keep = 3
    _as_if(pool, "small", takes_back=False, given_back=64, goes_back=5)
    assert pool._goes_back() == 64  # (another model's devices say nothing of this one)
    (key, (facts, source)), = [item for item in pool._cap.models.items() if item[0][1][0] == "m"]
    pool._cap.models[("another", key[1])] = (replace(facts, goes_back=7), source)
    assert pool._goes_back() == 7  # the least of the devices that hold it
    pool._cap.models[("another", key[1])] = (replace(facts, goes_back=None), source)  # a layer keeps a matrix there
    assert pool._goes_back() == 0 and pool._kept() == 8


def test_nothing_is_guessed_on_a_main_line_that_takes_back_none_of_a_passs_guesses():
    pool = _guessing_pool()
    _as_if(pool, "m", takes_back=False)  # as measured before devices said what they give back: none, then
    assert pool._cannot_guess() == ""  # (the main line is weighed where it lands)
    pool.settle()
    assert pool.made.serving.guesser is None
    assert any(line.startswith("nothing is guessed: a takes back none of the guesses a pass read") for line in pool.made.rests_on)


def test_a_main_line_that_gives_back_a_passs_guesses_is_guessed_on_though_its_jobs_cannot_be_taken_back_at_any_time():
    pool = _guessing_pool()
    _as_if(pool, "m", takes_back=False, given_back=64)
    pool.settle()
    assert not any("takes back none" in line or "keeps a matrix" in line for line in pool.made.rests_on)


def test_asked_to_it_says_each_stretch_of_the_lines_pace_with_each_devices_share():
    from fjotur.front import pace_said
    from fjotur.pace import Stretch

    said = pace_said("m", Stretch(3, 20.0, {"a": 6.0, "b": 9.5}, 120), ["a", "b"])
    assert said == ("PACE m: a token every 20.0 ms (120 of them, a job alone; a computes 6.0 ms of it; b computes 9.5 ms of it; "
                    "the rest, 4.5 ms, is the way between them and to here)")
    assert pace_said("m", Stretch(3, 20.0, {}, 120), ["a"]) == "PACE m: a token every 20.0 ms (120 of them, a job alone, on one device)"

    clock, slower, devices, pool = slowing_pool()
    pool.say_pace = True
    looked = lambda: pool.look(lambda name: devices.get(name), "ab")  # noqa: E731
    serve(pool, clock, 150)
    paced = [line for line in looked() if line.startswith("PACE ")]
    assert paced and paced[0].startswith("PACE m: a token every 500.0 ms")
    assert looked() == []  # each stretch once


def test_the_front_counts_what_each_model_served_for_the_usage_statistics():
    clock, slower, devices, pool = slowing_pool()
    answers = serve(pool, clock, 100)
    assert pool.served["tokens"] > 0 and pool.served["tokens"] % 40 == 0 and pool.served["carried"] == 0
    assert pool.served["failed"] == {}
    # and, for the pool's record, the line each answer was written on, and how fast the first was
    line = ",".join(sorted(s.device for s in pool.made.serving.plan.chosen.stages))
    assert list(pool.wrote) == [line] and pool.wrote[line]["answers"] == len(answers)
    assert pool.wrote[line]["per_s"] is None  # each written whole before it was read: no time between its tokens as given out
    pool.wrote.clear()
    answer = pool.submit("read slowly", PROMPT, 40)
    next(answer)
    clock.now += 19.5
    assert len(list(answer)) == 39 and pool.wrote[line] == {"answers": 1, "per_s": pytest.approx(2.0)}  # 39 more in 19.5 s
    assert set(pool.whole_bytes()) == {"a", "b"} and all(n > 0 for n in pool.whole_bytes().values())
    pool.say_pace = False
    pool.look(lambda name: devices.get(name), "ab")
    assert pool.pace_ms() == pytest.approx(500.0, rel=0.01)


def test_a_request_coming_and_ending_is_told_so_the_pools_view_says_at_once_whether_it_works():
    hold = {}
    clock, slower, devices, pool = slowing_pool(hold)
    # The job's first pass waits until what was said when it came has been looked at: a job of four tokens could
    # otherwise be written whole on the line's thread before that, and the queue be idle again by then.
    begun = threading.Event()
    hold.update(a=begun, b=begun, after=1)
    told = []
    pool.on_working = lambda: told.append(pool.queue.idle())
    answer = pool.submit("one", PROMPT, 4)
    assert told == [False]  # it came: the line has work
    begun.set()
    list(answer)
    for _ in range(200):  # told on the line's own thread once the job has ended there, a moment after the last token
        if len(told) == 2:
            break
        time.sleep(0.01)
    assert len(told) == 2 and pool.queue.idle()  # it ended
