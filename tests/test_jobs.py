"""The line of waiting jobs: dispatch decisions carried out on devices that
need no model, in this process and behind connections."""

import threading
import time
from types import SimpleNamespace

import pytest
from fake_engine import FakeEngine, Stepped
from test_transport import Network

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Part, Slot
from fjotur.coordinate import generate, helper_job
from fjotur.dispatch import HelpTheWaiting
from fjotur.engine import EngineError
from fjotur.jobs import ENDING_S, JobQueue, LineLost

WHOLE = ChunkRef("m")
FRONT = ChunkRef("m", Part(0, 2, True, False))
BACK = ChunkRef("m", Part(2, None, False, True))
PROMPT = [5, 6, 7]
N = 6


class Devices:
    """Makes devices, either in this process or each behind its own connection."""

    def __init__(self, net):
        self._net, self.agents = net, {}

    def __call__(self, name, *refs, engine=None, seats=1):
        engine = engine or FakeEngine()
        if self._net is not None:
            handle = self._net.device(name, *refs, seats=seats, engine=engine)
            self.agents[name] = self._net.agents[name]
            return handle, engine
        agent = DeviceAgent(name, engine, 1000)
        agent.assign([Slot("0", seats, None, frozenset(refs))])
        self.agents[name] = agent
        return agent, engine


@pytest.fixture(params=["same process", "over connections"])
def device(request):
    if request.param == "same process":
        yield Devices(None)
        return
    net = Network()
    yield Devices(net)
    net.close()


def until(condition, seconds=5.0):
    deadline = time.time() + seconds
    while not condition() and time.time() < deadline:
        time.sleep(0.005)
    return condition()


def heard_of(engine) -> set:
    """The jobs an engine remembers something of. Its devices' threads write and forget them while a test looks:
    the names are taken at once (a copy), never walked over as they change."""
    return {job for _, job in list(engine.history)}


def alone(prompt=PROMPT, n=N):
    agent = DeviceAgent("ref", FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    return list(generate([(agent, WHOLE)], "ref", prompt, n))


def nothing_left(agent, engine, job):
    # the engine forgets a stopped job just after its work has ended
    return until(lambda: not agent.live()["running"] and not job in heard_of(engine))


def test_without_helpers_jobs_are_answered_one_after_another_in_arrival_order(device):
    m, engine = device("m", WHOLE, engine=Stepped())
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], main_seats=1)
    first, second = jobs.submit("a", PROMPT, N), jobs.submit("b", [9, 9], N)
    assert jobs.waiting() == ["b"]
    engine.let(N)
    assert list(first) == [(token, False) for token in alone()]
    assert until(lambda: jobs.waiting() == [])  # b's turn came only when a had ended
    engine.let(N)
    assert list(second) == [(token, False) for token in alone([9, 9])]


def test_a_helper_answers_a_job_that_is_still_waiting_for_the_main_line(device):
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE)
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 1)})
    busy = jobs.submit("a", PROMPT, N)  # holds the main line's only seat, and is going nowhere yet
    answer = list(jobs.submit("b", [9, 9], N))
    assert answer == [(token, True) for token in alone([9, 9])]
    assert until(lambda: jobs.waiting() == [])  # b left the line without ever reaching the main line
    m_engine.let(N)
    assert list(busy) == [(token, False) for token in alone()]
    assert not "b" in heard_of(m_engine) and not jobs.cleanup_errors
    # Once answered, a job is forgotten everywhere: nothing here continues it later.
    assert until(lambda: not m_engine.history and not h_engine.history)
    assert jobs.copies == {"started": 1, "used": 1, "thrown away": 0}


def test_a_slow_helper_is_given_no_copy_it_could_not_finish_in_time(device):
    """With patience, a helper eight times slower than the main line copies a job only once three are ahead of
    it in the line; one as fast copies any waiting job, as it would without."""
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE)
    jobs = JobQueue(HelpTheWaiting(patience=2.0), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 1)}, slower={"h": 8.0})
    busy = jobs.submit("a", PROMPT, N)  # holds the main line's only seat, and is going nowhere yet
    waiting = [jobs.submit(name, [9, 9], N) for name in "bcd"]
    time.sleep(0.2)
    assert jobs.copies["started"] == 0 and not h_engine.history and jobs.waiting() == ["b", "c", "d"]  # none of them has three ahead
    answer = list(jobs.submit("e", [9, 9], N))  # this one has: the helper has time for it
    assert answer == [(token, True) for token in alone([9, 9])]
    assert jobs.copies == {"started": 1, "used": 1, "thrown away": 0}
    m_engine.let(4 * (N + 1))
    assert list(busy) == [(token, False) for token in alone()]
    assert [list(one) for one in waiting] == [[(token, False) for token in alone([9, 9])]] * 3
    assert not "e" in heard_of(m_engine) and not jobs.cleanup_errors

    quick, _ = device("q", WHOLE)
    main, main_engine = device("n", WHOLE, engine=Stepped())
    as_fast = JobQueue(HelpTheWaiting(patience=2.0), [(main, WHOLE)], 1, {"q": ([(quick, WHOLE)], 1)}, slower={"q": 1.0})
    held = as_fast.submit("a", PROMPT, N)
    assert list(as_fast.submit("b", [9, 9], N)) == [(token, True) for token in alone([9, 9])]  # nothing ahead but the one being written
    main_engine.let(N + 1)
    assert list(held) == [(token, False) for token in alone()]


def test_a_seat_is_passed_on_only_when_the_device_says_the_copy_that_lost_has_ended(device):
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE, engine=Stepped())
    # Asking every hundredth of a second: "still running" must mean "ask again", not "give up".
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 1)}, ask_every=0.01)
    x = jobs.submit("x", PROMPT, N)
    a = jobs.submit("a", [9, 9], N)  # waits; the helper holds a copy
    m_engine.let(N)
    assert list(x) == [(token, False) for token in alone()]
    # a's turn on the main line has come: its copy there is inside its first pass.
    assert until(lambda: any(w["job"] == "a" for w in device.agents["m"].live()["running"]))
    h_engine.let(N)
    assert list(a) == [(token, True) for token in alone([9, 9])]  # the helper had the whole answer first
    c = jobs.submit("c", [1, 2], N)
    # The main line's copy of a was told to stop but is still in its pass: its seat is not free.
    time.sleep(0.1)  # many times the asking interval
    assert device.agents["m"].live()["running"] and jobs.waiting() == ["c"]
    assert not "c" in heard_of(m_engine)
    m_engine.let(1 + N)  # the pass a was in, then all of c
    assert list(c) == [(token, False) for token in alone([1, 2])]  # c got the seat, and was not refused it
    h_engine.let(50)
    assert nothing_left(device.agents["m"], m_engine, "a") and not jobs.cleanup_errors
    assert nothing_left(device.agents["h"], h_engine, helper_job("c"))


def test_a_main_line_over_two_devices_is_served_the_same_way(device):
    x, x_engine = device("x", BACK, engine=Stepped())
    y, y_engine = device("y", FRONT)
    h, _ = device("h", WHOLE)
    jobs = JobQueue(HelpTheWaiting(), [(y, FRONT), (x, BACK)], 1, {"h": ([(h, WHOLE)], 1)})
    first = jobs.submit("a", PROMPT, N)
    second = list(jobs.submit("b", [9, 9], N))
    assert second == [(token, True) for token in alone([9, 9])]
    x_engine.let(N)
    assert list(first) == [(token, False) for token in alone()]


def test_two_seats_on_the_main_line_run_two_jobs_at_once(device):
    m, engine = device("m", WHOLE, engine=Stepped(), seats=2)
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], main_seats=2)
    answers = [jobs.submit(name, PROMPT, N) for name in "abc"]
    assert jobs.waiting() == ["c"]
    assert until(lambda: len(device.agents["m"].live()["running"]) == 2)
    engine.let(3 * N)
    assert [list(answer) for answer in answers] == [[(token, False) for token in alone()]] * 3


def test_walking_away_lets_the_next_job_in_and_leaves_nothing_behind(device):
    m, engine = device("m", WHOLE, engine=Stepped())
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], main_seats=1)
    a, b, c = (jobs.submit(name, PROMPT, N) for name in "abc")
    engine.let(2)
    assert [next(a), next(a)] == [(token, False) for token in alone()[:2]]
    b.close()  # never started anywhere
    assert jobs.waiting() == ["c"]
    a.close()  # part way through on the main line
    engine.let(1 + N)
    assert list(c) == [(token, False) for token in alone()]
    assert nothing_left(device.agents["m"], engine, "a") and not jobs.cleanup_errors
    with pytest.raises(StopIteration):
        next(a)


def test_a_job_that_fails_does_not_hold_up_the_line(device):
    class BreaksOnce(FakeEngine):
        def run(self, ref, job, **kwargs):
            if job == "a":
                raise EngineError("this one cannot be computed")
            return super().run(ref, job, **kwargs)

    m, _ = device("m", WHOLE, engine=BreaksOnce())
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], main_seats=1)
    a, b = jobs.submit("a", PROMPT, N), jobs.submit("b", PROMPT, N)
    with pytest.raises(EngineError, match="cannot be computed"):
        list(a)
    assert list(b) == [(token, False) for token in alone()]


def test_helpers_that_could_not_stand_in_are_refused_up_front(device):
    m, _ = device("m", WHOLE)
    other, _ = device("o", ChunkRef("small"))
    with pytest.raises(ValueError, match="not the same model"):
        JobQueue(HelpTheWaiting(), [(m, WHOLE)], 1, {"o": ([(other, ChunkRef("small"))], 1)})
    with pytest.raises(ValueError, match="may not use a device of the main line"):
        JobQueue(HelpTheWaiting(), [(m, WHOLE)], 1, {"m": ([(m, WHOLE)], 1)})
    held, _ = device("held", WHOLE, engine=Stepped())
    jobs = JobQueue(HelpTheWaiting(), [(held, WHOLE)], 1)
    jobs.submit("a", PROMPT, N)  # still being answered
    with pytest.raises(ValueError, match="already in the line"):
        jobs.submit("a", PROMPT, N)


def test_a_name_can_be_used_again_and_the_new_job_starts_from_nothing(device):
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE)
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 1)})
    blocker = jobs.submit("x", [1], N)
    for _ in range(2):  # answered by the helper both times
        assert list(jobs.submit("a", PROMPT, N)) == [(token, True) for token in alone()]
        assert until(lambda: "a" not in jobs._names)
    m_engine.let(N)
    list(blocker)
    assert until(lambda: "x" not in jobs._names)  # the main line's seat is confirmed free
    for _ in range(2):  # and by the main line both times
        answer = jobs.submit("a", PROMPT, N)
        m_engine.let(N)
        assert list(answer) == [(token, False) for token in alone()]
        assert until(lambda: "a" not in jobs._names)
    assert until(lambda: not m_engine.history and not h_engine.history) and not jobs.cleanup_errors


def test_a_seat_whose_device_cannot_be_reached_is_not_given_to_anyone():
    class Unreachable:
        """A device that does the work but cannot be asked whether it has stopped."""

        def __init__(self, agent):
            self._agent, self.name = agent, agent.name

        def __getattr__(self, name):
            return getattr(self._agent, name)

        def idle(self, *args, **kwargs):
            raise ConnectionError("no route to the device")

    devices = Devices(None)
    m, engine = devices("m", WHOLE, engine=Stepped())
    jobs = JobQueue(HelpTheWaiting(), [(Unreachable(m), WHOLE)], main_seats=1)
    a, b = jobs.submit("a", PROMPT, N), jobs.submit("b", PROMPT, N)
    engine.let(3 * N)
    assert list(a) == [(token, False) for token in alone()]
    # b is not started on a seat nobody can vouch for. It was the only seat, so b is told, not left waiting.
    with pytest.raises(LineLost, match="no usable seat left.*no route to the device"):
        list(b)
    assert not "b" in heard_of(engine)
    with pytest.raises(LineLost):
        jobs.submit("c", PROMPT, N)


def test_an_answer_ends_at_its_end_token_whoever_gives_it(device):
    whole = alone(n=12)
    end = whole[4]
    expected = whole[: whole.index(end) + 1]
    assert 1 < len(expected) < 12
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE)
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 1)})
    blocker = jobs.submit("x", [1], 3)
    # The helper's answer is whole as soon as it has ended, well short of the twelve tokens allowed.
    assert list(jobs.submit("a", PROMPT, 12, stop={end})) == [(token, True) for token in expected]
    assert h_engine.steps == len(expected)
    m_engine.let(3)
    list(blocker)
    assert until(lambda: not jobs._names)  # every copy of both jobs has ended: the main line's seat is free
    answer = jobs.submit("b", PROMPT, 12, stop={end})
    m_engine.let(len(expected))  # exactly as many passes as the answer has tokens
    assert list(answer) == [(token, False) for token in expected]
    assert until(lambda: not m_engine.history and not h_engine.history) and not jobs.cleanup_errors


def test_losing_the_last_seat_through_a_copy_that_lost_still_tells_whoever_waits():
    class CannotVouchForA:
        """Answers about every job but "a": for that one it cannot be reached."""

        def __init__(self, agent):
            self._agent, self.name = agent, agent.name

        def __getattr__(self, name):
            return getattr(self._agent, name)

        def idle(self, job, *args, **kwargs):
            if job == "a":
                raise ConnectionError("no route to the device")
            return self._agent.idle(job, *args, **kwargs)

    devices = Devices(None)
    m, m_engine = devices("m", WHOLE, engine=Stepped())
    h, h_engine = devices("h", WHOLE, engine=Stepped())
    jobs = JobQueue(HelpTheWaiting(), [(CannotVouchForA(m), WHOLE)], 1, {"h": ([(h, WHOLE)], 1)})
    x = jobs.submit("x", PROMPT, N)
    a = jobs.submit("a", [9, 9], N)  # waits; the helper holds a copy
    m_engine.let(N)
    assert list(x) == [(token, False) for token in alone()]
    assert until(lambda: any(w["job"] == "a" for w in m.live()["running"]))  # a's copy on the main line, mid-pass
    c = jobs.submit("c", [1, 2], N)  # waits with no copy: the helper's seat is taken,
    d = jobs.submit("d", [3, 4], N)  # and when it frees up the helper takes the newest, which is d
    h_engine.let(N)
    assert list(a) == [(token, True) for token in alone([9, 9])]
    m_engine.let(1)  # the main line's copy of a ends, but nobody can confirm it
    with pytest.raises(LineLost, match="no route to the device"):
        list(c)
    with pytest.raises(LineLost):
        jobs.submit("e", PROMPT, N)
    d.close()


def test_a_copy_that_fails_gives_its_seat_back_only_on_the_devices_word(device):
    class FailsFirst(Stepped):
        def run(self, ref, job, **kwargs):
            out = super().run(ref, job, **kwargs)
            if job == helper_job("b"):
                raise EngineError("the helper broke on this job")
            return out

    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE, engine=FailsFirst())
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 1)})
    a, b = jobs.submit("a", PROMPT, N), jobs.submit("b", [9, 9], N)
    h_engine.let(1)  # the helper's copy of b fails
    m_engine.let(2 * N)
    assert list(a) == [(token, False) for token in alone()]
    assert list(b) == [(token, False) for token in alone([9, 9])]  # the main line answered it at its turn
    assert until(lambda: not jobs._on_helper["h"]) and not jobs.cleanup_errors



def test_a_batch_job_is_given_to_a_helper_which_writes_it_while_the_main_line_writes_others(device):
    """What adds to what the devices write together: the main line never writes the job that was given away."""
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE, engine=Stepped())
    jobs = JobQueue(HelpTheWaiting(patience=2.0, give_margin=1.5), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 1)}, slower={"h": 1.0})
    a = jobs.submit("a", PROMPT, N, kind="batch")  # the main line takes it
    b = jobs.submit("b", [9, 9], N, kind="batch")  # the helper is given it: it is as fast, and b would wait
    c = jobs.submit("c", [8, 8], N, kind="batch")  # waits for whichever is free first
    assert until(lambda: jobs.given["started"] == 1) and jobs.waiting() == ["c"] and jobs.copies["started"] == 0
    h_engine.let(N + 1)
    assert list(b) == [(token, True) for token in alone([9, 9])]  # written by the helper, all of it
    assert not "b" in heard_of(m_engine)  # the main line never heard of it
    assert until(lambda: jobs.given == {"started": 2, "written": 1, "taken back": 0})  # and the helper, free again, is given c
    h_engine.let(N + 1)
    m_engine.let(N + 1)
    assert list(c) == [(token, True) for token in alone([8, 8])]
    assert list(a) == [(token, False) for token in alone()]
    assert until(lambda: jobs.idle() and not jobs._on_helper["h"]) and not jobs.cleanup_errors
    assert jobs.given == {"started": 2, "written": 2, "taken back": 0}
    assert until(lambda: not h_engine.history and not m_engine.history)  # forgotten everywhere once answered



def test_a_helper_of_several_seats_is_given_as_many_batch_jobs_at_once(device):
    """A helper that takes several jobs at once (read off its own curve) is given that many of the waiting batch jobs,
    each written by it alone, while the main line writes its own."""
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE, engine=Stepped(), seats=3)
    jobs = JobQueue(HelpTheWaiting(patience=2.0, give_margin=1.5), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 3)}, slower={"h": 1.0})
    answers = {name: jobs.submit(name, [ord(name), 1], N, kind="batch") for name in "abcde"}
    assert until(lambda: jobs.given["started"] == 3) and jobs.waiting() == ["e"]  # a on the main line; b, c, d on the helper
    h_engine.let(4 * (N + 1))  # e goes to whichever is free first: enough passes for either
    m_engine.let(2 * (N + 1))
    for name, answer in answers.items():
        assert [token for token, _ in answer] == alone([ord(name), 1])
    assert until(lambda: jobs.given["written"] >= 3) and not heard_of(m_engine) & set("bcd")  # counted after the answer is out
    assert until(lambda: jobs.idle()) and not jobs.cleanup_errors

def test_an_interactive_job_is_never_given_away_and_a_slow_helper_is_given_none_with_a_short_line(device):
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE)
    jobs = JobQueue(HelpTheWaiting(patience=2.0, give_margin=1.5), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 1)}, slower={"h": 1.0})
    a = jobs.submit("a", PROMPT, N)
    b = jobs.submit("b", [9, 9], N)  # interactive: copied (and here the copy is used), not given
    assert list(b) == [(token, True) for token in alone([9, 9])]
    assert jobs.given["started"] == 0 and jobs.copies == {"started": 1, "used": 1, "thrown away": 0}
    m_engine.let(N + 1)
    assert list(a) == [(token, False) for token in alone()]

    slow_main, slow_engine = device("n", WHOLE, engine=Stepped())
    phone, phone_engine = device("p", WHOLE)
    line = JobQueue(HelpTheWaiting(patience=2.0, give_margin=1.5), [(slow_main, WHOLE)], 1, {"p": ([(phone, WHOLE)], 1)}, slower={"p": 8.0})
    first = line.submit("a", PROMPT, N, kind="batch")
    rest = [line.submit(name, [9, 9], N, kind="batch") for name in "bcd"]
    time.sleep(0.2)
    assert line.given["started"] == 0 and line.copies["started"] == 0 and not phone_engine.history  # eight times slower: ten would have to be ahead
    slow_engine.let(4 * (N + 1))
    assert list(first) == [(token, False) for token in alone()]
    assert [list(one) for one in rest] == [[(token, False) for token in alone([9, 9])]] * 3


def test_a_helper_that_fails_on_a_job_it_was_given_tells_whoever_reads_and_frees_its_seat(device):
    class FailsLater(Stepped):
        def run(self, ref, job, **kwargs):
            out = super().run(ref, job, **kwargs)
            if job == helper_job("b") and self.passes_of_b >= 2:
                raise EngineError("the helper broke on this job")
            self.passes_of_b += job == helper_job("b")
            return out

        passes_of_b = 0

    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE, engine=FailsLater())
    jobs = JobQueue(HelpTheWaiting(give_margin=1.5), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 1)}, slower={"h": 1.0})
    a = jobs.submit("a", PROMPT, N, kind="batch")
    b = jobs.submit("b", [9, 9], N, kind="batch")
    h_engine.let(5)
    got = []
    with pytest.raises(EngineError, match="the helper broke"):
        for item in b:
            got.append(item)
    assert got == [(token, True) for token in alone([9, 9])[:2]]  # what it wrote before it broke was given out as it came
    assert until(lambda: not jobs._on_helper["h"]) and jobs.given == {"started": 1, "written": 0, "taken back": 0}
    assert not "b" in heard_of(m_engine)  # it is not put back in the line: whoever asked is told
    m_engine.let(N + 1)
    assert list(a) == [(token, False) for token in alone()]


def test_whoever_stops_reading_a_job_a_helper_was_given_frees_the_helper(device):
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE, engine=Stepped())
    jobs = JobQueue(HelpTheWaiting(give_margin=1.5), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 1)}, slower={"h": 1.0})
    a = jobs.submit("a", PROMPT, N, kind="batch")
    b = jobs.submit("b", [9, 9], 50, kind="batch")
    h_engine.let(3)
    assert next(b) == (alone([9, 9], 1)[0], True)
    b.close()  # the reader has gone
    h_engine.let(60)
    assert until(lambda: not jobs._on_helper["h"] and not h_engine.history) and not jobs.cleanup_errors
    m_engine.let(N + 1)
    assert list(a) == [(token, False) for token in alone()]


def test_helpers_come_and_go_under_a_queue_that_keeps_its_jobs_and_its_count_of_seats(device):
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE)
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], 1)
    a, b = jobs.submit("a", PROMPT, N), jobs.submit("b", [9, 9], N)
    assert jobs.waiting() == ["b"] and jobs.free_seats() == 0
    jobs.set_helpers({"h": ([(h, WHOLE)], 1)}, {"h": 1.0})  # a helper comes: the job that waits is copied at once
    assert list(b) == [(token, True) for token in alone([9, 9])]
    c = jobs.submit("c", [8, 8], N)
    assert until(lambda: jobs.copies["started"] == 2)
    jobs.set_helpers({})  # and goes: what waits is the main line's, whose one seat is still a's
    d = jobs.submit("d", [7, 7], N)
    assert jobs.free_seats() == 0 and jobs.copies["started"] == 2
    m_engine.let(3 * (N + 1))
    assert list(a) == [(token, False) for token in alone()]
    assert [token for token, _ in c] == alone([8, 8]) and list(d) == [(token, False) for token in alone([7, 7])]
    assert until(lambda: jobs.idle()) and not jobs.cleanup_errors


def test_a_helper_that_stays_keeps_its_count_of_seats_when_another_goes(device):
    """The helpers are told to the queue anew each time one comes or goes; one that was busy before is busy still."""
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h1, h1_engine = device("h1", WHOLE, engine=Stepped())
    h2, h2_engine = device("h2", WHOLE, engine=Stepped())
    rule = HelpTheWaiting(give_margin=1.5)
    jobs = JobQueue(rule, [(m, WHOLE)], 1, {"h1": ([(h1, WHOLE)], 1), "h2": ([(h2, WHOLE)], 1)}, slower={"h1": 1.0, "h2": 1.0})
    a = jobs.submit("a", PROMPT, N, kind="batch")  # the main line's
    b = jobs.submit("b", [9, 9], N, kind="batch")  # given to one helper
    c = jobs.submit("c", [8, 8], N, kind="batch")  # and to the other
    assert until(lambda: jobs.given["started"] == 2) and jobs.waiting() == []
    busy = {name for name, held in jobs._on_helper.items() if held}
    assert busy == {"h1", "h2"}
    jobs.set_helpers({"h1": ([(h1, WHOLE)], 1)}, {"h1": 1.0})  # h2 goes; h1 is told again, in a list made anew
    d = jobs.submit("d", [7, 7], N, kind="batch")
    time.sleep(0.2)
    assert jobs.given["started"] == 2 and jobs.waiting() == ["d"]  # h1 is still writing: it is given nothing more
    assert len(h1.live()["running"]) <= 1
    for engine in (h1_engine, h2_engine):
        engine.let(N + 1)
    assert until(lambda: jobs.given["started"] == 3)  # only once it has done is h1 given d
    h1_engine.let(N + 1)
    m_engine.let(N + 1)
    assert sorted(len(list(one)) for one in (a, b, c, d)) == [N] * 4
    assert until(lambda: jobs.idle()) and not jobs.cleanup_errors


def test_a_helper_that_will_not_begin_a_job_it_was_given_costs_the_job_nothing(device):
    """Nothing of the job has been given out: it goes back to its place in the line, and the main line writes it."""
    m, m_engine = device("m", WHOLE, engine=Stepped())
    h, h_engine = device("h", WHOLE)
    jobs = JobQueue(HelpTheWaiting(give_margin=1.5), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 1)}, slower={"h": 1.0})
    device.agents["h"].assign([])  # the helper no longer holds the model, and the queue has not been told
    a = jobs.submit("a", PROMPT, N, kind="batch")
    b = jobs.submit("b", [9, 9], N, kind="batch")  # given to the helper, which refuses it
    c = jobs.submit("c", [8, 8], N, kind="batch")
    assert until(lambda: jobs.given["taken back"] >= 1)
    m_engine.let(3 * (N + 1))
    assert list(a) == [(token, False) for token in alone()]
    assert list(b) == [(token, False) for token in alone([9, 9])]  # at its turn, on the main line
    assert list(c) == [(token, False) for token in alone([8, 8])]
    assert jobs.given["written"] == 0 and jobs.given["taken back"] == jobs.given["started"] == 2 and jobs.copies["started"] == 0
    assert until(lambda: jobs.idle()) and not jobs._on_helper["h"]


def test_a_batch_job_steps_aside_for_an_interactive_one_on_a_full_main_line_and_says_so_to_its_reader(device):
    """One seat, a batch job on it: an interactive job that comes stops it after the token it is on, takes the seat,
    and the batch job's reader gets every token written so far, then ``Yielded`` (``Carried`` puts it in again)."""
    from fjotur.jobs import Yielded

    m, m_engine = device("m", WHOLE, engine=Stepped())
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], 1, yields=True)
    batch = jobs.submit("b", PROMPT, N, kind="batch")
    m_engine.let(3)  # it reads its prompt and writes two tokens
    got = [next(batch), next(batch)]
    chat = jobs.submit("c", [9, 9], N)
    m_engine.let(4)  # the token it is on, and the passes its device may have begun after it (behind a connection, a few)
    seen = list(got)
    with pytest.raises(Yielded):
        for item in batch:
            seen.append(item)
    assert [token for token, _ in seen] == alone()[: len(seen)] and len(seen) < N  # what it wrote, as alone
    assert until(lambda: jobs.waiting() == []) and jobs.stepped_aside == 1  # the interactive one took the seat
    m_engine.let(N + 1)
    assert [token for token, _ in chat] == alone([9, 9])
    assert until(lambda: jobs.idle()) and not jobs.cleanup_errors


def test_without_yields_a_batch_job_keeps_its_seat_and_the_interactive_one_waits(device):
    m, m_engine = device("m", WHOLE, engine=Stepped())
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], 1)
    batch = jobs.submit("b", PROMPT, N, kind="batch")
    m_engine.let(2)
    next(batch)
    chat = jobs.submit("c", [9, 9], N)
    m_engine.let(2 * (N + 1))
    assert [token for token, _ in batch][-1:] and [token for token, _ in chat] == alone([9, 9])
    assert jobs.stepped_aside == 0


def test_a_job_goes_only_to_the_machines_it_may_and_waits_for_a_line_within_them():
    from fjotur.jobs import Outside

    main = [(device_named("pc.card"), WHOLE)]
    helper = [(device_named("mbp.cpu"), WHOLE)]
    line = JobQueue(HelpTheWaiting(give_margin=1.0), main, 1, {"mbp.cpu": (helper, 1)})
    with pytest.raises(Outside, match="pc.card"):
        line.submit("far", PROMPT, 3, machines=["mbp"])
    first = line.submit("first", PROMPT, 30, kind="batch", machines=["pc"])  # holds the one seat of the main line
    kept = line.submit("kept", PROMPT, 3, kind="batch", machines=["pc"])  # waits: the helper is not one it may go to
    free = line.submit("free", PROMPT, 3, kind="batch")  # may go anywhere: the helper takes it
    assert list(free) and line.given["started"] == 1
    assert len(list(first)) == 30 and len(list(kept)) == 3 and line.given["started"] == 1  # the main line wrote "kept"


def device_named(name):
    agent = DeviceAgent(name, FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    return agent


def test_the_wait_for_a_seat_is_reckoned_from_how_long_the_last_jobs_held_theirs(device):
    m, engine = device("m", WHOLE, engine=Stepped())
    now = [0.0]
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], main_seats=1, clock=lambda: now[0])
    assert jobs.expected_wait() == 0.0  # a seat is free
    first = jobs.submit("a", PROMPT, N)
    assert until(lambda: jobs.free_seats() == 0)
    assert jobs.expected_wait() is None  # all taken, and no job has given a seat up yet to reckon from
    now[0] = 10.0
    engine.let(N)
    list(first)
    assert until(lambda: jobs.free_seats() == 1)
    second, third = jobs.submit("b", PROMPT, N), jobs.submit("c", [9, 9], N)
    assert until(lambda: jobs.waiting() == ["c"])
    # One waits already behind the job that holds the seat: that holding's half, then one whole one.
    assert jobs.expected_wait() == pytest.approx(10.0 * 1.5)
    batch = jobs.submit("d", [8, 8], N, kind="batch")
    assert jobs.expected_wait() == pytest.approx(10.0 * 1.5)  # a batch job waiting is not ahead of an interactive one
    engine.let(3 * N)
    for answer in (second, third, batch):
        list(answer)
    assert until(lambda: jobs.idle())


def ends_when_let(agent):
    """The device says a job has ended only once it is let: the moment between an answer's last token and that."""
    let, idle = threading.Event(), agent.idle

    def slowly(*asked):
        assert let.wait(10)
        return idle(*asked)

    agent.idle = slowly
    return let


@pytest.mark.parametrize("ending", ["answered whole", "its reader left"])
def test_a_seat_whose_job_writes_no_more_is_no_wait_for_whoever_asks_next(device, ending):
    """One person's tool asks again the moment it has the answer. The seat is given up a little later, and by the last
    answers, five minutes each, the next was told to come back in two and a half minutes."""
    m, engine = device("m", WHOLE, engine=Stepped())
    now = [0.0]
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], main_seats=1, clock=lambda: now[0])
    jobs._held_for.extend([300.0] * 3)
    first = jobs.submit("a", PROMPT, N)
    assert until(lambda: jobs.free_seats() == 0) and jobs.expected_wait() == pytest.approx(150.0)  # still being written
    let = ends_when_let(m)
    if ending == "answered whole":
        engine.let(N)
        assert len(list(first)) == N
    else:
        engine.let(1)
        next(iter(first))
        first.close()
    assert jobs.free_seats() == 0 and jobs.expected_wait() == 0.0
    now[0] = ENDING_S - 1
    assert jobs.expected_wait() == 0.0
    now[0] = ENDING_S  # its device does not say that it ended: when the seat will be free is not known any more than before
    assert jobs.expected_wait() == pytest.approx(150.0)
    now[0] = 0.0
    second = jobs.submit("b", [9, 9], N)
    assert jobs.waiting() == ["b"] and jobs.expected_wait() == pytest.approx(150.0)  # a third would wait for b
    engine.let(2 * N)
    let.set()
    assert len(list(second)) == N


@pytest.mark.parametrize("ending", ["the main line wrote it", "the helper wrote it", "its reader left", "its reader left in the middle"])
def test_nor_is_the_seat_of_a_job_that_a_helper_computes_as_well(device, ending):
    """A job that waited has a copy on a helper, and one on the main line once a seat is free. Whichever's answer is
    used, the seat is about to be free from then on, though the job itself is done with before the other copy has stopped."""
    m, main = device("m", WHOLE, engine=Stepped())
    h, helper = device("h", WHOLE, engine=Stepped())
    jobs = JobQueue(HelpTheWaiting(), [(m, WHOLE)], 1, {"h": ([(h, WHOLE)], 1)})
    jobs._held_for.extend([300.0] * 3)
    first, both = jobs.submit("a", PROMPT, N), jobs.submit("b", [9, 9], N)
    assert until(lambda: jobs.copies["started"] == 1)
    main.let(N)
    assert len(list(first)) == N and until(lambda: "b" in jobs._on_main)
    let = ends_when_let(m)
    if ending == "its reader left":
        both.close()  # with nothing of either copy read yet
    elif ending == "its reader left in the middle":
        main.let(1)
        next(iter(both))
        both.close()
    else:
        (main if ending == "the main line wrote it" else helper).let(N)
        assert len(list(both)) == N
    assert jobs.expected_wait() == 0.0
    let.set()
    main.let(5 * N)
    helper.let(5 * N)
    assert until(lambda: jobs.free_seats() == 1) and not jobs._ending


def test_a_seat_that_was_lost_is_taken_off_once():
    jobs = JobQueue(HelpTheWaiting(), [(device_named("pc.card"), WHOLE)], main_seats=2)
    jobs._held_for.extend([300.0] * 3)
    with jobs._lock:  # as a job whose device could not be asked whether it ended leaves it
        jobs._on_main.add("gone")
        jobs._ending["gone"] = jobs._clock()  # it wrote no more just before: nor is its seat about to be free
        jobs._seat_lost(SimpleNamespace(name="gone"))
    assert jobs.free_seats() == 1 and jobs.expected_wait() == 0.0
    jobs._on_main.add("busy")  # the other is held as well: one ahead, over the one seat there is, and never fewer than none
    assert jobs.free_seats() == 0 and jobs.expected_wait() == pytest.approx(150.0)


def test_no_room_is_said_in_one_sentence_with_the_numbers_the_device_gave():
    from fjotur.jobs import NoRoomHere

    long = "no device had room for this request within 60 s: the card has no memory of its own left for a job ..."
    assert NoRoomHere(long, 4096, 2048).brief == ("no device had room to remember 4096 positions for this request"
                                                  " (it stopped after reading 2048 tokens of it)")
    assert NoRoomHere(long, 4096).brief == "no device had room to remember 4096 positions for this request"
    assert NoRoomHere(long, None, 512).brief == "no device had room for this request (it stopped after reading 512 tokens of it)"
    assert NoRoomHere(long).brief == "no device had room for this request" and str(NoRoomHere(long)) == long
