import threading

from fjotur.front import Rounds
from fjotur.host.supervise import Rules, Supervisor
from fjotur.host.watchdog import FrontWatch


class Front:
    """What the watchdog reads, made up."""

    def __init__(self):
        self.now, self.answers, self.state, self.age = 0.0, True, {"looking_for_s": 0.0, "ready": True, "unserved_recently": 0}, 1.0
        self.said = []

    def watch(self, **rules):
        return FrontWatch(lambda: self.answers, lambda: (self.state, self.age), lambda: self.now, say=self.said.append, **rules)

    def run(self, watch, seconds, step=10.0):
        """What the watchdog says over ``seconds``: the reasons it gave to start the front again."""
        reasons, end = [], self.now + seconds
        while self.now < end:
            self.now += step
            if why := watch.look():
                reasons.append(why)
                watch.started()
        return reasons


def test_an_idle_front_holding_no_model_is_left_alone():
    front = Front()
    watch = front.watch()
    assert front.run(watch, 3 * 3600) == []


def test_a_look_that_runs_long_while_requests_are_turned_away_starts_the_front_again():
    front = Front()
    watch = front.watch()
    front.state.update(looking_for_s=200.0, unserved_recently=4)
    assert front.run(watch, 60) == []  # a model being laid out takes minutes
    front.state["looking_for_s"] = 320.0
    assert front.run(watch, 10) == ["a look at the devices has run 320 s while requests were turned away"]


def test_a_long_look_with_no_one_waiting_is_given_longer():
    front = Front()
    watch = front.watch()
    front.state["looking_for_s"] = 900.0
    assert front.run(watch, 60) == []
    front.state["looking_for_s"] = 1900.0
    assert front.run(watch, 10) == ["a look at the devices has run 1900 s"]


def test_an_entry_that_stops_answering_three_times_in_a_row():
    front = Front()
    watch = front.watch()
    assert front.run(watch, 30) == []  # it has answered
    front.answers = False
    assert front.run(watch, 20) == []
    front.answers = True  # once more and the count starts over
    assert front.run(watch, 10) == []
    front.answers = False
    assert front.run(watch, 30) == ["its HTTP entry did not answer 3 times in a row"]


def test_a_front_that_never_gets_to_take_requests():
    front = Front()
    watch = front.watch()
    front.state["ready"] = False
    assert front.run(watch, 800) == []  # its first look lays models out: it is given fifteen minutes
    assert front.run(watch, 200) == ["it has not taken requests 910 s after it was started"]


def test_a_watch_over_the_devices_that_stopped_going_round_starts_the_front_again():
    front = Front()
    watch = front.watch()
    front.state["watched_s"] = 100.0
    assert front.run(watch, 30) == []  # a round that talks to the meeting point may take a while
    front.state["watched_s"] = 130.0
    assert front.run(watch, 10) == ["its watch over the devices has not gone round for 130 s"]


def test_a_watch_held_by_a_long_look_is_left_to_the_look_s_own_limits():
    front = Front()
    watch = front.watch()
    front.state.update(watched_s=600.0, looking_for_s=590.0)  # laying a model out: the round is the look
    assert front.run(watch, 60) == []


def test_a_front_that_has_not_gone_round_yet_is_not_counted_as_stopped():
    front = Front()
    watch = front.watch()
    front.state["watched_s"] = None  # an older front, or one not yet at its first round
    assert front.run(watch, 600) == []


def test_a_front_that_no_longer_says_how_it_stands():
    front = Front()
    watch = front.watch()
    front.age = 120.0
    assert front.run(watch, 30) == []  # just started: its file may be from before
    assert front.run(watch, 40) == ["it has not said how it stands for over 60 s"]


def test_at_most_three_restarts_an_hour_then_it_is_said_once_and_left():
    front = Front()
    watch = front.watch()
    front.state["looking_for_s"] = 5000.0
    assert len(front.run(watch, 600)) == 3
    assert sum("left as it is" in line for line in front.said) == 1
    front.now += 3600
    assert len(front.run(watch, 10)) == 1  # an hour on, it may try again


class Process:
    def __init__(self):
        self.stdout, self.stdin, self.ended, self.pid = iter(()), self, None, 1

    def close(self):
        self.ended = 0

    def poll(self):
        return self.ended

    def wait(self, timeout=None):
        return self.ended

    def kill(self):
        self.ended = -9


def test_a_restart_stops_the_front_and_starts_it_again_at_once_without_counting_as_an_end():
    clock, started, said = [0.0], [], []

    def spawn(command):
        started.append(Process())
        return started[-1]

    supervisor = Supervisor({"front": ["front"]}, spawn, say=said.append, clock=lambda: clock[0], rules=Rules())
    supervisor.step()
    supervisor.restart("front", "a look at the devices has run 1900 s")
    supervisor.step()
    assert len(started) == 2 and started[0].ended == 0  # the first asked to stop (its input closed), the second running
    assert supervisor.workers["front"].ends == [] and "RESTARTING front: a look at the devices has run 1900 s" in said


def test_a_front_whose_long_look_at_the_devices_has_just_ended_is_not_taken_for_one_whose_watch_stopped():
    """A round of the watch is over only after its look and what follows it (weighing the contexts, saying what each
    device holds). A look that took minutes, as when devices that came back are measured again, leaves a few seconds
    where no look runs and the round is minutes old: the watch goes on, and is given its time from when it was last
    seen looking."""
    front = Front()
    watch = front.watch()
    front.state.update(looking_for_s=190.0, watched_s=195.0)
    assert front.run(watch, 20) == []
    front.state.update(looking_for_s=0.0, watched_s=205.0)  # the look has ended, the round has not yet
    assert front.run(watch, 20) == []
    front.state["watched_s"] = 3.0
    assert front.run(watch, 600) == []
    front.state.update(looking_for_s=150.0, watched_s=155.0)
    assert front.run(watch, 10) == []
    front.state.update(looking_for_s=0.0, watched_s=280.0)  # ... but one that stays there after its look is stuck
    assert front.run(watch, 110) == []
    front.state["watched_s"] = 300.0
    assert front.run(watch, 20) == ["its watch over the devices has not gone round for 300 s"]


class Heard(Process):
    """A worker that keeps what is written to its input, and when that input was closed."""

    def __init__(self, takes=True):
        super().__init__()
        self.got, self.takes = [], takes

    def write(self, text):
        if not self.takes:
            raise BrokenPipeError("it reads no more")
        self.got.append(text)

    def flush(self):
        pass

    def close(self):
        self.got.append("its input closed")
        super().close()


def test_a_front_started_again_as_stuck_is_written_a_line_before_its_input_is_closed():
    """What the host asks of a front it takes for stuck (where its threads stand) is written to its input before that
    is closed. One whose input takes no line any more is said so, and stopped and started again all the same."""
    started, said = [], []

    def spawn(command):
        started.append(Heard(takes=len(started) != 1))
        return started[-1]

    supervisor = Supervisor({"front": ["front"]}, spawn, say=said.append, clock=lambda: 0.0, rules=Rules())
    supervisor.step()
    supervisor.restart("front", "its watch over the devices has not gone round for 202 s", first='{"threads": true}')
    assert started[0].got == ['{"threads": true}\n', "its input closed"] and started[0].ended == 0
    supervisor.step()
    supervisor.restart("front", "its watch over the devices has not gone round for 130 s", first='{"threads": true}')
    assert started[1].got == ["its input closed"] and said.count("NOT ASKED front: its input takes no line") == 1
    supervisor.step()
    assert len(started) == 3 and said.count("STOPPED front") == 2
    supervisor.restart("front", "a look at the devices has run 1900 s")  # no line: nothing is written
    assert started[2].got == ["its input closed"]


def test_a_front_that_reads_nothing_while_its_input_is_full_does_not_hold_its_restart():
    """A write to a full pipe nobody reads waits for good. The line asked first must not keep the host there: such a
    front is ended at once, and the next is started."""
    import threading

    class Full(Heard):
        def __init__(self):
            super().__init__()
            self.gone = threading.Event()

        def write(self, text):
            self.gone.wait(20)
            raise BrokenPipeError("nothing holds the other end")

        def kill(self):
            super().kill()
            self.gone.set()

    started, said = [], []

    def spawn(command):
        started.append(Full() if not started else Heard())
        return started[-1]

    supervisor = Supervisor({"front": ["front"]}, spawn, say=said.append, clock=lambda: 0.0, rules=Rules(tell_grace=0.05))
    supervisor.step()
    done = threading.Thread(target=lambda: supervisor.restart("front", "its watch over the devices has not gone round for 300 s",
                                                               first='{"threads": true}'), daemon=True)
    done.start()
    done.join(5)
    assert not done.is_alive() and started[0].gone.is_set()  # (ended, not waited on)
    assert "NOT ASKED front: the line was not written within 0.05 s; it is ended at once" in said and "STOPPED front" in said
    assert started[0].got == ["its input closed"]  # (the write over, its input is closed as any other's)
    supervisor.step()
    assert len(started) == 2 and supervisor.workers["front"].ends == []


def test_a_front_whose_input_stays_held_by_the_line_not_written_is_ended_without_closing_it():
    """Ending a worker need not end what holds the other end of its input (something it started may), and closing an
    input waits for the write that holds it: the restart goes on without closing that one."""
    import threading

    let_go = threading.Event()

    class Held(Heard):
        killed = False

        def write(self, text):
            let_go.wait(20)
            raise BrokenPipeError("nothing holds the other end")

        def close(self):
            let_go.wait(20)
            super().close()

        def kill(self):
            self.killed = True
            super().kill()

    started, said = [], []

    def spawn(command):
        started.append(Held() if not started else Heard())
        return started[-1]

    supervisor = Supervisor({"front": ["front"]}, spawn, say=said.append, clock=lambda: 0.0, rules=Rules(tell_grace=0.05))
    supervisor.step()
    done = threading.Thread(target=lambda: supervisor.restart("front", "its watch over the devices has not gone round for 300 s",
                                                               first='{"threads": true}'), daemon=True)
    done.start()
    done.join(5)
    try:
        assert not done.is_alive() and started[0].killed and started[0].got == [] and "STOPPED front" in said
        supervisor.step()
        assert len(started) == 2
    finally:
        let_go.set()


class Talking(Process):
    """A worker whose lines are given to it as the test goes: what it says of the jobs it computes for."""

    def __init__(self):
        super().__init__()
        import queue

        self.lines = queue.Queue()
        self.stdout = iter(self.lines.get, None)

    def say(self, line):
        self.lines.put(line + "\n")


def test_a_restart_that_can_wait_waits_until_the_unit_computes_for_nobody():
    import time

    started, said = [], []

    def spawn(command):
        started.append(Talking())
        return started[-1]

    def heard(worker, line):  # its lines are read on a thread of their own
        for _ in range(200):
            if supervisor.workers[worker].working == int(line.split()[1]):
                return
            time.sleep(0.01)
        raise AssertionError(f"{worker} was not heard saying {line}")

    supervisor = Supervisor({"cpu": ["serve"]}, spawn, say=said.append, clock=lambda: 0.0, rules=Rules())
    supervisor.step()
    started[0].say("WORKING 2")
    heard("cpu", "WORKING 2")
    supervisor.restart_when_idle("cpu", "its model is laid out to be mapped")
    supervisor.restart_when_idle("cpu", "its model is laid out to be mapped")  # asked again on the next look: said once
    supervisor.step()
    assert len(started) == 1 and started[0].ended is None  # two questions half answered: it keeps computing
    assert said.count("RESTARTING cpu once its 2 job(s) are done: its model is laid out to be mapped") == 1
    started[0].say("WORKING 0")
    heard("cpu", "WORKING 0")
    supervisor.step()  # stopped, its input closed
    supervisor.step()  # started again
    assert len(started) == 2 and started[0].ended == 0 and "RESTARTING cpu: its model is laid out to be mapped" in said
    assert supervisor.workers["cpu"].restart_after is None and supervisor.workers["cpu"].ends == []
    started[1].say("WORKING 1")
    heard("cpu", "WORKING 1")
    supervisor.step()
    assert len(started) == 2  # nothing waits to restart it now


def test_a_restart_that_can_wait_is_at_once_for_a_unit_computing_for_nobody():
    started, said = [], []

    def spawn(command):
        started.append(Process())
        return started[-1]

    supervisor = Supervisor({"cpu": ["serve"]}, spawn, say=said.append, clock=lambda: 0.0, rules=Rules())
    supervisor.step()
    supervisor.restart_when_idle("cpu", "its model is laid out to be mapped")
    supervisor.step()
    assert len(started) == 2 and started[0].ended == 0


def watched_front(longest=300.0):
    """A front whose watch is told of as the front tells it (``front.Rounds``)."""
    front = Front()
    rounds = Rounds(lambda: front.now, longest)
    rounds.went_round()
    tell = lambda: front.state.update(watched_s=rounds.since())  # noqa: E731
    return front, rounds, tell


def test_a_round_of_many_searches_is_not_taken_for_a_stopped_one():
    front, rounds, tell = watched_front()
    watch, reasons = front.watch(), []
    for _ in range(29):  # ten seconds each: 290 s in one round
        tell()
        reasons += front.run(watch, 10)
        rounds.searched()
    assert reasons == []


def test_searches_count_from_the_first_of_a_round_however_long_ago_the_round_before_ended():
    front, rounds, _ = watched_front()
    front.now = 900.0  # (a look of minutes comes before them in the round)
    rounds.searched()
    front.now = 1199.0
    rounds.searched()
    assert rounds.since() == 0.0
    front.now = 1201.0
    rounds.searched()
    assert rounds.since() == 2.0  # its time is up
    rounds.went_round()
    rounds.searched()
    front.now = 1300.0
    rounds.searched()
    assert rounds.since() == 0.0  # the next round has its own


def test_a_watch_held_by_anything_else_is_started_again_as_soon_as_before():
    front, rounds, tell = watched_front()
    watch, reasons = front.watch(), []
    rounds.searched()  # at 0 s; then it is held, and no search ends
    while not reasons:
        tell()
        reasons += front.run(watch, 10)
    assert len(reasons) == 1 and reasons[0].startswith("its watch over the devices has not gone round") and front.now <= 140


def test_searches_without_end_do_not_hold_the_watchdog_off_for_ever():
    front, rounds, tell = watched_front()
    watch, reasons = front.watch(), []
    while not reasons and front.now < 7200:
        tell()
        reasons += front.run(watch, 10)
        rounds.searched()  # (every ten seconds, without end)
    assert len(reasons) == 1 and 300 + 120 <= front.now <= 300 + 150


def test_what_another_thread_searches_says_nothing_of_the_watch():
    front, rounds, _ = watched_front()
    front.now = 100.0
    other = threading.Thread(target=rounds.searched)
    other.start()
    other.join()
    assert rounds.since() == 100.0
    rounds.searched()
    assert rounds.since() == 0.0
    assert Rounds(lambda: 5.0).since() is None  # not yet at its first round
