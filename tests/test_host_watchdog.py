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
