import threading
import time

import pytest

from fjotur.warmth import COLD, WARM, Kept, Warmth


class Device:
    """A device that loads what it is assigned: ``assigned`` is what it was sent, in order."""

    def __init__(self, fail=False, gate=None):
        self.assigned, self.table, self.fail, self.gate = [], (), fail, gate

    def assign(self, rows):
        if self.gate is not None:
            self.gate.wait(5)
        if self.fail and rows:
            raise RuntimeError("no room")
        self.assigned.append(tuple(rows))
        self.table = tuple(rows)

    def run(self):
        return "ran"


def test_a_cold_model_keeps_its_rows_and_loads_them_at_the_first_request_then_lets_go_when_idle():
    now = [0.0]
    warmth = Warmth(idle_after=300.0, clock=lambda: now[0])
    a, b = Device(), Device()
    ka, kb = warmth.kept(a), warmth.kept(b)
    ka.assign(["row-a"])
    kb.assign(["row-b"])
    assert a.assigned == [] and b.assigned == [] and ka.table == ("row-a",)  # laid out, nothing loaded
    assert ka.run() == "ran"  # the rest is the device's own
    warmth.asked([ka, kb])
    assert warmth.state == WARM and a.assigned == [("row-a",)] and b.assigned == [("row-b",)]
    warmth.asked([ka, kb])
    assert len(a.assigned) == 1  # already warm: not sent again
    now[0] = 200.0
    assert not warmth.look([ka, kb], working=False)  # not idle long enough
    now[0] = 250.0
    assert not warmth.look([ka, kb], working=True)  # work being done keeps it warm
    now[0] = 549.0
    assert not warmth.look([ka, kb], working=False)
    now[0] = 551.0
    assert warmth.look([ka, kb], working=False) and warmth.state == COLD
    assert a.assigned[-1] == () and b.assigned[-1] == () and ka.table == ("row-a",)  # let go, its rows kept
    warmth.asked([ka, kb])
    assert a.assigned[-1] == ("row-a",)  # loaded again


def test_while_warm_a_new_layout_is_sent_at_once_and_rows_given_up_are_given_up_even_cold():
    warmth = Warmth(idle_after=60.0, clock=lambda: 0.0)
    a = Device()
    ka = warmth.kept(a)
    ka.assign(["old"])
    warmth.asked([ka])
    ka.assign(["new"])
    assert a.assigned[-1] == ("new",)
    cold = Warmth(idle_after=60.0, clock=lambda: 0.0)
    b = Device()
    kb = cold.kept(b)
    kb.assign([])  # nothing to hold: said at once (it may have held something before)
    assert kb.holds is False


def test_a_device_that_will_not_load_leaves_the_model_cold_and_the_request_is_told():
    warmth = Warmth(idle_after=60.0, clock=lambda: 0.0)
    ok, bad = warmth.kept(Device()), warmth.kept(Device(fail=True))
    ok.assign(["a"])
    bad.assign(["b"])
    with pytest.raises(RuntimeError, match="no room"):
        warmth.asked([ok, bad])
    assert warmth.state == COLD


def test_requests_that_come_while_it_loads_wait_for_the_one_load():
    gate = threading.Event()
    warmth = Warmth(idle_after=60.0, clock=lambda: 0.0)
    device = Device(gate=gate)
    kept = warmth.kept(device)
    kept.assign(["r"])
    callers = [threading.Thread(target=warmth.asked, args=([kept],)) for _ in range(3)]
    for c in callers:
        c.start()
    gate.set()
    for c in callers:
        c.join(5)
    assert device.assigned == [("r",)] and warmth.state == WARM


def test_the_page_is_told_the_state_and_when_a_warm_model_will_be_let_go():
    warmth = Warmth(idle_after=300.0, clock=lambda: 0.0)
    assert warmth.said() == {"state": "cold", "idle_after_s": 300.0}
    kept = warmth.kept(Device())
    kept.assign(["r"])
    warmth.asked([kept])
    said = warmth.said()
    assert said["state"] == "warm" and said["cold_at"] > 0
    assert isinstance(kept, Kept) and warmth.kept(kept) is kept  # not wrapped twice


def test_a_device_that_still_holds_rows_from_a_front_before_lets_them_go_while_cold():
    warmth = Warmth(idle_after=300.0, clock=lambda: 0.0)
    device = Device()
    device.table = ("old-row",)  # loaded for the front that ran before this one
    kept = warmth.kept(device)
    assert kept.holds
    warmth.look([kept], working=False)
    assert device.assigned == [()] and not kept.holds and kept.table == ("old-row",)  # let go, its rows kept
    warmth.asked([kept])
    assert device.assigned[-1] == ("old-row",)


def test_while_warming_the_page_is_told_each_devices_progress_and_the_seconds_left():
    gate, now = threading.Event(), [0.0]

    class Loading(Device):
        def __init__(self, name, says=True):
            super().__init__(gate=gate)
            self.name, self.says = name, says

        def loading(self):
            if not self.says:
                raise NotImplementedError("loading")  # a device of a version before this
            return {"done": 30, "total": 100}

    warmth = Warmth(idle_after=60.0, clock=lambda: now[0])
    warmth.WATCH_EVERY = 0.01
    card, old = warmth.kept(Loading("pc.card")), warmth.kept(Loading("pc.cpu", says=False))
    card.assign(["c"])
    old.assign(["o"])
    asking = threading.Thread(target=warmth.asked, args=([card, old],))
    asking.start()
    for _ in range(200):
        if warmth.progress.get("pc.card", {}).get("done") == 30:
            break
        threading.Event().wait(0.01)
    now[0] = 3.0
    said = warmth.said()
    assert said["state"] == "warming" and said["devices"]["pc.card"] == {"done": 30, "total": 100, "ready": False}
    assert said["devices"]["pc.cpu"] == {"done": None, "total": None, "ready": False} and said["eta_s"] is None  # one cannot say
    warmth.progress["pc.cpu"]["ready"] = True  # the one that cannot say has loaded
    assert warmth.eta() == 7.0  # 30 of 100 in 3 s: 7 s more
    gate.set()
    asking.join(5)
    assert warmth.state == "warm" and "devices" not in warmth.said()


def test_the_device_itself_stays_reachable_behind_what_the_pool_keeps():
    asked = []

    class Remote(Device):
        @property
        def table(self):
            asked.append("table")
            return ()

        @table.setter
        def table(self, value):
            pass

    kept = Warmth(idle_after=60.0, clock=lambda: 0.0).kept(Remote())
    asked.clear()
    kept.assign(["r"])
    assert kept.table == ("r",) and asked == []  # what the pool keeps: no round trip
    kept.agent.table
    assert asked == ["table"]  # the device itself, as a look asks it whether it is still there


def test_whoever_shows_it_is_told_at_once_when_it_starts_warming_as_it_goes_and_when_it_is_warm():
    """Loading a small model is quicker than the pool's usual interval between saying where it stands: what the page
    reads is written as it changes, not at the next look."""
    gate, seen = threading.Event(), []

    class Loading(Device):
        def __init__(self):
            super().__init__(gate=gate)
            self.name, self.done = "pc.card", 10

        def loading(self):
            self.done = min(self.done + 10, 90)
            return {"done": self.done, "total": 100}

    warmth = Warmth(idle_after=60.0)
    warmth.WATCH_EVERY = 0.01
    warmth.changed = lambda: seen.append(warmth.said())
    card = warmth.kept(Loading())
    card.assign(["c"])
    asking = threading.Thread(target=warmth.asked, args=([card],))
    asking.start()
    for _ in range(300):
        if any(s.get("devices", {}).get("pc.card", {}).get("done") for s in seen):
            break
        threading.Event().wait(0.01)
    gate.set()
    asking.join(5)
    assert warmth.told()
    states = [s["state"] for s in seen]
    assert states[0] == "warming" and states[-1] == "warm"
    assert any(s["state"] == "warming" and s["devices"]["pc.card"]["done"] for s in seen)  # each step of the way
    before = len(seen)
    warmth.changed = lambda: (_ for _ in ()).throw(OSError("disk full"))  # one that cannot be told stops nothing
    warmth.look([card], working=False)
    assert warmth.state == "warm" and warmth.told() and len(seen) == before



def test_a_device_that_could_not_be_asked_once_is_asked_again_and_one_that_is_ready_says_so_without_sizes():
    """Asking how far a device has come can fail while it loads (no connection free, an answer late): it is asked
    again, not given up. A device that has its rows is ready, whether or not it ever said its sizes."""
    gate, seen = threading.Event(), []

    class Loading(Device):
        def __init__(self, name, fails=0, says=True):
            super().__init__(gate=gate)
            self.name, self.fails, self.says = name, fails, says

        def loading(self):
            if self.fails:
                self.fails -= 1
                raise TimeoutError("no answer in time")
            if not self.says:
                raise RuntimeError("unknown request: loading")  # a device of a version before this
            return {"done": 40, "total": 100}

    warmth = Warmth(idle_after=60.0)
    warmth.WATCH_EVERY = 0.01
    warmth.changed = lambda: seen.append(warmth.said())
    card, old = warmth.kept(Loading("pc.card", fails=3)), warmth.kept(Loading("pc.cpu", says=False))
    card.assign(["c"])
    old.assign(["o"])
    asking = threading.Thread(target=warmth.asked, args=([card, old],))
    asking.start()
    for _ in range(300):
        if warmth.progress.get("pc.card", {}).get("done") == 40:
            break
        threading.Event().wait(0.01)
    assert warmth.said()["devices"]["pc.card"] == {"done": 40, "total": 100, "ready": False}  # asked again after failing
    gate.set()
    asking.join(5)
    assert warmth.state == "warm" and warmth.told() and seen[-1]["state"] == "warm"  # and the latest is told


def test_a_request_waits_for_the_devices_it_is_written_on_and_a_helper_goes_on_loading_after():
    """The main line loaded: the model is warm and the request goes on, though a helper is still loading."""
    helper_gate, said = threading.Event(), []

    class Named(Device):
        def __init__(self, name, gate=None):
            super().__init__(gate=gate)
            self.name = name

    warmth = Warmth(idle_after=60.0, say=said.append)
    main, helper = warmth.kept(Named("pc.card")), warmth.kept(Named("pc.cpu", gate=helper_gate))
    main.assign(["m"])
    helper.assign(["h"])
    warmth.asked([main, helper], needed={"pc.card"})
    assert warmth.state == WARM and main.holds and not helper.holds  # it did not wait for the helper
    assert "pc.cpu still loading, not waited for" in said[-1]
    helper_gate.set()
    for _ in range(300):
        if helper.holds and any("helper pc.cpu loaded too" in line for line in said):
            break
        threading.Event().wait(0.01)
    assert helper.holds and any("helper pc.cpu loaded too" in line for line in said)


def test_a_device_the_request_needs_that_will_not_load_leaves_the_model_cold_but_a_helper_that_will_not_does_not():
    class Named(Device):
        def __init__(self, name, fail=False):
            super().__init__(fail=fail)
            self.name = name

    said = []
    warmth = Warmth(idle_after=60.0, say=said.append)
    main, helper = warmth.kept(Named("main")), warmth.kept(Named("helper", fail=True))
    main.assign(["m"])
    helper.assign(["h"])
    warmth.asked([main, helper], needed={"main"})
    assert warmth.state == WARM
    for _ in range(300):
        if any("could not load" in line for line in said):
            break
        threading.Event().wait(0.01)
    assert any("helper helper could not load" in line for line in said)
    cold = Warmth(idle_after=60.0)
    bad = cold.kept(Named("main", fail=True))
    bad.assign(["m"])
    with pytest.raises(RuntimeError):
        cold.asked([bad], needed={"main"})
    assert cold.state == COLD



def test_whoever_shows_it_is_told_on_a_thread_of_its_own_and_a_slow_telling_holds_up_no_load():
    gate, slow, seen = threading.Event(), threading.Event(), []

    class Named(Device):
        def __init__(self):
            super().__init__()
            self.name = "card"

    warmth = Warmth(idle_after=60.0)
    warmth.changed = lambda: (slow.wait(5), seen.append(warmth.said()["state"]))  # saying where it stands takes long
    card = warmth.kept(Named())
    card.assign(["c"])
    began = time.monotonic()
    warmth.asked([card])
    assert warmth.state == WARM and time.monotonic() - began < 1.0  # not held up by the telling
    slow.set()
    assert warmth.told() and seen[-1] == WARM  # the latest is told in the end


def test_a_model_about_to_be_asked_loads_meanwhile_and_the_request_waits_only_for_what_is_left():
    now, gate = [0.0], threading.Event()
    device = Device(gate=gate)
    warmth = Warmth(idle_after=900, clock=lambda: now[0])
    kept = warmth.kept(device)
    kept.assign(["rows"])
    assert warmth.ahead([kept]) and until(lambda: warmth.state == "warming")
    assert not warmth.ahead([kept])  # it is loading already
    asking = threading.Thread(target=warmth.asked, args=([kept],), daemon=True)
    asking.start()
    gate.set()
    asking.join(5)
    assert warmth.state == WARM and device.assigned == [("rows",)]  # one load for both


def test_said_over_and_over_it_does_not_stay_loaded_nor_load_and_let_go_in_turn_until_someone_asks():
    now = [0.0]
    device = Device()
    warmth = Warmth(idle_after=900, clock=lambda: now[0])
    kept = warmth.kept(device)
    kept.assign(["rows"])
    loads = []
    for _ in range(4 * 60 - 1):  # said every minute for four hours, and no request
        if warmth.ahead([kept]):
            loads.append(now[0])
            assert until(lambda: warmth.state == WARM)
        now[0] += 60
        warmth.look([kept], working=False)
    assert loads == [n * 1800.0 for n in range(8)]  # let go after its idle time, and not again before as long has passed
    assert warmth.state == COLD and not warmth.ahead([kept])
    warmth.asked([kept])  # a request loads it whatever was said, and what is said after it counts anew
    now[0] += 900
    assert warmth.look([kept], working=False) and warmth.ahead([kept]) and until(lambda: warmth.state == WARM)


def test_a_model_that_will_not_load_ahead_is_said_and_whoever_asks_is_told():
    now, said = [0.0], []
    warmth = Warmth(idle_after=0.5, clock=lambda: now[0], say=said.append, name="m")
    kept = warmth.kept(Device(fail=True))
    kept.assign(["rows"])
    assert warmth.ahead([kept]) and until(lambda: any("not loaded" in line for line in said)) and warmth.state == COLD
    now[0] = 59
    assert not warmth.ahead([kept])  # however short its idle time
    with pytest.raises(RuntimeError):
        warmth.asked([kept])
    assert not Warmth(idle_after=0, clock=lambda: now[0]).ahead([])  # let go at once after each answer: loaded for no one


def until(condition, seconds=5.0):
    ends = time.monotonic() + seconds
    while time.monotonic() < ends:
        if condition():
            return True
        time.sleep(0.005)
    return False
