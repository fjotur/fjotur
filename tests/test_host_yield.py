import io
import time
import pathlib

import sys

import pytest

from fjotur.host.owner import MacIdle, Yielding, driver_needed, to_hold
from fjotur.host.plan import read_settings
from fjotur.host.service import HOST_PROCESS, Job, windows_task_xml


def HOST(program, arguments, workdir):
    """The host's job, as install-service makes it: one a machine."""
    return Job("fjotur host", program, arguments, workdir, alone=HOST_PROCESS)
from fjotur.host.supervise import Supervisor


class Idle:
    def __init__(self, seconds):
        self.value = seconds

    def seconds(self):
        return self.value


def test_the_owner_coming_holds_at_once_and_going_lets_go_only_after_a_while():
    idle = Idle(3600.0)
    y = Yielding(idle, active=60, away=600)
    assert y.look() is False
    idle.value = 5  # the owner touches the mouse
    assert y.look() is True and "using this machine" in y.why
    idle.value = 300  # five minutes without input: not yet
    assert y.look() is True
    idle.value = 600
    assert y.look() is False and "away 10 min" in y.why


def test_the_pause_file_holds_whatever_the_input_says(tmp_path):
    pause = tmp_path / "pause"
    y = Yielding(Idle(3600.0), pause_file=pause)
    assert y.look() is False
    pause.touch()
    assert y.look() is True and "paused" in y.why
    pause.unlink()
    assert y.look() is False


def test_where_input_cannot_be_told_only_the_pause_file_holds(tmp_path):
    y = Yielding(None, pause_file=tmp_path / "pause")
    assert y.look() is False
    (tmp_path / "pause").touch()
    assert y.look() is True


def test_mac_idle_reads_the_hid_idle_time_in_this_process():
    assert MacIdle(lambda: 12_500_000_000).seconds() == 12.5
    assert MacIdle(lambda: None).seconds() is None

    def missing():
        raise OSError("no IOKit")

    assert MacIdle(missing).seconds() is None  # not a reason for the host to stop


@pytest.mark.skipif(sys.platform != "darwin", reason="IOKit is macOS's")
def test_on_a_mac_the_idle_time_and_the_power_source_come_from_iokit_at_no_cost_and_agree_with_its_tools():
    import re
    import subprocess
    import time

    from fjotur.host.owner import _mac_power_source, mac_on_battery

    clock = MacIdle()
    shown = subprocess.run(["/usr/sbin/ioreg", "-c", "IOHIDSystem"], capture_output=True, text=True).stdout
    said = int(re.search(r'"HIDIdleTime" = (\d+)', shown).group(1)) / 1e9
    assert abs(clock.seconds() - said) < 2.0
    assert _mac_power_source()() in ("AC Power", "Battery Power", "UPS Power")
    assert mac_on_battery(lambda: "Battery Power")() is True and mac_on_battery(lambda: "AC Power")() is False
    began = time.process_time()
    for _ in range(200):
        clock.seconds()
    assert (time.process_time() - began) / 200 < 0.002  # well under the 21 ms ioreg took a call


def test_a_slow_condition_is_asked_again_only_after_its_seconds():
    from fjotur.host.owner import Every, OnBattery

    now, asked = [0.0], []
    battery = Every(OnBattery(lambda: asked.append(now[0]) or True), 5.0, lambda: now[0])
    assert battery.now() and battery.code == "on_battery"
    now[0] = 3.0
    assert battery.now() and asked == [0.0]  # the answer it gave stands in between
    now[0] = 5.0
    battery.now()
    assert asked == [0.0, 5.0]


class FakeProcess:
    def __init__(self):
        self.stdin, self.stdout, self.code, self.killed = io.StringIO(), iter(()), None, False

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.killed = True


def test_held_workers_are_stopped_kept_stopped_and_started_again_when_let_go():
    started, said = [], []
    sup = Supervisor({"pc.card": ["a"], "pc.cpu": ["b"]}, lambda c: started.append((c, FakeProcess())) or started[-1][1], said.append)
    sup.step()
    card = started[0][1]
    sup.hold(["pc.card"], "the owner is using this machine")
    assert card.stdin.closed and any(line.startswith("HOLDING pc.card") for line in said)
    for _ in range(3):
        sup.step()
    assert len(started) == 2  # the held one is not started again
    sup.let_go(["pc.card"], "the owner has been away 10 min")
    sup.step()
    assert len(started) == 3 and started[-1][0] == ["a"]


def test_yield_settings():
    text = """
machine = "pc"
join = "h:1"
weights = ["w"]
whole_models = "m"
[[unit]]
name = "card"
engine = "whole"
device = "cuda"
[[unit]]
name = "cpu"
engine = "whole"
"""
    assert read_settings(text).yield_units == ()
    s = read_settings(text + "[yield]\ninput = true\naway_minutes = 5\n")
    assert s.yield_units == ("card", "cpu") and s.yield_away_s == 300
    assert read_settings(text + '[yield]\ninput = true\nunits = ["card"]\n').yield_units == ("card",)
    lends_to_jobs = text + "[commands]\nthreads = 8\nmemory_gib = 40\ncallers = [\"owner\"]\n"
    assert read_settings(lends_to_jobs + "[yield]\ninput = true\n").yield_units == ("card", "cpu", "commands")  # what is lent to command jobs too
    assert read_settings(lends_to_jobs + '[yield]\ninput = true\nunits = ["commands"]\n').yield_units == ("commands",)  # a driver: only its jobs
    with pytest.raises(ValueError, match="'commands'"):
        read_settings(text + '[yield]\ninput = true\nunits = ["commands"]\n')  # nothing is lent to command jobs here
    with pytest.raises(ValueError, match="'gpu'"):
        read_settings(text + '[yield]\ninput = true\nunits = ["gpu"]\n')


def test_the_owners_input_is_watched_where_input_says_so_or_where_only_it_would_use_what_is_written():
    """As a machine just set up, the keyboard and mouse hold nothing where [yield] says nothing of them: settings that
    came to have a [yield] for something else (memory kept for the owner, full screen, the battery, or nothing) stay
    so. Where it is written, input says; where units or the input's times are written, whoever wrote them wants it."""
    text = 'machine = "m"\njoin = "h:1"\nweights = []\n[[unit]]\nname = "card"\nengine = "whole"\ndevice = "cuda"\n'
    for table in ("[yield]\n", "[yield]\nkeep_free_gib = 8\nlend_at_most_gib = 30\n", "[yield]\nfull_screen = false\n",
                  "[yield]\non_battery = false\n", "[yield]\ninput = false\naway_minutes = 5\n", '[yield]\ninput = false\nunits = ["card"]\n'):
        assert read_settings(text + table).yield_units == (), table
    for table in ("[yield]\ninput = true\n", '[yield]\nunits = ["card"]\n', "[yield]\naway_minutes = 5\n", "[yield]\nactive_seconds = 30\n"):
        assert read_settings(text + table).yield_units == ("card",), table


def test_the_windows_task_starts_at_logon_as_the_user_and_comes_back_after_failing():
    xml = windows_task_xml(Job("fjotur host", r"C:\py\pythonw.exe", ("-m", "fjotur.host", "run", "--forever",
                                                                         "--settings", r"C:\dev\host pc.toml"), r"C:\dev\src"), "PC\\me", "2026-11-30T01:30:00")
    assert "<LogonTrigger><Enabled>true</Enabled><UserId>PC\\me</UserId></LogonTrigger>" in xml
    assert "<RunLevel>LeastPrivilege</RunLevel>" in xml and "<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>" in xml
    # Repeating from when it is installed: a logon trigger's own repetition would begin only at the next logon.
    assert ("<TimeTrigger><Enabled>true</Enabled><StartBoundary>2026-11-30T01:30:00</StartBoundary><Repetition><Interval>PT5M"
            "</Interval><StopAtDurationEnd>false</StopAtDurationEnd></Repetition></TimeTrigger>") in xml
    assert "<RestartOnFailure><Interval>PT1M</Interval>" in xml and "<MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>" in xml
    assert '"C:\\dev\\host pc.toml"' in xml and "<WorkingDirectory>C:\\dev\\src</WorkingDirectory>" in xml


def test_a_local_account_is_named_after_the_computer_not_the_domain_variable():
    from fjotur.host.service import local_account

    assert local_account({"COMPUTERNAME": "DESKTOP-1", "USERDOMAIN": "WORKGROUP"}, "me") == "DESKTOP-1\\me"
    assert local_account({}, "me") == "me"


def test_the_launchd_agent_starts_at_login_comes_back_and_runs_as_standard_work():
    import plistlib

    from fjotur.host.service import launchd_plist

    spec = plistlib.loads(launchd_plist(HOST("/py/python", ("-m", "fjotur.host", "run", "--forever"), "/dev/src")))
    assert spec["Label"] == "fjotur.host" and spec["RunAtLoad"] and spec["KeepAlive"]
    assert spec["ProcessType"] == "Standard" and spec["WorkingDirectory"] == "/dev/src"
    assert spec["ProgramArguments"] == ["/py/python", "-m", "fjotur.host", "run", "--forever"]


def _launchctl(loaded: bool, hosts: str):
    import subprocess as sp

    calls = []
    state = {"loaded": loaded}

    def run(words):
        calls.append(words)
        if words[:2] == ["launchctl", "bootout"]:
            state["loaded"] = False
        if words[:2] == ["launchctl", "print"] and not state["loaded"]:
            raise sp.CalledProcessError(113, words)
        if words[0] == "pgrep":
            if not hosts:
                raise sp.CalledProcessError(1, words)
            return hosts
        return ""

    return run, calls


def test_launchd_refuses_a_machine_where_another_host_runs(tmp_path):
    from fjotur.host.service import Launchd

    run, calls = _launchctl(loaded=False, hosts="4242\n")
    with pytest.raises(SystemExit, match="one host"):
        Launchd(run, agents=tmp_path, uid=501, app=tmp_path / "Fjotur.app").install(HOST("/py", (), "/w"))
    assert not any(w[:2] == ["launchctl", "bootstrap"] for w in calls) and not list(tmp_path.iterdir())


def test_launchd_replaces_its_own_agent(tmp_path):
    from fjotur.host.service import Launchd

    run, calls = _launchctl(loaded=True, hosts="")
    Launchd(run, agents=tmp_path, uid=501, app=tmp_path / "Fjotur.app").install(HOST("/py", ("-m", "a"), "/w"))
    plist = tmp_path / "fjotur.host.plist"
    assert plist.exists()
    assert calls.index(["launchctl", "bootout", "gui/501/fjotur.host"]) < calls.index(
        ["launchctl", "bootstrap", "gui/501", str(plist)])


def test_launchd_waits_for_its_own_host_to_end_before_looking_for_others(tmp_path):
    import subprocess as sp

    from fjotur.host.service import Launchd

    looks = iter(["83843\n", "83843\n", "83843\n", ""])  # before bootout, then still ending twice, then gone
    calls = []

    def run(words):
        calls.append(words)
        if words[0] == "pgrep":
            found = next(looks, "")
            if not found:
                raise sp.CalledProcessError(1, words)
            return found
        return ""

    Launchd(run, agents=tmp_path, uid=501, app=tmp_path / "Fjotur.app", sleep=lambda s: None).install(HOST("/py", (), "/w"))
    assert ["launchctl", "bootstrap", "gui/501", str(tmp_path / "fjotur.host.plist")] in calls


def test_a_full_screen_or_the_battery_holds_the_units_for_as_long_as_it_lasts(tmp_path):
    from fjotur.host.owner import FullScreen, OnBattery, Yielding

    screen, battery = [False], [False]
    yielding = Yielding(None, pause_file=tmp_path / "pause", conditions=[FullScreen(lambda: screen[0]), OnBattery(lambda: battery[0])])
    assert yielding.look() is False
    screen[0] = "Steam"
    assert yielding.look() and yielding.why == "something fills the screen"  # which program is told to nobody
    screen[0] = False
    assert yielding.look() is False and "no longer" in yielding.why
    battery[0] = True
    assert yielding.look() and yielding.why == "this machine runs on its battery"
    (tmp_path / "pause").touch()
    assert yielding.look() and "paused" in yielding.why
    (tmp_path / "pause").unlink()
    battery[0] = None  # cannot be told: holds nothing
    assert yielding.look() is False


def test_without_a_yield_section_the_keyboard_holds_nothing_and_the_screen_and_battery_do():
    from fjotur.host.plan import read_settings

    plain = read_settings('machine = "m"\njoin = "h:1"\nweights = []\n')
    assert plain.yield_units == () and plain.yield_full_screen and plain.yield_on_battery
    off = read_settings('machine = "m"\njoin = "h:1"\nweights = []\n[yield]\ninput = false\nfull_screen = false\n')
    assert off.yield_units == () and not off.yield_full_screen and off.yield_on_battery


def test_why_the_units_are_held_has_a_code_a_page_can_put_in_any_language(tmp_path):
    from fjotur.host.owner import FullScreen, OnBattery, Yielding

    screen, battery = [False], [False]
    yielding = Yielding(None, pause_file=tmp_path / "pause", conditions=[FullScreen(lambda: screen[0]), OnBattery(lambda: battery[0])])
    yielding.look()
    assert yielding.held_for is None
    screen[0] = "Steam"
    yielding.look()
    assert yielding.held_for == "full_screen"
    screen[0], battery[0] = False, True
    yielding.look()
    assert yielding.held_for == "on_battery"
    (tmp_path / "pause").touch()
    yielding.look()
    assert yielding.held_for == "pause"


def test_what_a_machine_could_lend_and_the_most_of_each():
    from fjotur.host.plan import lendable

    pc = {"processor": {"system": "Windows", "arch": "AMD64", "model": "Ryzen", "logical_cores": 24, "memory_bytes": 64 * 2**30},
          "cards": [{"kind": "cuda", "name": "RTX 4070 Ti", "memory_bytes": 12 * 2**30, "free_bytes": 11 * 2**30}],
          "engines": [{"engine": "whole-card", "usable": True, "reason": ""}, {"engine": "whole-cpu", "usable": True, "reason": ""}]}
    found = lendable(pc)
    assert found["card"] == {"kind": "nvidia", "model": "RTX 4070 Ti", "memory_total_bytes": 12 * 2**30, "device": "cuda"}
    assert found["cpu"]["kind"] == "cpu" and found["cpu"]["threads"] == 24
    mac = {"processor": {"system": "Darwin", "arch": "arm64", "model": "M4", "logical_cores": 10, "memory_bytes": 16 * 2**30},
           "cards": [], "engines": [{"engine": "whole-cpu", "usable": True, "reason": ""}]}
    assert lendable(mac) == {"cpu": {"kind": "mac", "model": "M4", "memory_total_bytes": 16 * 2**30, "threads": 10}}


def test_the_owner_pausing_holds_everything_lent_and_holding_by_itself_only_the_yield_units():
    lent, given_way = ("card", "cpu", "programs", "commands"), ("card",)
    assert to_hold(None, lent, given_way) == frozenset()
    assert to_hold("pause", lent, given_way) == frozenset(lent)  # the program unit and command jobs too
    for code in ("input", "full_screen", "on_battery"):
        assert to_hold(code, lent, given_way) == {"card"}
    assert to_hold("input", lent, ()) == frozenset(lent)  # no [yield] list: everything, as before


def test_pausing_while_the_input_holds_adds_the_rest_and_resuming_takes_back_only_that(tmp_path):
    idle, pause = Idle(5.0), tmp_path / "pause"
    y = Yielding(idle, active=60, away=600, pause_file=pause)
    lent, given_way = ("card", "programs"), ("card",)
    assert y.look() and to_hold(y.held_for, lent, given_way) == {"card"}
    pause.touch()
    assert y.look() and to_hold(y.held_for, lent, given_way) == {"card", "programs"}
    pause.unlink()
    y.look()
    assert to_hold(y.held_for, lent, given_way) == {"card"}  # the input still holds the card


def test_a_pause_stops_every_unit_this_machine_lends_by_its_workers_names_and_resuming_starts_them_again(tmp_path):
    from fjotur.host.owner import Holding

    class Supervisor:
        def __init__(self):
            self.held, self.said = set(), []

        def hold(self, names, why):
            self.held |= set(names)
            self.said.append(("hold", sorted(names)))

        def let_go(self, names, why):
            self.held -= set(names)

    pause, commands = tmp_path / "pause", tmp_path / "jobs" / "held"  # a folder the job service has not made yet
    supervisor = Supervisor()
    holding = Holding(Yielding(None, pause_file=pause), supervisor, "pc", ("card", "cpu", "programs", "commands"), (),
                      commands, say=lambda line: None)
    assert holding.look() == frozenset() and supervisor.held == set() and not commands.exists()
    pause.touch()
    holding.look()
    assert supervisor.held == {"pc.card", "pc.cpu", "pc.programs"} and commands.exists()  # the workers' names, as they run
    pause.unlink()
    holding.look()
    assert supervisor.held == set() and not commands.exists()
    with pytest.raises(ValueError, match="units' names"):  # devices' names (pc.card) would hold nothing: pc.pc.card is no one
        Holding(Yielding(None, pause_file=pause), supervisor, "pc", ("pc.card",), ())


def test_launchd_loads_an_agent_again_only_once_the_old_one_is_gone(tmp_path):
    import subprocess as sp

    from fjotur.host.service import Job, Launchd

    still = iter([True, True, True, False])  # loaded; then still going away twice after bootout; then gone
    calls = []

    def run(words):
        calls.append(words)
        if words[:2] == ["launchctl", "print"] and not next(still, False):
            raise sp.CalledProcessError(113, words)
        return ""

    Launchd(run, agents=tmp_path, uid=501, app=tmp_path / "Fjotur.app", sleep=lambda s: None).install(
        Job("fjotur tray", "/py", (), "/w", stays=False))
    prints = [i for i, w in enumerate(calls) if w[:2] == ["launchctl", "print"]]
    assert len(prints) == 4 and prints[-1] < calls.index(["launchctl", "bootstrap", "gui/501", str(tmp_path / "fjotur.tray.plist")])


def test_model_units_stepped_aside_for_memory_are_held_beside_what_the_owner_holds_and_let_go_when_they_come_back(tmp_path):
    from fjotur.host.owner import Holding

    class Supervisor:
        def __init__(self):
            self.held, self.said = set(), []

        def hold(self, names, why):
            self.held |= set(names)
            self.said.append(("hold", sorted(names), why))

        def let_go(self, names, why):
            self.held -= set(names)

    memory = {"held": frozenset(), "why": ""}
    pause = tmp_path / "pause"
    supervisor = Supervisor()
    holding = Holding(Yielding(None, pause_file=pause), supervisor, "pc", ("card", "cpu"), (), None, say=lambda line: None,
                      also=[lambda: (memory["held"], memory["why"])])
    holding.look()
    assert supervisor.held == set()
    memory.update(held=frozenset({"pc.cpu"}), why="3.0 GiB short of what the owner keeps")
    holding.look()
    assert supervisor.held == {"pc.cpu"} and ("hold", ["pc.cpu"], "3.0 GiB short of what the owner keeps") in supervisor.said
    pause.touch()
    holding.look()
    assert supervisor.held == {"pc.card", "pc.cpu"}
    pause.unlink()
    holding.look()
    assert supervisor.held == {"pc.cpu"}  # still out for memory
    memory["held"] = frozenset()
    holding.look()
    assert supervisor.held == set()


def test_the_supervisor_passes_on_what_workers_say_takes_lines_to_them_and_keeps_working_lines_out_of_its_log():
    class Speaking(FakeProcess):
        pid = 4242

        def __init__(self, lines):
            super().__init__()
            self.stdout = iter(lines)

    started, said, heard = [], [], []
    sup = Supervisor({"pc.cpu": ["a"], "jobs": ["b"]},
                     lambda c: started.append(Speaking(["READY 1\n", "WORKING 1\n"] if c == ["a"] else [])) or started[-1], said.append)
    sup.heard = lambda name, line: heard.append((name, line))
    sup.step()
    deadline = time.monotonic() + 5
    while len(heard) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert heard == [("pc.cpu", "READY 1"), ("pc.cpu", "WORKING 1")]
    assert "[pc.cpu] READY 1" in said and not any("WORKING" in line for line in said)
    assert sup.tell("jobs", '{"room_gib": 3}') and started[1].stdin.getvalue() == '{"room_gib": 3}\n'
    assert sup.pid_of("pc.cpu") == 4242 and not sup.tell("nobody", "x")
    sup.hold(["pc.cpu"], "out for memory")
    assert sup.pid_of("pc.cpu") is None and not sup.tell("pc.cpu", "x")


def test_on_the_driver_input_does_not_step_aside_from_a_model_no_other_machine_would_serve(tmp_path):
    """A pool of one Mac, made on its own page: the clicks that made it are input, and stepping aside then would
    leave the owner's first question with no device at all. Pause and the conditions still hold."""
    idle, pool = Idle(5.0), {"models": {"m": {"layout": None}}}  # just made: not laid out yet
    pause = tmp_path / "pause"
    y = Yielding(idle, active=60, away=600, pause_file=pause, needed=driver_needed(lambda: (pool, 2.0)))
    assert y.look() is False and y.why == "the owner is using this machine, but no other machine in the pool can serve m"
    pool["models"]["m"] = {"layout": "20 on a.cpu", "stands_without_driver": False}  # laid out on this machine alone
    assert y.look() is False and y.held_for is None
    pause.write_text("")
    assert y.look() is True and y.held_for == "pause"
    pause.unlink()
    assert y.look() is False
    # Another machine comes that would serve it alone: input steps aside again, as it always has.
    pool["models"]["m"] = {"layout": "20 on a.cpu", "stands_without_driver": True}
    assert y.look() is True and y.held_for == "input"
    # It goes, and the model is not served without this machine's units: they are let go at once.
    pool["models"]["m"] = {"layout": None}
    assert y.look() is False and y.held_for is None and "no other machine" in y.why
    # Where the pool cannot be told (no front, or not lately), the owner's input holds as before.
    stale = Yielding(Idle(5.0), active=60, away=600, needed=driver_needed(lambda: (pool, 600.0)))
    assert stale.look() is True and stale.held_for == "input"
    assert Yielding(Idle(5.0), active=60, away=600, needed=driver_needed(lambda: (None, None))).look() is True


def test_a_model_served_by_other_machines_without_the_drivers_units_lets_input_hold():
    pool = {"models": {"m": {"layout": "20 on b.card", "stands_without_driver": None}}}  # the driver's units are held
    assert driver_needed(lambda: (pool, 1.0))() is None
    two = {"models": {"m": {"layout": "x", "stands_without_driver": True}, "n": {"layout": "y", "stands_without_driver": False}}}
    assert driver_needed(lambda: (two, 1.0))() == "no other machine in the pool can serve n"


def test_the_owner_module_loads_where_there_is_no_user_id(monkeypatch):
    """Windows has no ``os.getuid``; the host loads this module there all the same."""
    import importlib
    import os

    import fjotur.host.owner as owner

    monkeypatch.delattr(os, "getuid", raising=False)
    importlib.reload(owner)
    assert owner.session_bus_address({"DBUS_SESSION_BUS_ADDRESS": "unix:path=/x"}) == "unix:path=/x"
    monkeypatch.undo()
    importlib.reload(owner)
