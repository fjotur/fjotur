import datetime
import pathlib
import re
import subprocess
from xml.sax.saxutils import unescape

import pytest

from fjotur.host.service import Job, WindowsTask, windows_task_xml

ARGS = "-m fjotur.host run --forever --settings C:\\Users\\a b\\fjotur\\host.toml --log C:\\Users\\a b\\fjotur\\host.log"
JOB = Job("fjotur host", "C:\\envs\\1.11.0\\Scripts\\pythonw.exe", tuple(ARGS.split(" ")), "C:\\code")


class Machine:
    """schtasks, PowerShell's process list and taskkill, as a Windows machine would answer them."""

    def __init__(self, running: bool = True, processes=()):
        self.running, self.processes, self.said, self.looks = running, list(processes), [], 0
        job = Job("fjotur host", "C:\\env\\Scripts\\pythonw.exe", tuple(ARGS.split(" ")), "C:\\code")
        self.xml = windows_task_xml(job, "PC\\a", "2026-12-13T20:00:00")

    def __call__(self, words):
        self.said.append(words)
        if words[:2] == ["schtasks", "/Query"]:
            return self.xml
        if words[0] == "powershell" and "Get-ScheduledTask" in words[-1]:
            self.looks += 1  # Task Scheduler goes on calling it running a moment after its processes have gone
            return "4\r\n" if self.running and self.looks < 3 else "3\r\n"
        if words[0] == "taskkill":
            self.processes = [(pid, command) for pid, command in self.processes if str(pid) != words[2]]
        if words[0] == "powershell":
            return "\n".join(f"{pid}\t{command}" for pid, command in self.processes) + "\n"
        if words[:2] == ["schtasks", "/End"] and not self.running:
            raise SystemExit("schtasks /End failed (1): not running")
        return f"SUCCESS: {' '.join(words[:2])}\n"


def test_removing_the_task_ends_every_process_it_runs_with_all_they_started_first():
    machine = Machine(processes=[
        (100, f"\"C:\\env\\Scripts\\pythonw.exe\" {ARGS}"),           # the launcher the task started
        (101, f"\"C:\\python\\pythonw.exe\" {ARGS}"),                 # the Python it started
        (102, "\"C:\\python\\pythonw.exe\" -m fjotur.front --port 47312"),  # the host's front: taken with the tree
        (200, "\"C:\\python\\pythonw.exe\" -m fjotur.tray --settings C:\\Users\\a b\\fjotur\\host.toml"),
        (300, "powershell -NoProfile -Command Get-CimInstance Win32_Process"),
    ])
    WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).uninstall("fjotur host")
    kills = [words for words in machine.said if words[0] == "taskkill"]
    assert kills == [["taskkill", "/PID", "100", "/T", "/F"], ["taskkill", "/PID", "101", "/T", "/F"]]
    order = [words[0] if words[0] != "schtasks" else words[1] for words in machine.said]
    assert order.index("/Query") < order.index("/Delete") < order.index("taskkill") < order.index("/End")


@pytest.mark.parametrize("what", ["install", "uninstall"])
def test_a_host_that_runs_as_another_program_than_its_task_is_ended_too(what):
    """The task starts ``pythonw.exe`` and that starts the host as ``python.exe`` (``again.behind_no_window``): what is
    looked for is what they were told to run, by whichever version, and never the program's name."""
    machine = Machine(processes=[
        (100, f"\"C:\\env\\Scripts\\pythonw.exe\" {ARGS}"), (101, f"\"C:\\python\\pythonw.exe\" {ARGS}"),  # the parent
        (110, f"C:\\env\\Scripts\\python.exe {ARGS}"), (111, f"C:\\python\\python.exe {ARGS}"),              # the host
        (400, "C:\\python\\python.exe C:\\Users\\a b\\my own.py"),                                      # its owner's own Python
    ])
    task = WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None)
    task.install(JOB) if what == "install" else task.uninstall("fjotur host")
    assert [words[2] for words in machine.said if words[0] == "taskkill"] == ["100", "101", "110", "111"]
    assert [pid for pid, _ in machine.processes] == [400]


def test_a_task_not_running_is_still_deleted():
    machine = Machine(running=False)
    said = WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).uninstall("fjotur host")
    assert not [words for words in machine.said if words[0] == "taskkill"]
    assert ["schtasks", "/Delete", "/TN", "fjotur host", "/F"] in machine.said
    assert "/Delete" in said


def test_a_task_that_cannot_be_read_ends_as_before():
    def run(words):
        if words[:2] == ["schtasks", "/Query"]:
            raise subprocess.CalledProcessError(1, words)
        return ""
    WindowsTask(run, user="PC\\a", sleep=lambda seconds: None).uninstall("fjotur tray")


def test_installing_again_ends_what_runs_and_starts_the_task_only_once_it_has_ended():
    machine = Machine(processes=[(100, f"\"C:\\envs\\1.10.0\\Scripts\\pythonw.exe\" {ARGS}"), (300, "\"C:\\env\\Scripts\\fjotur.exe\" install")])
    job = Job("fjotur host", "C:\\envs\\1.10.2\\Scripts\\pythonw.exe", tuple(ARGS.split(" ")), "C:\\code")
    WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).install(job)
    assert [words[2] for words in machine.said if words[0] == "taskkill"] == ["100"]  # and not the command doing this
    order = [words[1] if words[0] == "schtasks" else words[0] for words in machine.said]
    assert order.index("/Create") < order.index("taskkill") < order.index("/End") < order.index("/Run")
    assert machine.looks == 3 and order.index("/Run") > max(i for i, w in enumerate(machine.said) if "Get-ScheduledTask" in w[-1])


def test_the_first_install_has_nothing_to_end():
    said = []

    def run(words):
        said.append(words)
        if words[:2] in (["schtasks", "/Query"], ["schtasks", "/End"]):
            raise SystemExit("schtasks failed (1): the system cannot find the file specified")
        return ""
    WindowsTask(run, user="PC\\a", sleep=lambda seconds: None).install(Job("fjotur host", "pythonw.exe", tuple(ARGS.split(" ")), "C:\\code"))
    assert [words[1] for words in said if words[0] == "schtasks"][-3:] == ["/Create", "/End", "/Run"] and not [w for w in said if w[0] == "taskkill"]


class Stubborn(Machine):
    """One whose process does not end (another user's rights on it, say), as ``taskkill`` then says."""

    def __call__(self, words):
        if words[0] == "taskkill":
            self.said.append(words)
            raise SystemExit("taskkill failed (1): Access is denied.")
        return super().__call__(words)


def test_a_host_that_does_not_end_is_said_and_the_new_one_waits_for_the_next_login():
    """The task would not start a second time while it runs: the old version would go on as if it were the new. It is
    written all the same: whoever goes back to the version before removed it first, and nothing would start at login."""
    machine = Stubborn(processes=[(100, f"\"C:\\envs\\1.10.0\\Scripts\\pythonw.exe\" {ARGS}")])
    waited = []
    with pytest.raises(SystemExit) as stopped:
        WindowsTask(machine, user="PC\\a", sleep=waited.append, patience=3.0).install(JOB)
    assert "process 100" in str(stopped.value) and "the computer is restarted" in str(stopped.value) and sum(waited) == 3.0
    assert [words[1] for words in machine.said if words[1] in ("/Create", "/Delete", "/Run")] == ["/Create"]


def test_a_task_still_called_running_with_no_process_seen_is_not_started_over_either():
    class Running(Machine):
        def __call__(self, words):
            self.looks = 0
            return super().__call__(words)
    machine = Running()
    with pytest.raises(SystemExit, match="Task Scheduler still calls it running"):
        WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).install(JOB)
    assert [words[1] for words in machine.said if words[1] in ("/Create", "/Delete", "/Run")] == ["/Create"]


def test_a_question_that_fails_once_is_not_taken_for_stopped():
    class Unsure(Machine):
        asked = 0

        def __call__(self, words):
            if words[0] == "powershell" and "Get-ScheduledTask" in words[-1]:
                self.asked += 1
                if self.asked == 1:
                    raise SystemExit("powershell failed (1)")
            return super().__call__(words)
    machine = Unsure()
    WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).install(JOB)
    assert machine.looks == 3  # asked on until it was said to have ended
    assert machine.said[-1][1] == "/Run"


def test_where_windows_never_says_it_goes_on_and_tells_so():
    class Silent(Machine):
        def __call__(self, words):
            if words[0] == "powershell":
                raise SystemExit("powershell failed (1): blocked by policy")
            return super().__call__(words)
    machine = Silent()
    said = WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).install(JOB)
    assert "could not be asked" in said and machine.said[-1][1] == "/Run"


def test_removing_one_that_does_not_end_says_so_and_still_removes_the_task():
    machine = Stubborn(processes=[(100, f"\"C:\\env\\Scripts\\pythonw.exe\" {ARGS}")])
    said = WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).uninstall("fjotur host")
    assert "process 100" in said and "restart the computer" in said
    assert ["schtasks", "/Delete", "/TN", "fjotur host", "/F"] in machine.said


def test_installing_where_the_version_before_does_not_end_says_so_in_its_own_way(monkeypatch, capsys, tmp_path):
    """Whoever upgrades tells it from a host that could not be installed, and does not go back for it."""
    from types import SimpleNamespace

    from fjotur import install_release
    from fjotur.host import __main__ as host
    from fjotur.host.service import StillRuns

    installed = []

    class Manager:
        def install(self, job):
            installed.append(job.name)
            if job.name == "fjotur host":
                raise StillRuns("what fjotur host ran before does not end")
            return "installed"

    monkeypatch.setattr(host, "manager_for", lambda *given: Manager())
    monkeypatch.setattr(host, "tray_here", lambda system: True)
    with pytest.raises(SystemExit) as ended:
        host.service(SimpleNamespace(what="install-service", name="fjotur host", log=None), tmp_path / "host.toml")
    assert ended.value.code == install_release.STARTS_AT_LOGIN and "does not end" in capsys.readouterr().err
    assert installed == ["fjotur host", host.TRAY]


TRAY = Job("fjotur tray", "C:\\envs\\1.11.0\\Scripts\\pythonw.exe", ("-m", "fjotur.tray", "--settings", "C:\\fjotur\\host.toml"), "C:\\code", stays=False)


class ComesRound(Machine):
    """One whose task comes round at the worst moment, just after what it runs was ended: what the task holds then is
    started again, unless it was deleted, or written anew to come round only later."""

    def __init__(self, job=JOB):
        super().__init__()
        self.xml, self.there = windows_task_xml(job, "PC\\a", "2026-12-13T20:00:00"), True
        self.processes = [(100, self.command())]

    def command(self):
        return unescape(re.search("<Command>(.*?)<", self.xml)[1] + " " + re.search("<Arguments>(.*?)<", self.xml)[1])

    def due(self):
        begins = re.search("<StartBoundary>(.*?)<", self.xml)
        return self.there and (not begins or datetime.datetime.fromisoformat(begins[1]) <= datetime.datetime.now())

    def __call__(self, words):
        if words[:2] == ["schtasks", "/Create"]:
            self.xml = pathlib.Path(words[words.index("/XML") + 1]).read_text(encoding="utf-16")
        if words[:2] == ["schtasks", "/Delete"]:
            self.there = False
        if words[:2] == ["schtasks", "/Query"] and not self.there:
            raise SystemExit("schtasks /Query failed (1): no such task")
        had = bool(self.processes)
        said = super().__call__(words)
        if words[0] == "taskkill" and had and not self.processes and self.due():
            self.processes.append((500, self.command()))
        return said


def test_a_host_being_removed_is_not_started_again_by_its_own_task_meanwhile():
    """Seen on Windows 11: the host ended, started again by the task at 09:42:25, and only then was the task deleted."""
    machine = ComesRound()
    said = WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).uninstall("fjotur host")
    assert machine.processes == [] and not machine.there and "WARNING" not in said


def test_an_update_is_not_met_by_the_version_before_started_again():
    machine = ComesRound()
    new = Job(JOB.name, "C:\\envs\\1.12.0\\Scripts\\pythonw.exe", JOB.arguments, JOB.workdir)
    WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).install(new)
    assert machine.processes == [] and "1.12.0" in machine.xml and machine.said[-1][1] == "/Run"


@pytest.mark.parametrize("does", ["install", "uninstall"])
def test_the_icon_is_ended_and_written_or_removed_in_the_same_order(does):
    machine = ComesRound(TRAY)
    machine.due = lambda: False  # it comes round at login only
    task = WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None)
    task.install(TRAY) if does == "install" else task.uninstall(TRAY.name)
    assert machine.processes == [] and machine.there == (does == "install")


def test_an_update_ends_what_ran_before_though_the_new_task_gives_other_arguments():
    """What ran is told by the task as it was: once it is written anew, that is no longer there to be read."""
    machine = ComesRound(Job(JOB.name, JOB.program, ("-m", "fjotur.host", "run", "--settings", "C:\\old.toml"), JOB.workdir))
    WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).install(JOB)
    assert machine.processes == [] and machine.said[-1][1] == "/Run"


@pytest.mark.parametrize("what", ["/Create", "/Delete"])
def test_where_the_task_is_neither_written_nor_deleted_nothing_is_ended(what):
    class Refused(ComesRound):
        def __call__(self, words):
            if words[1] == what:
                raise SystemExit(f"schtasks {what} failed (1): Access is denied.")
            return super().__call__(words)
    machine = Refused()
    task = WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None)
    with pytest.raises(SystemExit, match="Access is denied"):
        task.install(JOB) if what == "/Create" else task.uninstall("fjotur host")
    assert machine.there and [pid for pid, _ in machine.processes] == [100]


def test_an_update_broken_off_in_the_middle_leaves_a_task_that_starts_the_host_within_five_minutes():
    class Pressed(ComesRound):
        def __call__(self, words):
            if words[0] == "taskkill":
                super().__call__(words)
                raise KeyboardInterrupt
            return super().__call__(words)
    machine = Pressed()
    with pytest.raises(KeyboardInterrupt):
        WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).install(JOB)
    begins = datetime.datetime.fromisoformat(re.search("<StartBoundary>(.*?)<", machine.xml)[1]) - datetime.datetime.now()
    assert machine.there and datetime.timedelta(minutes=4) < begins <= datetime.timedelta(minutes=5)
    assert "<Enabled>false</Enabled>" not in machine.xml


def test_a_number_that_has_gone_to_another_program_is_not_ended():
    class Reused(Machine):
        def __call__(self, words):
            said = super().__call__(words)
            if words[0] == "taskkill" and words[2] == "100":  # the second went with the first, and somebody else's has its number
                self.processes = [(101, "C:\\Windows\\notepad.exe")]
            return said
    machine = Reused(processes=[(100, f"pythonw.exe {ARGS}"), (101, f"pythonw.exe {ARGS}")])
    WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).uninstall("fjotur host")
    assert [words[2] for words in machine.said if words[0] == "taskkill"] == ["100"]


def test_removing_where_the_processes_cannot_be_listed_says_that_it_is_not_known():
    class Silent(ComesRound):
        def __call__(self, words):
            if words[0] == "powershell" and "Win32_Process" in words[-1]:
                raise SystemExit("powershell failed (1): blocked by policy")
            return super().__call__(words)
    assert "could not be asked" in WindowsTask(Silent(), user="PC\\a", sleep=lambda seconds: None).uninstall("fjotur host")
