import subprocess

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
    assert order.index("taskkill") < order.index("/End") < order.index("/Delete")


def test_a_task_not_running_is_still_deleted():
    machine = Machine(running=False)
    said = WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).uninstall("fjotur host")
    assert not [words for words in machine.said if words[0] == "taskkill"]
    assert machine.said[-1] == ["schtasks", "/Delete", "/TN", "fjotur host", "/F"]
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
    assert order.index("taskkill") < order.index("/End") < order.index("/Create") < order.index("/Run")
    assert machine.looks == 3 and order.index("/Create") > max(i for i, w in enumerate(machine.said) if "Get-ScheduledTask" in w[-1])


def test_the_first_install_has_nothing_to_end():
    said = []

    def run(words):
        said.append(words)
        if words[:2] in (["schtasks", "/Query"], ["schtasks", "/End"]):
            raise SystemExit("schtasks failed (1): the system cannot find the file specified")
        return ""
    WindowsTask(run, user="PC\\a", sleep=lambda seconds: None).install(Job("fjotur host", "pythonw.exe", tuple(ARGS.split(" ")), "C:\\code"))
    assert [words[1] for words in said if words[0] == "schtasks"][-2:] == ["/Create", "/Run"] and not [w for w in said if w[0] == "taskkill"]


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
    assert machine.said[-1][1] == "/Create" and not [words for words in machine.said if words[1] == "/Run"]


def test_a_task_still_called_running_with_no_process_seen_is_not_started_over_either():
    class Running(Machine):
        def __call__(self, words):
            self.looks = 0
            return super().__call__(words)
    machine = Running()
    with pytest.raises(SystemExit, match="Task Scheduler still calls it running"):
        WindowsTask(machine, user="PC\\a", sleep=lambda seconds: None).install(JOB)
    assert machine.said[-1][1] == "/Create"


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
    assert "process 100" in said and machine.said[-1][1] == "/Delete"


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
