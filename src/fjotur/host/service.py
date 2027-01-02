"""Keeping the host itself running: each kind of service manager is one implementation.

The host keeps its workers running; what keeps the host running is the machine's own service manager, and each
system has its own: Windows' Task Scheduler, launchd on macOS (or brunna, which writes launchd's for its
projects, and then this is not used there), systemd on Linux (the user's own, ``systemctl --user``). A machine is given to one of them only. What is installed runs the host with
``--forever``; how the host's environment is set up on that machine (which Python, where its code is) is the
owner's, given as the program and arguments to run.

Building what a manager is given is kept apart from handing it over, so it can be checked without the manager.
"""

from __future__ import annotations

import dataclasses
import datetime
import getpass
import os
import pathlib
import plistlib
import re
import subprocess
import tempfile
import time
from typing import Callable, Protocol
from xml.sax.saxutils import escape, unescape

Run = Callable[[list[str]], str]


@dataclasses.dataclass(frozen=True)
class Job:
    name: str  # what the manager calls it
    program: str
    arguments: tuple[str, ...]
    workdir: str
    stays: bool = True  # started again whenever it ends (the host); else only at login (the icon, which its owner may quit)
    alone: str | None = None  # a process that, already running and not started by this manager, refuses the install
    what: str = "fjotur's host, one resident process a machine"

    @property
    def label(self) -> str:
        """launchd's name for it: ``fjotur.host`` for ``fjotur host``."""
        return self.name.replace(" ", ".")


class ServiceManager(Protocol):
    def install(self, job: Job) -> str: ...
    def uninstall(self, name: str) -> str: ...


def windows_task_xml(job: Job, user: str, start: str) -> str:
    """A Task Scheduler task that starts the job when the user logs on, as that user and with no more rights,
    never stops it for running long, and never runs two at once. Task Scheduler's restart on failure covers a
    task that fails to start, not a host that ends later; so for a job that stays, a second trigger fires every five
    minutes from ``start`` (the moment it is installed: a logon trigger's own repetition begins only at the next
    logon), and a host still running makes that start nothing (IgnoreNew). A job that does not stay (the icon) is
    started at logon only, so quitting it holds until the next. Run only while the user is logged on, so neither
    fires without them."""
    args = " ".join(f'"{a}"' if " " in a else a for a in job.arguments)
    again = (f"<TimeTrigger><Enabled>true</Enabled><StartBoundary>{escape(start)}</StartBoundary><Repetition><Interval>PT5M"
             "</Interval><StopAtDurationEnd>false</StopAtDurationEnd></Repetition></TimeTrigger>") if job.stays else ""
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>{escape(job.name)}: {escape(job.what)}</Description></RegistrationInfo>
  <Triggers><LogonTrigger><Enabled>true</Enabled><UserId>{escape(user)}</UserId></LogonTrigger>{again}</Triggers>
  <Principals><Principal id="Author"><UserId>{escape(user)}</UserId><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <RestartOnFailure><Interval>PT1M</Interval><Count>999</Count></RestartOnFailure>
  </Settings>
  <Actions Context="Author"><Exec><Command>{escape(job.program)}</Command><Arguments>{escape(args)}</Arguments><WorkingDirectory>{escape(job.workdir)}</WorkingDirectory></Exec></Actions>
</Task>
"""


class StillRuns(SystemExit):
    """What ran before does not end, so the new one is written down to run and not started: it starts at the next login."""


class WindowsTask:
    """Task Scheduler, through ``schtasks``, as the user who runs this (no administrator rights)."""

    def __init__(self, run: Run, user: str | None = None, sleep=time.sleep, patience: float = 30.0):
        self.sleep, self.patience = sleep, patience
        # A local account is named after the computer. USERDOMAIN is not to be trusted for it: over ssh it says
        # WORKGROUP, and Task Scheduler then finds no such account.
        self.run, self.user = run, user or local_account(os.environ, getpass.getuser())

    def install(self, job: Job) -> str:
        # The task is written anew before what runs is ended, and first comes round five minutes from now: the one before
        # would start the version before again, where its five minutes come round in between. Whatever goes wrong from
        # here on, a task that is on is there to start the host.
        before = self._arguments(job.name)
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "task.xml"
            start = (datetime.datetime.now().replace(microsecond=0) + datetime.timedelta(minutes=5)).isoformat()
            path.write_text(windows_task_xml(job, self.user, start), encoding="utf-16")
            said = self.run(["schtasks", "/Create", "/TN", job.name, "/XML", str(path), "/F"])
        # What runs now goes on over that, and a task that runs is not started a second time: it is ended, or the host
        # would go on with the version and the settings it began with until the next login.
        ended, left = self._stop(job.name, before)
        said += ended
        if left:  # Windows starts no second one beside it; the task as written now is what runs from the next login on
            raise StillRuns(f"what {job.name} ran before does not end: {left}. Nothing is started beside it: "
                             "what is installed starts at the next login, once the computer is restarted")
        return said + self.run(["schtasks", "/Run", "/TN", job.name])

    def uninstall(self, name: str) -> str:
        return self._remove(name)

    def _remove(self, name: str) -> str:
        # The task goes first: its trigger of every five minutes would else start the host again where it comes round
        # while the host is being ended, and that one runs on, holding every file.
        arguments = self._arguments(name)
        said = "" if arguments else self._end(name)  # (what it runs cannot be told: only the task itself can end it)
        said += self.run(["schtasks", "/Delete", "/TN", name, "/F"])
        ended, left = self._stop(name, arguments)
        return said + ended + (f"\nWARNING: what {name} ran does not end: {left}. It is not started again: restart the "
                               "computer, then delete what is said to be left, if anything\n" if left else "")

    def _end(self, name: str) -> str:
        try:
            return self.run(["schtasks", "/End", "/TN", name])
        except (subprocess.CalledProcessError, SystemExit):
            return ""  # not running, or no such task any more

    def _stop(self, name: str, arguments: str | None) -> tuple[str, str | None]:
        """End what the task ran with these arguments, and wait until it has ended: what was said, and what still runs
        once the patience is over (None: nothing). The task itself may have been deleted or written anew meanwhile."""
        # Ending a task ends the one process it started, not the ones that one started: the host's front and units
        # would go on, holding its files open (the settings folder then cannot be removed). So each process the task
        # runs goes first, with all it started. They are asked for again before each: with the first may go the others,
        # and Windows may give a number that has become free to a program of somebody else.
        told: set[int] = set()
        while pids := [pid for pid in self._started_with(arguments) or () if pid not in told]:
            _ran(self.run, ["taskkill", "/PID", str(pids[0]), "/T", "/F"])
            told.add(pids[0])
        said = self._end(name)
        waited = 0.0
        while True:
            runs, pids = self._runs(name), self._started_with(arguments)
            if runs is False and pids == []:
                return said, None
            if waited >= self.patience:
                break
            self.sleep(0.5)
            waited += 0.5
        if pids:
            return said, f"process {', '.join(map(str, pids))} still runs after {self.patience:.0f} s"
        if runs:
            return said, f"Task Scheduler still calls it running after {self.patience:.0f} s"
        return said + f"\nWARNING: Windows could not be asked whether what {name} ran before has ended\n", None

    def _runs(self, name: str) -> bool | None:
        """Whether Task Scheduler takes the task for running (4, by number: its words are in the system's language);
        None where it could not be asked."""
        state = _ran(self.run, ["powershell", "-NoProfile", "-NonInteractive", "-Command",
                                f"[int](Get-ScheduledTask -TaskName '{name}' -ErrorAction SilentlyContinue).State"])
        return None if state is None else state.strip() == "4"

    def _arguments(self, name: str) -> str | None:
        """What the task as it stands gives its program; None where there is no such task or it cannot be read."""
        task = _ran(self.run, ["schtasks", "/Query", "/TN", name, "/XML"])
        found = re.search(r"<Arguments>(.*?)</Arguments>", task or "", re.S)
        return unescape(found.group(1).strip()) or None if found else None

    def _started_with(self, arguments: str | None) -> list[int] | None:
        """The processes running what the task runs: those whose command line holds the task's arguments (the
        launcher of a virtual environment's Python and the Python it starts both do); None where they could not be listed."""
        if not arguments:
            return []
        listing = _ran(self.run, ["powershell", "-NoProfile", "-NonInteractive", "-Command",
                                  "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"])
        if listing is None:
            return None
        pids = []
        for line in listing.splitlines():
            pid, _, command = line.partition("\t")
            if arguments in command and pid.strip().isdigit():
                pids.append(int(pid))
        return pids


LAUNCHD_LABEL = "fjotur.host"  # not brunna's "local.<project>.<service>", so neither overwrites the other's
HOST_PROCESS = r"fjotur\.host run"  # a host, however it was started


def launchd_plist(job: Job, app: str | None = None) -> bytes:
    """A launchd agent that starts the job when the user logs in and, for one that stays, starts it again whenever it
    ends (at most every 30 s). It runs as standard work: launchd's background work (and an agent that names no process
    type) is held to the efficiency cores at the lowest priority, measured 17 times slower on an M1 Pro; the owner
    keeps the first claim on the machine by the host yielding, not by its priority. One that does not stay (the
    icon) is loaded only in a session with a screen. ``app``: Fjotur.app's program, which the job runs inside
    (``macos_app``), so that what it does on the local network is asked about as Fjotur's."""
    from .macos_app import BUNDLE_ID

    return plistlib.dumps({
        "Label": job.label,
        "ProgramArguments": [*((app,) if app else ()), job.program, *job.arguments],
        **({"AssociatedBundleIdentifiers": [BUNDLE_ID]} if app else {}),
        "WorkingDirectory": job.workdir,
        "RunAtLoad": True,
        "KeepAlive": job.stays,
        "ThrottleInterval": 30,
        "ProcessType": "Standard",
        **({} if job.stays else {"LimitLoadToSessionType": "Aqua"}),
    })


def _ran(run: Run, words: list[str]) -> str | None:
    """What a command said, or None where it failed (``launchctl print`` of a job not loaded, ``pgrep`` finding none)."""
    try:
        return run(words)
    except (subprocess.CalledProcessError, SystemExit):
        return None


class Launchd:
    """launchd, as the user's own agent (``~/Library/LaunchAgents``, the user's ``gui`` domain): no administrator
    rights. Refused where a host already runs that this did not install, such as brunna's service on a machine
    brunna looks after: a machine has one host."""

    def __init__(self, run: Run, agents: pathlib.Path | None = None, uid: int | None = None, sleep=time.sleep,
                 patience: float = 30.0, app: pathlib.Path | None = None, version: str = "0"):
        """``app``: where Fjotur.app is written, which every job runs inside (the user's own Applications folder)."""
        self.run, self.sleep, self.patience, self.version = run, sleep, patience, version
        self.agents = agents or pathlib.Path.home() / "Library" / "LaunchAgents"
        self.app = app or pathlib.Path.home() / "Applications" / "Fjotur.app"
        self.domain = f"gui/{os.getuid() if uid is None else uid}"

    def _running(self, process: str) -> list[str]:
        return (_ran(self.run, ["pgrep", "-f", process]) or "").split()

    def _stop(self, label: str, process: str | None) -> str:
        """Unload our agent and wait for it to be gone: launchd answers before it has had its grace, and loading the
        agent again while the old one is still going away fails (``Bootstrap failed: 5``, seen with the icon). Gone is
        its process ended, where it has one to look for, and launchd no longer knowing the label."""
        if _ran(self.run, ["launchctl", "print", f"{self.domain}/{label}"]) is None:
            return ""
        before = set(self._running(process)) if process else set()
        said = self.run(["launchctl", "bootout", f"{self.domain}/{label}"])
        waited = 0.0
        while waited < self.patience and (before & set(self._running(process or "")) or
                                          _ran(self.run, ["launchctl", "print", f"{self.domain}/{label}"]) is not None):
            self.sleep(0.5)
            waited += 0.5
        return said

    def install(self, job: Job) -> str:
        said = self._stop(job.label, job.alone)
        others = self._running(job.alone) if job.alone else []
        if others:
            raise SystemExit(f"a host already runs on this machine (pid {', '.join(others)}) that this command did not "
                             "install, perhaps another user's or one started by hand: a machine has one host, so stop that "
                             "one first")
        from . import macos_app

        inside = macos_app.place(self.app, version=self.version, run=self.run)
        self.agents.mkdir(parents=True, exist_ok=True)
        path = self.agents / f"{job.label}.plist"
        path.write_bytes(launchd_plist(job, str(inside)))
        return said + self.run(["launchctl", "bootstrap", self.domain, str(path)])

    def uninstall(self, name: str) -> str:
        label = name.replace(" ", ".")
        said = self._stop(label, HOST_PROCESS if label == LAUNCHD_LABEL else None)
        path = self.agents / f"{label}.plist"
        path.unlink(missing_ok=True)
        if not any(self.agents.glob("fjotur.*.plist")):  # neither the host nor the icon is left to run inside it
            from . import macos_app

            macos_app.remove(self.app)
        return said + f"removed {path}"


def systemd_quoted(word: str) -> str:
    """One word of a systemd ``ExecStart``: quoted where it has a space or a quote, and its ``%`` and ``$`` doubled
    (systemd would read them as its own specifiers and variables)."""
    word = word.replace("%", "%%").replace("$", "$$")
    if re.search(r'[\s"\'\\;]', word) or not word:
        return '"' + word.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return word


def systemd_unit(job: Job) -> str:
    """A user service that starts with the user's manager (at boot, with lingering) and, for one that stays, again
    whenever it ends, at most every 30 s and never given up on."""
    command = " ".join(systemd_quoted(w) for w in (job.program, *job.arguments))
    workdir = job.workdir.replace("%", "%%")
    again = "Restart=always\nRestartSec=30\n" if job.stays else "Restart=no\n"
    return (f"[Unit]\nDescription={job.name}: {job.what}\n"
            "StartLimitIntervalSec=0\n\n"
            f"[Service]\nType=simple\nExecStart={command}\nWorkingDirectory={workdir}\n{again}\n"
            "[Install]\nWantedBy=default.target\n")


class SystemdUser:
    """systemd, as the user's own service (``~/.config/systemd/user``, ``systemctl --user``): no administrator rights.
    A user's services run while the user is logged in, unless the user lingers: a server nobody logs in to needs it,
    so it is asked for (``loginctl enable-linger``) first, which also starts the user's manager where no login did
    (a shell reached by ``su``, a machine nobody has logged in to since boot). Where the system refuses it without an
    administrator, the host is installed anyway if the user's manager runs, and the line an administrator runs is
    said; where no manager runs either, nothing is installed and that line is said. Refused where a host already runs
    that this did not install: a machine has one host."""

    def __init__(self, run: Run, units: pathlib.Path | None = None, user: str | None = None,
                 environ: dict | None = None, uid: int | None = None, sleep=time.sleep, patience: float = 10.0):
        environ = os.environ if environ is None else environ
        self.sleep, self.patience = sleep, patience
        config = pathlib.Path(environ.get("XDG_CONFIG_HOME") or pathlib.Path.home() / ".config")
        self.run, self.units, self.user = run, units or config / "systemd" / "user", user or getpass.getuser()
        # systemctl --user finds the user's manager through XDG_RUNTIME_DIR, which only a login sets.
        uid = os.getuid() if uid is None else uid
        self.systemctl = ["systemctl", "--user"] if environ.get("XDG_RUNTIME_DIR") else \
            ["env", f"XDG_RUNTIME_DIR=/run/user/{uid}", "systemctl", "--user"]

    @staticmethod
    def unit_name(name: str) -> str:
        return name.replace(" ", "-") + ".service"

    def install(self, job: Job) -> str:
        unit = self.unit_name(job.name)
        said = ""
        if (self.units / unit).exists():
            said += _ran(self.run, [*self.systemctl, "stop", unit]) or ""
        others = (_ran(self.run, ["pgrep", "-f", job.alone]) or "").split() if job.alone else []
        if others:
            raise SystemExit(f"a host already runs on this machine (pid {', '.join(others)}) that this command did not "
                             "install, perhaps another user's or one started by hand: a machine has one host, so stop that "
                             "one first")
        refused = self._linger()
        if not self._manager():
            raise SystemExit(f"{self.user} has no systemd manager of their own running, which keeps the host running: "
                             f"none starts without a login unless {self.user} lingers"
                             + (f", which this system did not let {self.user} do ({refused})" if refused else "")
                             + f". An administrator turns it on with:\n  sudo loginctl enable-linger {self.user}\n"
                             "and then this is run again")
        self.units.mkdir(parents=True, exist_ok=True)
        (self.units / unit).write_text(systemd_unit(job), encoding="utf-8")
        said += self.run([*self.systemctl, "daemon-reload"])
        said += self.run([*self.systemctl, "enable", "--now", unit])
        if refused:
            said += (f"\nWARNING: the host runs now, but it will stop when {self.user} logs out and will not start at "
                     f"boot: this system did not let {self.user} linger ({refused}). An administrator turns it on with:\n"
                     f"  sudo loginctl enable-linger {self.user}\n")
        return said

    def _manager(self) -> bool:
        """Whether the user's own manager answers: lingering just turned on starts it a moment later, not at once."""
        waited = 0.0
        while _ran(self.run, [*self.systemctl, "show-environment"]) is None:
            if waited >= self.patience:
                return False
            self.sleep(1.0)
            waited += 1.0
        return True

    def _linger(self) -> str | None:
        """Lingering asked for: without it the host stops at logout and does not start at boot. What the system said
        where it refused, None where the user lingers."""
        shown = _ran(self.run, ["loginctl", "show-user", self.user, "--property=Linger"]) or ""
        if "Linger=yes" in shown:
            return None
        try:
            self.run(["loginctl", "enable-linger", self.user])
            return None
        except (OSError, subprocess.CalledProcessError, SystemExit) as error:
            return str(error) or type(error).__name__

    def uninstall(self, name: str) -> str:
        unit = self.unit_name(name)
        said = _ran(self.run, [*self.systemctl, "disable", "--now", unit]) or ""
        path = self.units / unit
        if not path.exists():
            return said  # never installed (the icon, which Linux has none of)
        path.unlink()
        said += _ran(self.run, [*self.systemctl, "daemon-reload"]) or ""
        return said + f"removed {path}"  # lingering is left as it was: the user's other services may need it


def local_account(environ, user: str) -> str:
    computer = environ.get("COMPUTERNAME", "")
    return f"{computer}\\{user}" if computer else user


def manager_for(system: str, run: Run, version: str = "0") -> ServiceManager:
    managers = {"Windows": lambda: WindowsTask(run), "Darwin": lambda: Launchd(run, version=version),
                "Linux": lambda: SystemdUser(run)}
    if system not in managers:
        raise NotImplementedError(f"installing the host as a service is written for Windows, macOS and Linux so far, not {system}")
    return managers[system]()
