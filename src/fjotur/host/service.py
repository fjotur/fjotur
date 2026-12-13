"""Keeping the host itself running: each kind of service manager is one implementation.

The host keeps its workers running; what keeps the host running is the machine's own service manager, and each
system has its own: Windows' Task Scheduler, launchd on macOS (or brunna, which writes launchd's for its
projects, and then this is not used there), systemd on Linux (not written yet). A machine is given to one of them only. What is installed runs the host with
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


class WindowsTask:
    """Task Scheduler, through ``schtasks``, as the user who runs this (no administrator rights)."""

    def __init__(self, run: Run, user: str | None = None):
        # A local account is named after the computer. USERDOMAIN is not to be trusted for it: over ssh it says
        # WORKGROUP, and Task Scheduler then finds no such account.
        self.run, self.user = run, user or local_account(os.environ, getpass.getuser())

    def install(self, job: Job) -> str:
        said = ""
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "task.xml"
            start = datetime.datetime.now().replace(microsecond=0).isoformat()
            path.write_text(windows_task_xml(job, self.user, start), encoding="utf-16")
            said += self.run(["schtasks", "/Create", "/TN", job.name, "/XML", str(path), "/F"])
        return said + self.run(["schtasks", "/Run", "/TN", job.name])

    def uninstall(self, name: str) -> str:
        return self._remove(name)

    def _remove(self, name: str) -> str:
        # Ending a task ends the one process it started, not the ones that one started: the host's front and units
        # would go on, holding its files open (the settings folder then cannot be removed). So each process the task
        # runs goes first, with all it started.
        for pid in self._started_by(name):
            _ran(self.run, ["taskkill", "/PID", str(pid), "/T", "/F"])
        said = ""
        try:
            said = self.run(["schtasks", "/End", "/TN", name])
        except (subprocess.CalledProcessError, SystemExit):
            pass  # not running
        return said + self.run(["schtasks", "/Delete", "/TN", name, "/F"])

    def _started_by(self, name: str) -> list[int]:
        """The processes running what the task runs: those whose command line holds the task's arguments (the
        launcher of a virtual environment's Python and the Python it starts both do)."""
        task = _ran(self.run, ["schtasks", "/Query", "/TN", name, "/XML"])
        found = re.search(r"<Arguments>(.*?)</Arguments>", task or "", re.S)
        if not found or not found.group(1).strip():
            return []
        arguments = unescape(found.group(1).strip())
        listing = _ran(self.run, ["powershell", "-NoProfile", "-NonInteractive", "-Command",
                                  "Get-CimInstance Win32_Process | ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"])
        pids = []
        for line in (listing or "").splitlines():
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


def local_account(environ, user: str) -> str:
    computer = environ.get("COMPUTERNAME", "")
    return f"{computer}\\{user}" if computer else user


def manager_for(system: str, run: Run, version: str = "0") -> ServiceManager:
    managers = {"Windows": lambda: WindowsTask(run), "Darwin": lambda: Launchd(run, version=version)}
    if system not in managers:
        raise NotImplementedError(f"installing the host as a service is written for Windows and macOS so far, not {system}")
    return managers[system]()
