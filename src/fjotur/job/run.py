"""The resident side: taking requests in, and carrying command jobs out on this machine and on the program units of
other machines that connected to it.

Everything that touches the machine (starting a process, fetching, building an environment, asking how much memory
is free, writing a letter) comes in as ``Tools``, and the other machines as ``units``, so the rules here are checked
without any of it. As many jobs run at once on this machine, and on each program unit, as the threads and memory
lent (and the memory actually free) have room for.

Every few seconds it writes the machines it has (``MACHINES_FILE``): this one and each program unit, what each lends
and whether it is held, so that whoever hands jobs in can say which machine can take them.

Where a job goes: one that names no platform, or this machine's, runs here; one that names another platform waits
for a program unit of that platform; one that names several runs here or on a unit of any of them, wherever there is room
first. Only this side writes a job's state; a unit only reports on the attempt it was
given (``units``), and its outputs are taken in only when their hashes match what it reported.

Each attempt runs in a thread of its own, so requests (a cancel among them) are taken in while it runs. Stopping
the runner stops this machine's attempt and puts the job back in the line, a new attempt the next time; so does a
job found marked running when the runner starts. A unit that is lost puts its job back too; one that yields to its
machine's owner puts it back without that counting toward failing it.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime
import json
import os
import pathlib
import secrets
import shutil
import threading
import time
from typing import Callable, Protocol

from ..only_the_owners import opened
from .execute import Execution, Failed, Outcome, group_identity, sha256_of, staged, tail, unstaged
from .spec import NAME, Command, Refused, Source, read
from .store import ENDED, Clock, Folder, ended_before, now_utc, read_json, write_whole

MOST_INTERRUPTED = 3  # attempts ended by a runner stopping or a unit lost before the job is failed as device_lost
# A job stopped because its machine needed the memory back waits this long before it may start again, a longer wait
# after each stop (the last repeated): started again at once it was only stopped again, as often as every minute.
MEMORY_WAITS_S = (300.0, 600.0, 1200.0)
MOST_MEMORY_STOPS = 4  # stops for memory after which the job is not started again by itself: the machine cannot hold it now




MACHINES_FILE = "machines.json"  # the machines the job service has now, for whoever hands jobs in
ROOM_SEEN_EVERY_S = 60.0  # how often what command jobs could have here is kept, for what they usually have
ROOM_SEEN_MOST = 24 * 60  # a day of them


# Why an attempt ended part way, for each end that is tried again.
STOPPED_PART_WAY = {"device lost": "the machine it was on was lost", "yielded": "the machine's owner took it back",
                    "busy": "the machine was taken up by other work", "memory": "the machine ran short of memory"}


@dataclasses.dataclass(frozen=True)
class Lend:
    """What this machine lends to command jobs."""
    threads: int
    memory_gib: float | None  # None: no more than the room the host says there is
    callers: tuple[str, ...]
    seats: int = 0  # jobs at once at most; 0: as many as the threads and memory lent have room for


class Process(Protocol):
    pid: int
    def poll(self) -> int | None: ...


class Tools(Protocol):
    machine: str  # what the record calls this machine
    def platform(self) -> str: ...  # e.g. macos-arm64
    def processor(self) -> str: ...
    def free_memory_gib(self) -> float: ...
    def free_disk_gib(self, where: pathlib.Path) -> float: ...
    def fetch(self, url: str, into: pathlib.Path) -> None: ...
    def place(self, source: pathlib.Path, into: pathlib.Path) -> None: ...  # a copy the command may change freely
    def build_environment(self, python: str, folder: pathlib.Path) -> pathlib.Path: ...  # -> the environment's bin folder
    def packages(self, bin_folder: pathlib.Path) -> dict: ...  # python version and every package's version
    def start(self, argv: list[str], cwd: pathlib.Path, env: dict, log: pathlib.Path) -> Process: ...  # in a process group of its own
    def end(self, process: Process, grace_s: float = 4.0) -> None: ...  # the whole group: SIGTERM, then SIGKILL past grace_s
    def started_at(self, pid: int) -> str | None: ...  # when this process began, as the system says it (None: gone)
    def end_group(self, pgid: int) -> None: ...  # a group left by a runner that was ended without being told
    def memory_gib(self, process: Process) -> float: ...  # the whole group's resident memory
    def finished(self, process: Process) -> tuple[int | None, float | None]: ...  # its code once ended, and the most it held
    def load(self) -> tuple[float, float, int] | None: ...  # the 1- and 5-minute load averages and the cores; None: cannot be told
    def busiest(self, by: str, most: int = 3) -> list[str]: ...  # the programs using the most "cpu" or "memory" now, each said briefly
    def notify(self, caller: str, kind: str, text: str) -> None: ...


@dataclasses.dataclass
class _Attempt:
    caller: str
    key: str
    job: Command
    unit: object = None  # None: on this machine
    id: str = dataclasses.field(default_factory=lambda: secrets.token_hex(6))  # made when chosen: its share is held by it
    holding: float = 0.0  # GiB its command holds now, on this machine
    thread: threading.Thread | None = None
    began: float | None = None  # when its command started (the runner's tick), on this machine
    cancel: threading.Event = dataclasses.field(default_factory=threading.Event)
    memory_stop: int | None = None  # the host asked for it to be stopped for memory, by this stop's id
    memory_why: str | None = None  # and why, as it said: when, and the numbers it went by
    over: float | None = None  # the most it held once past what it asked (GiB): it is the first stopped for memory


SUMMARY = ("job", "key", "group", "batch", "state", "reason", "detail", "waiting", "received", "ended")


class LocalInputs:
    """Inputs as this machine finds them: fetched by hash into its cache, a caller's file by path, another job's output."""

    def __init__(self, folder: Folder, caller: str, execution: Execution):
        self.folder, self.caller, self.execution = folder, caller, execution

    def origin(self, name: str, source: Source) -> tuple[pathlib.Path, str]:
        if source.url:
            return self.execution.fetched(name, source), source.sha256
        if source.path:
            path = pathlib.Path(source.path)
            if path.is_dir() and not path.is_symlink():
                if source.unpack:
                    raise Failed("input_mismatch", f"{name}: {source.path} is a folder; unpack is for a tar file")
                return path, source.sha256  # cloned for the command (it never changes this one), then its hash checked
            if not path.is_file():
                gone = path.parent == self.folder.blobs and path.suffix == ".tgz"
                raise Failed("input_mismatch", f"{name}: no file at {source.path}" + (
                    "; a pack is let go a day after no open job names it: hand it in again (fjotur run packs it anew)" if gone else ""))
            return path, source.sha256
        state = self.folder.state(self.caller, source.job) or {}
        out = (state.get("outputs") or {}).get(source.output)
        if out is None:
            raise Failed("input_mismatch", f"{name}: {source.job} has no output {source.output!r}")
        return pathlib.Path(out["path"]), out["sha256"]


# A pack in the blobs folder that no open job names is let go once it has lain untouched this long: `fjotur run` packs
# before it asks "hand it in?" (and a dry run packs and hands nothing in), so a fresh one may be about to be named.
# Every hand-in packs again from the caller's own files, so one let go is never lost. A week: what is packed is a
# caller's own work, and is not kept longer than handing the same in again may be worth.
PACK_KEPT_S = 7 * 24 * 3600.0
PACKS_LOOKED_AT_EVERY_S = 3600.0
HELD_FILE = "held"  # in the jobs folder while this machine's owner is using it: why; no job starts here meanwhile
# In the jobs folder while a new version is put in place (``bin/deploy.sh``): why. No job starts, here or on a unit, so
# none is begun only to be stopped by the restart; those running go on. Not heeded once older than NOT_STARTING_S, so
# one a deploy that died left behind does not hold every job for ever.
NOT_STARTING_FILE = "not-starting"
NOT_STARTING_S = 30 * 60.0
# Written just before the runner is stopped on purpose (``bin/deploy.sh``): why, for the attempts it stops.
STOPPING_FILE = "stopping-why"


class Runner:
    def __init__(self, folder: Folder, lend: Lend, tools: Tools, say: Callable[[str], None] = print, clock: Clock = now_utc,
                 tick: Callable[[], float] = time.monotonic, every: float = 1.0, units=None,
                 held: Callable[[], str | None] = lambda: None, memory=None,
                 why_stopped: Callable[[], str] = lambda: "the runner was stopped"):
        self.why_stopped = why_stopped  # why the runner is being stopped, for the attempts that stop with it
        self.memory = memory  # what this machine's host says of its memory (``host_memory.HostMemory``), or None
        self._memory_stops: dict[int, set[str]] = {}  # a stop's id -> the attempts it stops that have not ended yet
        self.folder, self.lend, self.tools, self.say, self.clock, self.tick, self.every = folder, lend, tools, say, clock, tick, every
        self.held = held  # why this machine's own lending is held now (its owner is using it), or None
        self._said_no_load = False
        self._said_machines = -60.0
        # What command jobs could have here, with none of this service's own running, once a minute for a day: its
        # median is what they usually have, which is less than the most whenever other programs hold memory.
        self._room_seen: collections.deque = collections.deque(maxlen=ROOM_SEEN_MOST)
        self._room_since: str | None = None
        self.units = units  # the program units of other machines (``units.UnitServer``), or None
        self.execution = Execution(tools, folder.cache, tick, every, clock=lambda: self.clock().isoformat())
        self.lock = threading.Lock()
        self._group_lock = threading.Lock()  # attempts on several machines check a group at once
        # The jobs not ended yet, by (caller, key): read whole once, then kept by ``_write`` (the runner is the only
        # writer of a state), so a look reads the few that are open rather than every job ever handed in.
        self._open: set[tuple[str, str]] | None = None
        self.stopping = threading.Event()
        self.here: dict[str, _Attempt] = {}  # attempt -> this machine's attempts
        self.remote: dict[str, _Attempt] = {}  # attempt -> those on program units
        self._packs_looked_at: float | None = None
        self._recover()

    # -- state, written only here -------------------------------------------------------------------------------------

    def _write(self, caller: str, key: str, /, **changes) -> dict:
        with self.lock:
            path = self.folder.job(caller, key) / "state.json"
            state = read_json(path) or {}
            state.update(changes)
            write_whole(path, state)
            if self._open is not None:
                (self._open.discard if state.get("state") in ENDED else self._open.add)((caller, key))
            return state

    def _states(self):
        """The jobs not ended yet, each with its state."""
        if self._open is None:
            self._open = set()
            if self.folder.jobs.exists():
                for caller in sorted(self.folder.jobs.iterdir()):
                    for job in sorted(caller.iterdir()):
                        state = read_json(job / "state.json")
                        if state and state.get("state") not in ENDED:
                            self._open.add((caller.name, job.name))
        for caller, key in sorted(self._open):
            state = read_json(self.folder.job(caller, key) / "state.json")
            if not state or state.get("state") in ENDED:
                self._open.discard((caller, key))
                continue
            yield caller, key, state

    def _end(self, caller: str, key: str, state: str, reason: str | None = None, detail: str | None = None) -> dict:
        shutil.rmtree(self.folder.job(caller, key) / "checkpoint", ignore_errors=True)  # kept only while it may run again
        written = self._write(caller, key, state=state, reason=reason, detail=detail, waiting=None, ended=self.clock().isoformat())
        self.say(f"JOB {caller}/{key} {state.upper()}" + (f" ({reason}: {detail})" if reason else ""))
        self._notify(caller, key, written)
        return written

    def _notify(self, caller: str, key: str, state: dict) -> None:
        handed = read_json(self.folder.job(caller, key) / "job.json") or {}
        kind = (handed.get("handed") or {}).get("notify", "info")
        if kind == "none" or caller == "owner":
            return
        outputs = "、".join(f"{n}({o['bytes']} 位元組,sha256 {o['sha256'][:12]}…,在 {o['path']})" for n, o in (state.get("outputs") or {}).items())
        text = {"done": f"fjotur 的工作 {key} 做完了。輸出:{outputs or '沒有'}。紀錄用 `job result {key}` 拿。",
                "failed": f"fjotur 的工作 {key} 失敗了:{state.get('reason')}({state.get('detail')})。紀錄用 `job result {key}` 拿。",
                "cancelled": f"fjotur 的工作 {key} 已取消。"}[state["state"]]
        try:
            self.tools.notify(caller, kind, text)
        except Exception as e:  # noqa: BLE001 - the job's end stands; that the letter did not go is said and recorded
            self.say(f"JOB {caller}/{key}: could not write to {caller}: {e}")
            self._write(caller, key, notify_failed=str(e))

    def _recover(self) -> None:
        for caller, key, state in list(self._states()):
            if state.get("state") != "running":
                continue
            attempts = state.get("attempts", [])
            if attempts and attempts[-1].get("end") is None:
                last = attempts[-1]
                # The command is in a session of its own, so it outlives a runner that was killed: end it before the
                # job is started again, or two would write into one work folder. Only the same process (its pid and
                # when it began) on this machine, never a later one that was given the pid.
                here = last.get("device") == self.tools.machine
                if here and last.get("pgid") and self.tools.started_at(last["pgid"]) == last.get("began"):
                    self.tools.end_group(last["pgid"])
                    self.say(f"JOB {caller}/{key}: ended the command its last attempt left running (group {last['pgid']})")
                last.update(end="runner stopped", ended=self.clock().isoformat(),
                            why=self._stopping_said() or "the runner ended without stopping it (killed, or the machine went down)")
            self._write(caller, key, attempts=attempts)
            handed = read_json(self.folder.job(caller, key) / "job.json") or {}
            external = (handed.get("handed") or {}).get("effects") == "external"
            self._again_or_fail(caller, key, attempts, external)

    def _again_or_fail(self, caller: str, key: str, attempts: list, external: bool = False) -> None:
        interrupted = sum(1 for a in attempts if a.get("end") in ("runner stopped", "device lost"))
        if external and attempts and attempts[-1].get("pgid"):
            # Its command had begun: what it changed outside before it stopped is not known here, and running it again
            # could do it twice. Someone looks first.
            why = STOPPED_PART_WAY.get(attempts[-1].get("end"), "it was stopped with the runner")
            self._end(caller, key, "failed", "unknown",
                      f"{why} after its command had begun; it says it may change things outside its outputs (effects: "
                      "external), so it is not run again unasked: look at what it did, then hand it in again if it should run")
        elif interrupted >= MOST_INTERRUPTED:
            self._end(caller, key, "failed", "device_lost", f"stopped or lost {interrupted} times before it could finish")
        elif (memory := [a for a in attempts if a.get("end") == "memory"]) and len(memory) >= MOST_MEMORY_STOPS:
            held = [a["peak_memory_gib"] for a in memory if a.get("peak_memory_gib") is not None]
            self._end(caller, key, "failed", "memory",
                      f"stopped {len(memory)} times because the machine it ran on needed its memory back"
                      + (f", while it held {min(held):.1f} to {max(held):.1f} GiB" if held else "")
                      + ": that machine cannot hold it at this time; hand it in again later, or where there is more memory")
        else:
            why = STOPPED_PART_WAY.get(attempts[-1].get("end") if attempts else None, "the last attempt was stopped with the runner")
            if attempts and attempts[-1].get("end") == "memory":
                wait = MEMORY_WAITS_S[min(len(memory), len(MEMORY_WAITS_S)) - 1]
                after = self.clock() + datetime.timedelta(seconds=wait)
                self._write(caller, key, state="queued", not_before=after.isoformat(),
                            waiting=f"to start again from {after.isoformat(timespec='seconds')}: {why}")
            else:
                self._write(caller, key, state="queued", waiting=f"to start again: {why}")

    def _not_yet(self, state: dict) -> str | None:
        """When a job last stopped for memory may start again, while that is still to come."""
        attempts, after = state.get("attempts") or [], state.get("not_before")
        if not after or not attempts or attempts[-1].get("end") != "memory":
            return None  # handed in again since, or stopped for another reason: it waits for nothing
        return after if datetime.datetime.fromisoformat(after) > self.clock() else None

    # -- requests -----------------------------------------------------------------------------------------------------

    def take_requests(self) -> None:
        for path in self.folder.pending():
            request = read_json(path) or {}
            try:
                if request.get("what") == "submit":
                    self._admit(request["caller"], request["job"], request.get("at"))
                elif request.get("what") == "cancel":
                    if NAME.match(str(request.get("caller"))) and NAME.match(str(request.get("key"))):
                        self._cancel(request["caller"], request["key"])
                elif request.get("what") == "clear":
                    self._clear(str(request.get("caller")), bool(request.get("everyones")), datetime.datetime.fromisoformat(request["before"]))
            except Exception as e:  # noqa: BLE001 - one bad request must not stop the others
                self.say(f"REQUEST {path.name} not taken: {e}")
            path.unlink(missing_ok=True)

    def _clear(self, caller: str, everyones: bool, before: datetime.datetime) -> None:
        """Let go of the jobs that ended before then (``Desk.clear``), looked at again now: one that a job handed in since
        reads from stays."""
        callers = None if everyones and caller == "owner" else (caller,)
        gone = 0
        for who, key in ended_before(self.folder, before, callers):
            where = self.folder.job(who, key)
            try:  # out of the way first: one that is half gone is no job any more
                aside = where.with_name(f".letting-go-{secrets.token_hex(4)}")
                os.replace(where, aside)
                shutil.rmtree(aside)
                gone += 1
            except OSError as e:
                self.say(f"JOB {who}/{key} not let go: {e}")
        self.say(f"JOBS let go: {gone} that ended before {before.isoformat(timespec='minutes')}, asked by {caller}" + (" for everyone's" if callers is None else ""))

    def _admit(self, caller: str, data: dict, at: str | None) -> None:
        key = str(data.get("key"))
        if not (NAME.match(caller) and NAME.match(key)):
            return self.say(f"REQUEST from {caller!r} for {key!r} not taken: not names this takes")
        where = self.folder.job(caller, key)
        if (where / "job.json").exists():
            return  # handed in twice: the same job (a different one was refused at the desk)
        received = at or self.clock().isoformat()
        if caller not in self.lend.callers:
            write_whole(where / "job.json", {"caller": caller, "handed": data, "digest": None, "received": received})
            self._write(caller, key, job=f"{caller}/{key}", key=key, group=data.get("group"), batch=data.get("batch"), received=received,
                        attempts=[])
            self._end(caller, key, "failed", "refused", f"{caller} may not hand in command jobs here (they run its program on this machine)")
            return
        try:
            job = read(data, self.clock())
        except Refused as e:
            write_whole(where / "job.json", {"caller": caller, "handed": data, "digest": None, "received": received})
            self._write(caller, key, job=f"{caller}/{key}", key=key, group=data.get("group"), batch=data.get("batch"), received=received,
                        attempts=[])
            self._end(caller, key, "failed", e.reason, e.detail)
            return
        if job.replaces:  # it takes the place in line of the one it replaces, which is cancelled for it
            old = self.folder.state(caller, job.replaces) or {}
            if old.get("state") != "queued" or any(a.caller == caller and a.key == job.replaces for a in self._running()):
                write_whole(where / "job.json", {"caller": caller, "handed": data, "digest": job.digest, "received": received})
                self._write(caller, key, job=f"{caller}/{key}", key=key, group=job.group, batch=job.batch, received=received, attempts=[])
                self._end(caller, key, "failed", "refused", f"replaces: {job.replaces} is {old.get('state') or 'not here'} now, "
                          "not queued: nothing was replaced")
                return
            received = old.get("received") or received
            self._write(caller, job.replaces, replaced_by=key)
            self._end(caller, job.replaces, "cancelled", "replaced", f"by {key}")
        write_whole(where / "job.json", {"caller": caller, "handed": data, "digest": job.digest, "received": received})
        self._write(caller, key, job=f"{caller}/{key}", key=key, group=job.group, batch=job.batch, state="queued", received=received,
                    attempts=[],
                    waiting="in line")
        self.say(f"JOB {caller}/{key} QUEUED")
        why = self._cannot_meet(job)
        if why and self._elsewhere(job):  # too much for this machine, and another of the pool lends as much
            self._write(caller, key, too_big_here=why)
        elif why:
            self._end(caller, key, "failed", "cannot_meet", why)

    def _here(self, job: Command) -> bool:
        """Whether a job runs on this machine: it names no platform, or this machine's (or names it among several)."""
        if job.platforms:
            return self.tools.platform() in job.platforms
        return job.platform in (None, self.tools.platform())

    @staticmethod
    def _folders(job: Command) -> list[str]:
        """The caller's folders the job reads where they are: it runs only on this machine, the one they are on."""
        return [s.path for s in job.sources.values() if s.path and pathlib.Path(s.path).is_dir()]

    def _elsewhere(self, job: Command) -> bool:
        """Whether a machine connected now lends as much as the job asks, however busy it is."""
        return not self._folders(job) and any(
            job.may_run_on(u.platform) and not u.leaving and job.threads <= u.threads
            and all(most is None or job.memory_gib <= most for most in (u.memory_gib, u.cap_gib))
            for u in (self.units.connected() if self.units else []))

    def _cannot_meet(self, job: Command) -> str | None:
        if not self._here(job):
            if folders := self._folders(job):
                return (f"{folders[0]} is a folder on this machine ({self.tools.platform()}), read where it is: a job "
                        f"with one runs only here, and it asks for {' or '.join(job.platforms or (job.platform,))}")
            return None  # a unit of that platform may come; until then it waits, and says so
        if job.threads > self.lend.threads:
            return f"{job.threads} threads asked, {self.lend.threads} lent here"
        if self.lend.memory_gib is not None and job.memory_gib > self.lend.memory_gib:  # None: whatever is free (``_beyond_most``)
            return f"{job.memory_gib:g} GiB asked, {self.lend.memory_gib:g} GiB lent here"
        return self._beyond_most(job)

    def _beyond_most(self, job: Command) -> str | None:
        most = self.memory.most_gib() if self.memory is not None else None
        if most is not None and job.memory_gib > most:
            return (f"{job.memory_gib:g} GiB asked; command jobs here may have at most {most:.1f} GiB even with nothing "
                    "else running (this machine's memory less what its owner keeps and its models' shares), so it would "
                    "never start")
        return None

    def _cancel(self, caller: str, key: str) -> None:
        state = self.folder.state(caller, key)
        if state is None or state.get("state") in ("done", "failed", "cancelled"):
            return
        for attempt in self._running():
            if (attempt.caller, attempt.key) == (caller, key):
                attempt.cancel.set()  # the attempt's thread stops it and writes the end
                return
        self._end(caller, key, "cancelled")

    # -- the line -----------------------------------------------------------------------------------------------------

    def _next(self, unit=None, held: str | None = None):
        """The first queued job that can start now here (``unit`` None) or on that unit. With ``held`` (no job starts
        for now): None, once each queued job says what it waits for, one that would start now that it is held."""
        queued = sorted(((s.get("received", ""), c, k, self._not_yet(s)) for c, k, s in self._states() if s.get("state") == "queued"))
        taken = {(a.caller, a.key) for a in self._running()}
        for _, caller, key, not_yet in queued:
            if (caller, key) in taken or not_yet:
                continue
            handed = read_json(self.folder.job(caller, key) / "job.json")
            job = read(handed["handed"], self.clock() - datetime.timedelta(days=36500))  # the deadline is looked at below
            if unit is None and not self._here(job):
                if not self.units or not any(job.may_run_on(u.platform) for u in self.units.connected()):
                    self._note_waiting(caller, key, f"waiting for a {' or '.join(job.platforms or (job.platform,))} machine to connect")
                continue
            if unit is None and (why := self.held()):
                self._note_waiting(caller, key, f"waiting for this machine's owner to be done: {why}")
                continue
            if unit is not None and (not job.may_run_on(unit.platform) or self._folders(job)):
                continue
            waiting = self._waiting(caller, key, job, unit)
            if waiting is None and held is None:
                return caller, key, job
            if waiting is None:
                waiting = f"would start now, but no job starts here for now: {held}"
            self._note_waiting(caller, key, waiting)
        return None

    def _note_waiting(self, caller: str, key: str, waiting: str) -> None:
        if waiting == "ended":
            return
        state = self.folder.state(caller, key) or {}
        last = (state.get("attempts") or [{}])[-1]
        stopped = STOPPED_PART_WAY.get(last.get("end"))
        if stopped:  # it began before: so that what it waits for now is not taken for all it ever got here
            waiting += f"; its last attempt was stopped part way ({stopped}) and it is tried again by itself"
        if waiting != state.get("waiting"):
            self._write(caller, key, waiting=waiting)

    def _waiting(self, caller: str, key: str, job: Command, unit=None) -> str | None:
        """Why a queued job is not started now, or None to start it. A job that can never start is ended here."""
        before = list(job.after) + [s.job for s in job.sources.values() if s.job]
        for other in before:
            state = self.folder.state(caller, other)
            if state is None or state.get("state") in ("received", "queued", "running"):
                return f"waiting for {other}"
            if state["state"] != "done":
                self._end(caller, key, "failed", "cannot_meet", f"{other}, which this job comes after, ended {state['state']}")
                return "ended"
        if job.group and self._group_unsettled(caller, job.group):
            # Its first job has not yet said what the group runs with: a second started now could become a first too.
            return f"waiting for the first job of group {job.group} to settle what the group runs with"
        if job.deadline and self.clock() + datetime.timedelta(minutes=job.max_minutes) > job.deadline:
            self._end(caller, key, "failed", "cannot_meet", "cannot be done by its deadline any more")
            return "ended"
        if unit is not None:
            if job.threads > unit.threads or (unit.memory_gib is not None and job.memory_gib > unit.memory_gib):
                lends = f"{unit.memory_gib:g} GiB" if unit.memory_gib is not None else "what memory is free"
                return f"{unit.name} lends {unit.threads} threads and {lends}; this job asks {job.threads} and {job.memory_gib:g}"
            return unit.room(job.threads, job.memory_gib)
        if (too_big := (self.folder.state(caller, key) or {}).get("too_big_here")) and self._cannot_meet(job):
            return (f"waiting for room on another machine ({too_big})" if self._elsewhere(job)
                    else f"waiting for a machine that lends as much to connect again ({too_big})")
        here = list(self.here.values())
        seats = self.lend.seats or self.lend.threads
        if len(here) >= seats:
            return f"this machine takes {seats} at once and has {len(here)}"
        threads_left = self.lend.threads - sum(a.job.threads for a in here)
        if job.threads > threads_left:
            return f"waiting for {job.threads} threads ({threads_left} of the {self.lend.threads} lent are not given out)"
        given_out = sum(a.job.memory_gib for a in here)
        if self.lend.memory_gib is not None and job.memory_gib > self.lend.memory_gib - given_out:
            lent_left = self.lend.memory_gib - given_out
            return f"waiting for {job.memory_gib:g} GiB ({lent_left:g} of the {self.lend.memory_gib:g} GiB lent are not given out)"
        if self.memory is not None and (why := self.memory.not_taking()):
            return f"waiting: {why}"
        if why := self._beyond_most(job):  # the host may have said so only after it was taken in
            self._end(caller, key, "failed", "cannot_meet", why)
            return "ended"
        cap = self.memory.cap_gib() if self.memory is not None else None
        if cap is not None and job.memory_gib > cap - given_out:
            return f"waiting for {job.memory_gib:g} GiB ({max(cap - given_out, 0):.1f} GiB more may be lent here)"
        # What may be held now (the host's room once its owner and the models have theirs, or else what is free), less
        # what the jobs running here may still grow to: other work on the machine counts too.
        room = self.memory.room_gib() if self.memory is not None else None
        free = (room if room is not None else self.tools.free_memory_gib()) - sum(max(0.0, a.job.memory_gib - a.holding) for a in here)
        if free < job.memory_gib:
            most = self.memory.most_gib() if self.memory is not None else None
            return (f"waiting for {job.memory_gib:g} GiB of memory to be free ({max(free, 0):.1f} GiB is): other programs "
                    "on this machine hold the rest now, and it starts by itself once they let go"
                    + (f" (with nothing else running, command jobs here could have up to {most:.1f} GiB together)" if most is not None else ""))
        disk = self.tools.free_disk_gib(self.folder.root)
        if disk < job.disk_gib:
            return f"waiting for {job.disk_gib:g} GiB of disk ({disk:.1f} GiB is free)"
        # Other work on this machine (its owner's, agents', a training of its own): a job starts only where its threads
        # fit beside it and beside the jobs already running here, whose threads the load counts once they have run.
        load = self._load()
        if load is not None:
            ours = sum(a.job.threads for a in here)
            other = max(0.0, load[0] - ours)
            if other + ours + job.threads > load[2]:
                beside = f", jobs here use {ours}" if ours else ""
                return (f"waiting for this machine to be less busy: other work keeps a load of {other:.0f}{beside}, "
                        f"this job asks {job.threads} threads, it has {load[2]} cores")
        return None

    def _group_unsettled(self, caller: str, group: str) -> bool:
        if (self.folder.root / "groups" / caller / f"{group}.json").exists():
            return False
        return any(a.caller == caller and a.job.group == group for a in self._running())

    def _running(self) -> list[_Attempt]:
        return [*list(self.here.values()), *list(self.remote.values())]

    def _load(self) -> tuple[float, float, int] | None:
        try:
            load = self.tools.load()
        except Exception as e:  # noqa: BLE001 - cannot be told: jobs start whatever the load, and that is said once
            load, why = None, f"{type(e).__name__}: {e}"
        else:
            why = "this system does not say"
        if load is None and not self._said_no_load:
            self._said_no_load = True
            self.say(f"LOAD cannot be told here ({why}): jobs start and run here whatever the load")
        return load

    def _say_machines(self) -> None:
        if self.tick() - self._said_machines < 5.0:
            return
        self._said_machines = self.tick()
        here = {"name": self.tools.machine, "machine": self.tools.machine, "platform": self.tools.platform(),
                "threads": self.lend.threads, "memory_gib": self.lend.memory_gib, "seats": self.lend.seats or self.lend.threads,
                "running": len(self.here), "held": self.held(), "here": True}
        units = [{"name": u.name, "machine": u.machine, "platform": u.platform, "threads": u.threads, "memory_gib": u.memory_gib,
                  "seats": u.seats, "running": len(u.running), "held": "taken back by its owner" if u.leaving else None}
                 for u in (self.units.connected() if self.units else [])]
        here["memory"] = self.memory_said()
        try:
            write_whole(self.folder.root / MACHINES_FILE, {"at": self.clock().timestamp(), "machines": [here, *units]})
        except OSError as e:  # noqa: PERF203 - said, and the jobs go on
            self.say(f"MACHINES not written: {e}")
        # For its host, which shows the pool's page this machine working while a job runs here: the jobs running on
        # this machine, those queued (every caller's), and what those running hold now (as their peaks are measured).
        queued = sum(1 for _, _, state in self._states() if state.get("state") == "queued")
        self.say("JOBS NOW " + json.dumps({"running": len(self.here), "queued": queued,
                                           "memory_bytes": int(sum(a.holding for a in self.here.values()) * 2**30)}))

    def step(self) -> None:
        self.take_requests()
        self._say_machines()
        if self._packs_looked_at is None or self.tick() - self._packs_looked_at >= PACKS_LOOKED_AT_EVERY_S:
            self._packs_looked_at = self.tick()
            self.let_go_of_packs()
        for running in (self.here, self.remote):
            for done in [i for i, a in running.items() if a.thread and not a.thread.is_alive()]:
                ended = running.pop(done)
                # A cancel that came once it no longer looked for one, with its job back in the line: the job's, still.
                if ended.cancel.is_set() and (self.folder.state(ended.caller, ended.key) or {}).get("state") not in (None, *ENDED):
                    self._end(ended.caller, ended.key, "cancelled")
        self._stop_for_memory()
        if self.stopping.is_set():
            return
        if held := self._not_starting() or (self.memory.no_new_jobs() if self.memory is not None else None):
            # Each waits on what it would wait on anyway; only one that would start now says it is held, and until
            # when at most, so that the hold is not taken for what keeps a job from starting when it is not.
            while self._next(held=held):
                pass
            for unit in (self.units.connected() if self.units else []):
                while self._next(unit, held=held):
                    pass
            return
        while chosen := self._next():  # as many as have room here, one choice at a time
            attempt = _Attempt(*chosen)
            self.here[attempt.id] = attempt
            self._start(attempt, self._attempt)
        for unit in (self.units.connected() if self.units else []):
            while chosen := self._next(unit):
                attempt = _Attempt(*chosen, unit=unit)
                unit.take(attempt.id, attempt.job.threads, attempt.job.memory_gib)  # before the next choice looks at its room
                self.remote[attempt.id] = attempt
                self._start(attempt, self._attempt_on_unit_then_let_go)

    def _stop_for_memory(self) -> None:
        """Stops what the host asks to be stopped for memory, and answers once each stopped attempt has ended."""
        from .host_memory import victim

        for stop_id, left in list(self._memory_stops.items()):
            if not (left & set(self.here)):
                del self._memory_stops[stop_id]
                self.say(f"MEMORY STOPPED {stop_id} {','.join(sorted(left)) or 'none'}")
        stop = self.memory.stop_asked() if self.memory is not None else None
        if stop is None:
            return
        running = [(a.id, a.began, a.holding) for a in self.here.values() if a.began is not None and a.memory_stop is None]
        chosen = victim(running, bool(stop.get("all")), frozenset(a.id for a in self.here.values() if a.over is not None))
        for attempt_id in chosen:
            self.here[attempt_id].memory_stop, self.here[attempt_id].memory_why = stop["id"], stop.get("why")
        if chosen:
            self._memory_stops[stop["id"]] = set(chosen)
        else:
            self.say(f"MEMORY STOPPED {stop['id']} none")

    def let_go_of_packs(self) -> None:
        """Remove the packs in the blobs folder that no open job (or request not yet taken in) names and that have lain
        untouched for ``PACK_KEPT_S``. An ended job is not looked at again, so what it was handed is not read again.
        Only the blobs folder is looked in: an input's path may be any file of the caller's, and is never removed."""
        blobs = self.folder.blobs
        if not blobs.is_dir():
            return
        handed = [(read_json(self.folder.job(caller, key) / "job.json") or {}).get("handed") for caller, key, _ in list(self._states())]
        handed += [(read_json(path) or {}).get("job") for path in self.folder.pending()]
        named = {str(source.get("sha256")) for job in handed if isinstance(job, dict)
                 for source in (job.get("inputs") or {}).values() if isinstance(source, dict)}
        before = self.clock().timestamp() - PACK_KEPT_S
        gone: dict[str, int] = {}  # its name (the hash of what is in it) -> its bytes
        for pack in sorted(blobs.glob("*.tgz")):
            if pack.name.removesuffix(".tgz") in named:
                continue
            try:
                if not pack.is_file() or pack.stat().st_mtime > before:
                    continue
                # A hand-in of the same content may write this pack again right now: set it aside first, and keep it
                # if what was set aside is the one written just now. One written after that lands beside it, kept.
                aside = blobs / f".letting-go-{secrets.token_hex(4)}.tgz"
                os.replace(pack, aside)
                seen = aside.stat()
                if seen.st_mtime > before:
                    os.replace(aside, pack)
                    continue
                aside.unlink()
                gone[pack.name.removesuffix(".tgz")] = seen.st_size
            except OSError as e:  # noqa: PERF203 - said, and the others are looked at
                self.say(f"PACK {pack.name} not let go: {e}")
        if gone:
            whose = self._who_handed_in(gone)
            by = {caller: [size for name, size in gone.items() if caller in whose.get(name, ("nobody",))]
                  for caller in sorted({one for name in gone for one in whose.get(name, ("nobody",))})}
            self.say(f"PACKS let go: {len(gone)} no open job names ({sum(gone.values()) / 2**20:.0f} MiB); handed in by "
                     + ", ".join(f"{caller}: {len(sizes)} ({sum(sizes) / 2**20:.0f} MiB)" for caller, sizes in by.items()))

    def _who_handed_in(self, names) -> dict[str, set[str]]:
        """The callers of the jobs, ended ones among them, that name these packs. One no job names was packed and not
        handed in (a dry run, or an answer of no)."""
        found: dict[str, set[str]] = {}
        for path in (self.folder.root / "jobs").glob("*/*/job.json"):
            handed = (read_json(path) or {}).get("handed")
            for source in (handed.get("inputs") or {}).values() if isinstance(handed, dict) else ():
                if isinstance(source, dict) and str(source.get("sha256")) in names:
                    found.setdefault(str(source["sha256"]), set()).add(path.parent.parent.name)
        return found

    @staticmethod
    def _start(attempt: _Attempt, how) -> _Attempt:
        attempt.thread = threading.Thread(target=how, args=(attempt,), daemon=True)
        attempt.thread.start()
        return attempt

    def run(self, until: Callable[[], bool], sleep: Callable[[float], None] = time.sleep) -> None:
        try:
            while not until():
                self.step()
                sleep(self.every)
        finally:
            self.stop()

    def _not_starting(self) -> str | None:
        """Why no job starts here for now, and until when at most, or None."""
        path = self.folder.root / NOT_STARTING_FILE
        try:
            written = path.stat().st_mtime
            if time.time() - written > NOT_STARTING_S:
                return None
            said = path.read_text(encoding="utf-8").strip() or "no reason given"
        except FileNotFoundError:
            return None
        until = datetime.datetime.fromtimestamp(written + NOT_STARTING_S).astimezone()
        return f"{said} (until {until.strftime('%H:%M %Z').strip()} at the latest, unless it is said again)"

    def _stopping_said(self) -> str | None:
        """Why the runner is stopped, as whoever stops it on purpose wrote it a moment before."""
        path = self.folder.root / STOPPING_FILE
        try:
            if time.time() - path.stat().st_mtime > NOT_STARTING_S:
                return None
            return path.read_text(encoding="utf-8").strip() or None
        except FileNotFoundError:
            return None

    def memory_said(self) -> dict | None:
        """What command jobs may have here, as three numbers that are not to be mixed up: ``now_gib``, what a job
        starting now could have (beside those running, as they may grow to what they asked); ``usual_gib``, what jobs
        could have with none of these running, the median of a day of it (since ``usual_since``); ``most_gib``, what
        they could have with nothing else running on the machine. None where the host says none of it."""
        if self.memory is None or (room := self.memory.room_gib()) is None:
            return None
        here = list(self.here.values())
        held = sum(a.holding for a in here)
        bounds = [b for b in (self.memory.cap_gib(), self.lend.memory_gib) if b is not None]
        now = room - sum(max(0.0, a.job.memory_gib - a.holding) for a in here)
        now = min([now, *(b - sum(a.job.memory_gib for a in here) for b in bounds)])
        alone = min([room + held, *bounds])  # with none of this service's jobs running
        if not self._room_seen or self.tick() - self._room_seen[-1][0] >= ROOM_SEEN_EVERY_S:
            self._room_seen.append((self.tick(), alone))
            self._room_since = self._room_since or self.clock().isoformat()
        seen = sorted(gib for _, gib in self._room_seen)
        most = self.memory.most_gib()
        return {"now_gib": round(max(0.0, now), 1), "usual_gib": round(seen[len(seen) // 2], 1),
                "most_gib": None if most is None else round(min([most, *bounds]), 1),
                "usual_since": self._room_since, "usual_of": len(seen)}

    def _over(self, attempt: _Attempt, gib: float) -> None:
        attempt.over = gib
        self._write(attempt.caller, attempt.key, warning=(
            f"holds {gib:.1f} GiB, more than the {attempt.job.memory_gib:g} GiB it asked: it goes on while this machine "
            "has the room, and is the first stopped if the memory is needed (then it ends failed, to be handed in again asking more)"))

    def _busiest(self, by: str) -> str:
        """The programs that held the most then, for whoever is told the machine stopped a job: a measurement of an
        agent's, a training, its owner's work."""
        try:
            named = self.tools.busiest(by)
        except Exception:  # what is said of it is no reason to stop it otherwise
            return ""
        return f"; busiest then: {', '.join(named)}" if named else ""

    def stop(self) -> None:
        self.stopping.set()
        for attempt in self._running():
            if attempt.thread:
                attempt.thread.join()

    # -- attempts -----------------------------------------------------------------------------------------------------

    def _begin(self, attempt: _Attempt, device: str) -> list:
        state = self.folder.state(attempt.caller, attempt.key)
        # What jobs here could have as it started (the host's room, beside the others running): with what it asked, what a
        # stop for memory later is set against.
        room = self.memory.room_gib() if self.memory is not None and attempt.unit is None else None
        attempts = state.get("attempts", []) + [{"id": attempt.id, "device": device, "started": self.clock().isoformat(), "end": None,
                                                 **({"room_gib": round(room, 1)} if room is not None else {})}]
        self._write(attempt.caller, attempt.key, state="running", waiting=None, attempts=attempts)
        self.say(f"JOB {attempt.caller}/{attempt.key} RUNNING on {device} (attempt {len(attempts)}"
                 + (f"; {room:.1f} GiB room for jobs, {attempt.job.memory_gib:g} asked" if room is not None else "") + ")")
        with open(self.folder.job(attempt.caller, attempt.key) / "log.txt", "a", encoding="utf-8", opener=opened) as log:
            log.write(f"--- attempt {len(attempts)} on {device}, {attempts[-1]['started']} ---\n")
        return attempts

    def _stop_why(self, attempt: _Attempt) -> str | None:
        if attempt.cancel.is_set():
            return "cancelled"
        if self.stopping.is_set():
            return "runner stopped"
        if attempt.unit is None and self.held():
            return "yielded"  # this machine's owner is using it: not counted against the job, which waits to start again
        if attempt.memory_stop is not None:
            return "memory"  # the owner needs the memory back: not counted against the job either
        # Other work keeping the machine busy does not stop a job that runs: it only goes slower. (It did, past five
        # minutes; what was done was lost for a machine that was only slower meanwhile.) The busy start rule stays.
        return None

    def _group_check(self, caller: str, job: Command):
        """A group's jobs all run with what its first job ran with (``group_identity``)."""
        def check(engine: dict) -> None:
            if not job.group:
                return
            identity = group_identity(engine)
            path = self.folder.root / "groups" / caller / f"{job.group}.json"
            with self._group_lock:
                first = read_json(path)
                if first is None:
                    write_whole(path, identity)
            if first is not None and first != identity:
                raise Failed("cannot_meet", f"group {job.group} ran with {json.dumps(first, sort_keys=True)}; this job would run with "
                                            f"{json.dumps(identity, sort_keys=True)}")
        return check

    def _settle(self, attempt: _Attempt, attempts: list, outcome: Outcome, log: pathlib.Path, keep_outputs) -> None:
        """Write what an attempt came to, the same wherever it ran."""
        caller, key = attempt.caller, attempt.key
        changes = {"engine": outcome.engine, "command": outcome.command, "inputs": outcome.inputs,
                   "peak_memory_gib": round(outcome.peak_memory_gib, 2), "log": tail(log)}
        if outcome.end == "done":
            try:
                changes["outputs"] = keep_outputs()
            except Failed as e:
                outcome = dataclasses.replace(outcome, end="failed", reason=e.reason, detail=e.detail)
        end = {"done": "done", "failed": "failed"}.get(outcome.end, outcome.reason)
        attempts[-1].update(end=end, exit_code=outcome.code, ended=self.clock().isoformat(),
                            peak_memory_gib=round(outcome.peak_memory_gib, 2), memory=outcome.memory or None)
        if end == "runner stopped":
            attempts[-1]["why"] = self._stopping_said() or self.why_stopped()
        elif end == "memory":
            attempts[-1]["why"] = ("this machine's owner needed the memory back"
                                   + (f": {attempt.memory_why}" if attempt.memory_why else "") + self._busiest("memory"))
            if attempt.over is not None:  # tried again asking the same, it would only be stopped again
                attempts[-1]["why"] += f"; it held {outcome.peak_memory_gib:.1f} GiB, {attempt.job.memory_gib:g} GiB asked"
                self._write(caller, key, attempts=attempts, **{k: v for k, v in changes.items() if v is not None})
                self._end(caller, key, "failed", "memory",
                          f"held {outcome.peak_memory_gib:.1f} GiB, more than the {attempt.job.memory_gib:g} GiB it asked, and "
                          "was stopped when this machine's memory was needed: hand it in again asking for more")
                return
        self._write(caller, key, attempts=attempts, **{k: v for k, v in changes.items() if v is not None})
        if outcome.end == "done":
            self._end(caller, key, "done")
        elif outcome.end == "failed":
            self._end(caller, key, "failed", outcome.reason, outcome.detail)
        elif outcome.reason == "cancelled":
            self._end(caller, key, "cancelled")
        else:  # runner stopped, device lost, yielded: back in the line
            self._again_or_fail(caller, key, attempts, attempt.job.effects == "external")

    def _attempt(self, attempt: _Attempt) -> None:
        """One attempt on this machine."""
        caller, key, job = attempt.caller, attempt.key, attempt.job
        where = self.folder.job(caller, key)
        work, keep = where / "work", where / "out"
        attempts = self._begin(attempt, self.tools.machine)

        def started(pid: int, began: str | None) -> None:
            attempt.began = self.tick()
            attempts[-1].update(pgid=pid, began=began)
            self._write(caller, key, attempts=attempts)

        def keep_outputs() -> dict:
            keep.mkdir(exist_ok=True)
            found = {}
            for name, out in outcome.outputs.items():
                os.replace(work / "out" / name, keep / name)
                found[name] = {**out, "path": str(keep / name)}
            return found

        try:
            outcome = self.execution.run(job, work, LocalInputs(self.folder, caller, self.execution), where / "log.txt",
                                         lambda: self._stop_why(attempt), self._group_check(caller, job), started,
                                         lambda gib: setattr(attempt, "holding", gib), checkpoint=where / "checkpoint",
                                         over=lambda gib: self._over(attempt, gib))
            self._settle(attempt, attempts, outcome, where / "log.txt", keep_outputs)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _attempt_on_unit_then_let_go(self, attempt: _Attempt) -> None:
        try:
            self._attempt_on_unit(attempt)
        finally:
            attempt.unit.let_go(attempt.id)  # however it ended, before it reached the unit too

    def _attempt_on_unit(self, attempt: _Attempt) -> None:
        """One attempt on a program unit of another machine: its inputs go with it, its outputs come back and are
        taken in only if each matches the hash the unit reported."""
        from .units import UnitLost

        caller, key, job, unit = attempt.caller, attempt.key, attempt.job, attempt.unit
        where = self.folder.job(caller, key)
        log = where / "log.txt"
        attempts = self._begin(attempt, unit.machine)
        sending, received = where / "sending", where / "received"  # what crosses, while it does
        for folder in (sending, received):
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir()
        try:
            sent = {}
            inputs = LocalInputs(self.folder, caller, self.execution)
            for name, source in job.sources.items():
                if source.url:
                    continue  # public: the unit fetches it itself, by its hash
                path, expected = inputs.origin(name, source)
                file = staged(path, sending / f"{name}.tar")
                sent[name] = {"sha256": expected, "directory": path.is_dir(), "size": file.stat().st_size, "file": file}
            group = self.folder.root / "groups" / caller / f"{job.group}.json" if job.group else None
            ended = self.units.run(unit, attempts[-1]["id"], read_json(where / "job.json")["handed"], sent,
                                   read_json(group) if group else None, lambda: self._stop_why(attempt), received)
        except Failed as e:
            ended = {"end": "failed", "reason": e.reason, "detail": e.detail}
        except UnitLost as e:
            self.say(f"JOB {caller}/{key}: {unit.name} was lost ({e})")
            ended = {"end": "stopped", "reason": "device lost"}
        with open(log, "w", encoding="utf-8", opener=opened) as f:
            f.write(ended.get("log") or "")
        outcome = Outcome(ended["end"], ended.get("reason"), ended.get("detail"), ended.get("code"), ended.get("engine"),
                          ended.get("command"), ended.get("inputs") or {}, ended.get("outputs") or {}, ended.get("peak_memory_gib") or 0.0,
                          ended.get("memory") or [])
        if outcome.end == "done" and job.group and outcome.engine:
            try:
                self._group_check(caller, job)(outcome.engine)
            except Failed as e:
                outcome = dataclasses.replace(outcome, end="failed", reason=e.reason, detail=e.detail)

        def keep_outputs() -> dict:
            keep = where / "out"
            keep.mkdir(exist_ok=True)
            found = {}
            for name, out in outcome.outputs.items():
                target = keep / name
                out.pop("size", None)  # what crossed, not what the job made
                unstaged(out.pop("received"), target, out["directory"])
                if sha256_of(target) != out["sha256"]:
                    shutil.rmtree(target, ignore_errors=True) if target.is_dir() else target.unlink(missing_ok=True)
                    raise Failed("runner", f"{name} came back from {unit.machine} with another hash than it reported")
                found[name] = {**out, "path": str(target)}
            return found

        try:
            self._settle(attempt, attempts, outcome, log, keep_outputs)
        finally:
            for folder in (sending, received):
                shutil.rmtree(folder, ignore_errors=True)
