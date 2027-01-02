"""Keeping a machine's workers running.

Each worker is a ``serve`` process. It is started with its standard input held open (a worker stops when it
closes), its output is passed on with its name in front, and when it ends it is started again after a wait that
grows, unless it has ended too often lately: then it is left stopped and the reason said, rather than started
over and over.

How a process is started, and the clock, are handed in, so the rules can be tested without processes.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import threading
import time
from typing import Callable, Protocol


class Process(Protocol):
    stdin: object
    stdout: object

    def poll(self) -> int | None: ...
    def wait(self, timeout: float | None = None) -> int: ...
    def kill(self) -> None: ...


Spawn = Callable[[list[str]], Process]  # a command -> a started process with its stdin and stdout piped


@dataclasses.dataclass
class Rules:
    first_wait: float = 1.0  # seconds before the first restart
    longest_wait: float = 60.0
    window: float = 600.0  # seconds over which ends are counted
    most_ends: int = 5  # more ends than this in the window: left stopped
    tell_grace: float = 2.0  # seconds a line told to a worker about to be stopped may take to be written
    stop_grace: float = 12.0  # seconds a worker is given to stop once its input is closed: a service manager gives
                              # the host 20 s after SIGTERM before it is killed, and the host needs some of them


@dataclasses.dataclass
class _Worker:
    name: str
    command: list[str]
    process: Process | None = None
    ends: list = dataclasses.field(default_factory=list)
    wait: float = 0.0
    start_at: float = 0.0
    gave_up: str | None = None
    held: bool = False  # stopped on purpose (the owner is using the machine): not started again until let go
    waiting: str | None = None  # not started yet, and why: it has nothing to do until something comes (a model downloaded)
    started_at: float | None = None  # when the running process was started (the supervisor's clock)
    starts: int = 0
    cannot_join: str | None = None  # why it could not join the pool, as it said last; None once it joined
    jobs_now: dict | None = None  # the job service's jobs as it said them last (``JOBS NOW {…}``): running, queued, memory
    working: int = 0  # how many jobs it computes for now, as it said last (``WORKING n``)
    restart_after: str | None = None  # to be started again once it computes for nobody, and why (``restart_when_idle``)
    last: collections.deque = dataclasses.field(default_factory=lambda: collections.deque(maxlen=20))  # its latest lines


class Supervisor:
    def __init__(self, workers: dict[str, list[str]], spawn: Spawn, say: Callable[[str], None] = print,
                 clock: Callable[[], float] = time.monotonic, rules: Rules = Rules()):
        self.workers = {name: _Worker(name, command) for name, command in workers.items()}
        self.spawn, self.say, self.clock, self.rules = spawn, say, clock, rules
        self.stopping = False
        self.heard: Callable[[str, str], None] | None = None  # each line a worker says, with its name, to whoever listens

    def _start(self, worker: _Worker) -> None:
        worker.process = self.spawn(worker.command)
        worker.started_at, worker.starts = self.clock(), worker.starts + 1
        worker.working, worker.restart_after = 0, None
        self.say(f"STARTED {worker.name}")
        threading.Thread(target=self._pass_on, args=(worker, worker.process), daemon=True).start()

    def _pass_on(self, worker: _Worker, process: Process) -> None:
        for line in process.stdout:
            for_the_host = line.startswith(("WORKING ", "JOBS NOW "))  # said again and again: not for its log, nor why it ended
            if not for_the_host:
                worker.last.append(line.rstrip())
            if line.startswith("CANNOT JOIN: "):
                worker.cannot_join = line[len("CANNOT JOIN: "):].strip()
            elif line.startswith("JOINED"):
                worker.cannot_join = None
            elif line.startswith("WORKING "):
                try:
                    worker.working = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
            elif line.startswith("JOBS NOW "):
                try:
                    said = json.loads(line[len("JOBS NOW "):])
                    worker.jobs_now = said if isinstance(said, dict) else None
                except ValueError:
                    worker.jobs_now = None
            if self.heard is not None:
                try:
                    self.heard(worker.name, line.rstrip())
                except Exception as e:  # noqa: BLE001 - a listener's mistake must not stop the worker's output
                    self.say(f"[{worker.name}] (not heard: {e})")
            if not for_the_host:
                self.say(f"[{worker.name}] {line.rstrip()}")

    def pid_of(self, name: str) -> int | None:
        """The process of a worker running now (not held, not ended), or None."""
        worker = self.workers.get(name)
        process = worker.process if worker is not None and not worker.held else None
        if process is None or process.poll() is not None:
            return None
        return getattr(process, "pid", None)

    def tell(self, name: str, line: str) -> bool:
        """A line to a running worker's standard input; False when it is not running or cannot take it."""
        worker = self.workers.get(name)
        process = worker.process if worker is not None else None
        if process is None or process.poll() is not None:
            return False
        try:
            process.stdin.write(line + "\n")
            process.stdin.flush()
            return True
        except (OSError, ValueError):  # it is ending
            return False

    def _tell_first(self, worker: _Worker, line: str) -> bool:
        """A line to a worker about to be stopped, without waiting on it for long: a write to a full input nobody
        reads waits for good, and the stop with it. One whose write is not done in ``tell_grace`` seconds is ended
        at once. Whether its input can be closed after this: not while the write still holds it (closing waits for
        the write)."""
        process, took = worker.process, []

        def tell() -> None:
            try:
                took.append(self.tell(worker.name, line))
            except Exception:  # noqa: BLE001 - a question that cannot be asked must not keep the worker from being stopped
                took.append(False)

        telling = threading.Thread(target=tell, daemon=True)
        try:
            telling.start()
        except RuntimeError:  # no thread to be had
            self.say(f"NOT ASKED {worker.name}: nothing to write the line from")
            return True
        telling.join(self.rules.tell_grace)
        if not telling.is_alive():
            if not took or not took[0]:
                self.say(f"NOT ASKED {worker.name}: its input takes no line")
            return True
        self.say(f"NOT ASKED {worker.name}: the line was not written within {self.rules.tell_grace:g} s; it is ended at once")
        try:
            process.kill()
        except OSError:
            pass
        telling.join(self.rules.tell_grace)  # (the write ends once nothing holds the other end)
        return not telling.is_alive()

    def snapshot(self) -> dict:
        """Each worker as it stands now: for this machine's own owner (``fjotur status``), not for the pool."""
        now = self.clock()
        found = {}
        for worker in self.workers.values():
            if worker.gave_up:
                state = "gave up"
            elif worker.held:
                state = "held"
            elif worker.waiting:
                state = "waiting"
            elif worker.process is not None:
                state = "running"
            elif self.stopping:
                state = "stopped"
            else:
                state = "starting again"
            found[worker.name] = {"state": state, "pid": getattr(worker.process, "pid", None) if worker.process else None,
                                  "running_s": round(now - worker.started_at, 1) if worker.process and worker.started_at else None,
                                  "starts": worker.starts, "recent_ends": len([t for t in worker.ends if now - t < self.rules.window]),
                                  "gave_up": worker.gave_up, "waiting_for": worker.waiting, "last": list(worker.last)[-5:],
                                  "cannot_join": worker.cannot_join if worker.process else None,
                                  "jobs_now": worker.jobs_now if worker.process else None}
        return found

    def step(self) -> None:
        """Look at every worker once: start what is due, note what has ended."""
        now = self.clock()
        for worker in self.workers.values():
            if worker.gave_up or self.stopping or worker.held or worker.waiting:
                continue
            if worker.process is None:
                if now >= worker.start_at:
                    self._start(worker)
                continue
            code = worker.process.poll()
            if code is None:
                if worker.restart_after is not None and worker.working == 0:
                    self.restart(worker.name, worker.restart_after)
                continue
            worker.process = None
            worker.ends = [t for t in worker.ends if now - t < self.rules.window] + [now]
            if len(worker.ends) > self.rules.most_ends:
                worker.gave_up = (f"ended {len(worker.ends)} times in {self.rules.window / 60:g} minutes (last with code {code}); "
                                  "left stopped: see its last lines above")
                self.say(f"GAVE UP {worker.name}: {worker.gave_up}")
                continue
            worker.wait = self.rules.first_wait if not worker.wait else min(worker.wait * 2, self.rules.longest_wait)
            worker.start_at = now + worker.wait
            self.say(f"ENDED {worker.name} with code {code}; starting it again in {worker.wait:g} s")

    def hold(self, names, why: str) -> None:
        """Stop these workers on purpose and keep them stopped until ``let_go``: what they hold (a card's memory)
        is given back. The front sees them leave and lays the model out over what is left."""
        chosen = [w for w in self.workers.values() if w.name in names and not w.held]
        for worker in chosen:
            worker.held = True
        if chosen:
            self.say(f"HOLDING {', '.join(w.name for w in chosen)}: {why}")
            self._stop(chosen)

    def let_go(self, names, why: str) -> None:
        chosen = [w for w in self.workers.values() if w.name in names and w.held]
        for worker in chosen:
            worker.held, worker.wait, worker.start_at = False, 0.0, 0.0
        if chosen:
            self.say(f"LETTING GO {', '.join(w.name for w in chosen)}: {why}")

    def restart(self, name: str, why: str, first: str | None = None) -> None:
        """Stop this worker and start it again at once (it is stuck, not ended): not counted as one that ended.
        ``first``: a line written to its input before that is closed (what a stuck one stands at is asked while it
        still stands there). Whether it reads and answers it is its own matter: it is stopped all the same, and one
        whose input takes no line is said so."""
        worker = self.workers[name]
        if worker.process is None or worker.held or self.stopping:
            return
        self.say(f"RESTARTING {name}: {why}")
        self._stop([worker], close=first is None or self._tell_first(worker, first))
        worker.start_at = self.clock()

    def restart_when_idle(self, name: str, why: str) -> None:
        """``restart``, but not while the worker computes for a job: a question half answered would fail with it.
        It is started again at the first ``step`` that finds it computing for nobody."""
        worker = self.workers[name]
        if worker.process is None or worker.held or self.stopping:
            return
        if worker.working == 0:
            self.restart(name, why)
        elif worker.restart_after is None:
            worker.restart_after = why
            self.say(f"RESTARTING {name} once its {worker.working} job(s) are done: {why}")

    def set_command(self, name: str, command: list[str] | None, why: str) -> None:
        """Change what this worker runs, starting it again with it if it runs; ``None``: it has nothing to do (``why``)
        and is stopped until given a command. A worker held for its owner stays held either way."""
        worker = self.workers[name]
        if command is None:
            if worker.waiting != why:
                worker.waiting = why
                self.say(f"WAITING {name}: {why}")
                self._stop([worker])
            return
        was_waiting, worker.waiting = worker.waiting, None
        if command == worker.command and not was_waiting:
            return
        worker.command, worker.wait, worker.start_at, worker.gave_up = command, 0.0, self.clock(), None
        if worker.process is not None:
            self.say(f"RESTARTING {name}: {why}")
            self._stop([worker])

    def stop(self) -> None:
        """Close every worker's input, give it time to stop, then end it."""
        self.stopping = True
        self._stop([w for w in self.workers.values() if w.process is not None])

    def _stop(self, workers, close: bool = True) -> None:
        """Stop these: their input closed (``close``; not where one was ended already and its input is still held),
        each waited for ``stop_grace`` seconds and then ended."""
        running = [w for w in workers if w.process is not None]
        for worker in running if close else ():
            try:
                worker.process.stdin.close()
            except OSError:
                pass
        for worker in running:
            try:
                worker.process.wait(timeout=self.rules.stop_grace)
            except Exception:  # noqa: BLE001 - one that will not stop is ended
                worker.process.kill()
            worker.process = None
            self.say(f"STOPPED {worker.name}")

    def run(self, until: Callable[[], bool], every: float = 1.0, sleep: Callable[[float], None] = time.sleep,
            before_each: Callable[[], None] = lambda: None) -> None:
        try:
            while not until():
                before_each()
                self.step()
                sleep(every)
        finally:
            self.stop()
