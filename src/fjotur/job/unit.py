"""A program unit: lends this machine to command jobs that another machine takes in (``units`` is the other side).

It connects to that machine, says what it lends and how many attempts it takes at once, and carries them out with
the same ``Execution``
as there: its inputs are those handed over the connection (asked for in parts, ``parts``) and public ones fetched here
by hash; its outputs go back over the connection the same way. It keeps nothing of a job once the attempt has ended,
except the caches (fetched inputs, built environments): an input handed over is asked for again by the next attempt.

It ends when its standard input ends: that is how the host stops it, for instance when the machine's owner comes
back. The attempts it is on then are stopped and reported as yielded, so that they do not count against their jobs.
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import secrets
import queue
import shutil
import socket
import threading
import time
from typing import Callable

from .. import wire
from ..link import _context, _Link
from ..only_the_owners import own_folders
from ..where import Where, where_of
from . import parts
from .execute import Execution, Failed, Stopped, sha256_of, staged, tail, unstaged
from .spec import Source, read
from .units import MAX_MESSAGE, PROTOCOL

ALIVE_EVERY = 5.0
SPARE_DISK = 2 * 2**30  # left free beside what is handed over: the environment, the outputs, the command's own files


class GivenInputs:
    """Inputs handed over the connection, asked for when the command is being set up; public ones fetched here."""

    def __init__(self, given: dict, folder: pathlib.Path, execution: Execution,
                 pull: Callable[[str, int, pathlib.Path], None]):
        self.given, self.folder, self.execution, self.pull = given, folder, execution, pull

    def origin(self, name: str, source: Source) -> tuple[pathlib.Path, str]:
        if source.url:
            return self.execution.fetched(name, source), source.sha256
        item = self.given.get(name)
        if item is None:
            raise Failed("input_mismatch", f"{name} was not handed over")
        received = self.folder / f"{name}.received"
        self.pull(name, int(item["size"]), received)
        path = self.folder / name
        unstaged(received, path, item.get("directory", False))
        return path, item["sha256"]  # checked against its hash where it is placed


class ProgramUnit:
    def __init__(self, name: str, machine: str, threads: int, memory_gib: float | None, folder: pathlib.Path, tools,
                 say: Callable[[str], None] = print, part_bytes: int = parts.PART_BYTES,
                 free_disk: Callable[[pathlib.Path], int] = lambda path: shutil.disk_usage(path).free, seats: int | None = None):
        self.name, self.machine, self.threads, self.memory_gib, self.folder, self.tools, self.say = (
            name, machine, threads, memory_gib, folder, tools, say)
        self.seats = max(1, seats or threads)  # at once: the job service gives out the threads and memory it lends
        self.part_bytes, self.free_disk = part_bytes, free_disk
        self.execution = Execution(tools, folder / "cache")
        self.ending = threading.Event()  # standard input ended: stop
        from .host_memory import FIRST_WORD, HostMemory

        self.memory = HostMemory(first_word=os.environ.get(FIRST_WORD) == "1")  # what this machine's host says of its memory, from the lines on standard input
        self._memory_stops: dict[int, set[str]] = {}  # a stop's id -> the attempts it stops that have not ended yet
        # id -> {"id", "stop": Event, "why": str, "mail": Queue, "gone": Event, "returning": bool, "holding": GiB, "worker"}
        self.attempts: dict[str, dict] = {}
        self._telling = threading.Lock()  # held while the host is told how many: what it hears last is how it is
        self._serving = threading.Lock()  # held while a job service is put through to this unit
        self._waiting: set = set()  # the connections open at the meeting point
        self._not_connected = False  # the last thing said of the meeting point was that it could not be reached

    def _say_running(self) -> None:
        """For this machine's host, as the job service says its own: whether jobs run here, which an update would end."""
        with self._telling:
            self.say("JOBS NOW " + json.dumps({"running": len(self.attempts)}))

    def serve(self, address: tuple[str, int] | Where, secret: bytes, identity: str | None = None, spare: int = 2) -> None:
        """Wait at the pool's meeting point, as a program unit, under ``identity`` (its machine's credential) with
        ``spare`` connections open: one the meeting point may keep to ask whether this is still here, one the job
        service is put through to. Until told to end."""
        self.instance = secrets.token_hex(8)
        own_folders(self.folder, ("work", "given"), self.say)  # other people's jobs: what they are given, print and make
        self._say_running()  # none: a unit started again has none of those before
        where = where_of(address)  # given, or looked up on the home network before each connection
        threads = [threading.Thread(target=self._wait_at, args=(where, secret, identity or self.name), daemon=True)
                   for _ in range(spare)]
        for thread in threads:
            thread.start()
        self.ending.wait()
        while self.attempts:  # attempts being stopped report first, over their own connection
            time.sleep(0.1)
        for link in list(self._waiting):  # those still waiting would otherwise wait for the meeting point
            link.abort()
        for thread in threads:
            thread.join(30)

    def _wait_at(self, where: Where, secret: bytes, identity: str) -> None:
        """One connection waiting at the meeting point, opened again whenever it ends."""
        wait = 1.0
        while not self.ending.is_set():
            address = where.now()
            try:
                try:
                    raw = socket.create_connection(address, timeout=10)
                except OSError:
                    where.failed(address)  # it may be somewhere else now
                    raise
                link = _Link(_context(secret, server=False, identity=identity).wrap_socket(raw), MAX_MESSAGE)
                link.sock.settimeout(None)  # the wrapped socket: the raw one is spent once wrapped
                self._waiting.add(link)
                link.send({"hello": self.name, "id": self.instance, "machine": self.machine, "kind": "program", **wire.hello_versions()})
                while not self.ending.is_set():
                    message = link.receive()
                    if "refused" in message:
                        raise ConnectionError(f"the meeting point refused it: {message['refused']}")
                    if message.get("op") == "table":  # the meeting point asking whether this is still here
                        link.send({"ok": {}})
                        if self._not_connected:  # its last lines say so, not only that it could not connect
                            self._not_connected = False
                            self.say(f"CONNECTED to {address[0]}:{address[1]} again; waiting for the job service")
                        continue
                    if message.get("op") == "describe":
                        wait = 1.0
                        if not self._serving.acquire(blocking=False):  # one job service at a time
                            link.send({"op": "hello", "busy": True})
                            break
                        # In use now, not waiting: ending does not cut it off. It closes itself once its attempts have
                        # reported; cut off, what they last said could be lost on the way, and they would count as lost.
                        self._waiting.discard(link)
                        try:
                            self._not_connected = False
                            self.say(f"JOINED: the job service came through {address[0]}:{address[1]}")
                            self._session(link)
                        finally:
                            self._serving.release()
                        break
                    # Anything else is meant for a device of a model: said so, so that whoever asked does not wait for
                    # an answer that never comes.
                    link.send({"error": "WireError", "message": f"{self.name} is a program unit: it takes command jobs only"})
                self._waiting.discard(link)
                link.close()
            except Exception as e:  # noqa: BLE001 - say it and try again, waiting longer each time
                self.say(f"NOT CONNECTED to {address[0]}:{address[1]}: {e}; again in {wait:g} s")
                self._not_connected = True
                if self.ending.wait(wait):
                    break
                wait = min(wait * 2, 60.0)

    def _session(self, link: _Link) -> None:
        sending = threading.Lock()

        def send(message: dict) -> None:
            with sending:
                link.send(message)

        send({"op": "hello", "protocol": PROTOCOL, "unit": self.name, "machine": self.machine, "platform": self.tools.platform(),
              "processor": self.tools.processor(), "threads": self.threads, "memory_gib": self.memory_gib,
              "free_memory_gib": self._free(), "seats": self.seats,
              "cap_gib": self.memory.cap_gib(), "not_now": self.memory.no_new_jobs()})
        inbox: queue.Queue = queue.Queue()

        def read_all() -> None:
            try:
                while True:
                    inbox.put(link.receive())
            except Exception as e:  # noqa: BLE001
                inbox.put({"op": "gone", "why": str(e) or type(e).__name__})

        threading.Thread(target=read_all, daemon=True).start()
        said_alive, said_leaving = time.monotonic(), False
        try:
            while True:
                if self.ending.is_set() and not said_leaving:  # no more for it, from now
                    send({"op": "alive", "free_memory_gib": self._free(), "leaving": True})
                    said_leaving = True
                if self.ending.is_set() and not self.attempts:
                    self._answer_late_runs(inbox, send)
                    return
                self._stop_for_memory()
                if self.ending.is_set():
                    for attempt in list(self.attempts.values()):
                        if not attempt["returning"]:
                            attempt["why"] = "yielded"  # once its outputs are on their way back it is let finish
                            attempt["stop"].set()
                try:
                    message = inbox.get(timeout=ALIVE_EVERY)
                except queue.Empty:
                    message = {}
                op = message.get("op")
                if op == "gone":
                    raise ConnectionError(message["why"])
                attempt = self.attempts.get(message.get("attempt"))
                if op == "run" and attempt is None:
                    not_now = self.memory.no_new_jobs()  # (sent before the job service heard so)
                    if len(self.attempts) >= self.seats or self.ending.is_set() or not_now:
                        send({"op": "ended", "attempt": message["attempt"], "end": "stopped",
                              "reason": "yielded" if self.ending.is_set() or not_now else "busy",
                              "detail": not_now or f"{self.name} takes {self.seats} at once"})
                    else:
                        attempt = {"id": message["attempt"], "stop": threading.Event(), "why": None, "mail": queue.Queue(),
                                   "gone": threading.Event(), "returning": False, "holding": 0.0, "began": time.monotonic()}
                        attempt["worker"] = threading.Thread(target=self._attempt, args=(message, send, attempt), daemon=True)
                        self.attempts[attempt["id"]] = attempt
                        self._say_running()
                        attempt["worker"].start()
                elif op == "cancel" and attempt:
                    attempt["why"] = message.get("why") or "cancelled"
                    attempt["stop"].set()
                elif op in ("part", "get", "received") and attempt:
                    attempt["mail"].put(message)
                if time.monotonic() - said_alive >= ALIVE_EVERY or op in ("run", "cancel"):
                    send({"op": "alive", "free_memory_gib": self._free(), "cap_gib": self.memory.cap_gib(), "not_now": self.memory.no_new_jobs(),
                          "holding": {a["id"]: round(a["holding"], 2) for a in list(self.attempts.values())}})
                    said_alive = time.monotonic()
        finally:
            for attempt in list(self.attempts.values()):  # the connection broke: nobody will take these attempts' results
                attempt["why"] = attempt["why"] or "device lost"
                attempt["gone"].set()
                attempt["stop"].set()
            for attempt in list(self.attempts.values()):
                attempt["worker"].join()
            link.close()

    def _free(self) -> float:
        """What this unit says is free for command jobs: the host's room where it says one (it sees the whole machine:
        under WSL, what Windows programs use too), never more than this system's own reading; nothing while the host
        says to take no new jobs."""
        own = self.tools.free_memory_gib()
        if self.memory.not_taking() or self.memory.no_new_jobs():  # (0 also tells a job service from before ``not_now``)
            return 0.0
        room = self.memory.room_gib()
        return own if room is None else min(own, room)

    def _stop_for_memory(self) -> None:
        """Stops what the host asks to be stopped for memory; answers once each stopped attempt has ended."""
        from .host_memory import victim

        for stop_id, left in list(self._memory_stops.items()):
            if not (left & set(self.attempts)):
                del self._memory_stops[stop_id]
                self.say(f"MEMORY STOPPED {stop_id} {','.join(sorted(left))}")
        stop = self.memory.stop_asked()
        if stop is None:
            return
        running = [(a["id"], a["began"], a["holding"]) for a in list(self.attempts.values()) if not a["returning"] and a["why"] is None]
        chosen = victim(running, bool(stop.get("all")))
        for attempt_id in chosen:
            attempt = self.attempts[attempt_id]
            attempt["why"] = "memory"  # the owner needs the memory back: it goes back in the line, not counted against it
            attempt["stop"].set()
        if chosen:
            self._memory_stops[stop["id"]] = set(chosen)
        else:
            self.say(f"MEMORY STOPPED {stop['id']} none")

    def _answer_late_runs(self, inbox: queue.Queue, send, linger: float = 1.0) -> None:
        """An attempt sent before the job service heard this unit is leaving is answered as yielded, not left to be
        counted as lost when the connection closes under it."""
        end = time.monotonic() + linger
        while (left := end - time.monotonic()) > 0:
            try:
                message = inbox.get(timeout=left)
            except queue.Empty:
                return
            if message.get("op") == "run":
                send({"op": "ended", "attempt": message["attempt"], "end": "stopped", "reason": "yielded",
                      "detail": f"{self.name} is being taken back by its owner"})
            elif message.get("op") == "gone":
                return

    def _attempt(self, message: dict, send, attempt: dict) -> None:
        work = self.folder / "work" / attempt["id"]
        given = self.folder / "given" / attempt["id"]
        log = self.folder / "work" / f"{attempt['id']}.log"
        try:
            handing: dict = {}
            try:
                job = read(message["job"], datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=36500))  # its deadline was the other side's
                given.mkdir(parents=True, exist_ok=True)
                inputs = message.get("inputs") or {}
                needed = sum(int(i["size"]) * (2 if i.get("directory") else 1) for i in inputs.values())  # a folder: its tar, then unpacked
                free = self.free_disk(given)
                if needed + SPARE_DISK > free:
                    raise Failed("cannot_meet", f"the inputs handed over need {needed / 2**30:.1f} GiB here and "
                                                f"{SPARE_DISK / 2**30:g} GiB to spare; {free / 2**30:.1f} GiB is free")
                expected = message.get("group")

                def check(engine: dict) -> None:
                    from .execute import group_identity

                    if expected is not None and group_identity(engine) != expected:
                        raise Failed("cannot_meet", f"this machine's engine is not what the job's group ran with: {group_identity(engine)}")

                outcome = self.execution.run(job, work, GivenInputs(inputs, given, self.execution, lambda *a: self._pull(attempt, send, *a)),
                                             log, lambda: attempt["why"] if attempt["stop"].is_set() else None, check,
                                             lambda pid, began: send({"op": "started", "attempt": attempt["id"], "pid": pid}),
                                             lambda gib: attempt.__setitem__("holding", gib))
                outputs, files = {}, {}
                if outcome.end == "done":
                    (work / "sending").mkdir()
                    for name, out in outcome.outputs.items():
                        made = work / "out" / name
                        files[name] = staged(made, work / "sending" / f"{name}.tar")
                        if sha256_of(made) != out["sha256"]:
                            raise Failed("runner", f"{name} changed after it was hashed")
                        outputs[name] = {**out, "size": files[name].stat().st_size}
                reply = {"op": "ended", "attempt": attempt["id"], "end": outcome.end, "reason": outcome.reason, "detail": outcome.detail,
                         "code": outcome.code, "engine": outcome.engine, "command": outcome.command, "inputs": outcome.inputs,
                         "outputs": outputs, "peak_memory_gib": outcome.peak_memory_gib, "memory": outcome.memory, "log": tail(log)}
                handing = files
            except Exception as e:  # noqa: BLE001 - reported as the attempt's failure, in full
                reason = e.reason if isinstance(e, Failed) else "runner"
                reply = {"op": "ended", "attempt": attempt["id"], "end": "failed", "reason": reason, "detail": f"{type(e).__name__}: {e}"}
            self.say(f"ATTEMPT {attempt['id']} {reply['end']}" + (f" ({reply.get('reason')})" if reply.get("reason") else ""))
            attempt["returning"] = True
            try:
                send(reply)
            except Exception as e:  # noqa: BLE001 - the other side counts it lost
                self.say(f"could not report attempt {attempt['id']}: {e}")
                return
            if handing:
                self._hand_back(attempt, handing, send)
        finally:
            shutil.rmtree(work, ignore_errors=True)
            shutil.rmtree(given, ignore_errors=True)
            log.unlink(missing_ok=True)
            self.attempts.pop(attempt["id"], None)
            self._say_running()

    def _pull(self, attempt: dict, send, name: str, size: int, into: pathlib.Path) -> None:
        """One input, asked for in parts; ``Stopped`` as soon as the attempt is to stop."""
        def ask(offset: int) -> None:
            send({"op": "get", "attempt": attempt["id"], "input": name, "offset": offset})

        def next_part(offset: int) -> bytes:
            while True:
                if attempt["stop"].is_set():
                    raise Stopped(attempt["why"] or "stopped")
                try:
                    message = attempt["mail"].get(timeout=0.5)
                except queue.Empty:
                    continue
                if message.get("op") == "part" and message.get("input") == name and message.get("offset") == offset:
                    return message["data"]

        parts.pull(ask, next_part, into, size)

    def _hand_back(self, attempt: dict, files: dict, send) -> None:
        """The outputs, a part each time the other side asks, until it says it has them all or the connection goes."""
        while not attempt["gone"].is_set():
            try:
                message = attempt["mail"].get(timeout=0.5)
            except queue.Empty:
                continue
            if message.get("op") == "received":
                return
            if message.get("op") == "get" and message.get("output") in files:
                offset = int(message["offset"])
                try:
                    send({"op": "part", "attempt": attempt["id"], "output": message["output"], "offset": offset,
                          "data": parts.part_of(files[message["output"]], offset, self.part_bytes)})
                except Exception as e:  # noqa: BLE001 - the other side counts it lost
                    self.say(f"could not hand back {message['output']} of attempt {attempt['id']}: {e}")
                    return
