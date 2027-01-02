"""The program units of other machines, as the machine that takes jobs in sees them, and the protocol between them.

A program unit (``unit.py``) runs on a machine that lends compute to command jobs. It waits at the pool's meeting
point like any device, under its machine's credential, saying it is a program unit; the job service comes to the
meeting point as a coordinator and is put through to it, asks what it lends, and hands it attempts, as many at once as
its threads and memory have room for and it says it takes (``seats``; one, from a unit that does not say). It
never writes a job's state: it reports on the attempt it was given, and this side decides what that means.

Messages, here to a unit first: ``describe``; then, unit to here:

    hello   {protocol, machine, platform, processor, threads, memory_gib, free_memory_gib, seats?, busy?, cap_gib?, not_now?}  the answer
            to describe; memory_gib null: no fixed amount, only what is free (free_memory_gib, the host's room there)
    alive   {free_memory_gib, holding?, leaving?, cap_gib?, not_now?}  every few seconds; holding: attempt -> the GiB its command holds
            now; leaving: its owner is taking it back (an attempt sent after all is answered as yielded); not_now: why it
            takes none for now, null once it does again
    started {attempt, pid}
    ended   {attempt, end, reason, detail, code, engine, command, inputs, outputs, peak_memory_gib, memory, log}
            outputs: name -> {sha256, bytes, directory, returned, size}: size is what crosses (a folder as a tar)

and here to a unit:

    run      {attempt, job, inputs, group}  job: as handed in; inputs: name -> {sha256, directory, size} for those that
                                            are not public; group: what the job's group first ran with, or None
    cancel   {attempt}
    received {attempt}                      the outputs have all come: the unit may let the attempt go

Files cross in parts, the receiving side asking for each (``parts``): the unit asks for its inputs with
``get {attempt, input, offset}`` and is answered ``part {attempt, input, offset, data}``; once it has ended, this side
asks for the outputs the same way (``output`` in place of ``input``).

Both sides say which version of this they speak (``protocol``); a unit speaking another is not taken, and the log says so.
A unit that is silent for ``SILENT`` seconds, or whose connection breaks, is lost: its attempt counts as lost.
"""

from __future__ import annotations

import dataclasses
import pathlib
import queue
import threading
import time
from typing import Callable

from ..link import TransportError, _Link
from . import parts
from .spec import NAME

SILENT = 30.0
MAX_MESSAGE = 64 * 2**20  # a part and its framing, or an attempt's description: files cross in parts
PROTOCOL = 2


class UnitLost(Exception):
    pass


@dataclasses.dataclass(eq=False)
class Unit:
    name: str
    machine: str
    platform: str
    processor: str
    threads: int
    memory_gib: float | None  # None: no fixed amount
    free_memory_gib: float
    link: _Link
    heard: float
    seats: int = 1  # attempts it takes at once
    cap_gib: float | None = None  # what its machine's owner lends at most, beyond the models there
    lost: bool = False
    leaving: bool = False  # its owner is taking it back: nothing more is sent to it
    not_now: str | None = None  # why nothing is sent to it for now (it is being updated); what runs there goes on
    running: dict = dataclasses.field(default_factory=dict)  # attempt -> {threads, memory_gib, holding}: what it was given
    mail: dict = dataclasses.field(default_factory=dict)  # attempt -> the queue of what the unit said of it
    sending: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    keeping: threading.Lock = dataclasses.field(default_factory=threading.Lock)

    def send(self, message: dict) -> None:
        with self.sending:
            self.link.send(message)

    def room(self, threads: int, memory_gib: float) -> str | None:
        """Why an attempt needing this much does not start here now, or None. The memory is what it lends less what
        its attempts were given, and also what is free on the machine now less what those attempts may still grow to
        (each one's share less what it holds already): other work on the machine counts too."""
        if self.leaving:
            return f"{self.name} is being taken back by its owner"
        if self.not_now:
            return f"{self.name} takes no new job for now: {self.not_now}"
        with self.keeping:
            given = list(self.running.values())
        if len(given) >= self.seats:
            return f"{self.name} takes {self.seats} at once and has {len(given)}"
        threads_left = self.threads - sum(g["threads"] for g in given)
        if threads > threads_left:
            return f"waiting for {threads} threads on {self.name} ({threads_left} of {self.threads} are not given out)"
        given_out = sum(g["memory_gib"] for g in given)
        if self.memory_gib is not None and memory_gib > self.memory_gib - given_out:
            return (f"waiting for {memory_gib:g} GiB on {self.name} ({self.memory_gib - given_out:g} of {self.memory_gib:g} GiB "
                    "are not given out)")
        if self.cap_gib is not None and memory_gib > self.cap_gib - given_out:
            return f"waiting for {memory_gib:g} GiB on {self.name} ({max(self.cap_gib - given_out, 0):.1f} GiB more may be lent there)"
        free = self.free_memory_gib - sum(max(0.0, g["memory_gib"] - g["holding"]) for g in given)
        if memory_gib > free:
            return f"waiting for {memory_gib:g} GiB of memory to be free on {self.machine} ({max(free, 0):.1f} GiB is)"
        return None

    def take(self, attempt: str, threads: int, memory_gib: float) -> None:
        """Hold its share for an attempt chosen for it, before anything is sent: the next choice sees it."""
        with self.keeping:
            self.running[attempt] = {"threads": threads, "memory_gib": memory_gib, "holding": 0.0}
            self.mail[attempt] = queue.Queue()

    def let_go(self, attempt: str) -> None:
        with self.keeping:
            self.running.pop(attempt, None)
            self.mail.pop(attempt, None)


class UnitServer:
    """The program units the pool's meeting point has, reached through it: each one that says it is a program unit is
    put through to once and asked what it lends (``describe``); that connection then carries its attempts."""

    def __init__(self, meeting, say: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic,
                 every: float = 5.0, part_bytes: int = parts.PART_BYTES):
        self.meeting, self.say, self.clock, self.every, self.part_bytes = meeting, say, clock, every, part_bytes
        self.units: dict[str, Unit] = {}
        self.lock = threading.Lock()
        self.closed = False
        self.failed: dict[str, float] = {}  # name -> when reaching it last failed (not tried again for a while)
        self._looked = -every

    def connected(self) -> list[Unit]:
        now = self.clock()
        with self.lock:
            for unit in list(self.units.values()):
                if now - unit.heard > SILENT:
                    self._lose(unit, f"silent for {now - unit.heard:.0f} s")
        if now - self._looked >= self.every:
            self._looked = now
            self._find(now)
        with self.lock:
            return [u for u in self.units.values() if not u.lost]

    def _find(self, now: float) -> None:
        try:
            names = [n for n in self.meeting.waiting() if self.meeting.kind_of(n) == "program"]
        except Exception as e:  # noqa: BLE001 - the meeting point is not reachable now: say so, try at the next look
            self.say(f"UNITS not looked for: {e}")
            return
        for name in names:
            with self.lock:
                if name in self.units or now - self.failed.get(name, -60.0) < 30.0:
                    continue
            try:
                link = self.meeting.connect(name)
                link.sock.settimeout(10)
                link.send({"op": "describe", "protocol": PROTOCOL})
                hello = link.receive()
                if hello.get("op") != "hello" or hello.get("busy"):
                    raise TransportError(f"not taking a session: {str(hello)[:200]}")
                if hello.get("protocol") != PROTOCOL:
                    link.close()
                    raise TransportError(f"it speaks protocol {hello.get('protocol', 1)}, this job service {PROTOCOL}: "
                                         "the program on that machine is to be updated")
                link.sock.settimeout(SILENT)
                unit = Unit(name, str(self.meeting.machine_of(name) or hello.get("machine")), str(hello["platform"]),
                            str(hello.get("processor", "")), int(hello["threads"]),
                            float(hello["memory_gib"]) if hello.get("memory_gib") is not None else None,
                            float(hello["free_memory_gib"]), link, self.clock(), max(1, int(hello.get("seats", 1))),
                            cap_gib=float(hello["cap_gib"]) if hello.get("cap_gib") is not None else None,
                            not_now=str(hello["not_now"]) if hello.get("not_now") else None)
            except Exception as e:  # noqa: BLE001 - not reachable now: tried again after a while
                self.failed[name] = now
                self.say(f"UNIT {name} not reached: {e}")
                continue
            with self.lock:
                self.units[name] = unit
            self.say(f"UNIT CAME {unit.name} (machine {unit.machine}, {unit.platform}, {unit.threads} threads, "
                     f"{f'{unit.memory_gib:g} GiB' if unit.memory_gib is not None else 'what memory is free'}, "
                     f"{unit.seats} at once)")
            threading.Thread(target=self._read, args=(unit,), daemon=True).start()

    def _read(self, unit: Unit) -> None:
        try:
            while True:
                message = unit.link.receive()
                unit.heard = self.clock()
                op = message.get("op")
                if op == "alive":
                    unit.free_memory_gib = float(message.get("free_memory_gib", unit.free_memory_gib))
                    if "cap_gib" in message:
                        unit.cap_gib = float(message["cap_gib"]) if message["cap_gib"] is not None else None
                    unit.leaving = unit.leaving or bool(message.get("leaving"))
                    if "not_now" in message:
                        unit.not_now = str(message["not_now"]) if message["not_now"] else None
                    with unit.keeping:
                        for attempt, gib in (message.get("holding") or {}).items():
                            if attempt in unit.running:
                                unit.running[attempt]["holding"] = float(gib)
                elif op in ("started", "ended", "get", "part"):
                    with unit.keeping:
                        mail = unit.mail.get(message.get("attempt"))
                    if mail is not None:  # else about an attempt that is no longer this side's
                        mail.put(message)
        except Exception as e:  # noqa: BLE001 - the connection is gone either way
            with self.lock:
                self._lose(unit, str(e) or type(e).__name__)

    def _lose(self, unit: Unit, why: str) -> None:
        if unit.lost:
            return
        unit.lost = True
        unit.link.close()
        with unit.keeping:
            for mail in unit.mail.values():
                mail.put({"op": "lost", "why": why})
        if self.units.get(unit.name) is unit:
            del self.units[unit.name]
        self.say(f"UNIT LEFT {unit.name}: {why}")

    def run(self, unit: Unit, attempt: str, job: dict, inputs: dict, group: dict | None, stop: Callable[[], str | None],
            received: pathlib.Path, every: float = 0.5) -> dict:
        """Hand an attempt to a unit and wait for it to end; stop it when ``stop`` says so. ``inputs``: name ->
        {sha256, directory, size, file}, ``file`` being what crosses. The ``ended`` message, its outputs (when it is
        done) received into ``received`` (name -> ``received`` added to each: the file that came), or ``UnitLost``.
        The attempt's share was taken (``Unit.take``) when it was chosen; it is let go here, however it ends."""
        if attempt not in unit.mail:
            unit.take(attempt, 0, 0.0)  # handed straight here, as the tests of this protocol do
        try:
            self._send(unit, {"op": "run", "attempt": attempt, "job": job, "group": group,
                              "inputs": {name: {k: v for k, v in item.items() if k != "file"} for name, item in inputs.items()}})
            asked_to_stop = False
            while True:
                if not asked_to_stop and stop():
                    asked_to_stop = True
                    try:
                        unit.send({"op": "cancel", "attempt": attempt, "why": stop()})
                    except Exception:  # noqa: BLE001 - its loss shows up below
                        pass
                message = self._next(unit, attempt, every)
                if message is None:
                    continue
                if message["op"] == "get" and message.get("input") in inputs:
                    offset = int(message["offset"])
                    self._send(unit, {"op": "part", "attempt": attempt, "input": message["input"], "offset": offset,
                                      "data": parts.part_of(inputs[message["input"]]["file"], offset, self.part_bytes)})
                elif message["op"] == "ended":
                    if message.get("end") == "done":
                        self._take_outputs(unit, attempt, message, received, every)
                    return message
        finally:
            unit.let_go(attempt)

    def _take_outputs(self, unit: Unit, attempt: str, ended: dict, received: pathlib.Path, every: float) -> None:
        for name, out in (ended.get("outputs") or {}).items():
            def ask(offset: int, name=name) -> None:
                self._send(unit, {"op": "get", "attempt": attempt, "output": name, "offset": offset})

            def next_part(offset: int, name=name) -> bytes:
                while True:
                    message = self._next(unit, attempt, every)
                    if message and message["op"] == "part" and message.get("output") == name and message.get("offset") == offset:
                        return message["data"]

            out["received"] = received / f"{name}.received"
            parts.pull(ask, next_part, out["received"], int(out["size"]))
        self._send(unit, {"op": "received", "attempt": attempt})

    @staticmethod
    def _next(unit: Unit, attempt: str, every: float) -> dict | None:
        """The next message about this attempt, None when none came for ``every`` seconds; ``UnitLost`` once it is."""
        mail = unit.mail.get(attempt)
        if mail is None:
            raise UnitLost("the attempt was let go")
        try:
            message = mail.get(timeout=every)
        except queue.Empty:
            if unit.lost:
                raise UnitLost("its connection is gone")
            return None
        if message["op"] == "lost":
            raise UnitLost(message["why"])
        return message

    @staticmethod
    def _send(unit: Unit, message: dict) -> None:
        try:
            unit.send(message)
        except Exception as e:  # noqa: BLE001
            raise UnitLost(f"could not send to it: {e}") from e

    def close(self) -> None:
        self.closed = True
        with self.lock:
            for unit in list(self.units.values()):
                self._lose(unit, "the job service stopped")
