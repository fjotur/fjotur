"""The pool's record as this install keeps it (``fjotur.record``), on the driver, in one file beside the settings
(``record.json``), apart from the usage statistics: nothing is shared between the two.

Each time the host looks, what the pool's view says now (the front's ``pool.json``, and the driver's own state) is
handed to the record's rules: the machines in the pool, each by a key made of its name with this install's salt (the
name itself is not kept), and the lines that wrote answers whole. The tokens the front counted are added as they grew
since the last look (all of them where the count went down: the front started again).

Before the first change of each day the record as it stood is copied (``record-copy.json``). A record that is damaged is
put aside under another name, never deleted, and the copy goes on from there: at most a day is lost. One that is there
but cannot be read, with no copy to go on from, or that a later version wrote, is not started afresh over: it is said,
and left as it is. None of this is in the way of an answer: the front, which answers, never reads the record.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import secrets
import threading
import time
from collections.abc import Callable, Collection, Mapping

from .. import record as rules
from .. import record_moved as moved
from ..only_the_owners import opened


class RecordUnreadable(Exception):
    """The record's file is there and cannot be read: nothing is written over it."""


class Damaged(ValueError):
    """What the file holds is no record."""


def local_month(at: float) -> str:
    """The month a moment is in, by this machine's own clock and time zone: "2026-12"."""
    return time.strftime("%Y-%m", time.localtime(at))


def _day(at: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(at))


def _whole(found) -> dict:
    """``found`` when it is a record in every part that is counted on; ``Damaged`` when it is not."""
    def count(n) -> bool:
        return isinstance(n, (int, float)) and not isinstance(n, bool) and n >= 0

    if not isinstance(found, dict) or "version" not in found:
        raise Damaged("not a record")
    if found["version"] != rules.VERSION:
        raise RecordUnreadable(f"a record of version {found['version']!r}, and this Fjotur keeps version {rules.VERSION}")
    parts = {"salt": str, "machines": dict, "models": list, "badges": dict, "events": list}
    maybe = {"last": dict, "last_front": dict, "months": dict, "computers": dict, "sizes": dict, "others": dict, "same": dict, "reached": dict}
    if (not all(isinstance(found.get(k), kind) for k, kind in parts.items())
            or not all(isinstance(found.get(k, {}), kind) for k, kind in maybe.items())
            or not all(isinstance(found.get(k, ""), str) for k in ("name", "backup_saved")) or not count(found.get("since")) or not count(found.get("tokens_written"))
            or not all(isinstance(kinds, list) for kinds in found["machines"].values())
            or not all(isinstance(e, dict) and count(e.get("at")) for e in found["events"])
            or not all(isinstance(c, dict) for c in found.get("computers", {}).values())
            or not all(isinstance(p, dict) and set(p) >= set(moved.COUNTED) for p in found.get("others", {}).values())
            or not all(isinstance(m, dict) and count(m.get("answers")) and isinstance(m.get("work"), dict)
                       and all(count(n) for n in m["work"].values()) for m in found.get("months", {}).values())):
        raise Damaged("a part of it is missing, or not what it should be")
    found.setdefault("last", {})
    return found


class RecordState:
    def __init__(self, path: pathlib.Path, clock: Callable[[], float], born: Callable[[], float],
                 salt: Callable[[], str] = lambda: secrets.token_hex(16), *, origin: Callable[[], str] = lambda: secrets.token_hex(16), month_of: Callable[[float], str] = local_month,
                 members: Callable[[], Collection[str] | None] = lambda: None,
                 say: Callable[[str], object] = lambda line: print(line, flush=True)) -> None:
        """``born``: when this install began (its state folder was made), for a record started now. ``origin``: what this
        record goes by once it is put back on another machine. ``month_of``: the
        month a moment is in. ``members``: the machines that belong to the pool now, by name; None when not known."""
        self.path, self._clock, self._born, self._salt = path, clock, born, salt
        self._origin, self._month_of, self._members, self._say = origin, month_of, members, say
        self.copy = path.with_name(f"{path.stem}-copy{path.suffix}")
        self._lock = threading.RLock()  # the host's look and the page both come here: one at a time, or one's change is lost
        self._copied: str | None = None  # the day the copy was last made on

    def _read(self, path: pathlib.Path) -> dict | None:
        """The record in that file, None where there is none; ``Damaged`` where it is damaged."""
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as e:
            raise RecordUnreadable(f"{path}: {e}") from None
        try:
            return _whole(json.loads(raw))
        except (ValueError, RecursionError) as e:  # not JSON, or not text either
            raise Damaged(f"{path}: {e}") from None
        except RecordUnreadable as e:
            raise RecordUnreadable(f"{path}: {e}") from None

    def read(self) -> dict:
        with self._lock:
            damaged = None
            try:
                found = self._read(self.path)
            except Damaged as e:
                found, damaged = None, e
            if found is not None:
                return found
            try:
                found = self._read(self.copy)
            except Damaged:
                found = None
            if found is None:
                if damaged is not None:
                    raise RecordUnreadable(str(damaged)) from None
                return {**rules.started(self._born(), self._salt()), "last": {}, "undated": []}
            if damaged is not None:
                aside = self.path.with_name(f"{self.path.stem}-damaged-{int(self._clock())}{self.path.suffix}")
                try:
                    os.replace(self.path, aside)
                except OSError as e:
                    raise RecordUnreadable(f"{damaged}; and it cannot be put aside: {e}") from None
                self._say(f"RECORD damaged: put aside as {aside.name}; it goes on from the copy of its last day")
            return found

    def _write(self, data: dict, before: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        today = _day(self._clock())
        if self._copied != today and self.path.exists():
            if not self.copy.exists() or _day(self.copy.stat().st_mtime) != today:
                self._put(self.copy, before, sure=True)
            self._copied = today
        self._put(self.path, data)

    @staticmethod
    def _put(path: pathlib.Path, data: dict, sure: bool = False) -> None:
        """``sure``: on the disk itself before it takes the old one's place, so that a power cut leaves one of the two."""
        part = path.with_name(f".{path.name}.{os.getpid()}.part")
        with open(part, "w", encoding="utf-8", opener=opened) as out:
            out.write(json.dumps(data))
            if sure:
                out.flush()
                os.fsync(out.fileno())
        os.replace(part, path)

    def observe(self, pool: Mapping, own: Mapping) -> dict:
        """The record after what the pool's view (``pool``) and the driver's own state (``own``: its machine, and
        what it lends or could lend) say now; written."""
        with self._lock:
            before, now = self.read(), self._clock()
            # A clock that has not been set yet (1970) puts nothing before the record began.
            month = max(self._month_of(now), self._month_of(before["since"]))
            members = self._members()
            facts, last, front = facts_of(pool, own, lambda name: key_of(before["salt"], name), before["last"],
                                          before.get("last_front") or {}, month, members)
            data = {**rules.advance(before, facts, now), "last": last, **({"last_front": front} if front else {})}
            data.setdefault("origin", self._origin())
            data = self._joined_up(data, pool, own, members, now)
            if data != before or not self.path.exists():
                self._write(data, before)
            return data

    @staticmethod
    def _joined_up(data: dict, pool: Mapping, own: Mapping, members: Collection[str] | None, now: float) -> dict:
        """What all of it has earned; and, where a backup was put back, which of its machines are of this pool."""
        if not data.get("others"):
            return moved.earned(data, now)
        names = {*(pool.get("machines") or {}), *(members or ()), *([own["machine"]] if own.get("machine") else ())}
        return moved.earned({**data, "same": moved.known_here(data, names, key_of)}, now)

    def view(self, pool: Mapping, own: Mapping) -> dict:
        return rules.view(moved.whole(self.observe(pool, own)))

    def _card(self, data: Mapping, catalogue: Mapping[str, int]) -> dict:
        return rules.card(moved.whole(data), self._month_of(self._clock()), self._month_of, catalogue)

    def card(self, pool: Mapping, own: Mapping, catalogue: Mapping[str, int] = {}) -> dict:
        """The pool's card (``record.card``)."""
        with self._lock:
            data = self.observe(pool, own)
            found = self._card(data, catalogue)
        # What each is, as its system says it: from the machines as they are now, and never kept in the record.
        models = {key_of(data["salt"], name): model_of(hardware) for name, hardware in (
            *((name, (report or {}).get("hardware") or {}) for name, report in (pool.get("machines") or {}).items()),
            *([(own["machine"], own.get("hardware") or own.get("lendable") or {})] if own.get("machine") else ()))}
        for computer in found["computers"]:
            computer["model"] = models.get(computer["id"])
        return {**found, "backup_saved": data.get("backup_saved")}

    def name(self, shown: str | None) -> None:
        """Give the pool a name for its card, or take it away."""
        with self._lock:
            before = self.read()
            data = {k: v for k, v in before.items() if k != "name"} | ({"name": shown} if shown else {})
            if data != before:
                self._write(data, before)

    def backup(self, pool: Mapping, own: Mapping) -> dict:
        """The whole record as a file to take to another first machine (``record_moved``). The month it was last given
        out in is kept here, and is no part of the file: a file that was put back says nothing of files of this machine."""
        with self._lock:
            now, before = self._clock(), self.observe(pool, own)
            month = self._month_of(now)
            made = moved.backup(before, now, month)
            if before.get("backup_saved") != month:
                self._write({**before, "backup_saved": month}, before)
            return made

    def look(self, raw: bytes, pool: Mapping, own: Mapping, catalogue: Mapping[str, int] = {}) -> dict:
        """What is in a backup and what the record would be with it; nothing is written. ``NotABackup`` where it is none."""
        with self._lock:
            before = self.observe(pool, own)
            given, after = self._with(raw, before, pool, own)
            alone = moved.alone(given)
            said = lambda data: {"card": self._card(data, catalogue), "level": rules.view(moved.whole(data))["level"]}  # noqa: E731
            return {"saved_at": given["at"], "found": said(alone), "after": said(after), "adds": moved.counted(after) != moved.counted(before)}

    def put_back(self, raw: bytes, pool: Mapping, own: Mapping) -> None:
        """Take a backup in. The record as it was stays beside it (``record-before-restore.json``)."""
        with self._lock:
            before = self.observe(pool, own)
            _, after = self._with(raw, before, pool, own)
            if after != before:
                self._put(self.path.with_name(f"{self.path.stem}-before-restore{self.path.suffix}"), before, sure=True)
                self._put(self.path, after, sure=True)

    def _with(self, raw: bytes, before: Mapping, pool: Mapping, own: Mapping) -> tuple[dict, dict]:
        now = self._clock()
        given = moved.checked(raw, now, self._month_of(now + moved.A_DAY))
        after = moved.put_back(before, given, self._month_of(now))
        return given, self._joined_up(after, pool, own, self._members(), now)


def key_of(salt: str, name: str) -> str:
    return hashlib.sha256(f"{salt}\n{name}".encode()).hexdigest()[:16]


def _memory(hardware: Mapping) -> int:
    """A machine's memory in bytes: its cards' where it has any (what it is in a pool for), else its own."""
    of = {kind: sum(int(h.get("memory_total_bytes") or 0) for h in hardware.values() if isinstance(h, Mapping) and h.get("kind") == kind)
          for kind in rules.KINDS}
    return next((n for n in of.values() if n), 0)


def model_of(hardware: Mapping) -> str | None:
    """What a machine says it is: its card's model where it has one, else its own."""
    return next((h["model"] for kind in rules.KINDS for h in hardware.values() if isinstance(h, Mapping) and h.get("kind") == kind and h.get("model")), None)


def facts_of(pool: Mapping, own: Mapping, key: Callable[[str], str], last: Mapping, front: Mapping = {}, month: str = "",
             members: Collection[str] | None = None) -> tuple[rules.Facts, dict, dict]:
    """The facts the pool's view gives, and the front's counts to compare the next look's with: its tokens, and (from
    1.12, ``front``) which front it is and what its devices did. The counts begin again with each front, so what is said
    by another front than last time is all new; where the same front seems to say less, the view is an older one, and
    so is one of the front before it (two may read the view at once, and the later read come here first)."""
    this = pool.get("front")
    if this and this == front.get("before"):
        pool, this = {k: v for k, v in pool.items() if k not in ("models", "did", "front")}, None
    same = bool(this) and front.get("id") == this
    if this and front and not same:
        last = {}

    def grown(now: int, was: int) -> int:
        return max(0, now - was) if same or now >= was else now

    reports = {name: report for name, report in (pool.get("machines") or {}).items() if isinstance(report, Mapping)}
    kind_of: dict[str, str] = {}  # device -> its kind
    lent: dict[str, int] = {}  # device -> the memory it lends the pool
    kinds: dict[str, set] = {}  # machine -> its kinds
    memory = {name: _memory(report.get("hardware") or {}) for name, report in reports.items()}
    for name, report in reports.items():
        for device, hardware in (report.get("hardware") or {}).items():
            if hardware.get("kind"):
                kind_of[device] = hardware["kind"]
                kinds.setdefault(name, set()).add(hardware["kind"])
        for device, unit in (report.get("units") or {}).items():
            if unit.get("memory_bytes"):
                lent[device] = int(unit["memory_bytes"])
        kinds.setdefault(name, set())
    mine = own.get("machine")
    if mine:  # the driver is a machine of its pool whether or not it lends (it may not say so of itself)
        hardware = own.get("hardware") or {}
        for device, found in hardware.items():
            if found.get("kind"):
                kind_of[device] = found["kind"]
        for device, unit in (own.get("lent") or {}).items():
            if unit.get("memory_bytes"):
                lent[device] = int(unit["memory_bytes"])
        memory[mine] = _memory(hardware) or _memory(own.get("lendable") or {}) or memory.get(mine, 0)
        said = [h.get("kind") for h in (hardware.values() if hardware else (own.get("lendable") or {}).values()) if isinstance(h, Mapping)]
        kinds.setdefault(mine, set()).update(k for k in said if k)
    here = {device: (found or {}).get("machine") for device, found in (pool.get("devices") or {}).items()}

    def machine_of(device: str) -> str:
        """Its machine as the view says, or, for a device that has left since, as its name says (``machine.unit``)."""
        return here.get(device) or device.rsplit(".", 1)[0]

    answered, counts, tokens, answers, sizes = [], {}, 0, 0, {}
    wrote_before, did_before = (front.get("answers") or {}, front.get("did") or {}) if same else ({}, {})
    wrote_now: dict[str, int] = {}
    for model, found in sorted((pool.get("models") or {}).items()):
        now = ((found.get("served") or {}).get("tokens")) or 0
        was = last.get(model, 0)
        tokens += grown(now, was)
        counts[model] = max(now, was) if same else now
        whole = found.get("whole_bytes") or {}
        if whole:
            sizes[model] = min(whole.values())
        wrote_now[model] = max(sum(int((w or {}).get("answers") or 0) for w in (found.get("wrote") or {}).values()), wrote_before.get(model, 0))
        answers += wrote_now[model] - wrote_before.get(model, 0)
        on: dict[str, list] = {}
        for device in found.get("devices") or ():
            on.setdefault(machine_of(device), []).append(device)
        # Whether a machine could hold the model by itself is judged only where what each of its devices lends is
        # known: a device that has not said is not taken to lend nothing, which would make a small model a big one.
        holds = [sum(lent[d] for d in devices) >= min(whole[d] for d in devices if d in whole)
                 for devices in on.values() if any(d in whole for d in devices) and all(d in lent for d in devices)]
        for line, wrote in sorted((found.get("wrote") or {}).items()):
            if not (wrote or {}).get("answers"):
                continue
            devices = [d for d in line.split(",") if d]
            machines = frozenset(key(machine_of(d)) for d in devices)
            answered.append(rules.Answered(
                model, machines, frozenset(kind_of[d] for d in devices if d in kind_of),
                wrote.get("per_s"), len(machines) == 1 or any(holds) or not holds))  # one machine wrote it: one holds it
    for model, was in last.items():  # a model the view no longer has: its count is kept, should it come back
        counts.setdefault(model, was)
    did_now: dict[str, dict[str, int]] = {}
    work: dict[str, int] = {}
    for model, did in (pool.get("did") or {}).items():
        was = did_before.get(model) or {}
        did_now[model] = {device: max(int(n), was.get(device, 0)) for device, n in did.items()}
        for device, n in did_now[model].items():
            if more := n - was.get(device, 0):
                who = key(machine_of(device))
                work[who] = work.get(who, 0) + more
    belong = None if members is None else frozenset(key(name) for name in {*members, *([mine] if mine else ())})
    facts = rules.Facts({key(name): frozenset(k) for name, k in kinds.items()}, answered, tokens, month=month, work=work,
                        answers=answers if this else 0, memory={key(name): n for name, n in memory.items() if n}, members=belong, sizes=sizes)
    return facts, counts, {"id": this, "before": front.get("before") if same else front.get("id"), "answers": wrote_now, "did": did_now} if this else dict(front)
