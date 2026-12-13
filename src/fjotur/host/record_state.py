"""The pool's record as this install keeps it (``fjotur.record``), on the driver, in one file beside the settings
(``record.json``), apart from the usage statistics: nothing is shared between the two.

Each time the host looks, what the pool's view says now (the front's ``pool.json``, and the driver's own state) is
handed to the record's rules: the machines in the pool, each by a key made of its name with this install's salt (the
name itself is not kept), and the lines that wrote answers whole. The tokens the front counted are added as they grew
since the last look (all of them where the count went down: the front started again).

A record that is there but cannot be read is not started afresh over: it is said, and left as it is.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import secrets
from collections.abc import Callable, Mapping

from .. import record as rules


class RecordUnreadable(Exception):
    """The record's file is there and cannot be read: nothing is written over it."""


class RecordState:
    def __init__(self, path: pathlib.Path, clock: Callable[[], float], born: Callable[[], float],
                 salt: Callable[[], str] = lambda: secrets.token_hex(16)) -> None:
        """``born``: when this install began (its state folder was made), for a record started now."""
        self.path, self._clock, self._born, self._salt = path, clock, born, salt

    def read(self) -> dict:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {**rules.started(self._born(), self._salt()), "last": {}}
        except OSError as e:
            raise RecordUnreadable(f"{self.path}: {e}") from None
        try:
            found = json.loads(text)
            if not isinstance(found, dict) or found.get("version") != rules.VERSION or "salt" not in found:
                raise ValueError("not a record of this version")
        except ValueError as e:
            raise RecordUnreadable(f"{self.path}: {e}") from None
        found.setdefault("last", {})
        return found

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_name(f".{self.path.name}.{os.getpid()}.part")
        part.write_text(json.dumps(data), encoding="utf-8")
        os.replace(part, self.path)

    def observe(self, pool: Mapping, own: Mapping) -> dict:
        """The record after what the pool's view (``pool``) and the driver's own state (``own``: its machine, and
        what it lends or could lend) say now; written."""
        before = self.read()
        facts, last = facts_of(pool, own, lambda name: key_of(before["salt"], name), before["last"])
        data = {**rules.advance(before, facts, self._clock()), "last": last}
        if data != before or not self.path.exists():
            self._write(data)
        return data

    def view(self, pool: Mapping, own: Mapping) -> dict:
        return rules.view(self.observe(pool, own))


def key_of(salt: str, name: str) -> str:
    return hashlib.sha256(f"{salt}\n{name}".encode()).hexdigest()[:16]


def facts_of(pool: Mapping, own: Mapping, key: Callable[[str], str], last: Mapping) -> tuple[rules.Facts, dict]:
    """The facts the pool's view gives, and the front's token counts to compare the next look's with."""
    reports = {name: report for name, report in (pool.get("machines") or {}).items() if isinstance(report, Mapping)}
    kind_of: dict[str, str] = {}  # device -> its kind
    lent: dict[str, int] = {}  # device -> the memory it lends the pool
    kinds: dict[str, set] = {}  # machine -> its kinds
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
        said = [h.get("kind") for h in (hardware.values() if hardware else (own.get("lendable") or {}).values()) if isinstance(h, Mapping)]
        kinds.setdefault(mine, set()).update(k for k in said if k)
    here = {device: (found or {}).get("machine") for device, found in (pool.get("devices") or {}).items()}

    def machine_of(device: str) -> str:
        """Its machine as the view says, or, for a device that has left since, as its name says (``machine.unit``)."""
        return here.get(device) or device.rsplit(".", 1)[0]

    answered, counts, tokens = [], {}, 0
    for model, found in sorted((pool.get("models") or {}).items()):
        now = ((found.get("served") or {}).get("tokens")) or 0
        was = last.get(model, 0)
        tokens += now - was if now >= was else now
        counts[model] = now
        whole = found.get("whole_bytes") or {}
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
    return rules.Facts({key(name): frozenset(k) for name, k in kinds.items()}, answered, tokens), counts
