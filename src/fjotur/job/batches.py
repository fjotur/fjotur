"""Command jobs handed in together (``batch``), seen as batches: what the page lists beside the batches of asks.

A batch here is read from the jobs' own states in the job service's folder, never written: its items, what each did
(the attempts, on which machine), why one failed (the contract's reason as the code), and where its outputs are kept.
What was asked is the command as handed in, a template with ``{each}`` in it, not an instruction.
"""

from __future__ import annotations

import datetime
import json
import pathlib
import time
from typing import Callable

from .store import Desk, Folder, read_json

ENDED = ("done", "failed", "cancelled")


class NotFound(Exception):
    pass


def _seconds(iso: str | None) -> float | None:
    if not iso:
        return None
    try:
        return datetime.datetime.fromisoformat(iso).timestamp()
    except ValueError:
        return None


class CommandBatches:
    def __init__(self, folder: Folder, machine: str, clock: Callable[[], float] = time.time):
        self.folder, self.machine, self.clock = folder, machine, clock

    def _states(self, caller: str) -> dict[str, list[dict]]:
        mine = self.folder.jobs / caller
        found: dict[str, list[dict]] = {}
        for path in sorted(mine.iterdir()) if mine.exists() else []:
            state = read_json(path / "state.json")
            if state and state.get("batch"):
                found.setdefault(state["batch"], []).append(state)
        return found

    def _labels(self, batch: str) -> list[str] | None:
        run = read_json(self.folder.root / "runs" / f"{batch}.json")
        return (run or {}).get("items")

    def listed(self, caller: str) -> list[dict]:
        found = [self._about(caller, batch, states) for batch, states in self._states(caller).items()]
        return sorted(found, key=lambda b: b["created_at"] or 0, reverse=True)

    def progress(self, caller: str, batch: str) -> dict:
        states = self._states(caller).get(batch)
        if not states:
            raise NotFound(f"no batch {batch} of yours")
        return self._about(caller, batch, states)

    def _about(self, caller: str, batch: str, states: list[dict]) -> dict:
        counts = {"total": len(states), "waiting": 0, "running": 0, "done": 0, "failed": 0, "cancelled": 0}
        for s in states:
            state = s.get("state")
            counts["waiting" if state in ("received", "queued") else state if state in counts else "waiting"] += 1
        handed = (read_json(self.folder.job(caller, sorted(states, key=lambda s: s["key"])[0]["key"]) / "job.json") or {}).get("handed") or {}
        ended = all(s.get("state") in ENDED for s in states)
        state = ("running" if counts["running"] else "done" if ended and counts["done"] + counts["failed"] else
                 "cancelled" if ended else "waiting")
        environment = handed.get("environment") or {}
        requires = (handed.get("requires") or {}).get("platform")
        waiting_for = sorted({s["waiting"] for s in states if s.get("state") in ("received", "queued") and s.get("waiting")
                              and s["waiting"] != "in line"})
        return {"id": batch, "kind": "command", "state": state, "counts": counts,
                "created_at": min((_seconds(s.get("received")) or 0) for s in states) or None,
                "ended_at": max((_seconds(s.get("ended")) or 0) for s in states) or None if ended else None,
                "machines": sorted({s["attempts"][-1].get("device") for s in states
                                    if s.get("state") == "running" and s.get("attempts")}),
                "waiting_for": waiting_for,
                "plan": {"command": [w.replace("{in:each}", "{each}") for w in handed.get("command") or []],
                         "workdir": handed.get("workdir"),
                         "code_sha256": ((handed.get("inputs") or {}).get("code") or {}).get("sha256"),
                         "python": environment.get("python"), "project": environment.get("project"),
                         "lock_sha256": (environment.get("lock") or {}).get("sha256"),
                         "resources": handed.get("resources"),
                         "platforms": requires if isinstance(requires, list) else [requires] if requires else None,  # None: the driver only
                         "same_conditions": bool(handed.get("group")),
                         "outputs": {name: bool(o.get("directory")) for name, o in (handed.get("outputs") or {}).items()}}}

    def results(self, caller: str, batch: str) -> list[dict]:
        states = self._states(caller).get(batch)
        if not states:
            raise NotFound(f"no batch {batch} of yours")
        labels = self._labels(batch)
        pieces = []
        for s in sorted(states, key=lambda s: s["key"]):
            n = int(s["key"].rsplit("-", 1)[1]) if s["key"].rsplit("-", 1)[-1].isdigit() else None
            attempts = [{"machine": a.get("device"), "started": _seconds(a.get("started")), "ended": _seconds(a.get("ended")),
                         "end": a.get("end")} for a in s.get("attempts") or []]
            state = s.get("state")
            pieces.append({
                "n": n, "key": s["key"], "label": labels[n - 1] if labels and n and n <= len(labels) else s["key"],
                "state": "waiting" if state in ("received", "queued") else state,
                "code": s.get("reason") if state == "failed" else None,
                "reason": s.get("detail") if state == "failed" else s.get("waiting") if state in ("received", "queued") else None,
                "machines": sorted({a["machine"] for a in attempts if a["machine"]}),
                "attempts": attempts,
                "peak_memory_gib": s.get("peak_memory_gib"),
                "outputs": [{"name": name, "bytes": out.get("bytes"), "sha256": out.get("sha256"), "directory": bool(out.get("directory")),
                             "where": self.machine, "keep_until": None}
                            for name, out in (s.get("outputs") or {}).items()]})
        return pieces

    def cancel(self, caller: str, batch: str) -> dict:
        states = self._states(caller).get(batch)
        if not states:
            raise NotFound(f"no batch {batch} of yours")
        desk = Desk(self.folder)
        for s in states:
            if s.get("state") not in ENDED:
                desk.cancel(caller, s["key"])
        return self.progress(caller, batch)
