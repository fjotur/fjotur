"""Switching the model a pool serves (``PUT /api/serve``), followed across the host's starts: the host starts again for
the front to serve the new model, so where the switch stands is kept in a file beside the settings. Once the front has
laid the model out the switch is ``served``; where it has said it cannot for ``CANNOT_FOR_S`` with no layout since (a
layout tried before every machine has come may not stand yet), has not laid it out in ``GIVE_UP_S``, or the host starts
``MOST_STARTS`` times more trying, the host goes back to the model before (``went_back``)."""

from __future__ import annotations

import json
import pathlib
from collections.abc import Callable

from ..only_the_owners import write_text

GIVE_UP_S = 1800.0
CANNOT_FOR_S = 300.0
MOST_STARTS = 3
ASIDE_SAID_S = 30.0  # how often it is written down that a model taken anyway waits for memory: no more often than this


# Why a switch went back, for a page to say in its own words (``code``): memory is short and by how much is known; the
# front said it cannot serve the model, for the reason in ``why``; not laid out in time; the host started too often.
NO_ROOM, CANNOT, TIMEOUT, STARTS = "no_room", "cannot", "timeout", "starts"


class ServeChange:
    def __init__(self, path: pathlib.Path, clock: Callable[[], float], give_up_s: float = GIVE_UP_S, most_starts: int = MOST_STARTS,
                 cannot_for_s: float = CANNOT_FOR_S):
        self.path, self._clock, self._give_up_s, self._most_starts = path, clock, give_up_s, most_starts
        self._cannot_for_s = cannot_for_s

    def read(self) -> dict | None:
        try:
            found = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return found if isinstance(found, dict) else None

    def _write(self, data: dict) -> None:
        part = self.path.with_name(self.path.name + ".part")
        write_text(part, json.dumps(data))
        part.replace(self.path)

    def public(self) -> dict | None:
        """What the page is told (``serve_change`` in the status): the switch last asked for, and how it went."""
        found = self.read()
        return None if found is None else {key: found.get(key) for key in ("to", "from", "state", "at", "why", "code", "missing")}

    def loading(self) -> bool:
        return (self.read() or {}).get("state") == "loading"

    def begin(self, to: str, was: str, before: dict, anyway: bool = False) -> None:
        """A switch to ``to`` from ``was``; ``before``: the settings' ``[front]`` values to write back on going back.
        ``anyway``: asked for knowing that memory is short, so waiting for memory is no reason to go back."""
        self._write({"to": to, "from": was, "state": "loading", "at": self._clock(), "why": None, "starts": 0, "before": before,
                     **({"anyway": True} if anyway else {})})

    def started(self) -> str | None:
        """The host started (again) while the switch loads: why to go back, where it has started too often for it."""
        found = self.read()
        if not found or found.get("state") != "loading":
            return None
        found["starts"] = int(found.get("starts", 0)) + 1
        if found.get("anyway"):  # however long the machine was off, its owner still wants it: its time begins afresh
            found["aside_at"] = self._clock()
        too_often = found["starts"] > self._most_starts
        self._write({**found, "code": STARTS} if too_often else found)
        if too_often:
            return f"the host started {found['starts'] - 1} times without the front laying {found['to']} out"
        return None

    def heard(self, worker: str, line: str) -> None:
        """A line the front said while the switch loads: laid out, it is served; it cannot serve it, from when and why."""
        if worker != "front" or not line.startswith(("PLACED", "CANNOT SERVE")):
            return
        found = self.read()
        if not found or found.get("state") != "loading":
            return
        if line.startswith("PLACED"):
            found["state"], found["cannot_since"] = "served", None
        else:
            found["cannot"] = line[len("CANNOT SERVE"):].lstrip(": ").strip() or "the front cannot serve it"
            found["cannot_since"] = found.get("cannot_since") or self._clock()
        self._write(found)

    def overdue(self, aside: bool = False) -> str | None:
        """Why to go back now, if so: the front has said it cannot serve the model for ``CANNOT_FOR_S`` with no layout
        since, or has not laid it out within ``GIVE_UP_S``. ``aside``: the units here are out for their owner's memory
        now; where the switch was asked for anyway, that time does not count, and both are counted afresh after it."""
        found = self.read()
        if not found or found.get("state") != "loading":
            return None
        now, last_aside = self._clock(), float(found.get("aside_at", 0))
        if aside and found.get("anyway"):
            if now - last_aside >= ASIDE_SAID_S:
                self._write({**found, "aside_at": now, "starts": 0})  # (a start that got as far as waiting is none that failed)
            return None
        if found.get("cannot_since") is not None and now - max(float(found["cannot_since"]), last_aside) > self._cannot_for_s:
            self._write({**found, "code": CANNOT})
            return found.get("cannot") or "the front cannot serve it"
        if now - max(float(found.get("at", 0)), last_aside) > self._give_up_s:
            self._write({**found, "code": TIMEOUT})
            return f"the front did not lay {found['to']} out within {self._give_up_s / 60:.0f} minutes"
        return None

    def went_back(self, why: str, missing: dict | None = None) -> dict | None:
        """Mark the switch gone back, with what would have made it fit where that is known (the pool's ``missing``), and give the ``[front]`` values it is to write back."""
        found = self.read()
        if not found or found.get("state") != "loading":
            return None
        found.update(state="went_back", why=why, code=NO_ROOM if missing else found.get("code") or CANNOT, missing=missing)
        self._write(found)
        return found.get("before")
