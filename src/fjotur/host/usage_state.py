"""What this install keeps for its usage statistics (``fjotur.usage``): the owner's choice, and this week's tallies of what
the pool served, in one file beside the settings (``usage.json``).

The front counts from when it starts (``served`` in the pool's view: tokens, answers carried over, answers failed by
kind); it starts again now and then. So each time the host looks, what was counted since its last look is added to the
week's tally (all of it where the count went down: the front started again), and a new week starts the tally afresh.
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
from collections.abc import Callable, Mapping

from ..only_the_owners import write_text

CHOICES = ("share", "no")


def week_of(at: float) -> str:
    year, week, _ = datetime.datetime.fromtimestamp(at).isocalendar()
    return f"{year}-W{week:02d}"


class UsageState:
    def __init__(self, path: pathlib.Path, clock: Callable[[], float]) -> None:
        self.path, self._clock = path, clock

    def read(self) -> dict:
        try:
            found = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            found = {}
        now = self._clock()
        found.setdefault("choice", "unasked")
        found.setdefault("chosen_version", None)
        found.setdefault("since", now)  # the first time this install looked: how long the pool has been used
        found.setdefault("last", {})  # model -> the front's counts at the last look
        if found.get("week") != week_of(now):
            found["week"], found["tally"] = week_of(now), {"tokens": 0, "carried": 0, "failed": {}}
        return found

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_name(f".{self.path.name}.{os.getpid()}.part")
        write_text(part, json.dumps(data))
        os.replace(part, self.path)

    def choose(self, choice: str, version: int) -> dict:
        if choice not in CHOICES:
            raise ValueError(f"a choice is one of {', '.join(CHOICES)}")
        data = self.read()
        data["choice"], data["chosen_version"] = choice, version
        self._write(data)
        return data

    def observe(self, served: Mapping[str, Mapping]) -> dict:
        """Add what the front counted since the last look (``served``: model -> its counts) to this week's tally."""
        data = self.read()
        tally = data["tally"]
        for model, now in served.items():
            before = data["last"].get(model) or {}

            def grew(was, is_):
                return is_ - was if is_ >= was else is_  # gone down: the front started again, and counted from 0

            tally["tokens"] += grew(before.get("tokens", 0), now.get("tokens", 0))
            tally["carried"] += grew(before.get("carried", 0), now.get("carried", 0))
            for kind, n in (now.get("failed") or {}).items():
                tally["failed"][kind] = tally["failed"].get(kind, 0) + grew((before.get("failed") or {}).get(kind, 0), n)
            data["last"][model] = {"tokens": now.get("tokens", 0), "carried": now.get("carried", 0),
                                   "failed": dict(now.get("failed") or {})}
        self._write(data)
        return data
