"""What the front's entry was asked, one line per request, so that how much a pool is used, when and through which way
in can be read back: every request answered, and every request turned away (asked for when no device could take it,
outside a device's hours, too long, and so on: the demand that was not met).

A line holds a time, the model, the way in (``VIA``), how it ended, and counts of tokens. Nothing of what was asked
or answered is written, nor anything said of the caller beyond the way in: no address, key, header, tool or job id.
A model's name is written only where it is one the front serves (a refused request may name anything).

The lines go into one file a day (``<folder>/YYYY-MM-DD.jsonl``, by this machine's clock); files older than
``KEEP_DAYS`` are deleted when a new day's file begins. A line that cannot be written is said once and dropped: the
log never fails a request.
"""

from __future__ import annotations

import datetime
import json
import pathlib
import threading
from collections.abc import Callable, Collection

from .only_the_owners import opened

KEEP_DAYS = 92

# The ways in. The four APIs the entry answers, each a caller's own; and three of this program's own callers, which
# say who they are with ``CALLER_HEADER``: the host's asks (its chat page, MCP and the agents on this machine), a
# batch run, and the check of a client's setup. A header that says anything else counts as the API it came by.
APIS = ("openai", "anthropic", "responses", "ollama")
OWN = ("asks", "batch", "check")
VIA = APIS + OWN
CALLER_HEADER = "X-Fjotur-Caller"

# How a refused request was turned away: what the caller was told, in a word.
WHY = ("busy", "unserved", "outside", "too_long", "refused", "invalid", "key")


def via_of(said: str | None, api: str) -> str:
    """The way in of a request that came by ``api`` and whose ``CALLER_HEADER`` said ``said``."""
    if api not in APIS:
        raise ValueError(f"{api!r} is not one of {APIS}")
    return said if said in OWN else api


class RequestLog:
    def __init__(self, folder: pathlib.Path, wall_clock: Callable[[], float], served: Collection[str],
                 say: Callable[[str], None], keep_days: int = KEEP_DAYS) -> None:
        """``wall_clock``: the time of day, in seconds since the epoch (what the lines are stamped and filed by).
        ``served``: the models' names that may be written. ``say``: where a line that could not be written is said."""
        self._folder, self._clock, self._served, self._say = folder, wall_clock, frozenset(served), say
        self._keep = keep_days
        self._lock = threading.Lock()
        self._day: str | None = None
        self._failing = False

    def answered(self, *, via: str, model: str, kind: str, outcome: str, prompt_tokens: int, cached_tokens: int,
                 written: int, waited_s: float | None, took_s: float, thinking_ended_at: int | None = None) -> None:
        """A request the entry took, as it ended. ``waited_s``: from its arrival to the first text given, ``None`` if
        none was; ``took_s``: from its arrival to its end. ``thinking_ended_at``: after how many tokens its
        thinking was ended for the model; left out of the line where it was not."""
        self._write(self._clock() - took_s, {
            "via": self._via(via), "model": self._model(model), "kind": kind if kind in ("interactive", "batch") else "",
            "outcome": outcome, "prompt": int(prompt_tokens), "cached": int(cached_tokens), "written": int(written),
            "waited_s": None if waited_s is None else round(waited_s, 2), "took_s": round(took_s, 2),
            **({} if thinking_ended_at is None else {"thinking_ended_at": int(thinking_ended_at)})})

    def refused(self, *, via: str, why: str, model: str | None = None) -> None:
        """A request turned away before anything was written for it."""
        self._write(self._clock(), {"via": self._via(via), "model": self._model(model), "outcome": "refused",
                                    "why": why if why in WHY else "refused"})

    def _via(self, via: str) -> str:
        return via if via in VIA else "other"

    def _model(self, model: str | None) -> str | None:
        return model if model in self._served else None

    def _write(self, at: float, fields: dict) -> None:
        when = datetime.datetime.fromtimestamp(at)
        line = json.dumps({"at": when.isoformat(timespec="seconds"), **fields}, ensure_ascii=False) + "\n"
        day = datetime.datetime.fromtimestamp(self._clock()).date().isoformat()  # filed by when it is written
        with self._lock:
            try:
                self._folder.mkdir(parents=True, exist_ok=True)
                if day != self._day:
                    self._day = day
                    self._prune(day)
                with open(self._folder / f"{day}.jsonl", "a", encoding="utf-8", opener=opened) as f:
                    f.write(line)
                self._failing = False
            except OSError as why:
                if not self._failing:
                    self._failing = True
                    self._say(f"REQUEST LOG not written in {self._folder}: {why}; lines are dropped until it can be")

    def _prune(self, today: str) -> None:
        oldest = datetime.date.fromisoformat(today) - datetime.timedelta(days=self._keep)
        for path in self._folder.glob("*.jsonl"):
            try:
                if datetime.date.fromisoformat(path.stem) < oldest:
                    path.unlink()
            except ValueError:
                continue  # not one of ours
