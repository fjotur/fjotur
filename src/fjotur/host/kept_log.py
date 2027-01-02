"""The host's log as it is kept: a file a day, for so many days and so many bytes.

A host runs for weeks, and its log names this machine, its addresses and its folders: it is kept as long as something
gone wrong is looked into, and no longer. What is written goes to ``host.log``; the first line of another day, or one
past ``PART`` bytes, puts that aside as ``host-2026-12-26.log`` (``host-2026-12-26.2.log`` for a day's second) and
begins it anew. What was put aside goes once it is older than ``DAYS``, and the oldest before it where all of them
come to more than ``MOST`` bytes.
"""

from __future__ import annotations

import datetime
import os
import pathlib
import re
import threading
from typing import Callable

DAYS = 14
MOST = 50 << 20
PART = 10 << 20


def _aside(log: pathlib.Path) -> list[tuple[datetime.date, int, pathlib.Path]]:
    """What was put aside of ``log``, the oldest first; nothing else that lies beside it."""
    form = re.compile(re.escape(log.stem) + r"-(\d{4}-\d{2}-\d{2})(?:\.(\d+))?" + re.escape(log.suffix))
    found = []
    for path in log.parent.glob(f"{log.stem}-*{log.suffix}"):
        if (named := form.fullmatch(path.name)) is None:
            continue
        try:
            found.append((datetime.date.fromisoformat(named[1]), int(named[2] or 1), path))
        except ValueError:  # no day of the calendar
            continue
    return sorted(found)


def parts(log: pathlib.Path) -> list[pathlib.Path]:
    """The files the log is in now, the oldest first."""
    return [path for _, _, path in _aside(log)] + ([log] if log.exists() else [])


class KeptLog:
    """A text stream into ``log``, put aside and let go as above. ``today``: this machine's day."""

    def __init__(self, log: pathlib.Path, today: Callable[[], datetime.date], *, days: int = DAYS, most: int = MOST, part: int = PART) -> None:
        self._log, self._today, self._days, self._most, self._part = log, today, days, most, part
        self._lock = threading.Lock()
        try:  # begun by the host before this one
            was = log.stat()
            self._day, self._size = datetime.date.fromtimestamp(was.st_mtime), was.st_size
        except FileNotFoundError:
            self._day, self._size = today(), 0
        self._file, self._whole = self._opened(), True
        with self._lock:
            self._let_go()

    def _opened(self):
        """For its owner to read, and no other account of the machine."""
        file = open(self._log, "a", encoding="utf-8", errors="replace", buffering=1, opener=lambda path, flags: os.open(path, flags, 0o600))
        try:
            os.chmod(self._log, 0o600)  # one of a version before, too
        except OSError:
            pass
        return file

    def write(self, text: str) -> int:
        with self._lock:
            if self._whole and self._size and (self._today() != self._day or self._size >= self._part):  # between two lines only
                self._put_aside()
            self._file.write(text)
            self._size += len(text.encode("utf-8", "replace"))
            self._whole = text.endswith("\n") if text else self._whole
        return len(text)

    def _put_aside(self) -> None:
        held = [number for day, number, _ in _aside(self._log) if day == self._day]
        number = max(held, default=0) + 1
        aside = self._log.with_name(f"{self._log.stem}-{self._day.isoformat()}{f'.{number}' if number > 1 else ''}{self._log.suffix}")
        self._file.close()
        try:
            self._log.rename(aside)
            self._size = 0
        except OSError:  # held by another program (Windows): written on, and tried again a part later
            self._size = 1
        self._day, self._file = self._today(), self._opened()
        self._let_go()

    def _let_go(self) -> None:
        aside, total = _aside(self._log), self._size
        before = self._today() - datetime.timedelta(days=self._days)
        for day, _, path in reversed(aside):
            try:
                total += path.stat().st_size
                if day < before or total > self._most:
                    path.unlink()
            except OSError:
                pass  # held, or gone already: looked at again the next time

    def __getattr__(self, name: str):  # flush, close, encoding, fileno: the file's own
        return getattr(self._file, name)
