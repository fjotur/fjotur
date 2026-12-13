"""How likely an answer is to be read again, given who wrote it.

Two ways, and the front is given one:

- ``Fixed``: the same share of every answer, whoever wrote it.
- ``Earned``: a device is checked on every answer until it has agreed
  ``trust_after`` times in a row; after that, with odds 1 / (agreements in a
  row), never under ``floor``. One disagreement puts it back at nothing. This is
  BOINC's adaptive replication (its wiki, "Adaptive Replication": never trusted
  under 10 in a row, then a job is replicated with probability 1/CV, and one
  invalid result resets CV to 0), which it reports costs 5 to 10% of the work
  where checking everything costs at least half.

A disagreement says two devices differ, not which is wrong (``verify.py``), so
every device in it starts again, the checker too. ``undecided`` changes
nothing.

The counts are kept in memory: a front that restarts trusts no one again,
which costs checks, never trust.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from typing import Protocol


class CheckRate(Protocol):
    def share(self, writers: Iterable[str]) -> float:
        """The odds that an answer these devices wrote is read again."""

    def found(self, writers: Iterable[str], checker: str, verdict: str) -> None:
        """What a check of their answer found: ``agree``, ``disagree`` or ``undecided``."""


class Fixed:
    def __init__(self, share: float) -> None:
        self._share = share

    def share(self, writers: Iterable[str]) -> float:
        return self._share

    def found(self, writers: Iterable[str], checker: str, verdict: str) -> None:
        pass


class Earned:
    def __init__(self, floor: float = 0.05, trust_after: int = 10) -> None:
        if not 0 <= floor <= 1 or trust_after < 1:
            raise ValueError("the floor is a share from 0 to 1, and trust comes after at least one agreement")
        self.floor, self.trust_after = floor, trust_after
        self._lock = threading.Lock()
        self._in_a_row: dict[str, int] = {}

    def in_a_row(self, device: str) -> int:
        with self._lock:
            return self._in_a_row.get(device, 0)

    def _odds(self, device: str) -> float:
        agreed = self._in_a_row.get(device, 0)
        return 1.0 if agreed < self.trust_after else max(self.floor, 1.0 / agreed)

    def share(self, writers: Iterable[str]) -> float:
        with self._lock:
            return max((self._odds(device) for device in writers), default=1.0)

    def found(self, writers: Iterable[str], checker: str, verdict: str) -> None:
        with self._lock:
            if verdict == "agree":
                for device in set(writers):
                    self._in_a_row[device] = self._in_a_row.get(device, 0) + 1
            elif verdict == "disagree":
                for device in {*writers, checker}:
                    self._in_a_row[device] = 0
