"""What this machine's host says of its memory, one JSON line at a time on standard input (``host.memory``).

The room is what command jobs here may hold together, beyond what they hold already; ``take_new`` false: none starts
now; a stop asks for one job here (the newest worth stopping) or all of them to be stopped, by an id, answered with
``MEMORY STOPPED <id> <attempt|none>`` once its processes are gone. Started by a host that says it will speak
(``FIRST_WORD``), no job starts for ``QUIET_S`` until it has said how much memory is free (it does within seconds):
the system's free memory alone would let a job in that the host stops at its first look. Otherwise, before the host
has said anything nothing here changes. Once it has, a host that has gone quiet for ``QUIET_S`` by this process's own clock
lets no new job start.

The host says one thing more on the same input, on a line of its own: ``no_new_jobs``, why none starts here for now
whatever memory there is (this machine is being updated), or null once they may again.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable

FIRST_WORD = "FJOTUR_MEMORY_FROM_HOST"  # in a job service's environment, from its host: wait for its first word
QUIET_S = 120.0  # a host that ends closes the input, which ends this; this is for one stuck in a long round


class HostMemory:
    def __init__(self, clock: Callable[[], float] = time.monotonic, first_word: bool = False):
        self.clock, self.first_word = clock, first_word
        self._lock = threading.Lock()
        self._word: dict | None = None
        self._no_new: str | None = None
        self._heard_at: float | None = None
        self._handled: set[int] = set()
        self._born = clock()

    def take(self, line: str) -> None:
        try:
            word = json.loads(line)
        except ValueError:
            return
        if isinstance(word, dict) and "no_new_jobs" in word:
            with self._lock:
                self._no_new = str(word["no_new_jobs"]) if word["no_new_jobs"] else None
        elif isinstance(word, dict) and "room_gib" in word:
            with self._lock:
                self._word, self._heard_at = word, self.clock()

    @property
    def heard(self) -> bool:
        return self._word is not None

    def quiet(self) -> bool:
        return self._heard_at is not None and self.clock() - self._heard_at > QUIET_S

    def room_gib(self) -> float | None:
        """What jobs here may hold beyond what they hold now; None before the host has said."""
        with self._lock:
            return None if self._word is None else float(self._word["room_gib"])

    def cap_gib(self) -> float | None:
        with self._lock:
            return None if self._word is None or self._word.get("cap_gib") is None else float(self._word["cap_gib"])

    def most_gib(self) -> float | None:
        """The most jobs could ever hold here (nothing else running); None before the host has said, or from a host
        from before it said this."""
        with self._lock:
            return None if self._word is None or self._word.get("most_gib") is None else float(self._word["most_gib"])

    def no_new_jobs(self) -> str | None:
        """Why the host has no new job start here, for a reason other than memory; or None."""
        with self._lock:
            return self._no_new

    def not_taking(self) -> str | None:
        """Why no new job starts here now, or None."""
        with self._lock:
            if self._word is None:
                if self.first_word and self.clock() - self._born <= QUIET_S:
                    return "waiting for this machine's host to say how much memory is free"
                return None
            if self.quiet():
                return "this machine's host has not said how much memory is free"
            if not self._word.get("take_new", True):
                return f"this machine is short of memory: {self._word.get('why') or 'its owner needs it'}"
            return None

    def stop_asked(self) -> dict | None:
        """A stop not handled yet ({"id", "all"}), once: whoever takes it answers it."""
        with self._lock:
            stop = (self._word or {}).get("stop")
            if not isinstance(stop, dict) or stop.get("id") in self._handled:
                return None
            self._handled.add(stop["id"])
            return stop


def victim(running: list[tuple[str, float, float]], every: bool, over: frozenset[str] = frozenset()) -> list[str]:
    """Which of the jobs running here to stop, as (attempt, began, holding GiB): all of them; or of those holding more
    than they asked (``over``), the one holding the most; else the newest that holds at least half a GiB (stopping it
    gives memory back, and loses the least work), else the one that holds the most."""
    if every or not running:
        return [a for a, _, _ in running]
    beyond = [r for r in running if r[0] in over]
    if beyond:
        return [max(beyond, key=lambda r: r[2])[0]]
    holding = [r for r in running if r[2] >= 0.5]
    if holding:
        return [max(holding, key=lambda r: r[1])[0]]
    return [max(running, key=lambda r: r[2])[0]]
