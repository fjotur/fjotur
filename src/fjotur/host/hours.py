"""The hours a unit is lent in, and holding it outside them without cutting off what it is answering.

A unit whose settings give ``hours = "08:00-24:00"`` is lent from 08:00 to midnight by this machine's clock and held the
rest of the day; a window may run past midnight ("22:00-07:00", lent only at night). The front is told ahead: the host's
report says, for each such unit, whether it is open and when it next closes and opens, and from ``NOTICE_S`` before it
closes the front takes no new request that would need it (``front.Pool.follow_hours``). When it closes, the unit is held
once it is no longer answering, or ``GRACE_S`` after the close at the latest.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable, Mapping

NOTICE_S = 600.0  # the front is told this long before a unit closes: it takes no new request that would need it
GRACE_S = 1200.0  # what a unit is still answering at its close is waited for this long at most, then it is held

_SPAN = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*$")


class Hours:
    """A daily window, ``HH:MM-HH:MM`` by the machine's own clock: from the first time up to the second, past midnight
    where the second is earlier; ``24:00`` is midnight at its end. The same two times would be a window of no length,
    and are refused: a unit lent all day gives no hours."""

    def __init__(self, text: str):
        found = _SPAN.match(text) if isinstance(text, str) else None
        if found is None:
            raise ValueError(f"hours are written HH:MM-HH:MM, as 08:00-24:00; not {text!r}")
        start_h, start_m, end_h, end_m = (int(x) for x in found.groups())
        if start_h > 23 or end_h > 24 or start_m > 59 or end_m > 59 or (end_h == 24 and end_m):
            raise ValueError(f"hours are times of day, 00:00 to 24:00; not {text!r}")
        self.start, self.end = start_h * 60 + start_m, end_h * 60 + end_m
        if self.start == self.end % (24 * 60):
            raise ValueError(f"the hours {text!r} begin where they end: a unit lent all day gives no hours")
        self.text = f"{start_h:02d}:{start_m:02d}-{end_h:02d}:{end_m:02d}"

    def __str__(self) -> str:
        return self.text

    def __eq__(self, other) -> bool:
        return isinstance(other, Hours) and other.text == self.text

    def _minute(self, when: dt.datetime) -> float:
        return when.hour * 60 + when.minute + when.second / 60 + when.microsecond / 60e6

    def open_at(self, when: dt.datetime) -> bool:
        minute = self._minute(when)
        if self.start < self.end:
            return self.start <= minute < self.end
        return minute >= self.start or minute < self.end % (24 * 60)

    def _next(self, when: dt.datetime, at_minute: int) -> dt.datetime:
        day = when.replace(hour=0, minute=0, second=0, microsecond=0)
        for days in range(3):  # wall-clock times: a day of a clock change is a day all the same
            found = day + dt.timedelta(days=days, minutes=at_minute)
            if found > when:
                return found
        raise AssertionError("a time of day comes again within two days")

    def next_open(self, when: dt.datetime) -> dt.datetime:
        """When it next opens, after ``when``."""
        return self._next(when, self.start)

    def next_close(self, when: dt.datetime) -> dt.datetime:
        """When it next closes, after ``when``."""
        return self._next(when, self.end)

    def last_close(self, when: dt.datetime) -> dt.datetime:
        """When it last closed, at or before ``when``."""
        return self.next_close(when) - dt.timedelta(days=1)


class Working:
    """Whether each model unit is answering, from the ``WORKING n`` lines its worker writes: now, or within ``busy_s``."""

    def __init__(self, clock: Callable[[], float], busy_s: float = 60.0):
        self.clock, self.busy_s = clock, busy_s
        self._working: dict[str, bool] = {}
        self._worked: dict[str, float] = {}

    def heard(self, worker: str, line: str) -> None:
        words = line.split()
        if words[:1] == ["WORKING"] and len(words) >= 2:
            working = words[1] != "0"
            if working or self._working.get(worker):
                self._worked[worker] = self.clock()
            self._working[worker] = working

    def busy(self, worker: str) -> bool:
        worked = self._worked.get(worker)
        return bool(self._working.get(worker)) or (worked is not None and self.clock() - worked < self.busy_s)


class Schedule:
    """Which units to hold for their hours now, each time it is asked to ``look``.

    ``hours``: the units that give hours, by their workers' names (machine.unit). ``now()``: this machine's clock, as a
    datetime with its time zone. ``busy(worker)``: whether a unit is answering now (the front stops giving it work at the
    close, once the long requests on it are done). Changed while the host runs by ``change``."""

    def __init__(self, hours: Mapping[str, Hours], now: Callable[[], dt.datetime], busy: Callable[[str], bool],
                 say: Callable[[str], None] = print):
        self.hours, self._now, self.busy, self.say = dict(hours), now, busy, say
        self._held: set[str] = set()
        self._waiting: dict[str, float] = {}  # closed, still answering: since when (its close, in seconds)

    def change(self, worker: str, hours: Hours | None) -> None:
        if hours is None:
            self.hours.pop(worker, None)
        else:
            self.hours[worker] = hours

    def look(self) -> frozenset[str]:
        """The units to hold now: those outside their hours that are no longer answering, or past ``GRACE_S``."""
        now = self._now()
        held = set()
        for worker, hours in self.hours.items():
            if hours.open_at(now):
                self._waiting.pop(worker, None)
                continue
            if worker in self._held:
                held.add(worker)
                continue
            closed = hours.last_close(now).timestamp()
            since = self._waiting.setdefault(worker, closed)
            if self.busy(worker) and now.timestamp() - since < GRACE_S:
                continue
            self._waiting.pop(worker, None)
            held.add(worker)
            self.say(f"HOURS: {worker} closed at {dt.datetime.fromtimestamp(closed, now.tzinfo):%H:%M} ({hours}); "
                     + ("held, still answering after the grace" if self.busy(worker) else "held"))
        for worker in self._held - held:
            self.say(f"HOURS: {worker} opens ({self.hours[worker] if worker in self.hours else 'no hours now'})")
        self._held = held
        return frozenset(held)

    def why(self) -> str:
        return "outside its hours" + (f" ({', '.join(sorted({str(self.hours[w]) for w in self._held if w in self.hours}))})" if self._held else "")

    def said(self, worker: str) -> dict:
        """What the pool is told of a unit's hours: the hours, whether it is lent now (open, or still answering past
        its close), and when it next closes and opens, in seconds since the epoch. Empty for a unit that gives none."""
        hours = self.hours.get(worker)
        if hours is None:
            return {}
        now = self._now()
        open_now = hours.open_at(now)
        lent = worker not in self._held and (open_now or worker in self._waiting)
        return {"hours": str(hours), "open": lent,
                "closes_at": (hours.next_close(now) if open_now else hours.last_close(now)).timestamp() if lent else None,
                "opens_at": hours.next_open(now).timestamp()}
