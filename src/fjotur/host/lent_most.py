"""The most the pool's machines lend together at any time in the day ahead, and when: what a model that does not fit now
may be weighed against ("from 18:00"). By the hours the units give and nothing else: a unit held because its owner is
at the machine is counted, since nobody knows when they leave.

Takes the pool's view (``pool.json``'s ``machines``) as data; reads no clock and no file.
"""

from __future__ import annotations

from collections.abc import Mapping

from .hours import Hours

DAY_S = 24 * 3600.0
STALE_S = 45.0  # a machine that has not reported for this long is not there, as the page shows it


def _spans(unit: Mapping, now: float) -> list[tuple[float, float]]:
    """When this unit is lent within a day from ``now``, in seconds since the epoch."""
    ahead = now + DAY_S
    if unit.get("hours") is None:
        return [(now, ahead)]
    hours = Hours(unit["hours"])
    lasts = ((hours.end - hours.start) % (24 * 60) or 24 * 60) * 60.0
    opens = float(unit["opens_at"])  # the next time it opens, by its own machine's clock
    spans = [(max(now, opens - DAY_S), opens - DAY_S + lasts), (opens, min(ahead, opens + lasts))]
    return [(begins, ends) for begins, ends in spans if begins < ends]


def lent_most(machines: Mapping[str, Mapping], now: float) -> dict | None:
    """``{"bytes", "from", "until"}``: the most lent to models at once in the day from ``now``, and when that first
    begins and ends, in seconds since the epoch; ``from`` is None where it is so already, ``until`` where it stays so all
    day. Not counted: a machine that is not there or is paused, one lent in by someone else (it computes nothing of a question), and
    what is lent to command jobs. None where nothing is lent, or a unit does not say how much."""
    lent: list[tuple[float, float, int]] = []
    for machine in machines.values():
        if machine.get("paused") or machine.get("role") == "supplier" or now - machine.get("reported_at", now) > STALE_S:
            continue
        for unit in (machine.get("units") or {}).values():
            if unit.get("does") == "commands":
                continue
            try:
                lent += [(begins, ends, int(unit["memory_bytes"])) for begins, ends in _spans(unit, now)]
            except (KeyError, TypeError, ValueError):
                return None
    if not lent:
        return None
    turns = sorted({t for begins, ends, _ in lent for t in (begins, ends)})
    together = [(begins, sum(size for b, e, size in lent if b <= begins < e)) for begins in turns[:-1]]
    most = max(size for _, size in together)
    at = next(i for i, (_, size) in enumerate(together) if size == most)
    ends = next((begins for begins, size in together[at:] if size != most), turns[-1])
    return {"bytes": most, "from": None if together[at][0] <= now else together[at][0], "until": None if ends >= now + DAY_S else ends}
