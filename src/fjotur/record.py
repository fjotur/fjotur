"""The pool's own record (docs/progression.md, the personal version; docs/web-api.md, ``/api/record``): the kinds of
machine it has taken in, its badges, its milestones and level, and a timeline of codes.

Nothing here reads a file, a clock or the network: whoever calls hands in what is known now (``Facts``) and the record
as it stood, and gets the record as it stands after. The record only grows: a machine that left, a model deleted, a
front that started again take nothing from it, since what is handed in is only ever added. The rules (which badge,
which milestone, which level) are here and nowhere else; the page draws what ``view`` gives.

No machine's name or address and nothing anyone asked goes in: a machine is known by a key its caller makes of it
(salted, so that it says nothing outside this record), and by its kinds.

Since 1.12 it also says, month by month and machine by machine, how much each did (``Facts.work``: layers held times
tokens that went through them), for the rings on the pool's card (``card``). It stays in this record, on the pool's own
first machine.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from math import floor, log10

VERSION = 1
RULES = 2  # which rules the milestones and levels are by: 1 ended at fourteen milestones and level ten
KINDS = ("nvidia", "mac", "cpu")  # in this order, the one a machine of several kinds is said by
BADGES = ("combined", "three", "mac_nvidia", "big_model", "million")
MILLION = 1_000_000
# How many of each is a milestone: these, and after the last of them one more for each so many again. There is no last one.
STEPS = {"machines": ((2, 3, 5), 5), "models": ((3, 5, 10), 10), "months": ((3, 6, 12), 12)}
LEVEL_AFTER = 3  # milestones for each level past the last of ``LEVELS``
# The sizes a machine's memory is said by on the card (the community protocol's).
TIERS_GB = (4, 6, 8, 10, 12, 16, 20, 24, 32, 36, 48, 64, 96, 128, 192, 256, 384, 512)
REPORTED_SHORT = 1.09  # a machine sold with 32 GB reports a little less, what its system keeps: still the 32 GB size
LEVELS = (1, 2, 3, 5, 7, 9, 10, 11, 12, 14)  # milestones reached for each level from the first


@dataclass(frozen=True)
class Answered:
    """Answers written whole on one line: the model, the machines of the line's devices (by their keys), the kinds of
    those devices, how fast the first of them was written (tokens a second from its first token to its last; None
    where it was one token), and whether some one machine of the pool could hold the model by itself."""

    model: str
    machines: frozenset[str]
    kinds: frozenset[str]
    per_s: float | None = None
    one_machine_holds: bool = True


@dataclass(frozen=True)
class Facts:
    """What is known now. ``machines``: every machine in the pool now, by key, with its kinds. ``answered``: every
    line that has written an answer whole so far (handing the same one in again changes nothing). ``tokens``: tokens
    written since the last time facts were handed in.

    ``month`` ("2026-12", where the first machine is) is the one it all goes under; without one, nothing is put under
    any. ``work``: what each machine did since the last time. ``answers``: answers given out whole since then.
    ``memory``: each machine's memory in bytes, its card's where it has one. ``members``: the machines that belong to
    the pool now, here or not; None where that is not known just now. ``sizes``: what each model takes, in bytes."""

    machines: Mapping[str, frozenset[str]] = field(default_factory=dict)
    answered: Sequence[Answered] = ()
    tokens: int = 0
    month: str = ""
    work: Mapping[str, int] = field(default_factory=dict)
    answers: int = 0
    memory: Mapping[str, int] = field(default_factory=dict)
    members: frozenset[str] | None = None
    sizes: Mapping[str, int] = field(default_factory=dict)


def started(since: float, salt: str) -> dict:
    """A new record: installed at ``since``. ``salt``: what this install's machine keys are made with."""
    return {"version": VERSION, "salt": salt, "since": since, "machines": {}, "models": [], "badges": {},
            "tokens_written": 0, "events": [{"at": since, "code": "installed"}]}


def kind_of(kinds) -> str | None:
    """The kind a machine of these kinds is said by: its card, else a Mac, else a processor."""
    return next((k for k in KINDS if k in kinds), None)


def advance(record: Mapping, facts: Facts, now: float) -> dict:
    """The record after ``facts``, at ``now``."""
    after = copy.deepcopy(dict(record))
    events, badges = after["events"], after["badges"]

    def badge(name: str, **values) -> None:
        if name not in badges:
            badges[name] = now
            events.append({"at": now, "code": "badge", "badge": name, **values})

    for key, kinds in sorted(facts.machines.items()):
        if not kinds:  # a machine that has not said what it is yet: taken in once it has
            continue
        known = after["machines"].get(key)
        if known is None:
            after["machines"][key] = sorted(kinds)
            events.append({"at": now, "code": "machine_joined", "kind": kind_of(kinds)})
        elif not set(kinds) <= set(known):  # it lends something it did not before
            after["machines"][key] = sorted(set(known) | set(kinds))
    after["tokens_written"] += max(0, int(facts.tokens))
    for line in facts.answered:
        together = len(line.machines)
        if line.model not in after["models"]:
            after["models"].append(line.model)
            events.append({"at": now, "code": "model_first", "model": line.model, "machines": together})
        speed = {} if line.per_s is None else {"write_per_s": round(line.per_s, 1)}
        if together >= 2:
            badge("combined", model=line.model, machines=together, **speed)
        if together >= 3:
            badge("three", model=line.model, machines=together, **speed)
        if {"mac", "nvidia"} <= line.kinds:
            badge("mac_nvidia", model=line.model, machines=together, **speed)
        if not line.one_machine_holds:
            badge("big_model", model=line.model, machines=together, **speed)
    if after["tokens_written"] >= MILLION:
        badge("million")
    _by_month(after, facts, set(after["machines"]) - set(record["machines"]), now)
    return after


def _by_month(after: dict, facts: Facts, new: Collection[str], now: float) -> None:
    """What was done, put under the month; and what the card says of each machine: its memory, and since which month it
    is no longer the pool's (taken away again when it comes back, under the key it had). One that was seen to go, and
    not found gone when this was first kept, is an event too."""
    if not facts.month:
        return
    work = {key: int(n) for key, n in facts.work.items() if n > 0}
    if work or facts.answers > 0:
        this = after.setdefault("months", {}).setdefault(facts.month, {"answers": 0, "work": {}})
        this["answers"] += max(0, int(facts.answers))
        for key, n in work.items():
            this["work"][key] = this["work"].get(key, 0) + n
    for model, size in facts.sizes.items():
        if model in after["models"] and size > 0:
            after.setdefault("sizes", {})[model] = int(size)
    # A machine is taken in with an event, in the same order, so what an older version kept says when each came too.
    came = [e["at"] for e in after["events"] if e.get("code") == "machine_joined"]
    here_before = set(after.get("same", {}).values())  # in a record put back from another first machine
    for n, key in enumerate(after["machines"]):
        said = after.setdefault("computers", {}).setdefault(key, {})
        if "at" not in said and len(came) == len(after["machines"]):
            said["at"] = came[n]
        if size := tier(facts.memory.get(key, 0) / 2**30 * REPORTED_SHORT, TIERS_GB):
            said["tier_gb"] = size
        if key in facts.machines or (facts.members is not None and key in facts.members):
            said.pop("left", None)
            said["seen"] = True
            if key in new:
                said["joined"] = facts.month
        elif facts.members is not None and "left" not in said:
            said["left"] = facts.month
            if said.get("seen"):
                # How many months it was here, the first and the last counted; not said of one that was away in between,
                # or that was here before this was the first machine.
                first = said.pop("joined", None) if key not in here_before else None
                after["events"].append({"at": now, "code": "machine_left", "kind": kind_of(after["machines"][key]),
                                        **({"months": _months(first, facts.month)} if first else {})})


def _months(first: str, last: str) -> int:
    (y, m), (year, month) = (map(int, at.split("-")) for at in (first, last))
    return max(1, (year - y) * 12 + month - m + 1)


def tier(gb: float, tiers: Sequence[int]) -> int | None:
    """The largest of ``tiers`` that ``gb`` reaches; the smallest for less; None for nothing."""
    return max((t for t in tiers if t <= gb), default=tiers[0]) if gb > 0 else None


def two_digits(n: int) -> int:
    """``n`` down to its first two digits: 12,345,678 is 12,000,000."""
    if n < 100:
        return max(0, int(n))
    unit = 10 ** (floor(log10(n)) - 1)
    return n // unit * unit


def reached(what: str, count: int) -> list[int]:
    """The milestones of ``what`` that ``count`` reaches. Of tokens 10,000, 30,000, 100,000 and so on without end; the
    million is not among them, as it is a badge."""
    if what == "tokens":
        found, at = [], 10_000
        while at <= count:
            found.append(at)
            at = at * 3 if str(at)[0] == "1" else at // 3 * 10
        return [n for n in found if n != MILLION]
    first, more = STEPS[what]
    return [n for n in first if n <= count] + list(range(first[-1] + more, count + 1, more))


def milestones(record: Mapping) -> list[str]:
    """The milestones reached, by name. The kinds of machine taken in are not among them: they are the collection
    itself, there from the moment a machine comes, and counting them again made a pool climb levels by plugging in. A
    month counts when an answer was given out whole in it; months without one in between take nothing away."""
    counts = {"machines": len(record["machines"]), "models": len(record["models"]), "tokens": record["tokens_written"],
              "months": sum(1 for month in record.get("months", {}).values() if month["answers"] > 0)}
    return (["installed"] + (["first_answer"] if record["models"] else []) + [f"badge_{b}" for b in BADGES if b in record["badges"]]
            + [f"{what}_{n}" for what, count in counts.items() for n in reached(what, count)])


def milestones_on(record: Mapping, month_of: Callable[[float], str]) -> list[dict]:
    """Each milestone with the month it was reached in; None for tokens reached before that was kept."""
    joined = sorted(c["at"] for c in record.get("computers", {}).values() if "at" in c)
    models = sorted(e["at"] for e in record["events"] if e["code"] == "model_first")
    used = sorted(month for month, said in record.get("months", {}).items() if said["answers"] > 0)

    def on(name: str) -> str | None:
        what, _, count = name.partition("_")
        if name == "installed":
            return month_of(record["since"])
        if name == "first_answer":
            return month_of(models[0]) if models else None
        if what == "badge":
            return month_of(record["badges"][count])
        if what == "months":
            return used[int(count) - 1]
        if what == "tokens":
            return month_of(record["reached"][name]) if name in record.get("reached", {}) else None
        times = {"machines": joined, "models": models}[what]
        return month_of(times[int(count) - 1]) if len(times) >= int(count) else None
    return [{"id": name, "on": on(name)} for name in milestones(record)]


def level(count: int) -> dict:
    """The level ``count`` milestones make: what this level took, and what the next takes. There is always a next."""
    needs = lambda n: LEVELS[n - 1] if n <= len(LEVELS) else LEVELS[-1] + LEVEL_AFTER * (n - len(LEVELS))  # noqa: E731
    at = 0
    while needs(at + 1) <= count:
        at += 1
    return {"level": at, "reached": count, "from": needs(at) if at else 0, "next": needs(at + 1)}


def view(record: Mapping) -> dict:
    """The record as the page draws it (docs/web-api.md)."""
    counts = {k: 0 for k in ("mac", "nvidia", "cpu")}
    for kinds in record["machines"].values():
        for k in set(kinds) & set(counts):
            counts[k] += 1
    return {"since": record["since"], "level": level(len(milestones(record))), "kinds": counts,
            "badges": [{"id": b, "at": at} for b, at in sorted(record["badges"].items(), key=lambda item: (item[1], BADGES.index(item[0])))],
            "events": list(record["events"]), "tokens_written": record["tokens_written"]}


def card(record: Mapping, month: str, month_of: Callable[[float], str], catalogue: Mapping[str, int] = {}) -> dict:
    """The pool's card (docs/web-api.md): its name, its machines in the order they came, and what each did, month by
    month. ``month``: the one it is now; ``month_of``: the month a moment was in, where the first machine is;
    ``catalogue``: the public models and what each takes, in bytes. A model that is not public is not named."""
    months, said = record.get("months", {}), record.get("computers", {})
    joined = {key: month_of(said[key]["at"]) if "at" in said.get(key, {}) else None for key in record["machines"]}
    # One that worked and never said what it is comes after them, by the first month it worked in.
    for at in sorted(months):
        for key in months[at]["work"]:
            joined.setdefault(key, at)
    computers = [{"id": key, "kind": kind_of(record["machines"].get(key, ())), "tier_gb": said.get(key, {}).get("tier_gb"),
                  "joined": at, "left": said.get(key, {}).get("left")} for key, at in joined.items()]
    here = sum(c["tier_gb"] or 0 for c in computers if c["left"] is None)
    sizes = {**record.get("sizes", {}), **catalogue}
    largest = max((m for m in record["models"] if m in sizes), key=lambda m: sizes[m], default=None)
    return {"name": record.get("name"), "since_month": month_of(record["since"]), "this_month": month, "computers": computers,
            "memory_tier_gb": here or None, "largest_model": largest if largest in catalogue else None,
            "tokens": two_digits(record["tokens_written"]), "level": level(len(milestones(record))), "milestones": milestones_on(record, month_of), "rules": RULES,
            "months": [{"month": at, "work": dict(months[at]["work"])} for at in sorted(months) if months[at]["work"]]}
