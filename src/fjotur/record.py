"""The pool's own record (docs/progression.md, the personal version; docs/web-api.md, ``/api/record``): the kinds of
machine it has taken in, its badges, its milestones and level, and a timeline of codes.

Nothing here reads a file, a clock or the network: whoever calls hands in what is known now (``Facts``) and the record
as it stood, and gets the record as it stands after. The record only grows: a machine that left, a model deleted, a
front that started again take nothing from it, since what is handed in is only ever added. The rules (which badge,
which milestone, which level) are here and nowhere else; the page draws what ``view`` gives.

No machine's name or address and nothing anyone asked goes in: a machine is known by a key its caller makes of it
(salted, so that it says nothing outside this record), and by its kinds.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

VERSION = 1
KINDS = ("nvidia", "mac", "cpu")  # in this order, the one a machine of several kinds is said by
BADGES = ("combined", "three", "mac_nvidia", "big_model", "million")
MACHINES_REACHED = (2, 3, 5)
TOKENS_REACHED = (10_000, 100_000, 10_000_000)
MODELS_REACHED = 3
MILLION = 1_000_000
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
    written since the last time facts were handed in."""

    machines: Mapping[str, frozenset[str]] = field(default_factory=dict)
    answered: Sequence[Answered] = ()
    tokens: int = 0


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
    return after


def milestones(record: Mapping) -> list[str]:
    """The milestones reached, by name. The kinds of machine taken in are not among them: they are the collection
    itself, there from the moment a machine comes, and counting them again made a pool climb levels by plugging in."""
    machines, tokens = len(record["machines"]), record["tokens_written"]
    return (["installed"] + (["first_answer"] if record["models"] else [])
            + [f"machines_{n}" for n in MACHINES_REACHED if machines >= n]
            + [f"badge_{b}" for b in BADGES if b in record["badges"]]
            + ([f"models_{MODELS_REACHED}"] if len(record["models"]) >= MODELS_REACHED else [])
            + [f"tokens_{n}" for n in TOKENS_REACHED if tokens >= n])


def level(reached: int) -> dict:
    """The level ``reached`` milestones make: what this level took, and what the next takes (None at the top)."""
    at = sum(1 for need in LEVELS if reached >= need)
    return {"level": at, "reached": reached, "from": LEVELS[at - 1] if at else 0, "next": LEVELS[at] if at < len(LEVELS) else None}


def view(record: Mapping) -> dict:
    """The record as the page draws it (docs/web-api.md)."""
    counts = {k: 0 for k in ("mac", "nvidia", "cpu")}
    for kinds in record["machines"].values():
        for k in set(kinds) & set(counts):
            counts[k] += 1
    return {"since": record["since"], "level": level(len(milestones(record))), "kinds": counts,
            "badges": [{"id": b, "at": at} for b, at in sorted(record["badges"].items(), key=lambda item: (item[1], BADGES.index(item[0])))],
            "events": list(record["events"]), "tokens_written": record["tokens_written"]}
