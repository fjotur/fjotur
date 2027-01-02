"""The pool's record taken along to a new first machine (docs/web-api.md, ``/api/record/backup``).

A record says who began it (``origin``). What a backup brings is kept beside what this machine counts itself, one part
for each origin, and only what is read (``whole``) adds them up. Each part only ever grows, and two copies of one part
are put together by the larger of each number: so the same backup put back twice adds nothing, a newer one adds only what
is new, and a record that goes to another machine and comes back is not counted twice either.

A machine is known by a salted code of its name, and each origin has a salt of its own. ``same`` says which codes are one
machine: found when a machine of that name is in this pool (``known_here``).

A backup is anyone's file: ``checked`` takes nothing on trust, and one thing out of place refuses all of it. Nothing here
reads a file or a clock.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Iterable, Mapping

from . import record as rules

FORMAT, VERSION = "fjotur-record", 1
MOST_BYTES = 1 << 20
MOST_PARTS, MOST_MACHINES, MOST_MONTHS, MOST_EVENTS, MOST_MODELS = 32, 256, 1200, 5000, 1000
MOST = 10**13  # of any one count: past what a pool could do, and still a whole number in a browser when many are added
A_DAY = 86400.0  # a moment may be this far ahead: two machines' clocks and time zones differ
_ORIGIN, _SALT, _KEY = re.compile(r"[0-9a-f]{32}"), re.compile(r"[0-9a-f]{32}"), re.compile(r"[0-9a-f]{16}")
_MONTH = re.compile(r"(19[7-9]\d|20\d\d)-(0[1-9]|1[0-2])")
_TOKENS = re.compile(r"tokens_[13]0{3,14}")
COUNTED = ("origin", "salt", "since", "machines", "models", "badges", "events", "tokens_written", "months", "computers", "sizes", "reached")
# What each kind of event says besides ``at`` and ``code``: those it always does, those it may.
_EVENTS = {"installed": ((), ()), "machine_joined": (("kind",), ()), "machine_left": (("kind",), ("months",)),
           "model_first": (("model", "machines"), ()), "badge": (("badge",), ("model", "machines", "write_per_s"))}


class NotABackup(ValueError):
    """The file is not a backup of a record, or one thing in it is not as it should be."""


# --- what is kept and what is taken along

def own_part(record: Mapping) -> dict:
    return {**{k: copy.deepcopy(record[k]) for k in COUNTED if k in record}, "months": copy.deepcopy(record.get("months", {})),
            "computers": copy.deepcopy(record.get("computers", {})), "sizes": dict(record.get("sizes", {})), "reached": dict(record.get("reached", {}))}


def backup(record: Mapping, now: float, month: str) -> dict:
    """All of it, in one file: this machine's part and those it was given. What a clock that was wrong put after now is
    left out, or said as now: a backup with it would be refused."""
    parts = [own_part(record), *copy.deepcopy(list(record.get("others", {}).values()))]
    for part in parts:
        part["months"] = {m: said for m, said in part["months"].items() if m <= month}
        part["since"] = min(part["since"], now)
        for field in ("badges", "reached"):
            part[field] = {what: min(at, now) for what, at in part[field].items()}
        for each in (*part["events"], *part["computers"].values()):
            if "at" in each:
                each["at"] = min(each["at"], now)
        for each in part["computers"].values():
            for field in ("left", "joined"):
                if field in each:
                    each[field] = min(each[field], month)
    return {"format": FORMAT, "version": VERSION, "at": now, "name": record.get("name"), "parts": parts, "same": dict(record.get("same", {}))}


def put_back(record: Mapping, given: Mapping, month: str) -> dict:
    """The record with a checked backup in it. The name this pool has stays; one without a name takes the backup's."""
    after = copy.deepcopy(dict(record))
    others = after.setdefault("others", {})
    for part in given["parts"]:
        part = copy.deepcopy(part)
        if part["origin"] == record["origin"]:  # it was here before: what this machine says of its machines is newer
            back = _together(own_part(after), part)
            after.update({k: back[k] for k in COUNTED if k not in ("origin", "salt", "computers", "sizes")})
            continue
        for key in part["machines"]:  # gone, until one of that name is seen in this pool
            part["computers"].setdefault(key, {}).setdefault("left", month)
        before = others.get(part["origin"])
        others[part["origin"]] = part if before is None else _together(before, part)
    after["same"] = {**after.get("same", {}), **{a: b for a, b in given["same"].items() if a not in after.get("same", {})}}
    if given.get("name") and not after.get("name"):
        after["name"] = given["name"]
    if "undated" in after:  # what the backup had reached before it was dated is not dated as of today
        there = alone(given)
        after["undated"] = list(dict.fromkeys([*after["undated"], *(n for n in (f"tokens_{t}" for t in rules.reached("tokens", there["tokens_written"])) if n not in there["reached"])]))
    if len(others) >= MOST_PARTS or len(after["events"]) > MOST_EVENTS:
        raise NotABackup("the record would be larger than one that can be saved again")
    return after


def _together(one: Mapping, other: Mapping) -> dict:
    """Two copies of one part: of every count the larger, of every moment the earlier, of every list all."""
    made = copy.deepcopy(dict(one))
    made["since"] = min(one["since"], other["since"])
    made["tokens_written"] = max(one["tokens_written"], other["tokens_written"])
    made["machines"] = {k: sorted({*one["machines"].get(k, ()), *other["machines"].get(k, ())}) for k in {**one["machines"], **other["machines"]}}
    made["models"] = list(dict.fromkeys([*one["models"], *other["models"]]))
    for field in ("badges", "reached"):
        made[field] = {b: min(p[field][b] for p in (one, other) if b in p[field]) for b in {**one[field], **other[field]}}
    events = {json.dumps(e, sort_keys=True): e for e in (*one["events"], *other["events"])}
    made["events"] = sorted(events.values(), key=lambda e: e["at"])
    made["sizes"] = {m: max(p["sizes"].get(m, 0) for p in (one, other)) for m in {**one["sizes"], **other["sizes"]}}
    made["computers"] = {k: {**one["computers"].get(k, {}), **other["computers"].get(k, {})} for k in {**one["computers"], **other["computers"]}}
    made["months"] = {}
    for month in {**one["months"], **other["months"]}:
        a, b = (p["months"].get(month, {"answers": 0, "work": {}}) for p in (one, other))
        made["months"][month] = {"answers": max(a["answers"], b["answers"]),
                                 "work": {k: max(a["work"].get(k, 0), b["work"].get(k, 0)) for k in {**a["work"], **b["work"]}}}
    return made


def counted(record: Mapping) -> dict:
    """What it all comes to: the parts of the record that a backup can add to, for telling whether one adds anything."""
    one = whole(record)
    return {k: one.get(k) for k in ("since", "tokens_written", "machines", "models", "badges", "months")}


def earned(record: Mapping, now: float) -> dict:
    """What all parts together have reached, written down as of now where it is not yet: the badge for a million tokens
    that no part has by itself, and when each milestone of tokens was reached. Those reached before that was kept are not
    dated."""
    one = whole(record)
    after = dict(record)
    if one["tokens_written"] >= rules.MILLION and "million" not in one["badges"]:
        after |= {"badges": {**record["badges"], "million": now}, "events": [*record["events"], {"at": now, "code": "badge", "badge": "million"}]}
    names = [f"tokens_{n}" for n in rules.reached("tokens", one["tokens_written"])]
    if "undated" not in record:
        after["undated"] = names
    new = {name: now for name in names if name not in one.get("reached", {}) and name not in after["undated"]}
    if new or "reached" not in record:
        after["reached"] = {**record.get("reached", {}), **new}
    return after


def alone(given: Mapping) -> dict:
    """A checked backup read as one record, for saying what is in it."""
    first, *others = given["parts"]
    return whole({**first, "version": rules.VERSION, "name": given["name"], "others": {p["origin"]: p for p in others}, "same": given["same"]})


def known_here(record: Mapping, names: Iterable[str], key_of: Callable[[str, str], str]) -> dict[str, str]:
    """Which machines of the parts put back are machines of this pool: ``names``, those in it now; ``key_of``: a name's
    code by a salt."""
    found = dict(record.get("same", {}))
    for part in record.get("others", {}).values():
        there = {*part["machines"], *(k for m in part["months"].values() for k in m["work"])}
        for name in names:
            if (theirs := key_of(part["salt"], name)) in there:
                found[theirs] = key_of(record["salt"], name)
    return found


# --- read as one

def whole(record: Mapping) -> dict:
    """The record with the parts put back added up, in the shape of one that was always here."""
    others = list(record.get("others", {}).values())
    if not others:
        return dict(record)
    parts = [own_part(record), *others]
    one = _one_machine(record)
    made = {k: v for k, v in record.items() if k not in ("others", "same")}
    made["since"] = min(p["since"] for p in parts)
    made["tokens_written"] = sum(p["tokens_written"] for p in parts)
    made["models"] = list(dict.fromkeys(m for p in sorted(parts, key=lambda p: p["since"]) for m in p["models"]))
    for field in ("badges", "reached"):
        made[field] = {b: min(p[field][b] for p in parts if b in p[field]) for p in parts for b in p[field]}
    made["sizes"] = {m: max(p["sizes"].get(m, 0) for p in parts) for p in parts for m in p["sizes"]}
    made["months"] = {}
    for part in parts:
        for month, said in part["months"].items():
            to = made["months"].setdefault(month, {"answers": 0, "work": {}})
            to["answers"] += said["answers"]
            for key, n in said["work"].items():
                to["work"][one(key)] = to["work"].get(one(key), 0) + n
    # Its machines, each once: what this machine says of one of its own is what holds.
    machines: dict[str, set] = {}
    computers: dict[str, dict] = {}
    for part in (*others, parts[0]):
        for key, kinds in part["machines"].items():
            machines.setdefault(one(key), set()).update(kinds)
            said, before = part["computers"].get(key, {}), computers.get(one(key), {})
            at = min((c["at"] for c in (before, said) if "at" in c), default=None)
            now = {**before, **said} if part is not parts[0] else {**{k: v for k, v in before.items() if k != "left"}, **said}
            computers[one(key)] = {**now, **({} if at is None else {"at": at})}
    order = sorted(machines, key=lambda k: computers[k].get("at", 0.0))
    made["machines"], made["computers"] = {k: sorted(machines[k]) for k in order}, {k: computers[k] for k in order}
    made["events"] = _events(parts, made)
    return made


def _one_machine(record: Mapping) -> Callable[[str], str]:
    """The code each machine goes by: this record's own where it has one, whichever way round ``same`` was found."""
    goes_by: dict[str, str] = {}

    def one(key: str) -> str:
        while goes_by.get(key, key) != key:
            key = goes_by[key]
        return key

    own = {*record["machines"], *(k for m in record.get("months", {}).values() for k in m["work"])}
    for pair in record.get("same", {}).items():
        first, other = sorted(map(one, pair), key=lambda k: (k not in own, k))
        goes_by[other] = first
    return one


def _events(parts: list, made: Mapping) -> list[dict]:
    """The timeline of all of them: installed once, each machine come once, each model and badge by its first."""
    found = [{"at": made["since"], "code": "installed"}]
    found += [{"at": said["at"], "code": "machine_joined", "kind": rules.kind_of(made["machines"][key])}
              for key, said in made["computers"].items() if "at" in said]
    once = set()
    for event in sorted((e for p in parts for e in p["events"]), key=lambda e: e["at"]):
        what = {"model_first": ("model", event.get("model")), "badge": ("badge", event.get("badge"))}.get(event["code"])
        if event["code"] in ("installed", "machine_joined") or what in once:
            continue
        if what:
            once.add(what)
        found.append(event)
    return sorted(found, key=lambda e: e["at"])


# --- a file someone gives

def checked(raw: bytes, now: float, month: str) -> dict:
    """The backup in a file, or ``NotABackup``. ``month``: the latest there may be anything of."""
    if len(raw) > MOST_BYTES:
        raise NotABackup("the file is too large to be a backup of a record")
    try:
        said = json.loads(raw.decode("utf-8"), object_pairs_hook=_once_each, parse_constant=_no_number)
    except NotABackup:
        raise
    except (ValueError, RecursionError):
        raise NotABackup("the file is not a backup of a record") from None
    if not isinstance(said, dict) or said.get("format") != FORMAT:
        raise NotABackup("the file is not a backup of a record")
    if type(said.get("version")) is not int or said["version"] != VERSION:
        raise NotABackup("the backup is of another version of Fjotur than this one can read: update Fjotur here first")
    look = _Look(now + A_DAY, month)
    look.fields(said, {"format", "version", "at", "parts", "same", "name"})
    look.moment(said["at"])
    if said["name"] is not None:
        from .members import shown_name

        if not isinstance(said["name"], str) or not said["name"] or shown_name_of(shown_name, said["name"]) != said["name"]:
            raise NotABackup("the pool's name in it is not one a pool may have")
    look.true(isinstance(said["parts"], list) and 1 <= len(said["parts"]) <= MOST_PARTS, "parts")
    for part in said["parts"]:
        look.part(part)
    look.true(len({p["origin"] for p in said["parts"]}) == len(said["parts"]), "parts")
    look.true(isinstance(said["same"], dict) and len(said["same"]) <= MOST_PARTS * MOST_MACHINES, "same")
    for one, other in said["same"].items():
        look.key(one)
        look.key(other)
    return said


def shown_name_of(shown_name, text: str) -> str | None:
    try:
        return shown_name(text)
    except ValueError:
        return None


def _once_each(pairs):
    found = dict(pairs)
    if len(found) != len(pairs):
        raise NotABackup("something is said twice in the file")
    return found


def _no_number(_):
    raise NotABackup("a number in the file is none")


class _Look:
    """Each thing a part may hold, and nothing else."""

    def __init__(self, latest: float, month: str) -> None:
        self.latest, self.month = latest, month

    def true(self, so: bool, what: str) -> None:
        if not so:
            raise NotABackup(f"the backup is damaged, or was changed: {what}")

    def fields(self, said, must: set, may: set = frozenset()) -> None:
        self.true(isinstance(said, dict) and must <= set(said) <= must | set(may), "a part of it is missing, or not known")

    def count(self, n) -> None:
        self.true(type(n) is int and 0 <= n <= MOST, "a count")

    def moment(self, at) -> None:
        self.true(type(at) in (int, float) and 0 <= at <= self.latest, "a date")

    def in_a_month(self, month) -> None:
        self.true(isinstance(month, str) and _MONTH.fullmatch(month) is not None and month <= self.month, "a month")

    def key(self, key) -> None:
        self.true(isinstance(key, str) and _KEY.fullmatch(key) is not None, "a machine")

    def model(self, name) -> None:
        self.true(isinstance(name, str) and 0 < len(name) <= 200 and name.isprintable(), "a model")

    def many(self, said, kind: type, most: int, what: str) -> None:
        self.true(isinstance(said, kind) and len(said) <= most, what)

    def part(self, part) -> None:
        self.fields(part, set(COUNTED))
        self.true(isinstance(part["origin"], str) and _ORIGIN.fullmatch(part["origin"]) is not None, "origin")
        self.true(isinstance(part["salt"], str) and _SALT.fullmatch(part["salt"]) is not None, "salt")
        self.moment(part["since"])
        self.count(part["tokens_written"])
        self.many(part["machines"], dict, MOST_MACHINES, "machines")
        for key, kinds in part["machines"].items():
            self.key(key)
            self.true(isinstance(kinds, list) and 0 < len(kinds) <= len(rules.KINDS) and all(k in rules.KINDS for k in kinds), "a machine's kind")
        self.many(part["models"], list, MOST_MODELS, "models")
        self.many(part["sizes"], dict, MOST_MODELS, "sizes")
        for model in (*part["models"], *part["sizes"]):
            self.model(model)
        for size in part["sizes"].values():
            self.true(type(size) is int and 0 <= size <= 10**15, "a size")
        self.many(part["badges"], dict, len(rules.BADGES), "badges")
        for badge, at in part["badges"].items():
            self.true(badge in rules.BADGES, "a badge")
            self.moment(at)
        self.many(part["reached"], dict, 100, "milestones")
        for name, at in part["reached"].items():
            self.true(isinstance(name, str) and _TOKENS.fullmatch(name) is not None, "a milestone")
            self.moment(at)
        self.many(part["computers"], dict, MOST_MACHINES, "machines")
        for key, said in part["computers"].items():
            self.true(key in part["machines"], "a machine")
            self.computer(said)
        self.many(part["months"], dict, MOST_MONTHS, "months")
        for month, said in part["months"].items():
            self.in_a_month(month)
            self.fields(said, {"answers", "work"})
            self.count(said["answers"])
            self.many(said["work"], dict, MOST_MACHINES, "work")
            for key, n in said["work"].items():
                self.key(key)
                self.count(n)
        self.many(part["events"], list, MOST_EVENTS, "events")
        for event in part["events"]:
            self.event(event)

    def computer(self, said) -> None:
        self.fields(said, set(), {"at", "tier_gb", "left", "seen", "joined"})
        if "at" in said:
            self.moment(said["at"])
        self.true(said.get("tier_gb") is None or type(said["tier_gb"]) is int and said["tier_gb"] in rules.TIERS_GB, "a machine's memory")
        self.true(said.get("seen", True) is True, "a machine")
        for field in ("left", "joined"):
            if field in said:
                self.in_a_month(said[field])

    def event(self, event) -> None:
        self.true(isinstance(event, dict) and isinstance(event.get("code"), str) and event["code"] in _EVENTS, "an event")
        must, may = _EVENTS[event["code"]]
        self.fields(event, {"at", "code", *must}, set(may))
        self.moment(event["at"])
        if "kind" in event:
            self.true(event["kind"] in rules.KINDS, "an event's kind")
        if "model" in event:
            self.model(event["model"])
        if "badge" in event:
            self.true(event["badge"] in rules.BADGES, "an event's badge")
        for field, most in (("machines", MOST_MACHINES), ("months", MOST_MONTHS)):
            if field in event:
                self.true(type(event[field]) is int and 0 <= event[field] <= most, "an event")
        if "write_per_s" in event:
            self.true(type(event["write_per_s"]) in (int, float) and 0 <= event["write_per_s"] <= 10**6, "an event's speed")
