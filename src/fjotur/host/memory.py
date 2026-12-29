"""How much of this machine's memory is lent now, and who gives way when the owner needs it back.

What is lent follows what is free: command jobs here start only into the room left once the owner's share
(``keep_free``) and the model units' shares are set aside, and the models' shares stay set aside while they are
stopped (stepped aside, or held for the owner), so jobs never fill a model's place and the model can always come back.
Of a running model's share, what it holds already is missing from what the system says is available; the rest is still
counted there (its mapped weights, on macOS and Linux, and what it has yet to take), and is set aside.

A model smaller than what is lent will not take all of it. Whether memory is short, and whether a model that stepped
aside may come back, goes by what the models can need (``needs``): their files and ``FOR_ANSWERS``, never more than is
lent. Command jobs are still told only of the room beside the whole of what is lent. Should a model take more than that
after all, what it takes is gone from what is available, and is seen there.

When memory runs short, in this order: new command jobs stop being taken at once; if it lasts, either the newest command
job here is stopped (it goes back in the line, maybe to another machine) or the model units step aside (the front places
the model on the other machines), as ``short_of_memory`` says, and the other after that if it still lasts. Each stop is
waited for until the job's processes are gone, and memory is looked at again before the next. When the system itself
says memory is critical, everything lent goes at once. A model that stepped aside stays out at least ``OUT_S`` and comes
back once there has been room for it for ``BACK_S``. Where the owner keeps less for themselves meanwhile, that is their
word to try again: it comes back as soon as it fits beside what they keep now, as it would had the host been started
again, and once only; should it have to go again, the usual waits hold. Their word gives a container's or a service's
memory limit no more room: under one, its usual margin is asked for all the same.

A model unit held outside its hours (``hours``) is not lent then, and its share is not set aside: command jobs may take
it. When its hours begin it waits, its share still not set aside (a job running then is not stopped for it), until
there has been room for its share for ``BACK_S``.

The host tells the job processes over their standard input, one JSON line every look: the room, whether to take new
jobs, and a stop to make, by its id until they answer ``MEMORY STOPPED <id> <attempt|none>``. Only the host decides.
"""

from __future__ import annotations

import datetime
import json
import time
from collections.abc import Callable

from .plan import keep_free_default

GIB = 2**30
LOW_FOR_S = 6.0  # short this long before anything running is stopped: a moment's peak only stops new jobs
SETTLE_S = 30.0  # the longest a stop is waited for; then memory is looked at again
AFTER_STOP_S = 20.0  # short again this long after a stop has settled before the next one (WSL gives memory back slowly)
TAKE_AGAIN_S = 30.0  # room this long before new jobs are taken again
FOR_ANSWERS = GIB  # beside a model's file: what it remembers of the conversations it answers
OUT_S = 600.0  # a model that stepped aside stays out this long: each hand-over pauses the model about a minute
FULL_SOON_S = 5.0  # a limit that would be full this soon, at the rate something else fills it, is not waited on
BACK_S = 120.0  # and comes back once there has been room for it this long
ASKED_ROOM = GIB // 4  # what is to be left beside it for a model to come back at its owner's word
BUSY_S = 60.0  # a model unit that worked this recently is answering


def margin_bytes(total: int) -> int:
    """Room left free beyond the owner's share before a job is taken or a model comes back: a twentieth, at least 2 GiB."""
    return max(2 * GIB, total // 20)


def limit_margin_bytes(limit: int) -> int:
    """The same of a container's or a service's memory limit: a twentieth, with no least amount (two GiB of a small
    limit could never be left free, and what stepped aside would never come back)."""
    return limit // 20


def least_left_bytes(limit: int) -> tuple[int, int]:
    """What is to be left under such a limit whatever is promised: with less than the first the units step aside as
    where memory is short, with less than the second at two looks running, without waiting longer. A loaded model's
    share is all taken, so what is promised says nothing of a limit filling up beside it, and past the limit the system
    ends programs. Both are under the margin, so that what stepped aside does not come back only to go again."""
    return limit // 40, limit // 100


class Lending:
    def __init__(self, reader, models: dict[str, int], jobs: tuple[str, ...], tell: Callable[[str, str], bool],
                 process_of: Callable[[str], int | None] = lambda name: None, *, keep_free_gib: float | None = None, lend_at_most_gib: float | None = None,
                 short_of_memory: str = "by_busy", clock: Callable[[], float] = time.monotonic,
                 say: Callable[[str], None] = print, wall_clock: Callable[[], float] = time.time):
        """``reader``: this system's ``memory_now`` reader. ``models``: the model units lent here (workers' names) and the
        bytes each is lent. ``jobs``: the workers that run command jobs here. ``tell(worker, line)``: a line to a
        worker's standard input. ``process_of(worker)``: the process of a model unit running now, or None.
        ``wall_clock``: the time of day, said with a stop and the numbers it was made on."""
        self.reader, self.models, self.jobs, self.tell, self.process_of = reader, dict(models), tuple(jobs), tell, process_of
        self.keep_free_gib, self.lend_at_most_gib, self.short_of_memory = keep_free_gib, lend_at_most_gib, short_of_memory
        self.clock, self.say, self.wall_clock = clock, say, wall_clock
        self._seen: tuple | None = None  # what the last look read and worked out: (reading, keep, reserved, headroom)
        self.out: dict[str, float] = {}  # model units stepped aside for memory, since when
        self.away: frozenset[str] = frozenset()  # model units outside their hours: not lent, no share set aside
        self.files: dict[str, int] = {}  # model units -> the bytes of the model files they were given; not there: not known
        self.part_time: frozenset[str] = frozenset()  # model units that give hours: away some of every day
        self.opening: dict[str, float | None] = {}  # their hours begun, waiting for room: since when there has been room
        self.take_new, self.why = True, ""
        self.short: dict | None = None  # why memory is short now, as a code with its numbers
        self.reading = None
        self.room_gib: float | None = None  # what command jobs here may take now, beyond what they hold
        self._seq, self._stop_id = 0, 0
        self._stop: dict | None = None  # the stop asked of the job workers until each has answered
        self._answers: dict[str, str] = {}
        self._settling_until: float | None = None
        self._low_since: float | None = None
        self._room_since: float | None = 0.0 - TAKE_AGAIN_S  # taken from the start where there is room
        self._back_since: float | None = None
        self._asked_back = False  # its owner keeps less since the models went: they may come back without the usual waits
        self._worked: dict[str, float] = {}  # model unit -> when it last worked (now, while it works)
        self._working: dict[str, bool] = {}
        self._no_jobs_since: float | None = None  # the job workers said none of theirs runs here
        self._far = False
        # The last look's time, the limit then, what it left beyond what is promised, and that with what the jobs held.
        self._under: tuple[float, int, int, int] | None = None
        self.last: tuple[str, float] | None = None  # what was last done, and when

    # -- settings, changed from the page ---------------------------------------------------------------------------

    def change(self, **values) -> None:
        total = self.reading.total_bytes if self.reading is not None else None
        kept = self.keep_bytes(total) if total is not None else None
        for key, value in values.items():
            setattr(self, key, value)
        now = self.keep_bytes(total) if total is not None else None
        if self.out and kept is not None and now != kept:  # (more again: that word is taken back)
            self._asked_back, self._back_since = now < kept, None

    def set_away(self, names) -> None:
        """The model units outside their hours now. One whose hours have begun waits for room like one that stepped
        aside, and comes back once there has been room for it for ``BACK_S``."""
        names = frozenset(names) & set(self.models)
        opened = self.away - names
        for name in names:
            self.opening.pop(name, None)
        if opened:
            for name in opened:
                self.opening[name] = None
            self._did(f"{', '.join(sorted(opened))} opened: waiting for room", self.clock(), "opened", units=sorted(opened))
        self.away = names

    def keep_bytes(self, total: int) -> int:
        return int((self.keep_free_gib if self.keep_free_gib is not None else keep_free_default(total)) * GIB)

    # -- what the workers say -------------------------------------------------------------------------------------

    def heard(self, worker: str, line: str) -> None:
        words = line.split()
        if worker in self.models and words[:1] == ["WORKING"] and len(words) >= 2:
            working = words[1] != "0"
            if working or self._working.get(worker):
                self._worked[worker] = self.clock()
            self._working[worker] = working
        elif worker in self.jobs and words[:2] == ["MEMORY", "STOPPED"] and len(words) >= 4:
            if self._stop is not None and words[2] == str(self._stop["id"]):
                self._answers[worker] = words[3]

    def busy(self, name: str) -> bool:
        if self._working.get(name):
            return True
        worked = self._worked.get(name)
        return worked is not None and self.clock() - worked < BUSY_S

    # -- each look ------------------------------------------------------------------------------------------------

    def look(self) -> None:
        now = self.clock()
        r = self.reading = self.reader.now()
        keep, margin = self.keep_bytes(r.total_bytes), margin_bytes(r.total_bytes)
        here = [name for name in self.models if name not in self.away and name not in self.opening]
        reserved = sum(self._unclaimed(name, self.needs(name)) for name in here)
        beyond = sum(self._unclaimed(name, self.models[name]) for name in here) - reserved  # lent, and not looked to be needed
        headroom = r.available_bytes - reserved - keep  # what is left once the owner and the models have theirs
        far_short = headroom < -keep // 2  # of the machine and of the limit each by its own size: either is far
        at_limit = filling = False
        limit_lacks = 0  # what the limit's own margin lacks
        if r.limit_left_bytes is not None:  # a second ceiling, with what counts as a margin and as far short by its own size
            left, spare = r.limit_left_bytes - reserved, limit_margin_bytes(r.limit_bytes)
            little, least = least_left_bytes(r.limit_bytes)
            # A unit taking what it was promised changes nothing of ``left``. Command jobs run in the same group and are
            # told what room there is; what they take of it is theirs to take however fast, and each is held to its own
            # amount by its service. So what is left to lower this is something else's.
            others = left + sum(self.reader.holds_with_all_it_started(pid) for pid in map(self.process_of, self.jobs) if pid is not None)
            # Never more than what is left has itself gone down by: processes that share memory each say they hold it, so
            # what the jobs hold goes down as they end though nothing was taken. A limit just changed is no measure of it.
            before, self._under = self._under, (now, r.limit_bytes, left, others)
            taken = 0.0
            if before is not None and now > before[0] and before[1] == r.limit_bytes:
                taken = min(before[2] - left, before[3] - others) / (now - before[0])
            soon = taken > 0 and r.limit_left_bytes < taken * FULL_SOON_S
            filling = r.limit_left_bytes < little or soon
            far_short = far_short or soon or r.limit_left_bytes < least or left < -r.limit_bytes // 10  # (as half of a fifth is, of a machine)
            at_limit = filling or left < headroom
            spared = min(headroom - margin, left - spare)  # room enough only where both have theirs
            limit_lacks = max(0, spare - left)
            if at_limit:
                headroom = left
            margin = headroom - spared
        self._seen = (r, keep, reserved, headroom)
        commit = r.commit_left_bytes
        low = (headroom < 0 or filling or r.pressure in ("warn", "critical") or (commit is not None and commit < 2 * GIB))
        self._low_since = (self._low_since or now) if low else None
        # Severe: the system says memory is critical (at once), or far short for two looks running.
        far = far_short or (commit is not None and commit < GIB // 2)
        severe = r.pressure == "critical" or (far and self._far)
        self._far = far

        if low:
            self._room_since = None
            self.take_new = False
            self.why, self.short = self._why(r, headroom, at_limit)
        elif headroom >= margin:
            self._room_since = self._room_since if self._room_since is not None else now
            if now - self._room_since >= TAKE_AGAIN_S:
                self.take_new, self.why, self.short = True, "", None
        if not low:
            self._no_jobs_since = None
            self.short = None  # says what is short now; taking jobs again still waits for room to last
        if self.out and self._asked_back and (self.short or {}).get("code", "below_keep") in ("below_keep", "limit"):
            # Its owner keeps less, and it is not back: what that still waits for, the little it is to have to spare as well.
            lacks = min(margin, ASKED_ROOM) - headroom
            if limit_lacks > 0:  # (which keeping still less does nothing for)
                self.short = {"code": "limit", "short_gib": max(0.1, round(limit_lacks / GIB, 1)), "limit_gib": round(r.limit_bytes / GIB, 1)}
            else:
                self.short = {"code": "below_keep", "short_gib": max(0.1, round(lacks / GIB, 1))} if lacks > 0 else None

        self._settle(now)
        if low and self._settling_until is None and self._stop is None:
            if severe:
                self._give_all(now)
            elif now - self._low_since >= LOW_FOR_S:
                self._give_one(now)
        self._maybe_back(now, low or (self._asked_back and limit_lacks > 0), headroom, margin)
        self._maybe_open(now, low, headroom, margin)
        # A model waiting for room as its hours begin stops no job, and no new one takes its room meanwhile.
        self._tell_jobs(r, headroom - beyond - sum(self.models[name] for name in self.opening), margin, reserved)

    def needs(self, name: str) -> int:
        """The most a model unit is looked to need: what it is lent, or less where the models it was given are smaller."""
        files = self.files.get(name)
        return self.models[name] if files is None else min(self.models[name], files + FOR_ANSWERS)

    def _unclaimed(self, name: str, lent: int) -> int:
        """What of a model unit's share the system still counts as available: all of it while it is stopped."""
        pid = None if name in self.out else self.process_of(name)
        holds = self.reader.holds(pid) if pid is not None else None
        return lent if holds is None else max(0, lent - holds)

    def _running(self) -> list[str]:
        return [m for m in self.models if m not in self.out and m not in self.away and m not in self.opening
                and self.process_of(m) is not None]

    def _why(self, r, headroom: int, at_limit: bool) -> tuple[str, dict]:
        """Why memory is short: for the log, and as a code with its numbers for the page to say in its own words."""
        if r.pressure in ("warn", "critical"):
            return f"the system says memory is {r.pressure}", {"code": "pressure", "level": r.pressure}
        if r.commit_left_bytes is not None and r.commit_left_bytes < 2 * GIB:
            left = round(r.commit_left_bytes / GIB, 1)
            return f"{left:.1f} GiB more can be promised to programs", {"code": "commit", "left_gib": left}
        short = round(-headroom / GIB, 1)
        if at_limit:
            limit = round(r.limit_bytes / GIB, 1)
            short = max(short, 0.1)  # (filling up, with nothing more promised: little is short, and soon more)
            return (f"{short:.1f} GiB short under the memory limit Fjotur runs in ({limit:.1f} GiB: its container's or its service's)",
                    {"code": "limit", "short_gib": short, "limit_gib": limit})
        return f"{short:.1f} GiB short of what the owner keeps", {"code": "below_keep", "short_gib": short}

    def _settle(self, now: float) -> None:
        if self._stop is not None:
            if set(self._answers) >= set(self.jobs) or now >= self._stop["until"]:
                stopped = [a for a in self._answers.values() if a != "none"]
                said = self._stop["why"]
                self._stop, self._answers = None, {}
                if not stopped:  # none runs here (a worker that did not answer has no job service to stop one for):
                    self._no_jobs_since = now  # nothing was given back, so the next in the order goes at once
                    self._settling_until = None
                    return
                self._did(f"stopped command job {', '.join(stopped)}: {said}", now, "stopped_jobs", jobs=sorted(stopped))
                self._settling_until = now + AFTER_STOP_S
        if self._settling_until is not None and now >= self._settling_until:
            self._settling_until = None
            if self._low_since is not None:
                self._low_since = now  # looked at afresh: it has to stay short LOW_FOR_S again

    def _order(self) -> list[str]:
        moving = self.short_of_memory == "move_model" or (
            self.short_of_memory == "by_busy" and not any(self.busy(m) for m in self._running()))
        return ["models", "jobs"] if moving else ["jobs", "models"]

    def _give_one(self, now: float) -> None:
        for what in self._order():
            if what == "jobs" and self.jobs and self._no_jobs_since is None:
                self._ask_stop(now, every=False)
                return
            if what == "models":
                staying = self._running()
                if staying:
                    self._step_aside(staying, now)
                    return
        if self.last is None or self.last[0] != "nothing left to give":
            self._did("nothing left to give", now, "nothing_left")

    def _give_all(self, now: float) -> None:
        staying = self._running()
        if staying:
            self._step_aside(staying, now)
        if self.jobs and self._no_jobs_since is None:
            self._ask_stop(now, every=True)
        elif not staying:
            self._settling_until = now + AFTER_STOP_S

    def _ask_stop(self, now: float, every: bool) -> None:
        self._stop_id += 1
        self._stop, self._answers = {"id": self._stop_id, "all": every, "until": now + SETTLE_S, "why": self._why_now()}, {}

    def _why_now(self) -> str:
        """Why memory is short, with when and the numbers it was worked out from: said with a stop, in this host's log
        and in the stopped attempt's record, so that what stopped a job can be told apart afterwards."""
        at = datetime.datetime.fromtimestamp(self.wall_clock()).strftime("%H:%M:%S")
        if self._seen is None:
            return f"{self.why} (at {at})"
        r, keep, reserved, headroom = self._seen
        return (f"{self.why} (at {at}: {r.available_bytes / GIB:.1f} GiB available, {keep / GIB:.1f} kept for the owner, "
                f"{reserved / GIB:.1f} set aside for the model units, {headroom / GIB:.1f} left; "
                + (f"{r.limit_left_bytes / GIB:.1f} left of a limit of {r.limit_bytes / GIB:.1f}; " if r.limit_left_bytes is not None else "")
                + f"the system says "
                f"{r.pressure or 'nothing'} of its pressure)")

    def _step_aside(self, names: list[str], now: float) -> None:
        for name in names:
            self.out[name] = now
        self._back_since, self._asked_back = None, False
        self._settling_until = now + SETTLE_S
        self._did(f"{', '.join(names)} stepped aside: {self.why}", now, "stepped_aside", units=list(names))

    def _maybe_back(self, now: float, low: bool, headroom: int, margin: int) -> None:
        if not self.out:
            return
        # The models' shares are set aside while they are out too, so room here is room for them to come back into.
        asked = self._asked_back
        if low or headroom < (min(margin, ASKED_ROOM) if asked else margin) or (not asked and now - max(self.out.values()) < OUT_S):
            self._back_since = None
            return
        self._back_since = self._back_since if self._back_since is not None else now
        if now - self._back_since >= (LOW_FOR_S if asked else BACK_S):
            names = sorted(self.out)
            self.out.clear()
            self._back_since, self._asked_back = None, False
            self._did(f"{', '.join(names)} came back", now, "came_back", units=names)

    def _maybe_open(self, now: float, low: bool, headroom: int, margin: int) -> None:
        """A model whose hours have begun comes back once there has been room for its share for ``BACK_S``."""
        for name, since in list(self.opening.items()):
            if low or headroom - self.models[name] < margin:
                self.opening[name] = None
            elif since is None:
                self.opening[name] = now
            elif now - since >= BACK_S:
                del self.opening[name]
                self._did(f"{name} came back", now, "came_back", units=[name])

    def _did(self, what: str, now: float, code: str, **detail) -> None:
        self.last = (what, now, {"code": code, **detail})
        self.say(f"MEMORY: {what}")

    def _tell_jobs(self, r, headroom: int, margin: int, reserved: int) -> None:
        self._seq += 1
        lent_now = sum(lent for name, lent in self.models.items() if name not in self.away)
        cap = None if self.lend_at_most_gib is None else self.lend_at_most_gib * GIB - lent_now
        self.room_gib = round(max(0, headroom - margin) / GIB, 1)
        # The most jobs could ever have here, with nothing else running: all of it less what the owner keeps, the
        # shares of the models lent all day and the margin, and no more than the owner lends. A job asking more will
        # never start here; one that fits only outside a model's hours waits for them.
        all_day = sum(lent for name, lent in self.models.items() if name not in self.part_time)
        most = r.total_bytes - self.keep_bytes(r.total_bytes) - all_day - margin_bytes(r.total_bytes)
        if r.limit_bytes is not None:
            most = min(most, r.limit_bytes - all_day - limit_margin_bytes(r.limit_bytes))
        if self.lend_at_most_gib is not None:
            most = min(most, self.lend_at_most_gib * GIB - all_day)
        word = {"seq": self._seq, "room_gib": round(max(0, headroom - margin) / GIB, 3),
                "cap_gib": None if cap is None else round(max(0, cap) / GIB, 3), "most_gib": round(max(0, most) / GIB, 3),
                "take_new": self.take_new, "why": self.why or None}
        if self._stop is not None:
            word["stop"] = {"id": self._stop["id"], "all": self._stop["all"], "why": self._stop["why"]}
        line = json.dumps(word)
        for worker in self.jobs:
            self.tell(worker, line)

    # -- what the host holds, and what it says ------------------------------------------------------------------

    def held(self) -> frozenset[str]:
        """The model units stepped aside for memory, or waiting for room as their hours begin, by their workers' names."""
        return frozenset(self.out) | frozenset(self.opening)

    def status(self) -> dict:
        r = self.reading
        now = self.clock()
        total = r.total_bytes if r else None
        return {"keep_free_gib": self.keep_free_gib, "keep_free_default_gib": round(keep_free_default(total), 2) if total else None,
                "lend_at_most_gib": self.lend_at_most_gib, "short_of_memory": self.short_of_memory,
                "total_gib": round(total / GIB, 2) if total else None,
                "available_gib": round(r.room(0) / GIB, 2) if r else None,
                "limit_gib": round(r.limit_bytes / GIB, 2) if r and r.limit_bytes is not None else None, "pressure": r.pressure if r else None,
                "models_gib": round(sum(self.models.values()) / GIB, 2), "room_gib": self.room_gib,
                "taking_jobs": self.take_new, "short": self.short,
                "stepped_aside": {name: {"for_s": round(now - since), "back_after_s": 0 if self._asked_back else max(0, round(since + OUT_S - now))}
                                  for name, since in self.out.items()},
                "last": {**self.last[2], "ago_s": round(now - self.last[1])} if self.last else None}
