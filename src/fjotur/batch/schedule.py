"""Running the batches: one scheduler for all of them, keeping the pool busy and no busier (docs/batch.md).

How many pieces are at the front at once is one limit for the whole host, by model: the seats the pool has for it
(the main line's and every helper's) less a few kept for people chatting. Trials go first, then batches in the order
they came. Every piece is sent as batch work with ``behind``: how much of its batch is still to be sent, which is how
the front's rule decides whether a slower machine's share makes the batch end sooner. Which piece goes to which machine
is the front's to decide, not this.

What comes back is sorted (``Outcome``): a result or a refusal is kept in the ledger; a machine yielding or the front
being away (started again, deployed) puts the piece back to wait, which is not a failure; anything else counts toward
giving the piece up. How the entry is reached, what the pool holds, the clock and how threads start are handed in.
"""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from .ledger import DONE, FAILED, Ledger, Work, usage_of
from .shapes import shape_of

RESERVED = 2  # seats of a model left for people chatting: a batch is never what keeps them waiting
LOOK_EVERY_S = 30.0  # how often the scheduler looks again with nothing to wake it
FIRST_BACKOFF_S, MOST_BACKOFF_S = 2.0, 60.0
WINDOW_S = 600.0  # what the pace of a batch is read from
WRITING_S = 60.0  # a machine that wrote a piece of a batch this recently is said to be writing it
FEWEST_FOR_PACE = 5  # pieces done under the same machines before a time left is said


@dataclass(frozen=True)
class Sent:
    """The entry's answer to one piece: 200 and the whole answer (put together from its stream), or 400 and why it was
    refused. ``machines``: who wrote it, where the entry says."""

    status: int
    response: dict
    machines: tuple[str, ...] = ()


class Yielded(Exception):
    """The pool could not finish it: machines were taken back by their owners, or no layout stands (503, or a stream
    that ended ``interrupted``), or the line goes beyond where its content may go (``code`` "outside"). ``held``:
    machine -> why."""

    def __init__(self, why: str, held: Mapping[str, str] | None = None, code: str | None = None) -> None:
        super().__init__(why)
        self.held, self.code = dict(held or {}), code


class Unreached(Exception):
    """The front could not be reached, or went away mid-answer (it started again: a deploy)."""


class Broken(Exception):
    """Anything else the front answered (a 500): counted toward giving the piece up."""


Send = Callable[[dict, int, Callable[[], bool]], Sent]  # (body, behind, stopped) -> Sent, or one of the three above


@dataclass(frozen=True)
class Seats:
    """What the pool has for one model now: ``seats`` (its main line's and its helpers' together; 0 when it is not laid
    out), the machines taken back by their owners (machine -> why), and, when it is not laid out, why not and, where the
    front worked it out, what would make it fit (``missing``: ``lend_more``, unit -> bytes more; ``another_machine``,
    the bytes a machine not in the pool would have to bring)."""

    seats: int
    held: Mapping[str, str] = field(default_factory=dict)
    why_not: str | None = None
    missing: Mapping | None = None


@dataclass
class _Pace:
    """How fast one batch is coming out, under the machines that are writing it now."""

    done: deque = field(default_factory=deque)  # (when, machines) of pieces done since the machines last changed
    machines: frozenset = frozenset()

    def add(self, when: float, machines: tuple[str, ...]) -> None:
        self.machines |= frozenset(machines)
        self.done.append((when, tuple(machines)))
        while self.done and self.done[0][0] < when - WINDOW_S:
            self.done.popleft()

    def changed(self) -> None:
        """The machines writing it are not the same any more: what came before says nothing of what comes."""
        self.done.clear()
        self.machines = frozenset()

    def per_second(self, now: float) -> float | None:
        recent = [when for when, _ in self.done if when >= now - WINDOW_S]
        if len(recent) < FEWEST_FOR_PACE or now - recent[0] <= 0:
            return None
        return len(recent) / max(now - recent[0], 1.0)


class Scheduler:
    def __init__(self, ledger: Ledger, send: Send, seats: Callable[[], Mapping[str, Seats]], *,
                 clock: Callable[[], float] = time.time, start: Callable[[Callable[[], None]], None] | None = None,
                 timer: Callable[[], float] = time.monotonic,
                 jitter: Callable[[], float] = random.random, reserved: int = RESERVED) -> None:
        self._ledger, self._send, self._seats, self._clock, self._jitter = ledger, send, seats, clock, jitter
        self._timer = timer  # how long a piece took: not moved when the system's clock is set
        self._start = start or (lambda run: threading.Thread(target=run, daemon=True).start())
        self._reserved = reserved
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stopped = threading.Event()
        self._running: dict[tuple[str, int], Work] = {}  # pieces at the front now
        self._cancelled: set[str] = set()
        self._paused: dict[str, float] = {}  # model -> when it is tried again, after the pool could not take work
        self._backoff: dict[str, float] = {}
        self._held: dict[str, dict] = {}  # model -> machines taken back, as the front said last
        self._waiting_for: dict[str, dict] = {}  # model -> machines it waits for, when nothing of it can be done
        self._missing: dict[str, Mapping] = {}  # model -> what would make it fit, while it waits for the pool
        self._pace: dict[str, _Pace] = {}
        self._thread: threading.Thread | None = None
        self._forgot_at = float("-inf")

    # -- the loop

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="batches", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stopped.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join()

    def wake(self) -> None:
        """Look again now: a batch was handed in or retried, a piece came back, the pool changed."""
        self._wake.set()

    def _loop(self) -> None:
        while not self._stopped.is_set():
            try:
                wait = self.round()
            except Exception:  # noqa: BLE001 - one bad round (the ledger's disk, a pool file half written) is tried again
                wait = LOOK_EVERY_S
            self._wake.wait(wait)
            self._wake.clear()

    def round(self) -> float:
        """Start what may start now; how long until it is worth looking again."""
        self._ledger.expire_due()
        now, pool = self._clock(), self._seats()
        if now - self._forgot_at >= 3600:  # batches past their keeping are deleted, once an hour
            self._ledger.forget_old()
            self._forgot_at = now
        with self._lock:
            busy: dict[str, int] = {}
            for work in self._running.values():
                busy[work.model] = busy.get(work.model, 0) + 1
            running = set(self._running)
            sent_of: dict[str, int] = {}
            for batch, _ in running:
                sent_of[batch] = sent_of.get(batch, 0) + 1
        started: list[tuple[Work, int]] = []
        with self._lock:
            for model, have in pool.items():
                if have.held:
                    self._held[model] = dict(have.held)  # what the pool says its owners took back, whatever came back
                else:
                    self._held.pop(model, None)
                if have.seats > 0:
                    if self._paused.get(model, 0.0) <= now and model in self._waiting_for and not have.held:
                        self._waiting_for.pop(model, None)  # laid out, nobody's machine held, and its pause is over
                else:  # nothing can take its work: it waits for the machines taken back, or for a layout
                    self._waiting_for[model] = dict(have.held) or {"pool": have.why_not or "the model is not laid out"}
                if have.seats <= 0 and not have.held and have.missing:
                    self._missing[model] = have.missing
                else:
                    self._missing.pop(model, None)
        for model, have in pool.items():
            if have.seats <= 0 or self._paused.get(model, 0.0) > now:
                continue
            room = max(have.seats - self._reserved, 1) - busy.get(model, 0)
            for work in self._ledger.to_do(room, leaving=running, model=model):
                sent_of[work.batch] = sent_of.get(work.batch, 0) + 1
                behind = max(work.left - sent_of[work.batch], 0)  # of its batch, those not at the front yet
                started.append((work, behind))
        served = set(pool)
        for work in self._ledger.to_do(1, leaving=running):  # a batch for a model the pool does not serve: said so
            if work.model not in served:
                with self._lock:
                    self._waiting_for[work.model] = {"pool": "the pool does not serve this model"}
        with self._lock:
            for work, _ in started:
                self._running[(work.batch, work.n)] = work
        for work, behind in started:
            self._start(lambda work=work, behind=behind: self._one(work, behind))
        with self._lock:  # (pieces put a pause in and take one out from threads of their own)
            later = [when - now for when in self._paused.values() if when > now]
        nearest = self._ledger.next_start()
        if nearest is not None:
            later.append(nearest - now)
        return max(0.05, min([LOOK_EVERY_S, *later]))

    # -- one piece

    def _one(self, work: Work, behind: int) -> None:
        shape = shape_of(work.shape)
        try:
            body = shape.body(work.instruction, work.content, work.model, work.settings)
        except Exception as why:  # noqa: BLE001 - a piece whose request cannot be made (one from a file, not JSON)
            self._ledger.commit(work, FAILED, reason=f"its request could not be made: {type(why).__name__}", code="bad_request")
            with self._lock:
                self._running.pop((work.batch, work.n), None)
            self.wake()
            return
        if work.machines is not None:
            body = {**body, "machines": list(work.machines)}  # the front keeps it within them
        try:
            began = self._timer()
            sent = self._send(body, behind, lambda: work.batch in self._cancelled or self._stopped.is_set())
        except Yielded as why:
            self._ledger.yielded(work.batch)
            if why.code == "outside":  # no line within where it may go: it waits for one, said so, and is never sent wider
                self._back_off(work, waiting={"destination": str(why)})
            else:
                self._back_off(work, held=why.held or dict((self._seats().get(work.model) or Seats(0)).held) or {"pool": str(why)})
        except Unreached as why:
            self._ledger.yielded(work.batch)
            self._back_off(work, unreached=str(why))
        except Broken as why:
            self._ledger.strike(work, str(why))
        except Exception as why:  # noqa: BLE001 - what the sending raised that it should not have: counted, not final
            self._ledger.strike(work, f"sending it failed: {type(why).__name__}")
        else:
            outcome, value, code, reason = shape.result(sent.status, sent.response)
            thinking = ((sent.response.get("choices") or [{}])[0].get("message") or {}).get("reasoning_content")
            usage = usage_of(sent.response, self._timer() - began) if sent.status == 200 else None
            if self._ledger.commit(work, outcome, value, reason, thinking, sent.machines, code, usage) and outcome in (DONE, FAILED):
                self._went(work, sent.machines)
        finally:
            with self._lock:
                self._running.pop((work.batch, work.n), None)
            self.wake()

    def _went(self, work: Work, machines: tuple[str, ...]) -> None:
        """A piece came back from the pool: whatever held it up is over."""
        with self._lock:
            self._backoff.pop(work.model, None)
            self._paused.pop(work.model, None)
            self._waiting_for.pop(work.model, None)
            pace = self._pace.setdefault(work.batch, _Pace())
            if machines and pace.machines and not set(machines) <= pace.machines and len(pace.done) >= FEWEST_FOR_PACE:
                pace.changed()  # a machine began writing it that was not before: the pace is read anew
            pace.add(self._clock(), machines)

    def _back_off(self, work: Work, held: Mapping[str, str] | None = None, unreached: str | None = None,
                  waiting: Mapping[str, str] | None = None) -> None:
        model = work.model
        with self._lock:
            wait = min(self._backoff.get(model, FIRST_BACKOFF_S / 2) * 2, MOST_BACKOFF_S)
            self._backoff[model] = wait
            self._paused[model] = self._clock() + wait * (0.75 + 0.5 * self._jitter())
            if waiting and not any(w.model == model for key, w in self._running.items() if key != (work.batch, work.n)):
                self._waiting_for[model] = dict(waiting)
            if unreached and not any(w.model == model for key, w in self._running.items() if key != (work.batch, work.n)):
                # Nothing of it is being written, and the front cannot be reached (it is starting again): it waits.
                self._waiting_for[model] = {"front": "the pool's front cannot be reached now; it may be starting again"}
            if held:
                self._held[model] = dict(held)
                if not any(w.model == model for key, w in self._running.items() if key != (work.batch, work.n)):
                    self._waiting_for[model] = dict(held)  # nothing of it is being written: it waits for these
                for pace in self._pace.values():
                    pace.changed()

    # -- the caller's

    def cancel(self, caller: str, batch: str) -> None:
        """Cancel a batch: nothing more is sent, and what is at the front is stopped (the front stops a job whose caller
        goes away). Results that come back after are not kept (the ledger's ``commit``)."""
        from .ledger import CANCELLED

        self._ledger.end(caller, batch, CANCELLED)
        with self._lock:
            self._cancelled.add(batch)
        self.wake()

    def progress(self, caller: str, batch: str) -> dict:
        """The ledger's account of a batch, and what is happening to it now: what is at the front, machines taken back,
        what it waits for, how fast it comes out, how long is left."""
        about = self._ledger.about(caller, batch)
        now = self._clock()
        with self._lock:
            running = sum(1 for (b, _) in self._running if b == batch)
            held = dict(self._held.get(about["model"], {}))
            waiting = dict(self._waiting_for.get(about["model"], {}))
            missing = self._missing.get(about["model"])
            pace = self._pace.get(batch)
            rate = pace.per_second(now) if pace else None
            taken = set(held)
            machines = sorted({m for when, ms in (pace.done if pace else ()) if when >= now - WRITING_S for m in ms
                               if m.split(".")[0] not in taken})  # a machine taken back is not writing it, whatever it wrote
        counts = dict(about["counts"])
        counts["running"] = running
        left = counts["waiting"]
        if about["state"] != "open":
            state = about["state"]
        elif about["ended_at"] is not None:
            state = "done"
        elif about["start_at"] > now:
            state = "scheduled"
        elif waiting and running == 0:
            state = "waiting_for"
        else:
            state = "running"
        out = {**about, "kind": "ask", "state": state, "counts": counts, "held": held, "machines": machines,
               "rate_per_minute": None if rate is None else round(rate * 60, 2)}
        if waiting and state == "waiting_for":
            out["waiting_for"] = waiting
            if "pool" in waiting and missing:
                out["missing"] = {"lend_more": dict(missing.get("lend_more") or {}), "units": dict(missing.get("units") or {}),
                                  "another_machine": missing.get("another_machine")}
        if state == "running" and rate:
            out["eta_s"] = round(left / rate)
        return out
