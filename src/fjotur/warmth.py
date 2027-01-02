"""Whether a model's devices hold it now: loaded when it is asked for, given up when no one has asked for a while.

A pool lays its model out as before, and each device is told its rows as before, through a ``Kept`` that stands in
for the device. While the model is cold the rows are only kept, not sent, so nothing is loaded; the first request
sends every device its rows at once and waits until they are loaded; once no request has come for ``idle_after``
seconds, each device is sent no rows and lets the model go, and its rows are kept for the next request. Only
requests count: the pool's own looks, measurements and checks do not keep a model warm.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Collection, Iterable, Sequence

COLD, WARMING, WARM = "cold", "warming", "warm"
AHEAD_AGAIN_S = 60.0  # the least between two loadings no request came of, where the idle time is shorter
IDLE_AFTER_S = 900.0  # how long a model stays loaded after its last request (an owner may set it; 0: let go at once)


class Kept:
    """A device as the pool sees it: the rows the layout gives it are kept here, and sent while the model is warm."""

    def __init__(self, agent, warmth: "Warmth"):
        self._agent, self._warmth = agent, warmth
        self._rows: tuple = tuple(getattr(agent, "table", ()) or ())  # what the layout gives it
        self._sent: tuple = self._rows  # what it was last sent

    def __getattr__(self, name):  # everything else is the device's own
        return getattr(self._agent, name)

    @property
    def agent(self):
        return self._agent

    @property
    def table(self) -> tuple:
        return self._rows

    def assign(self, rows: Sequence) -> None:
        self._rows = tuple(rows)
        if not self._rows or self._warmth.state == WARM:  # rows given up are given up at once
            self.send()

    def send(self) -> None:
        if self._sent != self._rows:
            self._agent.assign(self._rows)
            self._sent = self._rows

    def let_go(self) -> None:
        """No rows sent, the rows kept for the next request."""
        if self._sent:
            self._agent.assign(())
            self._sent = ()

    @property
    def holds(self) -> bool:
        return bool(self._sent)


class Warmth:
    """One model's state over its devices: ``cold``, ``warming`` or ``warm``, and when it was last asked for.

    ``changed`` is called whenever the state, or a device's progress while warming, has changed: whoever shows it
    says so at once. Loading a small model takes less than the pool's usual interval between saying where it stands,
    and a page that waited for that would never see it warming."""

    def __init__(self, idle_after: float = IDLE_AFTER_S, clock: Callable[[], float] = time.monotonic,
                 say: Callable[[str], None] = lambda line: None, name: str = "", changed: Callable[[], None] = lambda: None):
        self.idle_after, self.clock, self.say, self.name, self.changed = idle_after, clock, say, name, changed
        self.state = COLD
        self.since = clock()
        self.last_asked: float | None = None
        self.took: dict[str, float] = {}  # each device's loading, the last time the model was made warm
        self.progress: dict[str, dict] = {}  # while warming: each device's bytes in memory of how many (None: it does not say)
        self._began: float | None = None
        self._turning = threading.Lock()
        self._ahead: float | None = None  # when it was last loaded before anyone asked, with no request since
        self._ahead_lock = threading.Lock()
        self._telling = threading.Lock()
        self._tell_again = False  # something changed since whoever tells last began
        self._teller: threading.Thread | None = None

    def kept(self, agent) -> Kept:
        return agent if isinstance(agent, Kept) else Kept(agent, self)

    def asked(self, devices: Iterable[Kept], needed: Collection[str] | None = None) -> None:
        """A request has come: the model is made warm first. Every device is sent its rows at once; the request waits
        for those it is written on (``needed``, by name: the main line and whatever guesses for it; all of them if not
        said). The others (helpers) go on loading after it is warm: a request that waited for a slower helper waited
        for nothing it needed, and a job given to a helper that has not loaded yet is put back on the main line."""
        self.last_asked, self._ahead = self.clock(), None
        self._warm(devices, needed)

    def ahead(self, devices: Iterable[Kept], needed: Collection[str] | None = None) -> bool:
        """Someone is about to ask: a cold model starts loading, on a thread of its own, and this returns at once with
        whether it does. It is no request: loaded so, the model is let go after ``idle_after`` seconds like any
        other, however often this is said meanwhile, and until a request has come it is not loaded so again before
        as long has passed since it was let go (by this clock: nothing a caller says changes it), so that saying it
        over and over does not have the devices load and let go in turn. One that will not load is said, and the
        model stays cold: whoever asks is told then."""
        with self._ahead_lock:
            now = self.clock()
            if self.state != COLD or self.idle_after <= 0:
                return False
            if self._ahead is not None and now - max(self._ahead, self.since) < max(self.idle_after, AHEAD_AGAIN_S):
                return False
            self._ahead = self.last_asked = now

        def load() -> None:
            try:
                self._warm(devices, needed)
            except Exception as error:  # noqa: BLE001 - no one waits for it
                self.say(f"AHEAD {self.name}: not loaded ({error})")

        self.say(f"AHEAD {self.name}: loading before it is asked")
        threading.Thread(target=load, name=f"ahead {self.name}", daemon=True).start()
        return True

    def _warm(self, devices: Iterable[Kept], needed: Collection[str] | None) -> None:
        if self.state == WARM:
            return
        with self._turning:
            if self.state == WARM:
                return
            devices = [d for d in devices if isinstance(d, Kept)]
            began, took = self.clock(), {}
            self.progress = {getattr(d, "name", "?"): {"done": None, "total": None} for d in devices}
            self._began = began
            self._set(WARMING)  # after the devices are listed: whoever is told sees which are loading
            watching = threading.Event()
            watcher = threading.Thread(target=self._watch, args=(devices, watching), daemon=True)
            watcher.start()

            def send(device: Kept) -> None:
                started = self.clock()
                device.send()
                name = getattr(device, "name", "?")
                took[name] = self.clock() - started
                found = self.progress.get(name) or {}
                self.progress[name] = {"done": found.get("total"), "total": found.get("total"), "ready": True}
                self._tell()  # one device being ready is news even while the others load

            waited_for = [d for d in devices if needed is None or getattr(d, "name", "?") in needed]
            later = [d for d in devices if d not in waited_for]
            each = ThreadPoolExecutor(max_workers=max(1, len(devices)))
            try:
                sending = {d: each.submit(send, d) for d in devices}
                for device in waited_for:
                    sending[device].result()  # a device the request needs will not load its rows: raised, the model left cold
            except Exception:
                self._set(COLD)
                raise
            finally:
                watching.set()
                each.shutdown(wait=False)  # the helpers' loads go on by themselves
            self._set(WARM)
            self.took = took
            each_took = ", ".join(f"{name} {seconds:.1f} s" for name, seconds in sorted(took.items(), key=lambda kv: -kv[1]))
            self.say(f"WARM {self.name} in {self.clock() - began:.1f} s ({each_took})"
                     + (f"; {', '.join(sorted(getattr(d, 'name', '?') for d in later if getattr(d, 'name', '?') not in took))} "
                        "still loading, not waited for" if any(getattr(d, "name", "?") not in took for d in later) else ""))
            for device in later:
                sending[device].add_done_callback(lambda done, name=getattr(device, "name", "?"): self._helper_done(name, done, began))

    def _helper_done(self, name: str, done, began: float) -> None:
        """A helper the request did not wait for has loaded, or could not: said, and the model stays warm either way
        (one that could not is no use as a helper, and the line does not need it)."""
        error = done.exception()
        if error is None:
            self.say(f"WARM {self.name}: helper {name} loaded too, {self.clock() - began:.1f} s after the request")
        else:
            self.say(f"WARM {self.name}: helper {name} could not load ({error})")

    WATCH_EVERY = 0.5  # seconds between asking each device how far its loading has come

    def _watch(self, devices: list[Kept], stop: threading.Event) -> None:
        """While warming, ask each device how far it has come, at once and then every ``WATCH_EVERY`` seconds. One
        that cannot say (a version before this, which does not know the request) is not asked again, and its
        progress stays unknown. One that could not be asked this time (no connection free while it loads, an
        answer that came late) is asked again next time: giving it up then left a whole load without a figure."""
        asking = list(devices)
        while asking and not stop.is_set():
            for device in list(asking):
                name = getattr(device, "name", "?")
                if (self.progress.get(name) or {}).get("ready"):
                    asking.remove(device)
                    continue
                try:
                    found = device.loading()
                except (NotImplementedError, AttributeError):  # it does not know the request
                    asking.remove(device)
                    continue
                except Exception as error:  # noqa: BLE001 - its answer, or the way to it
                    if "unknown request" in str(error):  # how a device of a version before this says it
                        asking.remove(device)
                    continue
                if found:
                    now = {"done": int(found["done"]), "total": int(found["total"])}
                    if self.progress.get(name) != now and not (self.progress.get(name) or {}).get("ready"):
                        self.progress[name] = now
                        self._tell()
            stop.wait(self.WATCH_EVERY)

    def eta(self) -> float | None:
        """Seconds left while warming, from how fast each device that says has come so far (the slowest decides)."""
        if self.state != WARMING or self._began is None:
            return None
        spent, left = self.clock() - self._began, []
        for p in self.progress.values():
            if p.get("ready"):
                continue
            if not p.get("total") or not p.get("done") or spent <= 0:
                return None  # one that does not say, or has not started: cannot be told
            left.append((p["total"] - p["done"]) / (p["done"] / spent))
        return round(max(left), 1) if left else 0.0

    def look(self, devices: Iterable[Kept], working: bool) -> bool:
        """At each of the pool's looks: while work is being done the model stays warm; once none has been asked for
        ``idle_after`` seconds, every device lets it go. Returns whether it was let go now."""
        if working:
            self.last_asked = self.clock()
            return False
        devices = [d for d in devices if isinstance(d, Kept)]
        if self.state == COLD:  # cold holds nothing: a device that still has rows from before (a front started again) lets them go
            with self._turning:
                if self.state == COLD:
                    for device in devices:
                        if device.holds:
                            try:
                                device.let_go()
                            except Exception:  # noqa: BLE001 - a device that has gone holds nothing anyway
                                pass
            return False
        if self.state != WARM or self.last_asked is None and self.clock() - self.since < self.idle_after:
            return False
        if self.last_asked is not None and self.clock() - self.last_asked < self.idle_after:
            return False
        with self._turning:
            for device in devices:
                if isinstance(device, Kept):
                    try:
                        device.let_go()
                    except Exception:  # noqa: BLE001 - a device that has gone holds nothing anyway
                        pass
            self._set(COLD)
        self.say(f"COLD {self.name}: no request for {self.idle_after:.0f} s")
        return True

    def _set(self, state: str) -> None:
        self.state, self.since = state, self.clock()
        self._tell()

    def _tell(self) -> None:
        """Whoever shows where it stands is told, on a thread of its own: saying it (writing the pool's status, telling
        the meeting point) took 0.2 s on the pool, and the request that waits for the model, and every device's load,
        waited for it. Changes that come while it is being told are told once more after, the latest only."""
        with self._telling:
            self._tell_again = True
            if self._teller is not None:
                return
            self._teller = threading.Thread(target=self._telling_loop, name=f"telling {self.name}", daemon=True)
            self._teller.start()

    def _telling_loop(self) -> None:
        while True:
            with self._telling:
                if not self._tell_again:
                    self._teller = None
                    return
                self._tell_again = False
            try:
                self.changed()
            except Exception as error:  # noqa: BLE001 - showing where it stands must not stop the loading itself
                self.say(f"{self.name}: could not say how far loading has come ({error})")

    def told(self, within: float = 5.0) -> bool:
        """Wait until every change so far has been told (for tests, and for whoever must see the latest)."""
        ends = time.monotonic() + within
        while time.monotonic() < ends:
            with self._telling:
                if self._teller is None and not self._tell_again:
                    return True
            time.sleep(0.005)
        return False

    def said(self) -> dict:
        """For the pool's page: the state, since when, and when a warm model will be let go."""
        cold_at = None
        if self.state == WARM:
            cold_at = time.time() + max(0.0, self.idle_after - (self.clock() - (self.last_asked or self.since)))
        # ``ready``: that device has its rows; its sizes may still be unknown (it never said them), which is not "not ready".
        warming = {"devices": {name: {"done": p.get("done"), "total": p.get("total"), "ready": bool(p.get("ready"))}
                               for name, p in self.progress.items()},
                   "eta_s": self.eta()} if self.state == WARMING else {}
        return {"state": self.state, "idle_after_s": self.idle_after, **({"cold_at": round(cold_at, 1)} if cold_at else {}), **warming}
