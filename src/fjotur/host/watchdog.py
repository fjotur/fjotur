"""Whether the front on this machine is stuck, so that the host starts it again.

On 2026-11-30 the front's look at the devices hung for 25 minutes: the meeting point and the host were well, the model
was never laid out, and no request could be answered. Starting the front again would have ended it in seconds. A front
that is only slow must not be started again for it, so what counts is narrow:

- its HTTP entry, once it has answered, does not answer ``misses`` times in a row;
- a look at the devices has run longer than ``stuck_with_demand`` while requests were being turned away for want of a
  layout, or longer than ``stuck_alone`` whatever the demand (a look lays a model out and can take minutes; with no
  one waiting it is given longer);
- it is not taking requests ``starting`` seconds after it was started;
- it has not said how it stands for ``silent`` seconds (what it says comes from its own file);
- no look is running, nor was one seen running in the last ``unwatched`` seconds, yet its watch over the devices has
  not gone round for that long: the thread that looks has stopped, or waits outside a look, and the front answers
  but never takes a device again. (A round ends after its look and what follows it, so right after a look of
  minutes the round is minutes old with no look running; that is a watch going on. Any look counts, also one
  another thread began when a job lost a device: a watch that has stopped is seen ``unwatched`` seconds after the
  last of those, so later the oftener devices are lost.)

An idle front, one that holds no model, one laying a model out, and one writing a long answer are none of these. It is
started again at most ``most_an_hour`` times an hour; past that the watchdog says so and leaves it to its owner.
"""

from __future__ import annotations

from typing import Callable


class FrontWatch:
    def __init__(self, probe: Callable[[], bool], alive: Callable[[], tuple[dict | None, float | None] | None], clock: Callable[[], float],
                 say: Callable[[str], None] = print, every: float = 10.0, misses: int = 3, stuck_with_demand: float = 300.0,
                 stuck_alone: float = 1800.0, starting: float = 900.0, silent: float = 60.0, most_an_hour: int = 3,
                 unwatched: float = 120.0):
        self.probe, self.alive, self.clock, self.say = probe, alive, clock, say
        self.every, self.misses, self.stuck_with_demand, self.stuck_alone = every, misses, stuck_with_demand, stuck_alone
        self.starting, self.silent, self.most_an_hour, self.unwatched = starting, silent, most_an_hour, unwatched
        self.restarts: list[float] = []
        self.started()

    def started(self) -> None:
        """The front was (re)started now."""
        self.since, self.answered, self.missed, self.last = self.clock(), False, 0, None
        self.looked: float | None = None  # when it was last seen in a look at the devices
        self._said_spent = False

    def look(self) -> str | None:
        """Why the front should be started again now, or None. Looks only every ``every`` seconds."""
        now = self.clock()
        if self.last is not None and now - self.last < self.every:
            return None
        self.last = now
        why = self._why(now)
        if why is None:
            return None
        self.restarts = [t for t in self.restarts if now - t < 3600]
        if len(self.restarts) >= self.most_an_hour:
            if not self._said_spent:
                self._said_spent = True
                self.say(f"WATCHDOG: the front would be started again ({why}), but it was {len(self.restarts)} times in the last "
                         "hour already: left as it is for its owner to look at")
            return None
        self.restarts.append(now)
        return why

    def _why(self, now: float) -> str | None:
        up = now - self.since
        read = self.alive()
        if read is None or read[0] is None or read[1] > self.silent:
            return f"it has not said how it stands for over {self.silent:.0f} s" if up > self.silent else None
        state, _ = read
        looking = float(state.get("looking_for_s", 0.0))
        if looking > self.stuck_alone:
            return f"a look at the devices has run {looking:.0f} s"
        if looking > self.stuck_with_demand and state.get("unserved_recently", 0):
            return f"a look at the devices has run {looking:.0f} s while requests were turned away"
        if looking:
            self.looked = now
        # A round of the watch ends after its look and what follows that, so a look of minutes leaves a round minutes
        # old with no look running: the watch is given its time from when it was last seen looking, too.
        watched = state.get("watched_s")
        since_looking = self.unwatched + 1 if self.looked is None else now - self.looked
        if not looking and isinstance(watched, (int, float)) and watched > self.unwatched and since_looking > self.unwatched:
            return f"its watch over the devices has not gone round for {watched:.0f} s"
        if not state.get("ready"):
            return f"it has not taken requests {up:.0f} s after it was started" if up > self.starting else None
        if self.probe():
            self.answered, self.missed = True, 0
            return None
        if not self.answered:  # it says it is ready but has not answered yet: given the time it takes to start
            return f"its HTTP entry has not answered {up:.0f} s after it was started" if up > self.starting else None
        self.missed += 1
        if self.missed >= self.misses:
            return f"its HTTP entry did not answer {self.missed} times in a row"
        return None
