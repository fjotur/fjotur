"""While a unit computes, its system is told not to slow it down to save power; once it has been idle a while, no longer.

A program with no window is taken for one that works in the background, and may be put on the small cores or run slower:
on Windows a pool started by Task Scheduler, as an installation's is, read a long prompt at 160 tokens a second where it
had read at 115 (an i7-12700K with 22 layers and a 4070 Ti with 18, the middle of six starts of each, 2026-12-26). It is said only while something is computed, and not on a battery: an idle pool costs its owner nothing.
Whether the unit works at all while its owner is at the machine is the host's to say (``host.owner``), before this.

Each system has its own way to be told (``for_system``); one that has none here is left as it is.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from typing import Protocol

RELEASE_AFTER_S = 30.0  # idle this long before the system may slow it again: two questions close together do not switch it


class PowerSaving(Protocol):
    def forbid(self) -> bool: ...  # this process is not to be slowed; whether the system took it

    def allow(self) -> bool: ...  # as it was before: for the system to decide


class WhileWorking:
    """Tells the system as the unit's work comes and goes. ``look`` is called again and again, with whether it works now."""

    def __init__(self, saving: PowerSaving | None, on_battery: Callable[[], bool | None], clock: Callable[[], float],
                 say: Callable[[str], None] = print) -> None:
        self._saving, self._on_battery, self._clock, self._say = saving, on_battery, clock, say
        self._worked_at: float | None = None
        self.forbidden = False

    def look(self, working: bool) -> None:
        if self._saving is None:
            return
        now = self._clock()
        if working:
            self._worked_at = now
        lately = self._worked_at is not None and now - self._worked_at < RELEASE_AFTER_S
        wanted = lately and not self._on_battery()  # (not known: as plugged in)
        if wanted == self.forbidden:
            return
        try:
            taken = self._saving.forbid() if wanted else self._saving.allow()
        except (OSError, AttributeError) as error:  # (an older system has no such call)
            taken = False
            self._say(f"FULL SPEED: this system cannot be told: {error}")
        if taken:
            self.forbidden = wanted
        else:  # said once, and left as it is: it computes all the same
            self._saving = None


class WindowsPowerSaving:
    """``SetProcessInformation`` with ``ProcessPowerThrottling``: controlled and off, the process is not slowed; not
    controlled, Windows goes by what it sees of the process."""

    THROTTLING, EXECUTION_SPEED = 4, 0x1

    class _State(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    def __init__(self, kernel32=None) -> None:
        self._kernel32 = kernel32 if kernel32 is not None else ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        self._kernel32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]

    def _told(self, control: int) -> bool:
        state = self._State(1, control, 0)
        return bool(self._kernel32.SetProcessInformation(self._kernel32.GetCurrentProcess(), self.THROTTLING, ctypes.byref(state), ctypes.sizeof(state)))

    def forbid(self) -> bool:
        return self._told(self.EXECUTION_SPEED)

    def allow(self) -> bool:
        return self._told(0)


def for_system(system: str) -> PowerSaving | None:
    return WindowsPowerSaving() if system == "Windows" else None
