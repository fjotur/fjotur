"""Whether the machine's owner is using it, so that what is lent can step aside.

How long since the owner last touched the keyboard or mouse is asked of the system in a different way on each
(``GetLastInputInfo`` on Windows, the HID idle time on macOS), so each is one ``IdleClock``. On top of it,
``Yielding`` decides, with some hysteresis, whether the lent units should be held now: as soon as the owner is
active, and again only after the owner has been away a while. A pause file the owner can make holds them whatever
the input says.
"""

from __future__ import annotations

import ctypes
import pathlib
import time
from typing import Callable, Protocol

from .plan import COMMANDS  # what a machine lends to command jobs, among its units' names: held by a file, not stopped


class IdleClock(Protocol):
    def seconds(self) -> float | None: ...  # since the owner's last input; None where it cannot be told


class WindowsIdle:
    """``GetLastInputInfo``: only answers in the owner's own session (a task started at logon is in it)."""

    def seconds(self) -> float | None:
        class LastInput(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

        info = LastInput(ctypes.sizeof(LastInput), 0)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
            return None
        now = ctypes.windll.kernel32.GetTickCount() & 0xFFFFFFFF
        return ((now - info.dwTime) & 0xFFFFFFFF) / 1000.0


class MacIdle:
    """The HID system's idle time, read from IOKit in this process: asked every second, it must cost next to nothing
    (``ioreg``, a program of its own, took 21 ms of processor time a call; this takes some microseconds)."""

    def __init__(self, read: Callable[[], int | None] | None = None):
        self.read = read if read is not None else _mac_hid_idle_ns()

    def seconds(self) -> float | None:
        if self.read is None:  # cannot be told here: the units are then held only by the pause file, and the host goes on
            return None
        try:
            found = self.read()
        except OSError:
            return None
        return found / 1e9 if found is not None else None


def _mac_frameworks():
    try:
        return (ctypes.cdll.LoadLibrary("/System/Library/Frameworks/IOKit.framework/IOKit"),
                ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"))
    except OSError:
        return None, None


_UTF8 = 0x08000100


def _mac_hid_idle_ns() -> Callable[[], int | None] | None:
    """A reader of IOHIDSystem's ``HIDIdleTime`` (nanoseconds since the last input), or None where IOKit is not."""
    iokit, cf = _mac_frameworks()
    if iokit is None:
        return None
    vp = ctypes.c_void_p
    iokit.IOServiceMatching.restype, iokit.IOServiceMatching.argtypes = vp, [ctypes.c_char_p]
    iokit.IOServiceGetMatchingService.restype, iokit.IOServiceGetMatchingService.argtypes = ctypes.c_uint32, [ctypes.c_uint32, vp]
    iokit.IORegistryEntryCreateCFProperty.restype = vp
    iokit.IORegistryEntryCreateCFProperty.argtypes = [ctypes.c_uint32, vp, vp, ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype, cf.CFStringCreateWithCString.argtypes = vp, [vp, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFNumberGetValue.restype, cf.CFNumberGetValue.argtypes = ctypes.c_bool, [vp, ctypes.c_int, vp]
    cf.CFGetTypeID.restype, cf.CFGetTypeID.argtypes = ctypes.c_ulong, [vp]
    cf.CFNumberGetTypeID.restype = ctypes.c_ulong
    cf.CFRelease.argtypes = [vp]
    service = iokit.IOServiceGetMatchingService(0, iokit.IOServiceMatching(b"IOHIDSystem"))  # kept for the host's life
    if not service:
        return None
    key = cf.CFStringCreateWithCString(None, b"HIDIdleTime", _UTF8)

    def read() -> int | None:
        found = iokit.IORegistryEntryCreateCFProperty(service, key, None, 0)
        if not found:
            return None
        try:
            value = ctypes.c_int64()
            if cf.CFGetTypeID(found) == cf.CFNumberGetTypeID() and cf.CFNumberGetValue(found, 4, ctypes.byref(value)):  # 4: SInt64
                return value.value
            return None
        finally:
            cf.CFRelease(found)
    return read


def idle_clock_for(system: str) -> IdleClock | None:
    return {"Windows": WindowsIdle, "Darwin": MacIdle}.get(system, lambda: None)()


class Condition(Protocol):
    def now(self) -> str | None: ...  # why the lent units should be held now; None: no reason; raises nothing


class OnBattery:
    code = "on_battery"
    """Holds while the machine runs on its battery. ``power()`` says True (battery), False (plugged in, or no
    battery), None (cannot be told: then it never holds, and that is said once by the host)."""

    def __init__(self, power: Callable[[], bool | None]):
        self.power = power

    def now(self) -> str | None:
        return "this machine runs on its battery" if self.power() else None


class FullScreen:
    code = "full_screen"
    """Holds while something fills the screen (a game, a film, a presentation). ``filled()`` says what (a name),
    True when it cannot say what, False when nothing, None when it cannot be told."""

    def __init__(self, filled: Callable[[], object]):
        self.filled = filled

    def now(self) -> str | None:
        found = self.filled()
        if not found:
            return None
        return f"{found} fills the screen" if isinstance(found, str) else "something fills the screen"


def mac_on_battery(source: Callable[[], str | None] | None = None) -> Callable[[], bool | None]:
    """Whether the machine draws from its battery, by the power source IOKit says provides it now ("Battery Power",
    "AC Power", "UPS Power"), read in this process rather than by ``pmset``."""
    source = source if source is not None else _mac_power_source()

    def power() -> bool | None:
        found = source() if source is not None else None
        return {"Battery Power": True, "AC Power": False, "UPS Power": False}.get(found) if found else None
    return power


def _mac_power_source() -> Callable[[], str | None] | None:
    iokit, cf = _mac_frameworks()
    if iokit is None:
        return None
    vp = ctypes.c_void_p
    iokit.IOPSCopyPowerSourcesInfo.restype = vp
    iokit.IOPSGetProvidingPowerSourceType.restype, iokit.IOPSGetProvidingPowerSourceType.argtypes = vp, [vp]
    cf.CFStringGetCString.restype, cf.CFStringGetCString.argtypes = ctypes.c_bool, [vp, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]
    cf.CFRelease.argtypes = [vp]

    def source() -> str | None:
        info = iokit.IOPSCopyPowerSourcesInfo()
        if not info:
            return None
        try:
            kind = iokit.IOPSGetProvidingPowerSourceType(info)  # not ours to release
            text = ctypes.create_string_buffer(64)
            return text.value.decode() if kind and cf.CFStringGetCString(kind, text, 64, _UTF8) else None
        finally:
            cf.CFRelease(info)
    return source


class Every:
    """A condition asked again only after ``seconds``: what it says lasts minutes (a film, the battery), so asking it
    every second spends the machine for nothing. The answer it last gave stands in between."""

    def __init__(self, condition: Condition, seconds: float, clock: Callable[[], float]):
        self.condition, self.seconds, self.clock = condition, seconds, clock
        self.code = getattr(condition, "code", "condition")
        self._at, self._said = None, None

    def now(self) -> str | None:
        if self._at is None or self.clock() - self._at >= self.seconds:
            self._at, self._said = self.clock(), self.condition.now()
        return self._said


def windows_on_battery() -> bool | None:
    class Status(ctypes.Structure):
        _fields_ = [("ACLineStatus", ctypes.c_ubyte), ("BatteryFlag", ctypes.c_ubyte), ("BatteryLifePercent", ctypes.c_ubyte),
                    ("SystemStatusFlag", ctypes.c_ubyte), ("BatteryLifeTime", ctypes.c_ulong), ("BatteryFullLifeTime", ctypes.c_ulong)]

    status = Status()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return None
    if status.BatteryFlag == 128:  # no battery: a desktop
        return False
    return {0: True, 1: False}.get(status.ACLineStatus)


def linux_on_battery(root: pathlib.Path = pathlib.Path("/sys/class/power_supply")) -> bool | None:
    try:
        supplies = list(root.iterdir())
    except OSError:
        return None
    mains = [s for s in supplies if (s / "type").exists() and (s / "type").read_text().strip() == "Mains"]
    if not mains:
        return False if not any((s / "type").exists() and (s / "type").read_text().strip() == "Battery" for s in supplies) else None
    return not any((s / "online").exists() and (s / "online").read_text().strip() == "1" for s in mains)


def windows_full_screen() -> object:
    """``SHQueryUserNotificationState``: what Windows itself goes by before it shows a notification."""
    state = ctypes.c_int(0)
    if ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state)) != 0:
        return None
    return {2: "an application", 3: "a game", 4: "a presentation"}.get(state.value, False)  # busy, full-screen Direct3D, presentation


def mac_full_screen() -> object:
    """A window of an ordinary application covering a whole display, from the window server's list (which needs no
    permission to give bounds and owners). Where that cannot be asked: None."""
    try:
        cg = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    except OSError:
        return None
    vp, c_long = ctypes.c_void_p, ctypes.c_long
    cg.CGWindowListCopyWindowInfo.restype, cg.CGWindowListCopyWindowInfo.argtypes = vp, [ctypes.c_uint32, ctypes.c_uint32]
    cg.CGGetActiveDisplayList.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]

    class Rect(ctypes.Structure):
        _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double), ("w", ctypes.c_double), ("h", ctypes.c_double)]

    cg.CGDisplayBounds.restype, cg.CGDisplayBounds.argtypes = Rect, [ctypes.c_uint32]
    cg.CGRectMakeWithDictionaryRepresentation.restype = ctypes.c_bool
    cg.CGRectMakeWithDictionaryRepresentation.argtypes = [vp, ctypes.POINTER(Rect)]
    cf.CFArrayGetCount.restype, cf.CFArrayGetCount.argtypes = c_long, [vp]
    cf.CFArrayGetValueAtIndex.restype, cf.CFArrayGetValueAtIndex.argtypes = vp, [vp, c_long]
    cf.CFDictionaryGetValue.restype, cf.CFDictionaryGetValue.argtypes = vp, [vp, vp]
    cf.CFStringCreateWithCString.restype, cf.CFStringCreateWithCString.argtypes = vp, [vp, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFStringGetCString.restype, cf.CFStringGetCString.argtypes = ctypes.c_bool, [vp, ctypes.c_char_p, c_long, ctypes.c_uint32]
    cf.CFNumberGetValue.restype, cf.CFNumberGetValue.argtypes = ctypes.c_bool, [vp, ctypes.c_int, vp]
    cf.CFRelease.argtypes = [vp]
    utf8 = 0x08000100

    def key(text):
        return cf.CFStringCreateWithCString(None, text.encode(), utf8)

    count = ctypes.c_uint32(0)
    ids = (ctypes.c_uint32 * 16)()
    if cg.CGGetActiveDisplayList(16, ids, ctypes.byref(count)) != 0:
        return None
    screens = [cg.CGDisplayBounds(ids[i]) for i in range(count.value)]
    screens = {(r.x, r.y, r.w, r.h) for r in screens}
    windows = cg.CGWindowListCopyWindowInfo(1 | 16, 0)  # on screen only, without the desktop's own
    if not windows:
        return None
    keys = {name: key(name) for name in ("kCGWindowLayer", "kCGWindowBounds", "kCGWindowOwnerName")}
    try:
        for i in range(cf.CFArrayGetCount(windows)):
            window = cf.CFArrayGetValueAtIndex(windows, i)
            layer = ctypes.c_int(-1)
            number = cf.CFDictionaryGetValue(window, keys["kCGWindowLayer"])
            if not number or not cf.CFNumberGetValue(number, 9, ctypes.byref(layer)) or layer.value != 0:  # 9: an int; layer 0: an application's windows
                continue
            rect = Rect()
            bounds = cf.CFDictionaryGetValue(window, keys["kCGWindowBounds"])
            if not bounds or not cg.CGRectMakeWithDictionaryRepresentation(bounds, ctypes.byref(rect)):
                continue
            if (rect.x, rect.y, rect.w, rect.h) in screens:
                owner = cf.CFDictionaryGetValue(window, keys["kCGWindowOwnerName"])
                name = ctypes.create_string_buffer(256)
                if owner and cf.CFStringGetCString(owner, name, 256, utf8) and name.value.decode() not in ("Finder", "Dock", "Window Server"):
                    return name.value.decode()
        return False
    finally:
        for value in keys.values():
            cf.CFRelease(value)
        cf.CFRelease(windows)


SLOW_CONDITIONS_S = 5.0  # how often the battery and a full screen are asked: input is asked every second


def conditions_for(system: str, full_screen: bool, on_battery: bool, clock: Callable[[], float] = time.monotonic,
                   every: float = SLOW_CONDITIONS_S) -> tuple[list[Condition], list[str]]:
    """The conditions this system can tell, of those asked for, and what of them it cannot (said once by the host);
    each asked every ``every`` seconds."""
    found, cannot = [], []
    battery = {"Darwin": mac_on_battery(), "Windows": windows_on_battery, "Linux": linux_on_battery}.get(system)
    screen = {"Darwin": mac_full_screen, "Windows": windows_full_screen}.get(system)
    if on_battery:
        (found.append(Every(OnBattery(battery), every, clock)) if battery else cannot.append(f"whether it runs on its battery cannot be told on {system}"))
    if full_screen:
        (found.append(Every(FullScreen(screen), every, clock)) if screen else cannot.append(f"whether something fills the screen cannot be told on {system}"))
    return found, cannot


def to_hold(held_for: str | None, lent: tuple[str, ...], given_way: tuple[str, ...]) -> frozenset[str]:
    """Which of what this machine lends to hold now. The owner's pause asks for the machine back: everything it lends,
    command jobs among it. Holding by itself (the owner's input, a full screen, the battery) holds the ``[yield]``
    units, or everything where no ``[yield]`` list says which. Nothing when not held."""
    if held_for is None:
        return frozenset()
    return frozenset(lent if held_for == "pause" or not given_way else given_way)


class Holding:
    """Holds and lets go of what this machine lends, as ``yielding`` says, each time it is asked to ``look``: the
    units it lends (by their names in the settings) are stopped through ``supervisor`` (``hold`` and ``let_go``, by
    their workers' names, machine.unit), and command jobs are held by ``commands_held``, a file the job service reads.
    What it lends is taken when it is made, as names: nothing later in the host can change what it holds."""

    def __init__(self, yielding: Yielding, supervisor, machine: str, lent: tuple[str, ...], given_way: tuple[str, ...],
                 commands_held: pathlib.Path | None = None, say: Callable[[str], None] = print,
                 also: Callable[[], tuple[frozenset[str], str]] | None = None):
        """``also``: workers (machine.unit) held for something else besides, and why: the model units stepped aside
        for memory (``memory.Lending``)."""
        if not all(isinstance(name, str) and "." not in name for name in lent):
            raise ValueError(f"what a machine lends is named by its units' names, not its devices': {lent}")
        self._yielding, self._supervisor, self._machine = yielding, supervisor, machine
        self._lent, self._given_way, self._commands_held, self._say = tuple(lent), tuple(given_way), commands_held, say
        self._also = also

    def look(self) -> frozenset[str]:
        """Hold what should be held now and let go of the rest; what is held, by the units' names."""
        self._yielding.look()
        holding = to_hold(self._yielding.held_for, self._lent, self._given_way)
        units = [f"{self._machine}.{name}" for name in holding if name != COMMANDS]
        lent_units = [f"{self._machine}.{name}" for name in self._lent if name != COMMANDS]
        also, also_why = self._also() if self._also is not None else (frozenset(), "")
        self._supervisor.let_go([u for u in lent_units if u not in units and u not in also], self._yielding.why or also_why)
        self._supervisor.hold(units, self._yielding.why)
        self._supervisor.hold([u for u in sorted(also) if u not in units], also_why)
        held = self._commands_held
        if held is not None and (COMMANDS in holding) != held.exists():
            if COMMANDS in holding:
                held.write_text(self._yielding.why + "\n", encoding="utf-8")
            else:
                held.unlink(missing_ok=True)
            self._say(f"{'HOLDING' if COMMANDS in holding else 'LETTING GO'} {self._machine}.{COMMANDS}: {self._yielding.why}")
        return holding


class Yielding:
    """Hold the lent units while the owner is using the machine: from the moment there was input within ``active``
    seconds, until there has been none for ``away`` seconds. A machine whose idle time cannot be told is never held
    by it (it is said once); the pause file holds whatever the idle time says."""

    def __init__(self, idle: IdleClock | None, active: float = 60.0, away: float = 600.0,
                 pause_file: pathlib.Path | None = None, exists: Callable[[pathlib.Path], bool] = pathlib.Path.exists,
                 conditions: list[Condition] = ()):
        self.idle, self.active, self.away, self.pause_file, self.exists = idle, active, away, pause_file, exists
        self.conditions = list(conditions)
        self.held, self.why = False, ""
        self._for = None  # what holds them now: "pause", a condition's code ("full_screen", "on_battery"), "input"

    @property
    def held_for(self) -> str | None:
        """Why they are held, as a fixed code a page can put in any language: "pause", "full_screen",
        "on_battery", "input"; None when they are not held."""
        return self._for if self.held else None

    def look(self) -> bool:
        """Whether the lent units should be held now; ``why`` says why it last changed."""
        if self.pause_file is not None and self.exists(self.pause_file):
            if not self.held or self._for != "pause":
                self.held, self.why, self._for = True, "the owner paused it", "pause"
            return True
        for condition in self.conditions:  # held while one of them says so, let go as soon as none does
            try:
                reason = condition.now()
            except Exception:  # noqa: BLE001 - a condition that cannot be told holds nothing
                reason = None
            if reason:
                if not self.held or self.why != reason:
                    self.held, self.why, self._for = True, reason, getattr(condition, "code", "condition")
                return True
        if self._for not in (None, "input"):
            self.held, self._for = False, None
            self.why = "not paused" if self.why.startswith("the owner paused") else f"no longer: {self.why}"
        if self.held is False and self._for is None and self.idle is None:
            return False
        seconds = self.idle.seconds() if self.idle else None
        if seconds is None:
            if self.held:
                self.held, self.why, self._for = False, "not paused, and the owner's input cannot be told here", None
            return False
        if not self.held and seconds < self.active:
            self.held, self.why, self._for = True, f"the owner is using this machine (input {seconds:.0f} s ago)", "input"
        elif self.held and seconds >= self.away:
            self.held, self.why, self._for = False, f"the owner has been away {seconds / 60:.0f} min", None
        return self.held
