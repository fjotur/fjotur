"""Whether the machine's owner is using it, so that what is lent can step aside.

How long since the owner last touched the keyboard or mouse is asked of the system in a different way on each
(``GetLastInputInfo`` on Windows, the HID idle time on macOS), so each is one ``IdleClock``. On top of it,
``Yielding`` decides, with some hysteresis, whether the lent units should be held now: as soon as the owner is
active, and again only after the owner has been away a while. A pause file the owner can make holds them whatever
the input says.
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import time
from typing import Callable, Protocol, Sequence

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


class SessionBus:
    """The user's session D-Bus, through libdbus in this process: asked every second, a program of its own each time
    (``gdbus``, ``busctl``) would cost what MacIdle's note says. ``call`` gives a method's first answer when it is a
    number or a truth, None where it cannot be had (no session, nobody serving that name), and raises nothing. A host
    started at boot by lingering is there before anyone logs in, so a connection is tried again, at most every
    ``retry`` seconds, until a session's bus answers, and again after it goes."""

    def __init__(self, address: Callable[[], str], clock: Callable[[], float] = time.monotonic, retry: float = 30.0,
                 library: str = "libdbus-1.so.3"):
        self.address, self.clock, self.retry, self.library = address, clock, retry, library
        self._lib, self._conn, self._tried = None, None, None

    def _connect(self):
        if self._conn is not None:
            if self._lib.dbus_connection_get_is_connected(self._conn):
                return self._conn
            self._drop()
        if self._tried is not None and self.clock() - self._tried < self.retry:
            return None
        self._tried = self.clock()
        lib = self._load()
        if lib is None:
            return None
        error = ctypes.create_string_buffer(64)  # a DBusError: two pointers, some bits and padding
        lib.dbus_error_init(error)
        conn = lib.dbus_connection_open_private(self.address().encode(), error)
        if not conn:
            lib.dbus_error_free(error)
            return None
        lib.dbus_connection_set_exit_on_disconnect(conn, False)
        if not lib.dbus_bus_register(conn, error):
            lib.dbus_error_free(error)
            lib.dbus_connection_close(conn)
            lib.dbus_connection_unref(conn)
            return None
        self._conn = conn
        return conn

    def _load(self):
        if self._lib is None:
            try:
                lib = ctypes.cdll.LoadLibrary(self.library)
            except OSError:
                return None
            vp, c_char_p, c_int = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
            for name, res, args in (("dbus_threads_init_default", c_int, []), ("dbus_error_init", None, [vp]),
                                    ("dbus_error_free", None, [vp]), ("dbus_error_is_set", c_int, [vp]),
                                    ("dbus_connection_open_private", vp, [c_char_p, vp]), ("dbus_bus_register", c_int, [vp, vp]),
                                    ("dbus_connection_set_exit_on_disconnect", None, [vp, c_int]),
                                    ("dbus_connection_get_is_connected", c_int, [vp]), ("dbus_connection_close", None, [vp]),
                                    ("dbus_connection_unref", None, [vp]),
                                    ("dbus_message_new_method_call", vp, [c_char_p, c_char_p, c_char_p, c_char_p]),
                                    ("dbus_connection_send_with_reply_and_block", vp, [vp, vp, c_int, vp]),
                                    ("dbus_message_unref", None, [vp]), ("dbus_message_iter_init", c_int, [vp, vp]),
                                    ("dbus_message_iter_get_arg_type", c_int, [vp]), ("dbus_message_iter_get_basic", None, [vp, vp])):
                function = getattr(lib, name)
                function.restype, function.argtypes = res, args
            lib.dbus_threads_init_default()
            self._lib = lib
        return self._lib

    def _drop(self):
        self._lib.dbus_connection_close(self._conn)
        self._lib.dbus_connection_unref(self._conn)
        self._conn = None

    def call(self, name: str, path: str, interface: str, method: str, timeout_ms: int = 500) -> int | None:
        conn = self._connect()
        if conn is None:
            return None
        lib = self._lib
        message = lib.dbus_message_new_method_call(name.encode(), path.encode(), interface.encode(), method.encode())
        if not message:
            return None
        error = ctypes.create_string_buffer(64)
        lib.dbus_error_init(error)
        reply = lib.dbus_connection_send_with_reply_and_block(conn, message, timeout_ms, error)
        lib.dbus_message_unref(message)
        if not reply:
            lib.dbus_error_free(error)
            return None
        try:
            where = ctypes.create_string_buffer(128)  # a DBusMessageIter
            if not lib.dbus_message_iter_init(reply, where):
                return None
            kind = chr(lib.dbus_message_iter_get_arg_type(where))
            if kind not in "tuxib":  # uint64, uint32, int64, int32, boolean
                return None
            value = (ctypes.c_uint64 if kind == "t" else ctypes.c_int64 if kind == "x" else
                     ctypes.c_uint32 if kind in "ub" else ctypes.c_int32)()
            lib.dbus_message_iter_get_basic(where, ctypes.byref(value))
            return value.value
        finally:
            lib.dbus_message_unref(reply)


def session_bus_address(environ=os.environ, uid: Callable[[], int] | None = None) -> str:
    """Where the user's session bus is: as the environment says, or where systemd puts it for a host started before
    any login set the environment. ``os.getuid`` is looked up only here: Windows has none, and this module is loaded
    there too."""
    return environ.get("DBUS_SESSION_BUS_ADDRESS") or f"unix:path=/run/user/{(uid or os.getuid)()}/bus"


# How long since the last input, asked of the desktop the owner is logged in to, in the order tried: GNOME's
# compositor (Mutter), on Wayland and on X11; KDE Plasma's screen locker, on X11 (on Wayland KWin answers that it is
# not supported there, so it cannot be told). Both in milliseconds. KDE is asked by its own name: the freedesktop.org
# screen saver name it also holds may be another desktop's, whose idle time the specification gives in seconds.
LINUX_IDLE = (("gnome", ("org.gnome.Mutter.IdleMonitor", "/org/gnome/Mutter/IdleMonitor/Core",
                         "org.gnome.Mutter.IdleMonitor", "GetIdletime"), 1000.0),
              ("kde", ("org.kde.screensaver", "/ScreenSaver", "org.freedesktop.ScreenSaver",
                       "GetSessionIdleTime"), 1000.0))


class LinuxIdle:
    """The idle time the owner's desktop keeps, over the session bus: GNOME's, else KDE's, whichever answers, the one
    that answered asked first. None where none does (a server nobody sits at, another desktop): the units are then
    held only by the pause file, as on a machine whose input cannot be told."""

    def __init__(self, call: Callable[..., int | None], sources=LINUX_IDLE):
        self.call, self.sources = call, list(sources)
        self.said_by = None  # which desktop answered last

    def seconds(self) -> float | None:
        for i, (desktop, where, per_second) in enumerate(self.sources):
            found = self.call(*where)
            if found is not None:
                if i:
                    self.sources.insert(0, self.sources.pop(i))
                self.said_by = desktop
                return found / per_second
        self.said_by = None
        return None


def idle_clock_for(system: str) -> IdleClock | None:
    if system == "Linux":
        return LinuxIdle(SessionBus(session_bus_address).call)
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
    """Holds while something fills the screen (a game, a film, a presentation). ``filled()``: what does, or True;
    False when nothing, None when it cannot be told. What it is stays here: the reason is told to the pool."""

    def __init__(self, filled: Callable[[], object]):
        self.filled = filled

    def now(self) -> str | None:
        return "something fills the screen" if self.filled() else None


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


# The layers of the window server's list that tell a full screen from a desktop: the first two are CGWindowLevel.h's;
# the last is a strip along the top that the window server keeps on every desktop, just above its icons, whatever hides
# itself or is turned off (seen on macOS 27; where it is missing, the icons decide).
MAC_ORDINARY, MAC_DESKTOP_ICONS, MAC_DESKTOP_TOP = 0, -2147483603, -2147483602


def mac_filled_by(screens: list[tuple[tuple, bool]], windows: list[tuple[int, tuple, str]]) -> str | None:
    """Whose window fills a whole screen, or None. ``screens``: (x, y, width, height) and whether it is the machine's
    own; ``windows``: layer, (x, y, width, height) and owner, the desktop's own among them.

    A window as large as its screen fills it. On a MacBook whose own screen has a camera housing, a full screen begins
    below the housing, and so does a window made as large as it goes while the Dock hides itself: what tells them apart
    is the desktop, which is behind the second and not behind the first. The menu bar does not: it can be set to stay
    in full screen. There a program may also show its full screen in pieces (a browser its tabs, its tools and its page,
    each a window as wide as the screen): one owner's windows, taken together, go from the housing to the bottom.

    Two cases it judges wrongly. Where both the menu bar and the Dock hide themselves and there is no housing, a window
    made as large as it goes is as large as the screen, and is taken for one: a game may fill the screen without
    leaving the desktop, which looks the same. And below a housing, where the desktop's icons are turned off and its
    strip is not in the list, a window made as large as it goes with the Dock hidden is taken for one."""
    ordinary = [(at, owner) for layer, at, owner in windows
                if layer == MAC_ORDINARY and owner and owner not in ("Finder", "Dock", "Window Server")]
    for screen, _ in screens:
        for at, owner in ordinary:
            if at == screen:
                return owner
    for (x, y, wide, high), own in screens:
        if not own or any(layer == MAC_DESKTOP_ICONS and at == (x, y, wide, high)
                          or layer == MAC_DESKTOP_TOP and at[:3] == (x, y, wide) for layer, at, _ in windows):
            continue
        pieces: dict[str, list[tuple[float, float]]] = {}  # each owner's windows as wide as the screen: from where to where down it
        for (left, top, w, h), owner in ordinary:
            if (left, w) == (x, wide) and y < top + h and top < y + high:  # (a program may keep one beside the screen, unseen)
                pieces.setdefault(owner, []).append((top - y, top - y + h))
        for owner, spans in pieces.items():
            begins = min(spans)[0]
            down = begins
            for top, bottom in sorted(spans):
                if top <= down + 1:
                    down = max(down, bottom)
            if 0 < begins <= 0.06 * high and abs(down - high) <= 1:
                return owner
    return None


def mac_full_screen(look: Callable[[], tuple[list, list] | None] | None = None) -> object:
    """Whose window fills a whole display, False where none does, None where it cannot be told. ``look``: the displays
    and the windows on screen, as ``mac_filled_by`` takes them, or None."""
    seen = (look if look is not None else mac_windows)()
    return None if seen is None else mac_filled_by(*seen) or False


def mac_windows() -> tuple[list[tuple[tuple, bool]], list[tuple[int, tuple, str]]] | None:
    """The displays, and the windows on screen of the three layers ``mac_filled_by`` reads, from the window server's
    list (which needs no permission to give bounds and owners). Where that cannot be asked: None."""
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

    cg.CGDisplayIsBuiltin.restype, cg.CGDisplayIsBuiltin.argtypes = ctypes.c_uint32, [ctypes.c_uint32]
    count = ctypes.c_uint32(0)
    ids = (ctypes.c_uint32 * 16)()
    if cg.CGGetActiveDisplayList(16, ids, ctypes.byref(count)) != 0:
        return None
    screens = [((r.x, r.y, r.w, r.h), bool(cg.CGDisplayIsBuiltin(ids[i]))) for i in range(count.value)
               for r in (cg.CGDisplayBounds(ids[i]),)]
    windows = cg.CGWindowListCopyWindowInfo(1, 0)  # what is on screen, the desktop's own windows too
    if not windows:
        return None
    keys = {name: key(name) for name in ("kCGWindowLayer", "kCGWindowBounds", "kCGWindowOwnerName")}
    seen = []
    try:
        for i in range(cf.CFArrayGetCount(windows)):
            window = cf.CFArrayGetValueAtIndex(windows, i)
            layer, rect = ctypes.c_int(0), Rect()
            number = cf.CFDictionaryGetValue(window, keys["kCGWindowLayer"])
            if not number or not cf.CFNumberGetValue(number, 9, ctypes.byref(layer)):  # 9: an int
                continue
            if layer.value not in (MAC_ORDINARY, MAC_DESKTOP_ICONS, MAC_DESKTOP_TOP):
                continue
            bounds = cf.CFDictionaryGetValue(window, keys["kCGWindowBounds"])
            if not bounds or not cg.CGRectMakeWithDictionaryRepresentation(bounds, ctypes.byref(rect)):
                continue
            owner = cf.CFDictionaryGetValue(window, keys["kCGWindowOwnerName"])
            name = ctypes.create_string_buffer(256)
            said = name.value.decode() if owner and cf.CFStringGetCString(owner, name, 256, utf8) else ""
            seen.append((layer.value, (rect.x, rect.y, rect.w, rect.h), said))
        return screens, seen
    finally:
        for value in keys.values():
            cf.CFRelease(value)
        cf.CFRelease(windows)


def user_environment(run: Callable[[list[str]], str] | None = None) -> dict[str, str] | None:
    """The environment of the user's systemd manager, which GNOME and KDE fill in at login (DISPLAY, WAYLAND_DISPLAY,
    XAUTHORITY): a host started at boot has none of it in its own. None where it cannot be had."""
    import subprocess

    def asked(words):
        return subprocess.run(words, capture_output=True, text=True, timeout=5, check=True).stdout

    try:
        said = (run or asked)(["systemctl", "--user", "show-environment"])
    except (OSError, subprocess.SubprocessError):
        return None
    return dict(line.split("=", 1) for line in said.splitlines() if "=" in line)


def xauthority_cookie(path: str | None, display: str, read=lambda p: pathlib.Path(p).read_bytes()) -> bytes | None:
    """The MIT-MAGIC-COOKIE-1 an Xauthority file keeps for a local ``display`` (":0", ":0.0"), None where there is
    none (no file, or a server that asks for none). Each entry: a family (2 bytes), then address, display number, name
    and data, each a 2-byte length and its bytes, all big-endian."""
    if not path:
        return None
    try:
        raw = read(path)
    except OSError:
        return None
    number = display.rsplit(":", 1)[-1].split(".")[0].encode()
    at, found = 0, []
    while at + 2 <= len(raw):
        family = int.from_bytes(raw[at:at + 2], "big")
        at, fields = at + 2, []
        for _ in range(4):
            if at + 2 > len(raw):
                return None
            size = int.from_bytes(raw[at:at + 2], "big")
            fields.append(raw[at + 2:at + 2 + size])
            at += 2 + size
        _, entry_number, name, data = fields
        if name == b"MIT-MAGIC-COOKIE-1" and entry_number in (number, b"") and family in (256, 65535, 0):
            found.append(data)  # local (by host name), any, or by address
    return found[0] if found else None


class X11FullScreen:
    """Whether the active window of the owner's X11 session fills its screen, by what every window manager of the
    freedesktop.org standard keeps on the root window (``_NET_ACTIVE_WINDOW``, and that window's ``_NET_WM_STATE``
    holding ``_NET_WM_STATE_FULLSCREEN``): the window's class where one does, False where none does. None where it
    cannot be told: no session, or a Wayland one, whose compositor tells no other program what fills the screen
    (its X11 windows alone would leave out every other, so they are not asked). Through libxcb in this process,
    which reports a server gone as an error where Xlib would end the host with it; the session's display is looked
    for again, at most every ``retry`` seconds, until one answers, and again after it goes."""

    def __init__(self, environment: Callable[[], dict[str, str] | None] = user_environment,
                 clock: Callable[[], float] = time.monotonic, retry: float = 30.0, library: str = "libxcb.so.1"):
        self.environment, self.clock, self.retry, self.library = environment, clock, retry, library
        self._lib, self._conn, self._tried, self._atoms, self._root = None, None, None, {}, None

    def __call__(self) -> object:
        conn = self._connect()
        if conn is None:
            return None
        try:
            active = self._property(self._root, "_NET_ACTIVE_WINDOW", 1)
            if active is None:
                return None
            window = int.from_bytes(active[:4], "little") if len(active) >= 4 else 0
            if not window:
                return False
            state = self._property(window, "_NET_WM_STATE", 64) or b""
            full = self._atom("_NET_WM_STATE_FULLSCREEN")
            if not full or full not in [int.from_bytes(state[i:i + 4], "little") for i in range(0, len(state) - 3, 4)]:
                return False
            names = (self._property(window, "WM_CLASS", 64) or b"").split(b"\0")
            return (names[1] if len(names) > 1 and names[1] else names[0]).decode("utf-8", "replace") or True
        finally:
            if self._lib.xcb_connection_has_error(conn):
                self._drop()

    def _connect(self):
        if self._conn is not None:
            return self._conn
        if self._tried is not None and self.clock() - self._tried < self.retry:
            return None
        self._tried = self.clock()
        found = self.environment() or {}
        if found.get("WAYLAND_DISPLAY") or not found.get("DISPLAY") or self._load() is None:
            return None
        lib = self._lib
        cookie = xauthority_cookie(found.get("XAUTHORITY"), found["DISPLAY"])
        if cookie is not None:  # the session's own, handed to this connection alone: the host's environment is left
            name, data = b"MIT-MAGIC-COOKIE-1", cookie
            auth = self._Auth(len(name), name, len(data), data)
            conn = lib.xcb_connect_to_display_with_auth_info(found["DISPLAY"].encode(), ctypes.byref(auth), None)
        else:
            conn = lib.xcb_connect(found["DISPLAY"].encode(), None)
        if not conn or lib.xcb_connection_has_error(conn):
            if conn:
                lib.xcb_disconnect(conn)
            return None
        self._conn, self._atoms = conn, {}
        self._root = lib.xcb_setup_roots_iterator(lib.xcb_get_setup(conn)).data.contents.root
        return conn

    def _load(self):
        if self._lib is None:
            try:
                lib, libc = ctypes.cdll.LoadLibrary(self.library), ctypes.CDLL(None)
            except OSError:
                return None
            vp, u32, c_int = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int

            class Screen(ctypes.Structure):
                _fields_ = [("root", u32)]

            class ScreenIterator(ctypes.Structure):
                _fields_ = [("data", ctypes.POINTER(Screen)), ("rem", c_int), ("index", c_int)]

            class Cookie(ctypes.Structure):
                _fields_ = [("sequence", ctypes.c_uint)]

            class Auth(ctypes.Structure):
                _fields_ = [("namelen", c_int), ("name", ctypes.c_char_p), ("datalen", c_int), ("data", ctypes.c_char_p)]

            for name, res, args in (("xcb_connect", vp, [ctypes.c_char_p, vp]), ("xcb_connection_has_error", c_int, [vp]),
                                    ("xcb_connect_to_display_with_auth_info", vp, [ctypes.c_char_p, vp, vp]),
                                    ("xcb_disconnect", None, [vp]), ("xcb_get_setup", vp, [vp]),
                                    ("xcb_setup_roots_iterator", ScreenIterator, [vp]),
                                    ("xcb_intern_atom", Cookie, [vp, ctypes.c_uint8, ctypes.c_uint16, ctypes.c_char_p]),
                                    ("xcb_intern_atom_reply", vp, [vp, Cookie, vp]),
                                    ("xcb_get_property", Cookie, [vp, ctypes.c_uint8, u32, u32, u32, u32, u32]),
                                    ("xcb_get_property_reply", vp, [vp, Cookie, vp]),
                                    ("xcb_get_property_value", vp, [vp]), ("xcb_get_property_value_length", c_int, [vp])):
                function = getattr(lib, name)
                function.restype, function.argtypes = res, args
            libc.free.argtypes = [vp]
            self._lib, self._free, self._Auth = lib, libc.free, Auth
        return self._lib

    def _drop(self):
        self._lib.xcb_disconnect(self._conn)
        self._conn = None

    def _atom(self, name: str) -> int:
        if name not in self._atoms:
            lib, error = self._lib, ctypes.c_void_p()
            reply = lib.xcb_intern_atom_reply(self._conn, lib.xcb_intern_atom(self._conn, 1, len(name), name.encode()),
                                              ctypes.byref(error))
            self._free(error)
            if not reply:
                return 0
            self._atoms[name] = ctypes.c_uint32.from_address(reply + 8).value  # after type, pad, sequence and length
            self._free(reply)
        return self._atoms[name]

    def _property(self, window: int, name: str, longs: int) -> bytes | None:
        """A property's bytes, None where it could not be read (a window gone between two asks, a server gone)."""
        atom = self._atom(name)
        if not atom:
            return None
        lib, error = self._lib, ctypes.c_void_p()
        reply = lib.xcb_get_property_reply(self._conn, lib.xcb_get_property(self._conn, 0, window, atom, 0, 0, longs),
                                           ctypes.byref(error))
        self._free(error)
        if not reply:
            return None
        try:
            return ctypes.string_at(lib.xcb_get_property_value(reply), lib.xcb_get_property_value_length(reply))
        finally:
            self._free(reply)


SLOW_CONDITIONS_S = 5.0  # how often the battery and a full screen are asked: input is asked every second


def battery_of(system: str) -> Callable[[], bool | None] | None:
    """What says whether this system's machine runs on its battery; None where nothing can."""
    return mac_on_battery() if system == "Darwin" else {"Windows": windows_on_battery, "Linux": linux_on_battery}.get(system)


def conditions_for(system: str, full_screen: bool, on_battery: bool, clock: Callable[[], float] = time.monotonic,
                   every: float = SLOW_CONDITIONS_S) -> tuple[list[Condition], list[str]]:
    """The conditions this system can tell, of those asked for, and what of them it cannot (said once by the host);
    each asked every ``every`` seconds."""
    found, cannot = [], []
    battery = battery_of(system)
    screen = {"Darwin": mac_full_screen, "Windows": windows_full_screen, "Linux": X11FullScreen()}.get(system)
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
                 also: Sequence[Callable[[], tuple[frozenset[str], str]]] = ()):
        """``also``: workers (machine.unit) held for something else besides, each source with why: the model units
        stepped aside for memory (``memory.Lending``), units outside their hours (``hours.Schedule``)."""
        if not all(isinstance(name, str) and "." not in name for name in lent):
            raise ValueError(f"what a machine lends is named by its units' names, not its devices': {lent}")
        self._yielding, self._supervisor, self._machine = yielding, supervisor, machine
        self._lent, self._given_way, self._commands_held, self._say = tuple(lent), tuple(given_way), commands_held, say
        self._also = tuple(also)

    def look(self) -> frozenset[str]:
        """Hold what should be held now and let go of the rest; what is held, by the units' names."""
        self._yielding.look()
        holding = to_hold(self._yielding.held_for, self._lent, self._given_way)
        units = [f"{self._machine}.{name}" for name in holding if name != COMMANDS]
        lent_units = [f"{self._machine}.{name}" for name in self._lent if name != COMMANDS]
        besides = [source() for source in self._also]
        also = frozenset().union(*(held for held, _ in besides))
        self._supervisor.let_go([u for u in lent_units if u not in units and u not in also],
                                self._yielding.why or next((why for _, why in besides if why), ""))
        self._supervisor.hold(units, self._yielding.why)
        for held, why in besides:
            self._supervisor.hold([u for u in sorted(held) if u not in units], why)
        held = self._commands_held
        if held is not None and (COMMANDS in holding) != held.exists():
            if COMMANDS in holding:
                held.parent.mkdir(mode=0o700, parents=True, exist_ok=True)  # held before the job service has begun once
                held.write_text(self._yielding.why + "\n", encoding="utf-8")
            else:
                held.unlink(missing_ok=True)
            self._say(f"{'HOLDING' if COMMANDS in holding else 'LETTING GO'} {self._machine}.{COMMANDS}: {self._yielding.why}")
        return holding


class Yielding:
    """Hold the lent units while the owner is using the machine: from the moment there was input within ``active``
    seconds, until there has been none for ``away`` seconds. A machine whose idle time cannot be told is never held
    by it (it is said once); the pause file holds whatever the idle time says.

    ``needed`` says why the owner's input is not to hold them now, or None: on the pool's driver, where the owner asks
    the pool from this machine, a model no other machine here could serve. Stepping aside would leave the owner's own
    question unanswered, so input alone does not; the pause file and the conditions hold all the same."""

    def __init__(self, idle: IdleClock | None, active: float = 60.0, away: float = 600.0,
                 pause_file: pathlib.Path | None = None, exists: Callable[[pathlib.Path], bool] = pathlib.Path.exists,
                 conditions: list[Condition] = (), needed: Callable[[], str | None] | None = None):
        self.idle, self.active, self.away, self.pause_file, self.exists = idle, active, away, pause_file, exists
        self.conditions, self.needed = list(conditions), needed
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
        if seconds < self.away and (not self.held and seconds < self.active or self.held):
            try:
                kept = self.needed() if self.needed is not None else None
            except Exception:  # noqa: BLE001 - what cannot be told keeps nothing: the owner comes first
                kept = None
            if kept:
                if self.held or not self.why.startswith("the owner is using this machine, but"):
                    self.held, self.why, self._for = False, f"the owner is using this machine, but {kept}", None
                return False
        if not self.held and seconds < self.active:
            self.held, self.why, self._for = True, f"the owner is using this machine (input {seconds:.0f} s ago)", "input"
        elif self.held and seconds >= self.away:
            self.held, self.why, self._for = False, f"the owner has been away {seconds / 60:.0f} min", None
        return self.held


POOL_STALE_S = 60.0  # the driver's front writes the pool every look (seconds apart): older than this, its front is not there


def driver_needed(read: Callable[[], tuple[dict | None, float | None]], stale_s: float = POOL_STALE_S) -> Callable[[], str | None]:
    """For ``Yielding.needed`` on the pool's driver: which model no other machine of the pool would serve, from the
    pool its front writes (``read``: the pool and its age). A model laid out that would not be without the driver's
    own devices; or one not served now at all (being made, or not laid out since the driver's units stepped aside),
    which nothing else here serves either. None where the pool cannot be told (no front, or not lately): then the
    owner's input holds as it always has."""

    def needed() -> str | None:
        pool, age = read()
        if not pool or age is None or age > stale_s:
            return None
        for weights, model in sorted((pool.get("models") or {}).items()):
            if not model.get("layout") or model.get("stands_without_driver") is False:
                return f"no other machine in the pool can serve {weights}"
        return None

    return needed
