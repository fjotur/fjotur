"""How the owner's browser comes to hold the token of this machine's page.

The page's server listens on 127.0.0.1, where every account of the machine can ask it, so what it serves to whoever asks
carries no token. The token is in a file only the owner can read (``secrets/page-token.json``), and reaches the browser
by a second such file: a small page, opened from the disk, that goes on to the page's address with the token after its
``#``. A browser keeps that part to itself, and the program that opens it is given only the file's name, since the words
a program is started with can be seen by the machine's other accounts too. The page keeps the token in the browser
(``frontend/src/wayIn.ts``).

The token is kept while the host starts again, as many settings make it do, so that a page left open goes on. It is made
anew where another may have had it: at the first start of a version that no longer serves it, after the machine itself
started, and where the page's port was another's for a while.
"""

from __future__ import annotations

import json
import pathlib
import secrets
import subprocess
import sys
import time
from typing import Callable, TypeVar

from ..members import write_private, write_private_text

FORMAT = 2  # 1 had no "v": its token was in the page itself, for whoever asked
HELD_BY_ANOTHER_S = 30.0  # longer than a host that ended keeps the port from the one started after it

T = TypeVar("T")


def this_boot(platform: str = sys.platform, now: Callable[[], float] = time.time) -> str | None:
    """What names this start of the machine, and no other; None where it cannot be told."""
    try:
        if platform == "linux":
            return pathlib.Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip() or None
        if platform == "darwin":
            return subprocess.run(["/usr/sbin/sysctl", "-n", "kern.bootsessionuuid"], capture_output=True, text=True, timeout=5,
                                  check=True).stdout.strip() or None
        if platform == "win32":
            import ctypes

            ticks = ctypes.windll.kernel32.GetTickCount64
            ticks.restype = ctypes.c_ulonglong
            return f"at {now() - ticks() / 1000:.0f}"
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def same_boot(one: str | None, other: str | None) -> bool:
    """Where it is told by the clock (Windows), a clock set right in between moves it a little."""
    if one is None or other is None:
        return one is other
    if one.startswith("at ") and other.startswith("at "):
        return abs(float(one[3:]) - float(other[3:])) < 120
    return one == other


def token_file(settings: pathlib.Path) -> pathlib.Path:
    return settings.parent / "secrets" / "page-token.json"


def _kept(settings: pathlib.Path) -> dict | None:
    try:
        found = json.loads(token_file(settings).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) and isinstance(found.get("token"), str) and found["token"] else None


class PageToken:
    """The host's side: the token of its page, kept for the owner's own programs and for the next start."""

    def __init__(self, settings: pathlib.Path, port: int, *, boot: str | None, clock: Callable[[], float] = time.monotonic):
        self._settings, self._port, self._boot, self._clock = settings, port, boot, clock
        self._refused_at: float | None = None
        kept = _kept(settings)
        if kept is not None and kept.get("v") == FORMAT and same_boot(kept.get("boot"), boot):
            self._keep(kept["token"])
        else:
            self._keep(secrets.token_urlsafe(24))

    def _keep(self, token: str) -> None:
        self.token = token
        write_private(token_file(self._settings), {"v": FORMAT, "token": token, "port": self._port, "boot": self._boot})

    def open(self, server: Callable[[str], T]) -> T:
        """The page's server, made with the token. Where the port was another program's for a while, a browser may have
        taken that program for the page and told it the token, so it is a new one that opens."""
        if self._refused_at is not None and self._clock() - self._refused_at >= HELD_BY_ANOTHER_S:
            self._keep(secrets.token_urlsafe(24))
        try:
            return server(self.token)
        except OSError:
            if self._refused_at is None:
                self._refused_at = self._clock()
            raise


def address(settings: pathlib.Path, port: int) -> str:
    """The page's address as its owner may paste it into a browser: for their eyes, never for a log."""
    kept = _kept(settings)
    return f"http://127.0.0.1:{port}/" + (f"#token={kept['token']}" if kept else "")


def opening(settings: pathlib.Path, port: int) -> str:
    """What to have the browser open: a file only the owner can read, written anew, that goes on to the page."""
    if _kept(settings) is None:  # no host has run here yet
        return f"http://127.0.0.1:{port}/"
    path = token_file(settings).with_name("open-page.html")
    to = json.dumps(address(settings, port)).replace("<", "\\u003c")
    write_private_text(path, '<!doctype html><html><head><meta charset="utf-8"><meta name="referrer" content="no-referrer">'
                             f"<title>Fjotur</title><script>location.replace({to})</script></head><body></body></html>\n")
    return path.resolve().as_uri()
