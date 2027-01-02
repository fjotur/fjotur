"""Settings that take effect while the host runs, when their file is edited by hand: read again as the file changes."""

from __future__ import annotations

import pathlib
from collections.abc import Callable


class Followed:
    """``apply`` is given what ``read`` finds in the file's text each time that is something else than before. A file
    being written, or one with a mistake in it, changes nothing: the mistake is said once, and what held before holds.
    ``found``: what the file said when it was read before this was made; the first look finds what changed since."""

    def __init__(self, path: pathlib.Path, read: Callable[[str], dict], apply: Callable[[dict], None], found: dict,
                 say: Callable[[str], None] = print) -> None:
        self._path, self._read, self._apply, self._say = path, read, apply, say
        self._found, self._stamp, self._wrong = found, None, ""

    def _stamped(self) -> tuple[int, int] | None:
        try:
            found = self._path.stat()
        except OSError:
            return None
        return found.st_mtime_ns, found.st_size

    def look(self) -> None:
        stamp = self._stamped()
        if stamp is None or stamp == self._stamp:
            return
        self._stamp = stamp
        try:
            found = self._read(self._path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as error:
            if str(error) != self._wrong:
                self._wrong = str(error)
                self._say(f"SETTINGS not taken: {error}")
            return
        self._wrong = ""
        if found != self._found:
            self._found = found
            self._apply(found)
            self._say("SETTINGS taken: " + ", ".join(f"{k} {'its default' if v is None else v}" for k, v in found.items()))
