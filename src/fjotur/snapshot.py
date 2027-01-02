"""What a resident process is doing now, written whole to a small file that whoever asks on the same machine reads.

The host and the front each keep one, rewritten every few seconds; ``fjotur status`` and ``fjotur pool`` read them. A
snapshot says when it was written and by which process, so a reader can tell a running process's state from a
stopped one's last: an old snapshot is shown as the last known, never as now.
"""

from __future__ import annotations

import json
import os
import pathlib
import secrets
import time

from .only_the_owners import write_text


def write(path: pathlib.Path, data: dict, clock=time.time, sleep=time.sleep, tries: int = 5,
          replace=os.replace) -> None:
    part = path.with_name(f".{path.name}.{secrets.token_hex(4)}.part")
    write_text(part, json.dumps({"at": clock(), "pid": os.getpid(), **data}, ensure_ascii=False, default=str))
    for left in range(tries - 1, -1, -1):
        try:
            replace(part, path)
            return
        except PermissionError:
            # On Windows a file another process is reading cannot be replaced until it lets go, a moment later.
            if not left:
                part.unlink(missing_ok=True)
                raise
            sleep(0.05)


def read(path: pathlib.Path, clock=time.time) -> tuple[dict | None, float | None]:
    """The snapshot and how many seconds old it is, or (None, None)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None, None
    return data, clock() - float(data.get("at", 0))


class WhenChanged:
    """A snapshot written when what it says has changed, and at least every ``heartbeat`` seconds so that a reader
    still sees it is current: a host asked every second would otherwise rewrite the same file every second.
    ``stable`` gives the part that counts as a change (without the figures that move all the time, such as free disk
    space or how long a process has run)."""

    def __init__(self, path: pathlib.Path, stable=lambda data: data, heartbeat: float = 10.0, clock=time.monotonic,
                 writer=write):
        self.path, self.stable, self.heartbeat, self.clock, self.writer = path, stable, heartbeat, clock, writer
        self._said, self._at = None, None

    def __call__(self, data: dict) -> bool:
        said = json.dumps(self.stable(data), sort_keys=True, ensure_ascii=False, default=str)
        if said == self._said and self._at is not None and self.clock() - self._at < self.heartbeat:
            return False
        self.writer(self.path, data)
        self._said, self._at = said, self.clock()
        return True
