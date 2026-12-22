"""The host's log with the time before every line.

What a host says goes to a file where it runs with no console, and nothing in a line said when: how long a look at
the devices took, when a front was started again, how often a machine came back could not be read off it afterwards.
"""
from __future__ import annotations

import re
from typing import Callable, TextIO

STAMP = "%Y-%m-%d %H:%M:%S"
_STAMPED = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} ")


class Stamped:
    """A text stream that writes each line with the local time it was begun at before it. A line may come in
    pieces (``print`` writes its words and its end apart): the time is written once, when the line begins."""

    def __init__(self, stream: TextIO, now: Callable[[], object]) -> None:
        self._stream, self._now, self._begun = stream, now, False

    def write(self, text: str) -> int:
        for piece in text.splitlines(keepends=True):
            if not self._begun:
                self._stream.write(self._now().strftime(STAMP) + " ")
            self._stream.write(piece)
            self._begun = not piece.endswith("\n")
        return len(text)

    def __getattr__(self, name: str):  # flush, close, encoding, fileno: the stream's own
        return getattr(self._stream, name)


def unstamped(line: str) -> str:
    """A line of the log as the host said it: without the time before it, where it has one (a log begun by a
    version from before lines had the time has lines of both kinds)."""
    return _STAMPED.sub("", line, count=1)
