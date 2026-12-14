"""What a model laid out for the processor's core (``image``) begins with: eight bytes saying it is one, then the
version of the layout. Kept apart from ``image`` so that whoever only has to tell whether a file there is of the
layout this build writes (the host, deciding what to lay out again) can, without loading the core.

The version changes with the core's records (``forward.c``'s ``IMAGE_VERSION``): both change together. A file of
another version is refused by the core, which then loads the model from its numbers, more slowly, until it is laid
out again.
"""

from __future__ import annotations

import pathlib

MAGIC, VERSION = b"wholeimg", 13


def version_of(path: pathlib.Path) -> int | None:
    """The layout version a file says it is of, or None where it is no such file (or cannot be read)."""
    try:
        with open(path, "rb") as file:
            head = file.read(16)
    except OSError:
        return None
    if len(head) < 16 or head[:8] != MAGIC:
        return None
    return int.from_bytes(head[8:16], "little")
