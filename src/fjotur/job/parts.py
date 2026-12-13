"""A file handed from one machine to another in parts, over the connection that carries the attempt.

The side that receives asks for each part in turn (``get`` with an offset) and the other answers with it (``part``),
so only one part is ever on its way: a slow disk or a slow link holds the sender back instead of filling memory, and
each message is small enough that a connection never goes quiet for long while a large file crosses.
"""

from __future__ import annotations

import pathlib
from typing import Callable

PART_BYTES = 4 * 2**20


def part_of(path: pathlib.Path, offset: int, most: int = PART_BYTES) -> bytes:
    with open(path, "rb") as f:
        f.seek(offset)
        return f.read(most)


def pull(ask: Callable[[int], None], next_part: Callable[[int], bytes], into: pathlib.Path, size: int) -> None:
    """Write ``size`` bytes into ``into``: ``ask(offset)`` asks for the part from there, ``next_part(offset)`` waits
    for it (and raises when the transfer is to end: stopped, or the connection gone)."""
    with open(into, "wb") as f:
        offset = 0
        while offset < size:
            ask(offset)
            data = next_part(offset)
            if not data:
                raise ConnectionError(f"nothing came at {offset} of {size} bytes")
            f.write(data)
            offset += len(data)
    if offset != size:
        raise ConnectionError(f"{offset} bytes came, {size} were said")
