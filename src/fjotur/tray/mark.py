"""The mark in one colour, drawn at the size a system asks for, as a PNG: the shapes of ``docs/images/mark-small.svg``,
the cut for small sizes (a shorter, thicker stitch, kept clear of both halves, so it stays a stitch at 16 pixels).

Drawn here rather than kept as image files, so every size is sharp and fading is only its opacity.
"""

from __future__ import annotations

import struct
import zlib

ORIGIN, VIEW = 2.6, 18.8  # the SVG's view: the square from (2.6, 2.6), 18.8 on a side
# The two halves of the block (filled, with a 1-wide round-joined outline) and the stitch across the cut (2.4 wide,
# round ends), in the SVG's coordinates.
HALVES = (((3.5, 6.0), (6.0, 3.5), (16.5, 3.5), (3.5, 16.5)),
          ((20.5, 7.5), (20.5, 18.0), (18.0, 20.5), (7.5, 20.5)))
HALF_OUTLINE = 0.5
STITCH = ((11.2, 11.2), (12.8, 12.8))
HALF_STITCH = 1.2
SAMPLES = 4  # each pixel's cover is measured at 4 by 4 points


def _distance(p, a, b) -> float:
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return ((px - ax - t * dx) ** 2 + (py - ay - t * dy) ** 2) ** 0.5


def _inside(p, polygon) -> bool:
    x, y = p
    inside = False
    for (ax, ay), (bx, by) in zip(polygon, polygon[1:] + polygon[:1]):
        if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (by - ay):
            inside = not inside
    return inside


def _covered(p) -> bool:
    for polygon in HALVES:
        edges = zip(polygon, polygon[1:] + polygon[:1])
        if _inside(p, polygon) or any(_distance(p, a, b) <= HALF_OUTLINE for a, b in edges):
            return True
    return _distance(p, *STITCH) <= HALF_STITCH


def cover(size: int) -> list[list[float]]:
    """How much of each pixel the mark covers, 0 to 1, row by row."""
    step = VIEW / size
    rows = []
    for y in range(size):
        row = []
        for x in range(size):
            hits = sum(_covered((ORIGIN + (x + (i + 0.5) / SAMPLES) * step, ORIGIN + (y + (j + 0.5) / SAMPLES) * step))
                       for i in range(SAMPLES) for j in range(SAMPLES))
            row.append(hits / SAMPLES ** 2)
        rows.append(row)
    return rows


def png(size: int, colour: tuple[int, int, int] = (0, 0, 0), opacity: float = 1.0) -> bytes:
    """The mark as an RGBA PNG of ``size`` by ``size`` pixels, in ``colour``, at ``opacity``."""
    r, g, b = colour
    raw = b"".join(b"\0" + bytes(v for c in row for v in (r, g, b, round(255 * c * opacity))) for row in cover(size))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


FADED_OPACITY = 0.35  # paused, offline or yielded: there, but not working
