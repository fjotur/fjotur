"""What a model's file of whole numbers holds, in a few characters.

Two devices that say the same for a model compute the same model, to the bit; from different exports of one
model they do not. It is taken from what the file holds, not from how it was written: the same numbers saved
twice are the same model. A device that has no such file (a phone, given the model already laid out) is told
it by the file it was laid out into (image.py).
"""

from __future__ import annotations

import hashlib

import numpy as np


def of(arrays, lying=None) -> str:
    """``arrays``: the opened file (name -> numbers). ``lying``: what gives an array's bytes as the file has them,
    a piece at a time (``stored.ReadThrough``). Taken from the opened file alone, every array is read into memory
    to be read through: a model whose table is larger than the machine's memory cannot be read so, and of the
    gigabytes read and let go again the system's allocator keeps some (1.8 GiB after a file of 28 GiB, on one
    machine). Where an array lies in the file row after row, its bytes are read from the file instead: the same
    bytes, and nothing of the process's own but the piece in hand."""
    said = hashlib.sha256()
    for name in sorted(arrays.keys()):
        said.update(name.encode())
        pieces = lying.pieces(name) if lying is not None else None
        if pieces is not None:
            for piece in pieces:
                said.update(piece)
            continue
        numbers = np.ascontiguousarray(arrays[name])
        if numbers.size:
            said.update(memoryview(numbers).cast("B"))
    return said.hexdigest()[:16]
