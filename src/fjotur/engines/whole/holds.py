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
    """``arrays``: the opened file (name -> numbers). ``lying``: what gives the file's arrays where they lie in it
    (``stored.Together``). Taken from the opened file alone, every array is read into memory to be read through:
    a model whose table is larger than the machine's memory cannot be read so, and of the gigabytes read and let
    go again the system's allocator keeps some (1.8 GiB after a file of 28 GiB, on one machine). Where an array
    lies in the file as it is, it is read there instead: the same bytes, and nothing of the process's own."""
    said = hashlib.sha256()
    for name in sorted(arrays.keys()):
        said.update(name.encode())
        there = lying.get(name) if lying is not None else None
        numbers = np.ascontiguousarray(arrays[name] if there is None else there)
        if numbers.size:  # read where they lie: a model's largest array is not copied to be read
            said.update(memoryview(numbers).cast("B"))
    return said.hexdigest()[:16]
