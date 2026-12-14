"""A model as the processor's core has it laid out, written as one file.

A device without Python (a phone) has no loader to lay a model's numbers out for the C side. So the loader's
work is done here, once, on a machine that has it: a model loaded the way that device will compute it is
written as the records the C side reads (``forward.Model``, its layers, their products) with every address in
them replaced by where in the file the numbers lie, then the numbers. The C side maps the file and puts the
addresses back (``image_open`` in forward.c).

The records are written as this machine's build of the C side has them, so the file is for devices whose
build has them alike: the same kind of processor (64-bit Arm for a phone, written on a 64-bit Arm machine).
The file carries the records' sizes and the C side refuses one that differs.

A device with Python gains from such a file too: it maps the file (``forward.Mapped``) and has nothing to load
or lay out when it starts. ``lay`` writes one next to a model's file of numbers, where the processor's core
looks for it; as a command, for each file named::

    python -m fjotur.engines.whole.image MODEL.npz ...

It is written when someone asks, never because a model was loaded: laying a model out takes the whole of it in
memory, and the file is as large again as the model on disk.
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import struct

import numpy as np

from . import forward, holds as what, shifts as by_grids
from .image_format import MAGIC, VERSION
ALIGNED = 64  # numbers start on a multiple of this many bytes in the file
NOT_THE_FILES = ("layer", "pool", "spent", "done", "below", "mixture")  # addresses the C side makes for itself when it opens the file


def written_as_one_file(whole) -> None:
    """Raises ``ValueError`` for a model that is not written as one file yet, saying which of its ways is not. A
    model says all of this once opened, with none of its pieces held: asked before they are, a model that cannot
    be written costs neither the minutes nor the memory of being laid out."""
    if whole.streams > 1:
        raise ValueError("a model that keeps several streams to a position is not written as one file yet: it is loaded from its numbers")
    if whole.experts:
        raise ValueError("a model whose feed-forward step is a mixture of experts is not written as one file yet: it is loaded from its numbers")
    if whole.chooses:
        raise ValueError("a model whose attention looks only at positions chosen for it is not written as one file yet: it is loaded from its numbers")
    if whole.in_runs:
        raise ValueError("a model whose weights are kept in runs of small whole numbers is not written as one file yet: it is loaded from its numbers")
    if any(of.kind in (by_grids.GATED, by_grids.MATRIX) for of in whole.shifts.layers):
        raise ValueError("a model whose layers mix their positions by a gate or a matrix is not written as one file yet: it is loaded from its numbers")


def write(whole, path, holds: str = "") -> int:
    """Write ``whole`` (a ``forward.Whole`` with every piece held) to ``path`` as it is laid out now: its products
    go, in a call of many positions, the way it was loaded with. ``holds``: what the file of whole numbers it was
    loaded from holds (``holds.of``), for a device that is to say which model it computes; empty leaves it unsaid.
    Gives the bytes written."""
    written_as_one_file(whole)
    missing = [piece for piece in [*range(whole.layers), "table", "scores"] if piece not in whole.kept]
    if missing:
        raise ValueError(f"only a model held whole can be written: not held: {missing}")
    numbers = {}  # the address the C side was given -> the numbers there
    for kept in whole.kept.values():
        for value in kept:
            if isinstance(value, np.ndarray):
                numbers[value.ctypes.data] = value
    placed, at = {}, [0]  # address -> where in the file; the file's length so far

    def reserve(count):
        start = -(-at[0] // ALIGNED) * ALIGNED
        at[0] = start + count
        return start

    head_size = 8 + 8 * 8 + 64 + 64 + 32
    reserve(head_size)
    model_at = reserve(ctypes.sizeof(forward.Model))
    layers_at = reserve(ctypes.sizeof(forward.Layer) * whole.layers)

    def where(address):
        if not address:
            return 0
        if address not in placed:
            if address not in numbers:
                raise ValueError("the model points at numbers the loader did not keep")
            placed[address] = reserve(numbers[address].nbytes)
        return placed[address]

    def record(made) -> bytes:
        """A record's bytes, with each address replaced by a place in the file (records inside it likewise)."""
        out = bytearray(bytes(made))
        for name, kind in made._fields_:
            offset = getattr(type(made), name).offset
            if kind is forward.ptr:
                address = getattr(made, name) or 0
                if name == "many":
                    put = 1 if address else 0  # whether this product goes the file's way: the way itself is the build's
                elif name in NOT_THE_FILES:
                    put = 0
                else:
                    put = where(address)
                out[offset:offset + 8] = struct.pack("<Q", put)
            elif isinstance(kind, type) and issubclass(kind, ctypes.Structure):
                inner = record(getattr(made, name))
                out[offset:offset + len(inner)] = inner
        return bytes(out)

    model = record(whole.model)
    layers = b"".join(record(whole.made[number]) for number in range(whole.layers))
    size = -(-at[0] // ALIGNED) * ALIGNED
    way, below = ((found.name if found else "").encode() for found in (whole.way, whole.below))
    if max(len(way), len(below)) >= 64:
        raise ValueError("the way's name is too long for the file")
    said = holds.encode()
    if len(said) >= 32:
        raise ValueError("what the model holds is said in too many characters for the file")
    head = MAGIC + struct.pack("<8Q", VERSION, ctypes.sizeof(forward.Model), ctypes.sizeof(forward.Layer), ctypes.sizeof(forward.Product),
                               whole.layers, model_at, layers_at, size) + way.ljust(64, b"\0") + below.ljust(64, b"\0") + said.ljust(32, b"\0")
    with open(path, "wb") as file:
        file.truncate(size)
        file.seek(0)
        file.write(head)
        file.seek(model_at)
        file.write(model)
        file.seek(layers_at)
        file.write(layers)
        for address, start in placed.items():
            file.seek(start)
            file.write(memoryview(np.ascontiguousarray(numbers[address])).cast("B"))
    return size


def lay(core, numbers, to=None) -> tuple[pathlib.Path, int]:
    """Lay the model in the file ``numbers`` out as ``core`` (a ``forward.Processor``) computes it on this
    machine, and write it where that core keeps such files (or ``to``). It is written under another name and
    then given its own, so whoever opens it finds the old one whole or the new one whole. A program that has
    the old one mapped goes on computing from it where the system lets a mapped file be replaced; where it
    does not (Windows), this raises ``OSError`` saying so, and the old file stays. Gives where it is and its
    bytes."""
    numbers = pathlib.Path(numbers)
    to = pathlib.Path(to) if to is not None else pathlib.Path((core.laid or forward.beside)(numbers))
    made = to.with_name(f"{to.name}.{os.getpid()}")
    with np.load(numbers) as arrays:
        whole = core.open(arrays)  # from its numbers, whatever lies laid out already
        written_as_one_file(whole)  # (before any of it is brought into memory)
        for piece in [*range(whole.layers), "table", "scores"]:
            whole.hold(piece)
        try:
            size = write(whole, made, what.of(arrays))
            try:
                os.replace(made, to)
            except OSError as error:
                raise OSError(f"{to} could not be replaced ({error}): a device that computes from it has it mapped; stop the device and lay the model out again") from None
        finally:
            made.unlink(missing_ok=True)
    return to, size


def opened(lib, path, threads=(1, 1)):
    """The file opened by the C side (for setting it against the model it was written from): what
    ``lib.image_model`` and ``lib.image_close`` take. Raises ``ValueError`` with the C side's words if it will not."""
    why = ctypes.create_string_buffer(200)
    image = lib.image_open(str(path).encode(), threads[0], threads[1], why, len(why))
    if not image:
        raise ValueError(f"{path}: {why.value.decode()}")
    return image


if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) < 2:
        sys.exit(__doc__)
    core, unused = forward.Processor(), 0
    for name in sys.argv[1:]:
        began = time.perf_counter()
        to, size = lay(core, name)
        took = time.perf_counter() - began
        with np.load(name) as arrays:
            mapped = core.open(arrays, beside=name)  # as a device will open it: says so if the file just written is not used
            print(f"{name}: laid out in {to} ({size / 2**30:.2f} GiB, {took:.1f} s); {'mapped' if isinstance(mapped, forward.Mapped) else 'NOT USED'}: {mapped.went()}")
            if isinstance(mapped, forward.Mapped):
                mapped.close()
            else:
                unused += 1
    core.close()
    sys.exit(1 if unused else 0)  # a file that a device here would not use is not what was asked for
