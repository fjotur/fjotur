"""An array of a ``.npz`` mapped where it lies in the file, not read into memory.

``numpy.savez`` stores each array uncompressed, as a ``.npy`` file inside the zip: its bytes are in the ``.npz``
as they are in memory. So a table too large to read whole (a model's word table, gigabytes) is mapped there, read a
row at a time as it is used, kept in the system's page cache and given back when memory is wanted, with no second
copy on the disk. An array stored compressed cannot be mapped and is refused, rather than read whole unasked.
"""

from __future__ import annotations

import functools
import io
import math
import pathlib
import struct
import zipfile

import numpy as np

_LOCAL = struct.Struct("<IHHHHHIIIHH")  # a zip member's local header: its signature first, its name and extra lengths last
_SIGNATURE = 0x04034B50


_LONGEST_HEADER = 10000  # bytes: what numpy itself reads of a header from a file it is not told to trust


class NotMappable(ValueError):
    pass


def header(file) -> tuple:
    """The shape, whether by columns, and the kind of number of the array whose ``.npy`` begins where ``file`` stands,
    which is left where its numbers begin. A model's file has an array for every matrix of every expert, a hundred
    thousand and more, and they say one of a few dozen things: each is worked out once. ``NotMappable`` for one that is
    not of plain numbers, or is written in a way ``numpy.savez`` does not write a model's."""
    version = np.lib.format.read_magic(file)
    if version not in ((1, 0), (2, 0)):
        raise NotMappable(f"an array written in version {version[0]}.{version[1]} of the format, which no model's file is")
    length = struct.Struct("<H" if version == (1, 0) else "<I")
    said = file.read(length.size)
    if len(said) != length.size or length.unpack(said)[0] > _LONGEST_HEADER:
        raise NotMappable("an array whose header ends early or is too long")
    said += file.read(length.unpack(said)[0])
    if len(said) != length.size + length.unpack(said[:length.size])[0]:
        raise NotMappable("an array whose header ends early")
    return _read(version == (1, 0), said)


@functools.lru_cache(maxsize=1024)
def _read(first: bool, said: bytes) -> tuple:
    shape, by_columns, kind = (np.lib.format.read_array_header_1_0 if first else np.lib.format.read_array_header_2_0)(io.BytesIO(said))
    if kind.hasobject or kind.fields is not None:
        raise NotMappable("an array that holds Python objects or records, not numbers")
    return shape, by_columns, kind


def first_of(arrays, name: str) -> tuple:
    """The kind of number of the array ``name``, its shape, and the first of its numbers where they are whole and there is
    one (else None): of a file opened and not read (``numpy.load``), or of arrays by name. A file has such a small array for
    every matrix kept in runs, tens of thousands."""
    opened = getattr(arrays, "zip", None)
    if opened is None:
        held = np.asarray(arrays[name])
        return held.dtype, held.shape, int(held.reshape(-1)[0]) if held.dtype.kind in "iu" and held.size else None
    with opened.open(name + ".npy") as member:
        shape, _, kind = header(member)
        first = member.read(kind.itemsize) if kind.kind in "iu" and all(shape) else b""
        return kind, shape, int(np.frombuffer(first, dtype=kind)[0]) if first and len(first) == kind.itemsize else None


def mapped(path: str | pathlib.Path, name: str) -> np.memmap:
    """The array ``name`` of the ``.npz`` at ``path``, read-only, mapped in place."""
    return mapped_together(path, (name,))[name]


def mapped_together(path: str | pathlib.Path, names) -> dict[str, np.memmap]:
    """``mapped`` for each of ``names``, the file's list read once."""
    with zipfile.ZipFile(path) as z:
        return {name: _mapped(path, name, z) for name in names}


def _mapped(path, name: str, z: zipfile.ZipFile) -> np.memmap:
    try:
        info = z.getinfo(name + ".npy")
    except KeyError:
        raise NotMappable(f"{path} has no array {name}") from None
    if info.compress_type != zipfile.ZIP_STORED:
        raise NotMappable(f"{name} in {path} is compressed: it cannot be mapped (save it with numpy.savez)")
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        local = _LOCAL.unpack(f.read(_LOCAL.size))
        if local[0] != _SIGNATURE:
            raise NotMappable(f"{path}: no zip member where {name} should begin")
        start = info.header_offset + _LOCAL.size + local[9] + local[10]
        f.seek(start)  # past the name and the extra field this header has
        shape, fortran, dtype = header(f)
        offset = f.tell()
        taken = offset - start + dtype.itemsize * math.prod(shape)  # (whole numbers without an end: a product of 64 bits can come round to a small one)
        if taken != info.file_size or start + taken > f.seek(0, 2):
            raise NotMappable(f"{name} in {path}: its numbers take {taken} bytes by what it says of them, and it has {info.file_size}: the file is not a model's")
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")
