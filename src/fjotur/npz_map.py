"""An array of a ``.npz`` mapped where it lies in the file, not read into memory.

``numpy.savez`` stores each array uncompressed, as a ``.npy`` file inside the zip: its bytes are in the ``.npz``
as they are in memory. So a table too large to read whole (a model's word table, gigabytes) is mapped there, read a
row at a time as it is used, kept in the system's page cache and given back when memory is wanted, with no second
copy on the disk. An array stored compressed cannot be mapped and is refused, rather than read whole unasked.
"""

from __future__ import annotations

import pathlib
import struct
import zipfile

import numpy as np

_LOCAL = struct.Struct("<IHHHHHIIIHH")  # a zip member's local header: its signature first, its name and extra lengths last
_SIGNATURE = 0x04034B50


class NotMappable(ValueError):
    pass


def mapped(path: str | pathlib.Path, name: str) -> np.memmap:
    """The array ``name`` of the ``.npz`` at ``path``, read-only, mapped in place."""
    with zipfile.ZipFile(path) as z:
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
        f.seek(info.header_offset + _LOCAL.size + local[9] + local[10])  # past the name and the extra field this header has
        version = np.lib.format.read_magic(f)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if version == (1, 0)
                                 else np.lib.format.read_array_header_2_0(f))
        if dtype.hasobject:
            raise NotMappable(f"{name} in {path} holds Python objects")
        offset = f.tell()
    return np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=shape, order="F" if fortran else "C")
