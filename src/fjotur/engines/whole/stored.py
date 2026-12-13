"""A model's arrays where they lie in its file of numbers.

The file is a zip of arrays, each kept as it is (not compressed). Read through the zip, an array is copied out of
the file and every byte of it summed for the zip's check: for a model's weights that is most of what loading
them takes, and it checks what was checked when the file came (whoever fetched it verified the whole of it).
Here an array is given as the file's own bytes, mapped: nothing is copied until whoever takes it reads it, and it
is read once, by whatever carries it to where it is computed.

Only the arrays that lie in the file as they are; anything else is not among what this gives, and is read
through the file as ever.

The file is opened here for itself each time, never through what another reader of it has open: mapping a file
moves where its reader stands in it on some systems, and the other reader would read on from the wrong place.
"""

from __future__ import annotations

import mmap
import os
import pathlib
import struct
import zipfile

import numpy as np

LOCAL = struct.Struct("<4s22xHH")  # before each array in the file: a mark, then (among the rest) how long its name and what follows it are


def _seen(file) -> tuple:
    seen = os.fstat(file.fileno())
    return seen.st_size, seen.st_mtime_ns


class Stored:
    """The arrays of a file of numbers that can be had where they lie. An array given is mapped by itself and for
    as long as it is kept, so nothing of the file stays open or mapped after the last of them is dropped; written
    to, it would change nothing but itself."""

    def __init__(self, path: pathlib.Path, seen: tuple, at: dict) -> None:
        # ``at``: name -> where its numbers start in the file, their type, shape, and whether they lie column by column
        self.path, self.seen, self.at = path, seen, at

    def get(self, name):
        """The array of that name, mapped; None if it is not one that lies in the file as it is, or the file there
        now is not the one these places were read from (it is then for whoever asks to read it another way)."""
        if name not in self.at:
            return None
        start, dtype, shape, by_columns = self.at[name]
        count = int(np.prod(shape, dtype=np.int64))
        if not count:
            return np.zeros(shape, dtype=dtype)
        page = start - start % mmap.ALLOCATIONGRANULARITY  # a mapping starts where the system lets one start
        try:
            with open(self.path, "rb") as file:
                if _seen(file) != self.seen:
                    return None
                mapped = mmap.mmap(file.fileno(), start - page + count * dtype.itemsize, access=mmap.ACCESS_COPY, offset=page)
        except (OSError, ValueError):
            return None
        return np.frombuffer(mapped, dtype=dtype, count=count, offset=start - page).reshape(shape, order="F" if by_columns else "C")


    def together(self) -> "Together | None":
        """Every one of them in one mapping of the whole file: for whoever takes thousands (a processor's core
        keeps tens of thousands of a mixture's arrays; a mapping and an opening of the file to each is too many).
        None where the file there now is not the one these places were read from, or cannot be mapped."""
        try:
            with open(self.path, "rb") as file:
                if _seen(file) != self.seen:
                    return None
                return Together(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ), self.at)
        except (OSError, ValueError):
            return None


class Together:
    """A file's arrays where they lie, all in one mapping of the file that nothing can write through: what is
    given is the file's own pages, which the system reads when they are first touched, keeps while it has room,
    and drops and reads again when it has not (nothing of them is the process's to be swapped out). The file
    stays mapped while this or any array it gave is kept."""

    def __init__(self, mapped, at: dict) -> None:
        self.mapped, self.at = mapped, at

    def get(self, name, dtype=None):
        """The array of that name as it lies in the file, not to be written to. None if it does not lie there as
        it is, or (``dtype`` given) is not kept as numbers of that kind, row after row, each starting where such
        a number may: whoever asks then reads it another way."""
        if name not in self.at:
            return None
        start, kept_as, shape, by_columns = self.at[name]
        if dtype is not None and (kept_as != np.dtype(dtype) or (by_columns and len(shape) > 1) or start % kept_as.itemsize):
            return None
        count = int(np.prod(shape, dtype=np.int64))
        if not count:
            return np.zeros(shape, dtype=kept_as)
        return np.frombuffer(self.mapped, dtype=kept_as, count=count, offset=start).reshape(shape, order="F" if by_columns else "C")


def where_they_lie(path) -> Stored | None:
    """``path``: a file of numbers as ``numpy.savez`` writes one. None where it cannot be read as such a file:
    everything is then read through the file."""
    path, at = pathlib.Path(path), {}
    try:
        with open(path, "rb") as file, zipfile.ZipFile(file) as inside:
            seen = _seen(file)
            if not seen[0]:
                return None
            whole = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)  # only to read where each array starts
            try:
                for member in inside.infolist():
                    if member.compress_type != zipfile.ZIP_STORED or member.flag_bits & 1 or not member.filename.endswith(".npy"):
                        continue
                    # What stands before the array is read where it stands: the list at the end of the file need
                    # not say the same of it (a large file's list carries more).
                    mark, name, more = LOCAL.unpack_from(whole, member.header_offset)
                    if mark != b"PK\x03\x04":
                        continue
                    data = member.header_offset + LOCAL.size + name + more
                    whole.seek(data)
                    version = np.lib.format.read_magic(whole)
                    if version not in ((1, 0), (2, 0)):
                        continue
                    shape, by_columns, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(whole)
                    start = whole.tell()
                    if dtype.hasobject or start - data + int(np.prod(shape, dtype=np.int64)) * dtype.itemsize != member.file_size:
                        continue
                    at[member.filename[:-len(".npy")]] = (start, dtype, shape, by_columns)
            finally:
                whole.close()
    except (OSError, ValueError, struct.error, zipfile.BadZipFile):
        return None
    return Stored(path, seen, at)
