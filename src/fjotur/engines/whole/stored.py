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

import math
import mmap
import os
import pathlib
import struct
import zipfile

import numpy as np

from ...npz_map import header

LOCAL = struct.Struct("<4s22xHH")  # before each array in the file: a mark, then (among the rest) how long its name and what follows it are


class NotAModels(ValueError):
    """The file's members are not a model's file's: each array once, as the member called by its name and ".npy",
    and called so where it lies."""


def members(inside: zipfile.ZipFile) -> dict:
    """Every array of a file of arrays by its name, as the member the file's list has for it. A model's file has
    each array once, as the member called by its name and ".npy": in one with a member called otherwise, or two
    by one name, an array asked for by its name need not be the one that was looked at, and the file is refused
    (``NotAModels``). Whoever looks at an array or takes it where it lies goes by the member given here, and
    whoever reads one by its name then reads that member: there is no other by the name."""
    found = {}
    for listed in inside.infolist():
        name = listed.filename
        called = name.removesuffix(".npy")
        if called == name or called in found:
            raise NotAModels(f"{name}: an array of a model's file is one member, called by its name and '.npy', and this one "
                             f"{'is not called so' if called == name else 'comes twice'}: the file is not a model's")
        found[called] = listed
    return found


def _called_there(written: bytes, listed: zipfile.ZipInfo) -> bool:
    """The name before a member where it lies is the one the file's list has for it (as the zip's own reader asks)."""
    try:
        return written.decode("utf-8" if listed.flag_bits & 0x800 else "cp437") == listed.orig_filename
    except UnicodeDecodeError:
        return False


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


    def read_through(self) -> "ReadThrough | None":
        """Every one of them as the bytes it is in the file, to be read through once from first to last (for what
        the file holds to be said, ``holds.of``). None where the file there now is not the one these places were
        read from, or cannot be opened."""
        try:
            file = open(self.path, "rb", buffering=0)
        except OSError:
            return None
        if _seen(file) != self.seen:
            file.close()
            return None
        return ReadThrough(file, self.at)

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


class ReadThrough:
    """A file's arrays as their bytes, read from the file a piece at a time as any reader of a file reads it.

    Not mapped, though a mapping would give the same bytes: a mapped page that has been read is the process's own
    to the system until the mapping goes, so a file read through that way is, for as long as the reading takes,
    as much memory the machine counts as in use (a file of 28 GiB took a machine's free memory down by as much
    for the quarter of a minute it was read, and what else ran on the machine was told to make room). Read as a
    file, what has been read is the system's to keep or drop, and nothing of it is this process's but the one
    piece in hand."""

    def __init__(self, file, at: dict, piece: int = 8 << 20) -> None:
        self.file, self.at, self.piece = file, at, bytearray(piece)

    def __enter__(self) -> "ReadThrough":
        return self

    def __exit__(self, *raised) -> None:
        self.file.close()

    def pieces(self, name):
        """The bytes of the array of that name, row after row, a piece at a time (each piece is only good until the
        next is asked for). None if the array does not lie in the file so: whoever asks then reads it another way."""
        if name not in self.at:
            return None
        start, kept_as, shape, by_columns = self.at[name]
        if by_columns and len(shape) > 1:
            return None
        return self._read(start, int(np.prod(shape, dtype=np.int64)) * kept_as.itemsize)

    def _read(self, start, left):
        self.file.seek(start)
        into = memoryview(self.piece)
        while left:
            got = self.file.readinto(into[:min(left, len(into))])
            if not got:
                raise OSError("the file ends before the array it was said to hold")
            left -= got
            yield into[:got]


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
    everything is then read through the file. A file whose members are not a model's file's (``members``), or
    in which an array goes by another name where it lies than in the file's list, is refused (``NotAModels``)
    whoever asks and whatever was looked at before: what is given where it lies is then the array of that name
    and no other."""
    path, at = pathlib.Path(path), {}
    try:
        with open(path, "rb") as file, zipfile.ZipFile(file) as inside, open(path, "rb") as whole:
            seen = _seen(file)
            if not seen[0]:
                return None
            # Where each array starts is read from the file as a file (a reader of its own beside the zip's): mapped
            # to be read, a file of a hundred thousand arrays has a page of each touched, and those are the
            # process's own until the mapping goes (2 GiB of a 28 GiB file, for the seconds this takes).
            for called, member in members(inside).items():
                if member.compress_type != zipfile.ZIP_STORED or member.flag_bits & 1:
                    continue
                # What stands before the array is read where it stands: the list at the end of the file need
                # not say the same of it (a large file's list carries more).
                whole.seek(member.header_offset)
                before = whole.read(LOCAL.size)
                if len(before) != LOCAL.size:
                    continue
                mark, name, more = LOCAL.unpack(before)
                if mark != b"PK\x03\x04":
                    continue
                if not _called_there(whole.read(name), member):
                    raise NotAModels(f"{member.filename}: where it lies in the file this member goes by another name than in the file's list: the file is not a model's")
                data = member.header_offset + LOCAL.size + name + more
                whole.seek(data)
                shape, by_columns, dtype = header(whole)
                start = whole.tell()
                # Counted as the reader of one array counts it (``npz_map.mapped``): in whole numbers without an
                # end (a product of 64 bits can come round to a small one), and held to the file's own length.
                taken = start - data + dtype.itemsize * math.prod(shape)
                if dtype.hasobject or taken != member.file_size or data + taken > seen[0]:
                    continue
                at[called] = (start, dtype, shape, by_columns)
    except NotAModels:
        raise
    except (OSError, ValueError, struct.error, zipfile.BadZipFile):
        return None
    return Stored(path, seen, at)
