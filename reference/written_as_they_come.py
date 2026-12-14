"""A model's arrays written into its file as they are made, for a model too large to hold whole.

``integer_spec.export`` puts every array of a model into a mapping by name, and a model's file (an ``.npz``) is
those arrays. Kept in memory until the last is made, they are the file's size in memory at once. ``AsTheyCome``
is such a mapping that writes each large array into the file when it is given, and gives it back from where it
lies there (the file's own bytes, mapped, read only). The small ones (grids, tables, a layer's numbers, which are
read back and changed while the model is written) stay in memory and are written when the file is closed.

The file is the one ``numpy.savez`` writes of the same arrays, but for the order they lie in: each array as
numpy writes one, stored as it is. Whoever reads a model's file reads its arrays by name.
"""

from __future__ import annotations

import collections.abc
import os
import pathlib
import struct
import zipfile

import numpy as np

LARGE = 64 << 20  # an array of this many bytes or more is written when it comes


class AsTheyCome(collections.abc.MutableMapping):
    def __init__(self, path, large: int = LARGE) -> None:
        """``path``: the model's file. It is written beside itself (``.part``) and given its name when closed, so a
        run that ends early leaves no file that looks like a model. ``large``: see ``LARGE``."""
        self.to, self.large = pathlib.Path(path), large
        self.path = self.to.with_name(self.to.name + ".part")
        self.small: dict = {}
        self.lying: dict = {}  # name -> where its numbers begin in the file, their shape and kind
        self.file = zipfile.ZipFile(self.path, "w", zipfile.ZIP_STORED, allowZip64=True)

    def _write(self, name, value) -> None:
        with self.file.open(name + ".npy", "w", force_zip64=True) as member:
            np.lib.format.write_array(member, np.asanyarray(value), allow_pickle=False)

    def __setitem__(self, name, value) -> None:
        if self.file is None:
            raise ValueError(f"{self.to.name} is written: nothing more goes into it")
        if name in self.lying:
            raise ValueError(f"{name} lies in the file already: an array that large is written once, and not changed after")
        value = np.asanyarray(value)
        if value.nbytes < self.large:
            self.small[name] = value
            return
        self.small.pop(name, None)
        self._write(name, value)
        self.file.fp.flush()
        # where its numbers lie: past the member's own header in the file, and past the array's
        with open(self.path, "rb") as file:
            file.seek(self.file.getinfo(name + ".npy").header_offset)
            head = file.read(30)
            file.seek(sum(struct.unpack("<2H", head[26:30])), os.SEEK_CUR)
            version = np.lib.format.read_magic(file)
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(file) if version == (1, 0) else np.lib.format.read_array_header_2_0(file)
            assert not fortran and shape == value.shape and dtype == value.dtype, (name, shape, dtype)
            self.lying[name] = (file.tell(), shape, dtype)

    def __getitem__(self, name):
        if name in self.small:
            return self.small[name]
        at, shape, dtype = self.lying[name]
        return np.memmap(self.path, dtype=dtype, mode="r", offset=at, shape=shape)

    def __delitem__(self, name) -> None:
        if name in self.lying:
            raise ValueError(f"{name} lies in the file already, and is not taken out of it")
        del self.small[name]

    def __iter__(self):
        yield from self.lying
        yield from self.small

    def __len__(self) -> int:
        return len(self.lying) + len(self.small)

    def close(self) -> None:
        """Write the small arrays as they are now and give the file its name. The arrays are read as before."""
        if self.file is None:
            return
        for name, value in self.small.items():
            self._write(name, value)
        self.file.close()
        self.file = None
        os.replace(self.path, self.to)
        self.path = self.to

    def abandon(self) -> None:
        """Leave nothing behind of a file that was not finished."""
        if self.file is not None:
            self.file.close()
            self.file = None
            self.path.unlink(missing_ok=True)
