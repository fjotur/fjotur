"""Sums of 8-bit by 8-bit products on a card, by the card maker's own library.

The library a card multiplies matrices with has a product of 8-bit numbers whose sums are 32-bit whole numbers
(cublasLt), exact as long as a sum fits 32 bits. PyTorch carries the library and offers its products of
floating point; of this one it has only a private wrapper (``torch._int_mm``) that takes fewer shapes: none of
16 positions or fewer, which is what jobs computed side by side are. So the library is called here directly, on
the stream PyTorch is using: its steps take their place among PyTorch's own and are recorded and played back
with them.

With it the weights are read as the bytes they are, for one position or for hundreds, and nothing is kept as
floating point. Where the library cannot be found or will not take a product, ``ByteProducts.here`` or ``of``
gives None and the products go the way they went without it.
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
import warnings

BYTES, WHOLE_32, SUMS_IN_32, AS_IT_IS, TURNED, OF_FIRST, OF_SECOND = 3, 10, 72, 0, 1, 3, 4  # the library's names for these, as numbers
WORKING_ROOM = 32 << 20  # bytes the library may use while it works
ROWS = 16  # rows are given to the library a whole number of these at a time


def library_files(lib: str, windows: bool) -> list[str]:
    """Where PyTorch's own copy of cublasLt is: beside its own libraries on Windows; on Linux in one of NVIDIA's
    packages beside PyTorch, ``nvidia/cublas/lib`` up to CUDA 12 and ``nvidia/cu13/lib`` from 13 on."""
    if windows:
        return sorted(glob.glob(os.path.join(lib, "cublasLt64_*.dll")))
    return sorted(glob.glob(os.path.join(lib, "libcublasLt.so*")) + glob.glob(os.path.join(lib, "..", "..", "nvidia", "*", "lib", "libcublasLt.so*")))


class ByteProducts:
    def __init__(self, torch) -> None:
        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        found = library_files(lib, sys.platform == "win32")
        self.t, self.lt, self.handle = torch, ctypes.CDLL(found[0]), ctypes.c_void_p()
        self.lt.cublasLtMatmulDescCreate.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.lt.cublasLtMatmulDescSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        self.lt.cublasLtMatrixLayoutCreate.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64]
        self.lt.cublasLtMatmul.argtypes = [ctypes.c_void_p] * 13 + [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        if self.lt.cublasLtCreate(ctypes.byref(self.handle)):
            raise RuntimeError("the card's library would not start")
        self.one, self.nothing = ctypes.c_int32(1), ctypes.c_int32(0)
        self.described: dict = {}  # rows, columns, positions -> how the library is told of them; None: it does not take them
        self.room = None

    @classmethod
    def here(cls, torch):
        return cls.tried(torch)[0]

    @classmethod
    def tried(cls, torch):
        """The product of bytes where it can be called, or None; and, where it cannot, why in a few words."""
        try:
            return cls(torch), ""
        except IndexError:
            return None, "the card maker's library (cublasLt) is not among the files this PyTorch came with"
        except OSError as error:
            return None, f"the card maker's library could not be loaded: {error}"
        except AttributeError as error:
            return None, f"the card maker's library has no product of bytes to call ({error})"
        except RuntimeError as error:
            return None, str(error)

    @property
    def refused(self) -> list:
        """The products (rows, columns, positions) the library did not take: those went the way without it."""
        return sorted(key for key, told in self.described.items() if told is None)

    def _refused(self, key) -> None:
        self.described[key] = None  # said once, and not asked again
        rows, cols, positions = key
        if rows < ROWS:  # fewer rows than it is given at a time (the one row a shared expert is counted by): little to sum either way, and nothing to tell
            return
        warnings.warn(f"the card's library does not take a product of bytes of {rows} rows by {cols} columns for {positions} positions: "
                      "those sums go by floating point (the same sums, more slowly)", stacklevel=3)

    def _told(self, rows: int, cols: int, positions: int):
        """The product, as the library is told of it: the weights (columns x rows, as it counts) turned, against the
        values (columns x positions), into rows x positions: which is positions x rows as PyTorch lays them."""
        lt, product, first, second, sums = self.lt, *(ctypes.c_void_p() for _ in range(4))
        failed = lt.cublasLtMatmulDescCreate(ctypes.byref(product), SUMS_IN_32, WHOLE_32)
        for which, how in ((OF_FIRST, TURNED), (OF_SECOND, AS_IT_IS)):
            failed = failed or lt.cublasLtMatmulDescSetAttribute(product, which, ctypes.byref(ctypes.c_int32(how)), 4)
        failed = failed or lt.cublasLtMatrixLayoutCreate(ctypes.byref(first), BYTES, cols, rows, cols)
        failed = failed or lt.cublasLtMatrixLayoutCreate(ctypes.byref(second), BYTES, cols, positions, cols)
        failed = failed or lt.cublasLtMatrixLayoutCreate(ctypes.byref(sums), WHOLE_32, rows, positions, rows)
        return None if failed else (product, first, second, sums)

    def of(self, weights, values):
        """``weights``: runs x rows x columns, bytes; ``values``: runs x positions x columns, bytes. Gives each run's
        sums, runs x positions x rows (64-bit, as the steps after take them), or None where the library does not
        take such a product. A run's sum must fit 32 bits (1024 columns of 8-bit by 8-bit do).

        The library takes some counts of rows only for a few positions (on the one card this was tried on: any
        count for 5 positions, but for 64 only 4, 8 and multiples of 16 of those tried). So rows that are not a
        whole number of ``ROWS`` are taken in two products: all the whole ``ROWS`` there are, and the last ``ROWS``
        rows again, of which the ones not yet had are kept."""
        sums = self.sums(weights, values)
        return None if sums is None else sums.long()

    def sums(self, weights, values):
        """The same sums as the library gives them: 32-bit, which is all a run's sum takes. For a step that ends
        them itself (a kernel of the card's own), a quarter of what the 64-bit ones are to read."""
        t = self.t
        rows = weights.shape[1]
        over = rows % ROWS
        if not over or rows < ROWS:
            return self._of(weights, values, 0, rows)
        most, last = self._of(weights, values, 0, rows - over), self._of(weights, values, rows - ROWS, ROWS)
        if most is None or last is None:
            return None
        sums = t.empty((*most.shape[:2], rows), dtype=t.int32, device=weights.device)
        sums[..., :rows - over], sums[..., rows - over:] = most, last[..., ROWS - over:]
        return sums

    def _of(self, weights, values, first: int, rows: int):
        """The sums of ``rows`` rows of each run's weights from row ``first`` on, as the library gives them (32-bit)."""
        t = self.t
        runs, all_rows, cols = weights.shape
        positions = values.shape[1]
        key = (rows, cols, positions)
        if key not in self.described:
            self.described[key] = self._told(*key)
            if self.described[key] is None:
                self._refused(key)
        if self.described[key] is None:
            return None
        if self.room is None:
            self.room = t.empty(WORKING_ROOM, dtype=t.uint8, device=weights.device)
        product, a, b, sums = self.described[key]
        out = t.empty((runs, positions, rows), dtype=t.int32, device=weights.device)
        stream = t.cuda.current_stream().cuda_stream
        for run in range(runs):
            into = out.data_ptr() + 4 * run * positions * rows
            if self.lt.cublasLtMatmul(self.handle, product, ctypes.addressof(self.one), weights.data_ptr() + (run * all_rows + first) * cols, a,
                                      values.data_ptr() + run * positions * cols, b, ctypes.addressof(self.nothing), into, sums, into, sums,
                                      None, self.room.data_ptr(), self.room.numel(), stream):
                self._refused(key)
                return None
        return out
