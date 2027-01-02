"""Sums of 8-bit by 8-bit products on a card, by the card maker's own library.

The library a card multiplies matrices with has a product of 8-bit numbers whose sums are 32-bit whole numbers
(cublasLt on NVIDIA's cards, hipBLASLt on AMD's), exact as long as a sum fits 32 bits. PyTorch carries the library and
offers its products of floating point; of this one it has only a private wrapper (``torch._int_mm``) that takes fewer
shapes: none of 16 positions or fewer, which is what jobs computed side by side are. So the library is called here
directly, on the stream PyTorch is using: its steps take their place among PyTorch's own and are recorded and played
back with them.

With it the weights are read as the bytes they are, for one position or for hundreds, and nothing is kept as
floating point. Where the library cannot be found or will not take a product, ``ByteProducts.tried`` or ``of``
gives None and the products go the way they went without it.

``ByteProducts`` is what every maker's have in common: what is asked, what is remembered of it, and the room the
library works in. What differs is a ``Library``, one for each maker's, which the maker hands over (``makers``).
"""

from __future__ import annotations

import ctypes
import glob
import os
import sys
import threading
import warnings
import weakref

TRIED_ON = ((48, 5), (33, 2), (33, 17))  # rows and positions of the products a library is held to before it is used


class Unusable(RuntimeError):
    """The library is there and does not do what is asked of it: it did not start, failed, or gave wrong sums."""


class Library:
    """One maker's library of products, called by the names, numbers and rules that are its own. The two makers' take
    the same arguments in the same order, so what they are called with is written once; neither one's numbers are the
    other's, so each says all of its own."""

    name: str
    begins: str  # what its functions' names begin with
    BYTES: int  # its numbers: a signed byte, a 32-bit whole number, sums kept in 32-bit whole numbers,
    WHOLE_32: int
    SUMS_IN_32: int
    AS_IT_IS: int  # a matrix as it lies and turned, and which matrix is meant
    TURNED: int
    OF_FIRST: int
    OF_SECOND: int
    DOES_NOT_TAKE: frozenset  # what it answers to a product it has no way to do: any other answer is a failure
    ROWS: int  # rows are given to it a whole number of these at a time
    ROOM: int  # bytes of the card's memory it may use while it works

    def __init__(self, path: str) -> None:
        self.handle, self.one_at_a_time = ctypes.c_void_p(), threading.Lock()  # (cards opened in one process share it)
        lt = ctypes.CDLL(path)
        asked = lambda what: getattr(lt, self.begins + what)  # noqa: E731
        self.create, self.product, self.product_is, self.layout, self.multiply, self.product_gone, self.layout_gone = (asked(what) for what in (
            "Create", "MatmulDescCreate", "MatmulDescSetAttribute", "MatrixLayoutCreate", "Matmul", "MatmulDescDestroy", "MatrixLayoutDestroy"))
        self.product_gone.argtypes = self.layout_gone.argtypes = [ctypes.c_void_p]
        self.create.argtypes = [ctypes.c_void_p]
        self.product.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        self.product_is.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
        self.layout.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64]
        self.multiply.argtypes = [ctypes.c_void_p] * 13 + [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]

    @classmethod
    def found(cls, torch, device) -> str:
        """Where PyTorch's own copy of it is. Raises LookupError, saying why, where there is none to use on ``device``."""
        raise NotImplementedError


class CublasLt(Library):
    """NVIDIA's. It takes some counts of rows only for a few positions (on the one card this was tried on: any count
    for 5 positions, but for 64 only 4, 8 and multiples of 16 of those tried). Sums in 32-bit whole numbers it does only
    of bytes that begin at a multiple of 4, in rows that are one long (its documentation, on the type the sums are
    computed in; and so it was seen to be): what a model's products are."""

    name, begins = "cublasLt", "cublasLt"
    BYTES, WHOLE_32, SUMS_IN_32, AS_IT_IS, TURNED, OF_FIRST, OF_SECOND = 3, 10, 72, 0, 1, 3, 4
    DOES_NOT_TAKE = frozenset({15})
    ROWS, ROOM = 16, 32 << 20

    @classmethod
    def found(cls, torch, device) -> str:
        files = library_files(os.path.join(os.path.dirname(torch.__file__), "lib"), sys.platform == "win32")
        if not files:
            raise LookupError("the card maker's library (cublasLt) is not among the files this PyTorch came with")
        return files[0]


class HipblasLt(Library):
    """AMD's. Tried on an RX 9060 XT (gfx1200; hipBLASLt 1.0.5 of ROCm 10.2): every count of rows, columns and
    positions tried was taken and exact, with no room to work in (and no slower for it: PyTorch's own call, which gives it
    some, took longer for each of five shapes). AMD's
    table of what its product takes has no row for bytes, so what stands for these sums is that they were compared. To
    kinds of number it has no product of it answers that something failed inside it (6), not that they are not supported
    (7). That is what it says of any failure, so it is taken for one: a card that has no such product is found out
    by the products tried first."""

    name, begins = "hipBLASLt", "hipblasLt"
    BYTES, WHOLE_32, SUMS_IN_32, AS_IT_IS, TURNED, OF_FIRST, OF_SECOND = 3, 10, 9, 111, 112, 0, 1
    DOES_NOT_TAKE = frozenset({7})
    ROWS, ROOM = 1, 0
    TRIED = ("gfx1200",)  # the cards its products were compared on: on any other they are not used

    @classmethod
    def found(cls, torch, device) -> str:
        kind = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").split(":")[0]
        if kind not in cls.TRIED:
            raise LookupError(f"the card maker's product of bytes (hipBLASLt) has not yet been checked on this kind of card ({kind or 'not said'})")
        loaded = loaded_from("libhipblaslt.so")
        if loaded is None:
            raise LookupError("the card maker's library (hipBLASLt) is not among those this PyTorch has loaded")
        return loaded


def library_files(lib: str, windows: bool) -> list[str]:
    """Where PyTorch's own copy of cublasLt is: beside its own libraries on Windows; on Linux in one of NVIDIA's
    packages beside PyTorch, ``nvidia/cublas/lib`` up to CUDA 12 and ``nvidia/cu13/lib`` from 13 on."""
    if windows:
        return sorted(glob.glob(os.path.join(lib, "cublasLt64_*.dll")))
    return sorted(glob.glob(os.path.join(lib, "libcublasLt.so*")) + glob.glob(os.path.join(lib, "..", "..", "nvidia", "*", "lib", "libcublasLt.so*")))


def loaded_from(name: str, maps: str = "/proc/self/maps") -> str | None:
    """The file a library already in this process came from (Linux), or None. PyTorch for AMD's cards loads its copy
    as it starts, from its own packages or from the system's ROCm: a second copy beside it would be another library."""
    try:
        with open(maps, encoding="utf-8", errors="replace") as lines:
            files = [line.split(None, 5)[5].strip() for line in lines if len(line.split(None, 5)) == 6]
    except OSError:
        return None
    return next((file for file in files if os.path.basename(file).startswith(name)), None)


STARTED: dict = {}  # library, its file, card -> the library as it was started there
STARTING = threading.Lock()  # (two threads asking first at once would start it twice, each with a lock of its own)


def started(torch, library: type[Library], device, kept: dict) -> Library:
    """The library, started for a card once in a process and kept in ``kept``: it takes some of the card's memory each
    time it is started (34 MiB for hipBLASLt on the card this was seen on) and gives none back by itself."""
    path, number = library.found(torch, device), torch.device(device).index
    key = (library, path, torch.cuda.current_device() if number is None else number)
    with STARTING:
        if key not in kept:
            theirs = library(path)
            with torch.cuda.device(device):  # (it is started for the card that is current)
                failed = theirs.create(ctypes.byref(theirs.handle))
            if failed:
                raise Unusable(f"the card maker's library ({library.name}) would not start (it answered {failed})")
            kept[key] = theirs
        return kept[key]


def forgotten(library: Library, described: dict) -> None:
    """Gives back what the library made to be told of products by. (It reads them as it is called: a recorded pass
    does not.)"""
    while described:
        _, told = described.popitem()
        given_back(library, told)


def given_back(library: Library, told) -> None:
    for which, one in enumerate(told):
        if one.value:
            (library.layout_gone if which else library.product_gone)(one)


def begins_at(address: int) -> int:
    """The largest power of two, to 64, that this address is a whole number of."""
    return (address | 64) & -(address | 64)


class ByteProducts:
    """The product of bytes by one maker's library. One of these belongs to the one thread that computes on its card,
    as an engine has it. The library itself may be shared with others (a lock lets one at a time hand it a product),
    but the room it works in is this one's, and the card works on after the call: two threads on streams of their own
    would have two products in one room, whose sums come out wrong with no word."""

    def __init__(self, torch, library: Library) -> None:
        self.t, self.library = torch, library
        self.one, self.nothing = ctypes.c_int32(1), ctypes.c_int32(0)
        self.described: dict = {}  # rows, columns, positions -> how the library is told of them
        # Whether it takes a product turns on its shape and on where its bytes begin: so what it took and what it did
        # not is kept by rows, columns, positions, and what the weights' address and the values' are a whole number of.
        self.taken: set = set()
        self.not_taken: set = set()
        self.room = None
        weakref.finalize(self, forgotten, library, self.described).atexit = False

    @classmethod
    def tried(cls, torch, library: type[Library], device="cuda", checked: bool = True, kept: dict = STARTED):
        """The product of bytes where it can be called on ``device``, or None; and, where it cannot, why in a few words.
        ``checked``: it is first held to a few products worked out here, which uses the card; without that, all that
        is said is that the library is there."""
        try:
            products = cls(torch, started(torch, library, device, kept))
            if checked:
                products.check(device)
            return products, ""
        except LookupError as error:
            return None, str(error)
        except OSError as error:
            return None, f"the card maker's library ({library.name}) could not be loaded: {error}"
        except AttributeError as error:
            return None, f"the card maker's library ({library.name}) has no product of bytes to call ({error})"
        except Unusable as error:  # (anything else that goes wrong on the card meanwhile is no word on the library, and is raised)
            return None, str(error)

    def check(self, device) -> None:
        """A few products held against the same sums in 64-bit whole numbers on the processor. Raises ``Unusable``
        where one differs or is not taken. Among them the largest a sum of so many columns comes to, less a little: an
        odd number past 2^24, which goes wrong if any of it goes by 32-bit floating point."""
        t, cols = self.t, 2048
        at = t.arange(cols)
        for rows, positions in TRIED_ON:  # (no two rows alike, so that sums that come out in another's place are seen)
            weights, values = (((at * by + (at // 256 + by) * t.arange(many)[:, None]) % 256 - 128).to(t.int8) for many, by in ((rows, 37), (positions, 91)))
            for one in (weights, values):
                one[0], one[0, 0] = -128, -127
            sums = self.sums(weights[None].to(device), values[None].to(device))
            if sums is None:
                raise Unusable(f"the card maker's library ({self.library.name}) does not take the products it is tried on first")
            if not t.equal(sums[0].cpu().long(), values.long() @ weights.long().T):
                raise Unusable(f"the card maker's library ({self.library.name}) gives wrong sums for the products it is tried on first")
        forgotten(self.library, self.described)  # (what a model asks of it is told apart from this)
        self.taken.clear()
        self.not_taken.clear()

    @property
    def refused(self) -> list:
        """The products (rows, columns, positions, what the weights' and the values' addresses are a whole number of) the
        library did not take: those went the way without it."""
        return sorted(self.not_taken)

    def _not_done(self, key, answer: int) -> None:
        """The library answered something other than yes. That it has no way to do such a product is remembered, and
        those go the way without it; anything else, or a product it has done before, is a failure and is raised:
        taken for a refusal it would leave the card slow, or a recorded pass without a step, with nobody told."""
        rows, cols, positions, *begins = key
        begin = " and ".join(map(str, begins))
        if answer not in self.library.DOES_NOT_TAKE or key in self.taken:
            raise Unusable(f"the card maker's library ({self.library.name}) failed on a product of bytes of {rows} rows by {cols} columns for "
                            f"{positions} positions, at addresses that are a whole number of {begin} (it answered {answer})")
        self.not_taken.add(key)  # said once, and not asked again
        if rows < 16:
            return  # (the one row a shared expert is counted by, say): little to sum either way, and nothing to tell
        warnings.warn(f"the card's library does not take a product of bytes of {rows} rows by {cols} columns for {positions} positions, at addresses that are a whole number of {begin}: "
                      "those sums go by floating point (the same sums, more slowly)", stacklevel=3)

    def _told(self, rows: int, cols: int, positions: int):
        """The product, as the library is told of it: the weights (columns x rows, as it counts) turned, against the
        values (columns x positions), into rows x positions: which is positions x rows as PyTorch lays them. And what
        the library answered: 0, or why it could not be told (then nothing is kept of it)."""
        of, (product, first, second, sums) = self.library, (ctypes.c_void_p() for _ in range(4))
        failed = of.product(ctypes.byref(product), of.SUMS_IN_32, of.WHOLE_32)
        for which, how in ((of.OF_FIRST, of.TURNED), (of.OF_SECOND, of.AS_IT_IS)):
            failed = failed or of.product_is(product, which, ctypes.byref(ctypes.c_int32(how)), 4)
        failed = failed or of.layout(ctypes.byref(first), of.BYTES, cols, rows, cols)
        failed = failed or of.layout(ctypes.byref(second), of.BYTES, cols, positions, cols)
        failed = failed or of.layout(ctypes.byref(sums), of.WHOLE_32, rows, positions, rows)
        if failed:
            given_back(of, (product, first, second, sums))
        return (product, first, second, sums), failed

    def of(self, weights, values):
        """``weights``: runs x rows x columns, bytes; ``values``: runs x positions x columns, bytes. Gives each run's
        sums, runs x positions x rows (64-bit, as the steps after take them), or None where the library does not
        take such a product. A run's sum must fit 32 bits (1024 columns of 8-bit by 8-bit do).

        Rows that are not a whole number of the library's ``ROWS`` are taken in two products: all the whole ``ROWS``
        there are, and the last ``ROWS`` rows again, of which the ones not yet had are kept."""
        sums = self.sums(weights, values)
        return None if sums is None else sums.long()

    def sums(self, weights, values):
        """The same sums as the library gives them: 32-bit, which is all a run's sum takes. For a step that ends
        them itself (a kernel of the card's own), a quarter of what the 64-bit ones are to read.

        Where one of two products is not taken while a pass is recorded, the other stays in the pass and is played
        with it: it writes where it was given to write, before the steps that take that memory next, and nobody reads it."""
        t, at_a_time = self.t, self.library.ROWS
        rows = weights.shape[1]
        over = rows % at_a_time
        if not over or rows < at_a_time:
            return self._of(weights, values, 0, rows)
        most, last = self._of(weights, values, 0, rows - over), self._of(weights, values, rows - at_a_time, at_a_time)
        if most is None or last is None:
            return None
        sums = t.empty((*most.shape[:2], rows), dtype=t.int32, device=weights.device)
        sums[..., :rows - over], sums[..., rows - over:] = most, last[..., at_a_time - over:]
        return sums

    def _of(self, weights, values, first: int, rows: int):
        """The sums of ``rows`` rows of each run's weights from row ``first`` on, as the library gives them (32-bit)."""
        t, library = self.t, self.library
        runs, all_rows, cols = weights.shape
        positions = values.shape[1]
        if not (weights.is_contiguous() and values.is_contiguous()):  # (it reads on from an address, and would say nothing)
            raise ValueError("a product of bytes is of weights and values that lie row after row")
        if not (weights.dtype == values.dtype == t.int8 and values.shape == (runs, positions, cols) and weights.device == values.device):
            raise ValueError(f"a product of bytes is of bytes, and of as many runs and columns, on one card: not {weights.dtype} {tuple(weights.shape)} on {weights.device} by "
                             f"{values.dtype} {tuple(values.shape)} on {values.device}")
        # A run after another, each beginning where it does: cublasLt was seen to refuse, of bytes that began at another
        # address, a shape it had taken.
        starts = [(weights.data_ptr() + (run * all_rows + first) * cols, values.data_ptr() + run * positions * cols) for run in range(runs)]
        shape = (rows, cols, positions)
        keys = [(*shape, *map(begins_at, start)) for start in starts]
        if not self.not_taken.isdisjoint(keys):
            return None
        if shape not in self.described:
            told, failed = self._told(*shape)
            if failed:  # (it could not be told of it, wherever the bytes begin)
                self._not_done(keys[0], failed)
                self.not_taken.update(keys)
                return None
            self.described[shape] = told
        if self.room is None and library.ROOM:
            self.room = t.empty(library.ROOM, dtype=t.uint8, device=weights.device)
        room = (None, 0) if self.room is None else (self.room.data_ptr(), self.room.numel())
        product, a, b, sums = self.described[shape]
        out = t.empty((runs, positions, rows), dtype=t.int32, device=weights.device)
        stream = t.cuda.current_stream(weights.device).cuda_stream
        for run, (key, (its_weights, its_values)) in enumerate(zip(keys, starts)):
            into = out.data_ptr() + 4 * run * positions * rows
            with library.one_at_a_time:
                failed = library.multiply(library.handle, product, ctypes.addressof(self.one), its_weights, a, its_values, b,
                                          ctypes.addressof(self.nothing), into, sums, into, sums, None, *room, stream)
            if failed:
                self._not_done(key, failed)
                return None
            self.taken.add(key)
        return out
