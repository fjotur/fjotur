"""What a model reads from a table by its tokens: which rows, and their numbers.

Some models add to their streams, before one of their layers, numbers read from a large table: for each position a
few rows, found by the position's token and the one or two before it. Which rows is whole-number arithmetic on the
tokens alone; a row's numbers are the table's, kept multiplied out or as they lay in the file the model came from
(``AS_IT_LIES``). Neither depends on the core
that computes the rest of the step, so both are here, once: a core is given the rows a pass reads (positions x a
position's rows end to end, 16-bit) and takes the step from there. The reference has the same two steps
(``reference/integer_spec.py``: ``Table.which`` and ``Table.rows``), and this is set against it.

Nothing here opens a file. The arrays are given: read into memory (a small model's), or mapped from where the
model's file keeps them (a table larger than the memory there is), which behave alike.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

SIXTEEN_STEPS = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.int64)
RUN = 32  # the weights of a run, in every way a table is kept as it lies


def halves(packed: np.ndarray) -> np.ndarray:
    """A run's 16 bytes to the 4 bits of each of its 32 weights: the low halves of the bytes the first sixteen."""
    return np.concatenate([packed & 15, packed >> 4], -1)


def five_bits(packed: np.ndarray) -> np.ndarray:
    """A run's 20 bytes to the 5 bits of each of its 32 weights: the first four bytes are a 32-bit number, low
    byte first, whose bit ``j`` is weight ``j``'s fifth bit; the other sixteen hold the low four (``halves``)."""
    fifth = (packed[..., :4, None] >> np.arange(8)) & 1  # … x 4 bytes x 8 bits, a byte's low bit first
    return halves(packed[..., 4:]) | (fifth.reshape(*packed.shape[:-1], RUN) << 4)


@dataclass(frozen=True)
class Lying:
    """A way a table's small numbers are kept as they lay in the file the model came from (the file formats'
    own). ``wide``: the bytes a run of 32 weights takes. ``small``: those bytes (any shape x ``wide``, 64-bit) to
    the run's 32 small numbers. ``over``: a weight is its small number times its run's 16-bit whole number, over
    this power of two."""

    wide: int
    over: int
    small: Callable[[np.ndarray], np.ndarray]


# The ways there are, by the name a model's file has the small numbers under ("N.table.NAME"): 4 bits a weight
# naming one of sixteen fixed steps, 4 bits less 8, and 5 bits less 16.
AS_IT_LIES = {
    "steps": Lying(16, 8, lambda packed: SIXTEEN_STEPS[halves(packed)]),
    "even": Lying(16, 4, lambda packed: halves(packed) - 8),
    "five": Lying(20, 4, lambda packed: five_bits(packed) - 16),
}


@dataclass(frozen=True)
class Table:
    """A model's table as its file says it. ``layer``: the layer it is read before. ``size``: by how many tokens a
    row is found at most (the position's and those before it); ``per``: heads to each number of tokens from two
    up, so a position reads ``(size - 1) * per`` rows. ``end``: the end-of-text token, which the tokens before a
    position are not taken from across. ``taps``: how many positions the step's last sums go over (the core's
    business; said here with the rest). ``by``: the odd number each place's token is multiplied by; ``sizes`` and
    ``starts``: each head's rows in the table, how many and from where.

    The numbers, one of two ways: ``rows`` (every row multiplied out, 16-bit, on the table's grid); or ``steps``
    and ``by_run`` (rows x runs x a run's bytes, every weight's few bits where its file had them; and rows x runs,
    the 16-bit whole number a run's small numbers are multiplied by, the product over a power of two being the
    weight on the table's grid), with ``way``: which of ``AS_IT_LIES`` the bytes are read by."""

    layer: int
    size: int
    per: int
    end: int
    taps: int
    by: np.ndarray
    sizes: np.ndarray
    starts: np.ndarray
    rows: np.ndarray | None = None
    steps: np.ndarray | None = None
    by_run: np.ndarray | None = None
    way: str = "steps"

    @property
    def heads(self) -> int:
        """How many rows a position reads."""
        return (self.size - 1) * self.per

    @property
    def wide(self) -> int:
        """How many numbers a position reads: its rows end to end."""
        each = self.rows.shape[1] if self.rows is not None else self.steps.shape[1] * RUN
        return self.heads * each


def said(arrays, numbers=None, wide: int | None = None) -> Table | None:
    """The table of a model's file (``_said``), its heads' rows all in it and a position's numbers as many as a core takes
    (``wide``): the rows are counted from what the tokens are, and what is read is handed to a core as it is."""
    table = _said(arrays, numbers)
    if table is None:
        return None
    rows = len(table.rows if table.rows is not None else table.steps)
    if int(table.sizes.min()) < 1 or int(table.starts.min()) < 0 or int((table.starts + table.sizes).max()) > rows or (wide is not None and table.wide != wide):
        raise ValueError(f"a table of {rows} rows read by heads of {table.sizes.tolist()} rows from {table.starts.tolist()} on, {table.wide} numbers to a position "
                         f"where {wide} are taken: these do not go together, and the file is not a model's")
    return table


def _said(arrays, numbers) -> Table | None:
    """The table of a model's file opened (name -> numbers), or None where the model reads none. ``numbers``: the
    table's own arrays by the same names, where they are given apart from the rest (mapped from the file, so that
    a table larger than the memory is not read into it); else they are taken from ``arrays``."""
    if "table" not in arrays.keys():
        return None
    told = [int(n) for n in arrays["table"]]
    if len(told) != 5:
        raise ValueError(f"what it reads from a table by its tokens is said in {len(told)} numbers, where 5 are known (the file's 'table'): it was written by a later program")
    layer, size, per, end, taps = told
    under = f"{layer}.table."
    by, sizes, starts = (np.asarray(arrays[under + name]).astype(np.int64) for name in ("by", "sizes", "starts"))
    if size < 2 or len(by) != size or len(sizes) != (size - 1) * per or len(starts) != len(sizes):
        raise ValueError(f"a table read by {size} tokens with {per} heads to each number of them, and {len(by)} multipliers, {len(sizes)} sizes and {len(starts)} starts: these do not go together")
    kept = arrays if numbers is None else numbers
    if under + "rows" in kept.keys():
        return Table(layer, size, per, end, taps, by, sizes, starts, rows=kept[under + "rows"])
    way = next((way for way in AS_IT_LIES if under + way in kept.keys()), None)
    if way is None or under + "m" not in kept.keys():
        raise ValueError(f"its table is kept neither multiplied out nor in a way known here (the file's '….table.rows', or one of {', '.join(f'….table.{each}' for each in AS_IT_LIES)} "
                         "with '….table.m'): it was written by a later program")
    steps, by_run = kept[under + way], kept[under + "m"]
    if steps.dtype != np.uint8 or by_run.dtype != np.int16:  # (both are taken where they lie in the file)
        raise ValueError(f"a table kept as '{way}' in numbers of the kind {steps.dtype} with multipliers of the kind {by_run.dtype}, where uint8 and int16 are read: the file is not a model's")
    if steps.ndim != 3 or steps.shape[2] != AS_IT_LIES[way].wide or by_run.shape != steps.shape[:2]:
        raise ValueError(f"a table kept as '{way}' of shape {steps.shape} with multipliers of shape {by_run.shape}: rows x runs x {AS_IT_LIES[way].wide} bytes and rows x runs are what is known")
    return Table(layer, size, per, end, taps, by, sizes, starts, steps=steps, by_run=by_run, way=way)


def which(table: Table, tokens, before=()) -> np.ndarray:
    """The rows each position reads: positions x heads, whole numbers.

    ``tokens``: the positions' own. ``before``: the tokens just before them in the same text, the nearest last (as
    many as there are, at most ``size - 1``: fewer where the text begins). Each token's number times the odd number
    of its place, the products combined bit by bit (exclusive or), the remainder over a head's rows, from where
    the head starts. A token before a position that lies across the end-of-text token, or before the text, counts
    as that token."""
    tokens, reach = np.asarray(tokens, dtype=np.int64), table.size - 1
    before = np.asarray(before, dtype=np.int64)[-reach:] if reach else np.zeros(0, dtype=np.int64)
    count = len(tokens)
    text = np.concatenate([np.full(reach - len(before), table.end, dtype=np.int64), before, tokens])  # position i's own token lies at reach + i
    ends = text == table.end
    combined, rows = tokens * table.by[0], []
    cut = np.zeros(count, dtype=bool)
    for back in range(1, table.size):  # the token ``back`` places before, unless an end of text lies between
        cut |= ends[reach - back:reach - back + count]
        there = np.where(cut, table.end, text[reach - back:reach - back + count])
        combined = combined ^ (there * table.by[back])
        heads = slice((back - 1) * table.per, back * table.per)
        rows.append(combined[:, None] % table.sizes[heads][None] + table.starts[heads][None])
    return np.concatenate(rows, 1)


def pages_of(inside: int, each: int, rows, page: int) -> list[tuple[int, int]]:
    """Where the rows numbered ``rows`` lie in a mapping whose first row starts ``inside`` bytes into it, each row
    ``each`` bytes: the stretches of whole pages that hold them, in order, none twice (start, length; a row that
    lies across two pages takes both)."""
    starts = set()
    for row in rows:
        at = inside + int(row) * each
        starts.update(range(at // page * page, at + each, page))
    return [(start, page) for start in sorted(starts)]


def told_ahead(mapped, rows) -> None:
    """Tell the system which pages of a table mapped from its file are about to be read, all at once. A position
    reads a few rows that lie anywhere in a table of gigabytes; read as they come, each page not in memory is
    waited for by itself, one after another (5 ms a position for 16 rows of each of the two arrays, on one
    machine); asked for together they are fetched together (0.4 ms). Nothing where the table is not mapped, or
    the system has no way of being told."""
    import mmap

    whole = getattr(mapped, "_mmap", None)
    if whole is None or not hasattr(mmap, "MADV_WILLNEED") or not hasattr(whole, "madvise"):
        return
    page = mmap.ALLOCATIONGRANULARITY
    for start, length in pages_of(mapped.offset % page, int(np.prod(mapped.shape[1:], dtype=np.int64)) * mapped.dtype.itemsize, rows, page):
        whole.madvise(mmap.MADV_WILLNEED, start, min(length, len(whole) - start))


def numbers(table: Table, rows) -> np.ndarray:
    """The rows numbered ``rows`` (positions x heads) as whole numbers on the table's grid, a position's end to
    end: positions x ``wide``, 16-bit. From a table kept as it lay in its file, a weight is the number its bits
    name times the run's whole number, over a power of two (``AS_IT_LIES``), rounded to the nearest (halves
    upward), as every shift of the model is."""
    rows = np.asarray(rows, dtype=np.int64)
    if table.rows is not None:
        return np.asarray(table.rows[rows], dtype=np.int16).reshape(len(rows), -1)
    order = np.sort(rows, axis=None)  # read in the order they lie: from a mapped file that is the order of the disk
    for mapped in (table.steps, table.by_run):
        told_ahead(mapped, order)
    lying = AS_IT_LIES[table.way]
    small = lying.small(np.asarray(table.steps[order]).astype(np.int64))  # asked x runs x 32
    by = np.asarray(table.by_run[order]).astype(np.int64)  # asked x runs
    made = ((small * by[..., None] + (1 << lying.over - 1)) >> lying.over).reshape(len(order), -1)
    return made[np.searchsorted(order, rows.reshape(-1))].astype(np.int16).reshape(len(rows), -1)


def read(table: Table, tokens, before=()) -> np.ndarray:
    """What a pass over ``tokens`` reads from the table: positions x ``wide``, 16-bit (``which``, then ``numbers``)."""
    return numbers(table, which(table, tokens, before))
