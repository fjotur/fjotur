"""Matrices kept in runs of small whole numbers, as a model's file has them: what a core needs to know of one.

Such a matrix has, in place of its 8-bit weights ("….w"), the arrays named below after its name; what a weight
is, and how a kind packs its small numbers, the reference says (``reference/runs.py``) and the processor's core
says again beside its sums (``forward.c``). Here is only what lays a model out: the kinds by the number a file
gives, a matrix's shape from its arrays' shapes, and the limits a core's sums count on its numbers to keep.
"""

from __future__ import annotations

import operator

import numpy as np

from ...npz_map import first_of

WEIGHTS_AS = np.int8  # what 8-bit weights are written as
KEPT_AS = {"small": np.uint8, "run.scale": np.int8, "run.less": np.uint8, "block.scale": np.int32, "block.less": np.int32}  # and each part of a matrix kept in runs
PARTS = ("runs", "small", "run.scale", "run.less", "block.scale", "block.less")  # what follows a matrix's name ("runs": its kind's number)
# by a kind's number: columns to a run, runs to a super-block, bytes a super-block's small numbers are packed into,
# whether a run has a scale of its own, whether it has an offset (and its super-block a scale for those)
KINDS = ((32, 8, 128, True, True), (32, 8, 160, True, True), (16, 16, 192, True, False), (32, 1, 32, False, False), (16, 16, 96, True, False),
         (32, 4, 32, False, False))
VALUES_RUN = 32  # such weights are summed against values narrowed in runs of this many columns, not mixed
MOST = (15, 31, 32, 128, 4, 2)  # by a kind's number: the most a small number of it can be, either way
# What a run's scale and offset make of a small number at most (the super-block's scale times the run's times the
# number, and the super-block's scale for offsets times the run's offset): the writer of a file puts every row on a
# grid that keeps this, and the cores' sums are exact because of it. A row's weights against values of 127 that
# stand for 259 each at most then add up below 2^53 for so many columns, which a core adds up in 64 bits.
WIDE = 2**23 - 1
EXACT_COLUMNS = 2**53 // (WIDE * 127 * 259)
CHECKED_AT_ONCE = 1 << 20  # runs whose numbers are multiplied out at a time, where they have to be


def parts_of(kind: int) -> tuple[str, ...]:
    """The arrays a matrix of a kind has, besides its kind's number and its rows' grids."""
    _, _, _, scaled, offsets = KINDS[kind]
    return ("small", "block.scale") + (("run.scale",) if scaled else ()) + (("run.less", "block.less") if offsets else ())


def names(arrays) -> list[str]:
    """The matrices of a model kept so, by name."""
    return [key[:-len(".runs")] for key in arrays.keys() if key.endswith(".runs")]


def shape(shapes, kind: int, name: str) -> tuple[int, int]:
    """A matrix's rows and columns, from its arrays' shapes. A matrix that lacks an array of its kind, has one
    its kind has not, or whose arrays' shapes do not go together, is refused: the C side reads each by the others'
    sizes, with nothing to tell it where one ends."""
    run, runs, size, _, _ = KINDS[kind]
    have = {part for part in PARTS[1:] if f"{name}.{part}" in shapes}
    rows = tuple(shapes.get(name + ".f", ()))
    packed = tuple(shapes.get(name + ".small", ()))
    fits = have == set(parts_of(kind)) and len(rows) == 1 and len(packed) == 2 and packed[0] == rows[0] and packed[1] > 0 and packed[1] % size == 0
    if fits:
        blocks = packed[1] // size
        fits = all(tuple(shapes[f"{name}.{part}"]) == (rows[0], blocks * (runs if part.startswith("run.") else 1)) for part in have - {"small"})
    if not fits:
        raise ValueError(f"{name}: its arrays are not those of a matrix kept in runs of the kind it says ({', '.join(sorted(have)) or 'none'}, "
                         f"of shapes that do not go together or not the kind's): the file is not a model's")
    return rows[0], blocks * run * runs


def refuse_other_kinds(kinds, in_runs) -> None:
    """Refuses a file whose weights are not written as the numbers a core reads them as (``kinds``: the kind of
    number every array of the file is written as, by name): 8-bit weights ("….w": a product's, a table's) as
    signed bytes, and each part of a matrix kept in runs as its own (``KEPT_AS``). A core takes these as they
    lie in the file, or makes them numbers of that kind where they cannot be mapped: a number past the kind's
    range would then go on as another number, with nothing said."""
    weights, parts = np.dtype(WEIGHTS_AS), {part: np.dtype(kind) for part, kind in KEPT_AS.items()}
    lasts = {part.rpartition(".")[2] for part in parts}  # what a part's name ends in: only names ending so are looked at further
    for name, kind in kinds.items():  # (a file of a large model has a name for each of a hundred thousand arrays and more)
        head, under, last = name.rpartition(".")
        if not under:  # (a name of one word is no matrix's)
            continue
        if last == "w":
            wanted = weights
        elif last in lasts:  # a part named in one word ("X.small": of X), or in two ("X.run.scale": of X)
            matrix, two, before = head.rpartition(".")
            wanted = parts.get(last) if head in in_runs else None
            if wanted is None and two and matrix in in_runs:
                wanted = parts.get(f"{before}.{last}")
        else:
            continue
        if wanted is not None and kind != wanted:
            raise ValueError(f"{name}: written as numbers of the kind {np.dtype(kind)}, where a core reads {wanted}: the file is not a model's")


def largest_of_each(numbers) -> np.ndarray:
    """The largest of each group of numbers (rows x groups x a group's numbers), in 64 bits. Taken one number of
    every group at a time: numpy finds the largest along an axis a group at a time, and a model of tens of
    billions of weights has a hundred million groups of 8 or 16 scales, which that way takes seconds; a pass
    over the groups for each of a group's numbers takes a fraction of it."""
    largest = numbers[:, :, 0].astype(np.int64)
    for at in range(1, numbers.shape[2]):
        np.maximum(largest, numbers[:, :, at], out=largest)
    return largest


def refuse_past_limits(name: str, kind: int, cols: int, block_scale, run_scale=None, run_less=None, block_less=None):
    """A matrix whose numbers a core's sums have no room for is refused: one of more columns than a row's sum is
    exact for, or with a run whose scale and offset make more of a small number than ``WIDE``. The arrays as the
    file has them (rows x super-blocks, rows x runs; those the kind has not: None); the small numbers are not
    looked at, every one being within what its kind's bits hold. To be called where a matrix is held, with the
    arrays that are then read anyway.

    Gives, for each row, the most its weights can come to together, either way (whole numbers of 64 bits): every
    weight of a super-block as much as the super-block's scales can make of one. Times the most a value can be
    (``VALUE_MOST``) it is the most the row's sum can be (``refuse_without_room``)."""
    a_run, to_a_block, _, scaled, offsets = KINDS[kind]
    together = np.zeros(len(block_scale), dtype=np.int64)
    if cols > EXACT_COLUMNS:
        raise ValueError(f"{name}: a matrix kept in runs of {cols} columns: more than a row's sum is exact for ({EXACT_COLUMNS}): the file is not a model's")
    most, blocks = MOST[kind], block_scale.shape[1]
    for first in range(0, len(block_scale), max(1, CHECKED_AT_ONCE // max(1, blocks * to_a_block))):
        rows = slice(first, first + max(1, CHECKED_AT_ONCE // max(1, blocks * to_a_block)))
        by_block = np.abs(block_scale[rows].astype(np.int64))
        if scaled:  # (a run's scale is 8 bits and may be the least such a number can be, whose size is none: sizes are read without a sign, where that one is 128)
            of_runs = np.abs(np.asarray(run_scale[rows], dtype=np.int8)).view(np.uint8).reshape(len(by_block), blocks, to_a_block)
            largest = largest_of_each(of_runs)
        else:
            largest = 1
        reach = by_block * largest * most  # the most any run of the super-block makes by its scale
        if offsets:
            by_offsets = np.abs(block_less[rows].astype(np.int64))
            offset = run_less[rows].reshape(len(by_block), blocks, to_a_block)
            reach = reach + by_offsets * largest_of_each(offset)  # no less than any run's: its largest scale with its largest offset
            if (reach > WIDE).any():  # (the two may be different runs': then each run by itself)
                reach = (by_block[:, :, None] * of_runs.astype(np.int64) * most + by_offsets[:, :, None] * offset.astype(np.int64)).max(axis=2)
        if (reach > WIDE).any():
            raise ValueError(f"{name}: a run's scale and offset make more of a small number than a core's sums have room for "
                             f"({int(reach.max())}, past {WIDE}): the file is not a model's")
        together[rows] = reach.sum(axis=1) * (a_run * to_a_block)
    return together


VALUE_MOST = 127 * 259  # the most a value is as a product takes it (its 8 bits times its run's step), either way: it was a 16-bit number


def value_most(mix: int) -> int:
    """The same of values mixed first in blocks of ``mix`` columns (0: not mixed): so many 16-bit numbers added up."""
    return 127 * -(-mix * 32768 // 127) if mix else VALUE_MOST


def refuse_without_room(name: str, reach, by, bias=None, times: int = 1, shared: int = 1, back: int = 0) -> None:
    """A product whose rows' sums cannot be ended in 64 bits is refused. A row's sum has its bias added and is then
    shifted by the row's ``by``: down with half of the last place added first, or up (a multiplication). ``reach``:
    the most a row's sum can be either way, one number for all rows or one each; ``by``: each row's shift as the
    cores are given it (the file's grid and the steps' own together); ``bias``: each row's, or None.

    A shift is one of -62 to 63 places (the cores write 1 shifted by ``by - 1`` or by ``-by``), and
    reach + |bias| + 2^(by-1) (down), or (reach + |bias|) * 2^-by (up), is below 2^63. The sizes are reckoned
    without sign in 64 bits, where the least number a bias can be has one.

    ``times``: what the step that takes the sum multiplies it by at most, or how many numbers of its size it adds
    up (2 where it is added to a stream): the sum has room for that as well, reckoned as if it were so many times
    larger before it is shifted.

    ``shared``: what the sum is multiplied by at most once it is shifted (what goes back to one of several streams
    is the sum times that stream's share), and ``back``: the places that product is then shifted by, down with half
    of the last place added first (or up). The shifted sum, rounded as the cores round it, times ``shared``, has
    room for that shift as well, and what it leaves is below 2^62: it is added to a stream's number, itself
    shifted to 2^62 at most (``shifts.OF_A_STREAM``)."""
    # (these three are reckoned with below as whole numbers of any size: as numbers of 64 bits a product of two of
    #  them wraps round. One that is not a whole number, or is a yes or no, is no such number at all.)
    if any(isinstance(number, bool) for number in (times, shared, back)):  # (numpy's own yes or no is refused below, as any number that is not whole)
        raise TypeError(f"{name}: what a sum is multiplied by, a stream's share of it and the shift after it are whole numbers: {times!r}, {shared!r}, {back!r}")
    times, shared, back = operator.index(times), operator.index(shared), operator.index(back)
    if np.ndim(by) == 0 and not -62 <= int(by) <= 63:  # (one shift for all rows, reckoned from several grids: it may be past what 64 bits hold)
        raise ValueError(f"{name}: a row's sum is shifted by {int(by)} places, and a core shifts by -62 to 63: the file is not a model's")
    by = np.asarray(by, dtype=np.int64).reshape(-1)
    if not by.size:
        return
    if int(by.min()) < -62 or int(by.max()) > 63:
        raise ValueError(f"{name}: a row's sum is shifted by {int(by.min()) if int(by.min()) < -62 else int(by.max())} places, "
                         "and a core shifts by -62 to 63: the file is not a model's")
    limit = 2**63 - 1
    if int(reach if np.ndim(reach) == 0 else np.max(reach)) > limit:  # (looked at before anything is added to it: a size of 64 bits has room for one below 2^63 and a bias)
        raise ValueError(f"{name}: a row's sum can be {int(reach if np.ndim(reach) == 0 else np.max(reach))}, more than 64 bits hold: the file is not a model's")
    if int(reach if np.ndim(reach) == 0 else np.min(reach)) < 0:  # (without a sign it would be a large number, which a bias brings round to a small one)
        raise ValueError(f"{name}: a row's sum can be {int(reach if np.ndim(reach) == 0 else np.min(reach))} at most, a size below nothing: the file is not a model's")
    most = np.broadcast_to(np.asarray(reach).astype(np.uint64), by.shape).copy()
    if bias is not None:
        bias = np.asarray(bias, dtype=np.int64).reshape(-1)
        most += np.where(bias < 0, (~bias).astype(np.uint64) + np.uint64(1), bias.astype(np.uint64))  # (never past 2^64: a reach is below 2^63)
    if times > 1:
        if int(most.max()) * times > limit:
            raise ValueError(f"{name}: a row's sum can be {int(most.max())} with its bias, and the step that takes it needs room for {times} times that in 64 bits: the file is not a model's")
        most *= np.uint64(times)
    down = by > 0
    room = np.where(down, np.uint64(limit) - (np.uint64(1) << np.where(down, by - 1, 0).astype(np.uint64)), np.uint64(limit) >> np.where(down, 0, -by).astype(np.uint64))
    if (most > room).any():
        row = int(np.argmax(most > room))
        raise ValueError(f"{name}: row {row}'s sum, as much as {int(most[row])} with its bias, has no room to be shifted by {int(by[row])} places "
                         "in 64 bits: the file is not a model's")
    if shared > 1:  # (the shift itself has room, as seen above: nothing below runs past 64 bits)
        places = np.abs(by).astype(np.uint64)
        after = np.where(down, (most + (np.uint64(1) << np.where(down, by - 1, 0).astype(np.uint64))) >> places, most << np.where(down, 0, -by).astype(np.uint64))
        if not -62 <= back <= 63:
            raise ValueError(f"{name}: a stream's share of a row's sum is shifted by {back} places, and a core shifts by -62 to 63: the file is not a model's")
        # (down by one place or more, what is left of a number below 2^63 is below 2^62 already)
        product = limit - (1 << (back - 1)) if back > 0 else (2**62 - 1) >> -back
        if (after > np.uint64(product // shared)).any():
            row = int(np.argmax(after > np.uint64(product // shared)))
            raise ValueError(f"{name}: row {row}'s sum, as much as {int(after[row])} once it is shifted by {int(by[row])} places, has no room to be multiplied "
                             f"by a stream's share of it (up to {shared}) and shifted by {back} places in 64 bits: the file is not a model's")


def refuse_unless_computed(arrays, run: int, mix: int, summed: int) -> dict[str, int]:
    """Every matrix kept in runs with its kind's number; a model no core here computes is refused in words.
    ``summed``: how many of the kinds, the first so many, the core that asks sums by."""
    found = {}
    for name in names(arrays):
        said, shape, kind = first_of(arrays, name + ".runs")
        if kind is None or len(shape) != 1:
            raise ValueError(f"{name}: the kind of runs it is kept in (the file's '{name}.runs') is a whole number, and the file's is {said} of shape {shape}: "
                             f"the file is not a model's")
        found[name] = kind
    later = sorted(name for name, kind in found.items() if not 0 <= kind < len(KINDS))
    if later:
        raise ValueError(f"{later[0]} is kept in runs of a kind this program does not know (the file's '{later[0]}.runs'): it was written by a later one")
    if "values.turned" in arrays.keys():
        raise ValueError("its sums take values turned first, every block of columns mixed after a sign each (the file's 'values.turned'): no core here computes that yet")
    beyond = sorted(name for name, kind in found.items() if kind >= summed)
    if beyond:
        raise ValueError(f"{beyond[0]} is kept in runs of a kind this core does not sum by yet (the file's '{beyond[0]}.runs' says {found[beyond[0]]})")
    if found and (run != VALUES_RUN or mix):
        raise ValueError(f"its weights are kept in runs of small whole numbers, which are summed against values in runs of {VALUES_RUN} columns, not mixed: "
                         f"this file says runs of {run}" + (f", mixed in blocks of {mix}" if mix else ""))
    return found
