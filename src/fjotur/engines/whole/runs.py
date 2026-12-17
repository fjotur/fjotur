"""Matrices kept in runs of small whole numbers, as a model's file has them: what a core needs to know of one.

Such a matrix has, in place of its 8-bit weights ("….w"), the arrays named below after its name; what a weight
is, and how a kind packs its small numbers, the reference says (``reference/runs.py``) and the processor's core
says again beside its sums (``forward.c``). Here is only what lays a model out: the kinds by the number a file
gives, and a matrix's shape from its arrays' shapes.
"""

from __future__ import annotations

PARTS = ("runs", "small", "run.scale", "run.less", "block.scale", "block.less")  # what follows a matrix's name ("runs": its kind's number)
# by a kind's number: columns to a run, runs to a super-block, bytes a super-block's small numbers are packed into,
# whether a run has a scale of its own, whether it has an offset (and its super-block a scale for those)
KINDS = ((32, 8, 128, True, True), (32, 8, 160, True, True), (16, 16, 192, True, False), (32, 1, 32, False, False), (16, 16, 96, True, False),
         (32, 4, 32, False, False))
VALUES_RUN = 32  # such weights are summed against values narrowed in runs of this many columns, not mixed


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


def refuse_unless_computed(arrays, run: int, mix: int, summed: int) -> dict[str, int]:
    """Every matrix kept in runs with its kind's number; a model no core here computes is refused in words.
    ``summed``: how many of the kinds, the first so many, the core that asks sums by."""
    found = {name: int(arrays[name + ".runs"][0]) for name in names(arrays)}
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
