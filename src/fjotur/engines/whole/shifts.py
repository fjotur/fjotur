"""Every shift a model's steps take, worked out once from the grids its file gives.

A model's file says, for each kind of value, the grid it is kept on (a whole number of 2^-f: the arrays named
"….f"). A step that takes values on one grid and gives them on another shifts by the difference, and which
grids a step lies between is the model's definition, not a core's business: a shift that is off by one gives
wrong numbers with no word, on that core only. So the differences are taken here, by name, and a core reads
them; none adds grids up for itself. The reference (``reference/integer_spec.py``) keeps its own sums of the
same grids: it is what every core is set against, and what this is set against.

Nothing here depends on what is being computed (how many positions, how many jobs): only on the file.

What a mixture of experts adds (its router, its experts' finer sums, a shared expert's own grids) is here
with the rest: ``OfMixture``; and what a dense step beside a mixture adds: ``OfBeside``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, is_dataclass

import numpy as np

from .runs import WIDE, refuse_without_room

# The arithmetic's number: it goes up whenever the same file of a model comes to give other whole numbers (a limit
# moved, a step rounded another way). An engine says it with what a model's file holds (``numerics``), so that two
# devices of different builds are not taken to compute the same thing. The C side says the same number (``arithmetic``).
#   1: as first deployed.  2: an expert's sums cut off eight bits past the stream's limit, not at it.
ARITHMETIC = 2
SCORE, LOGIT = 10, 12  # attention's scores are kept to 2^-10 where a layer does not say otherwise ("score.f"); a token's score to 2^-12
GATE, UNIT = 11, 15  # a gate is summed to 2^-11 (the grid its sigmoid's table is read by); a row brought to length one is kept to 2^-15
ATTENTION, GATED, MATRIX, NORMED, NORMED_LET = 0, 1, 2, 3, 4  # what mixes a layer's positions, by the number a model's file says for each layer ("kinds")
ORDERS = 2  # the orders known in which a layer that keeps a matrix gives its heads of values to its last product (``heads_at``)
FINER = 6  # in a mixture of experts: an expert's sums are kept this many bits finer than the stream until they are added up (the spec's)
REACH = 8  # ... and may be this many bits past the stream's limit before they are cut off: each counts for a share of itself (the spec's)
DENSE_OR_MIXTURE, BESIDE = 0, 1  # a layer's feed-forward step, by the number a model's file says ("feed"): a dense step, or a mixture where the file has one ("moe"); a dense step beside a mixture
ASKED = 26  # a router beside a dense step reads the stream kept to so many bits (the spec's)
SHARE = GATE  # the score a shared expert is counted by is on the grid its sigmoid's table is read by (the spec's)


def kept_sizes(arrays) -> tuple[tuple[int, int, int, int], int]:
    """What a model whose layers keep a matrix says of them ("kept"): heads of keys, heads of values, a key's width
    and a value's; and the number of the order its heads of values are given to the last product in (0 where the
    file says none). A file that says more, or an order no core here computes, is refused."""
    said = [int(n) for n in arrays["kept"]]
    if not 4 <= len(said) <= 5 or not 0 <= (said + [0])[4] < ORDERS:
        raise ValueError("its layers that keep a matrix are said in a way this program does not know (the file's 'kept'): it was written by a later one")
    return tuple(said[:4]), (said + [0])[4]


def mixture_said(arrays) -> tuple[int, int, int, bool] | None:
    """What a model whose feed-forward step is a mixture of experts says of it ("moe"): how many experts a layer
    has, how many a position goes through, the number of the way those are weighted, and whether every position
    goes through one expert more (three numbers: none). None for a model that is not one. Whether the way of
    weighting is one it computes is each core's to say: it is the core that has the ways."""
    if "moe" not in arrays.keys():
        return None
    said = [int(n) for n in arrays["moe"]]
    experts, chosen, mixing, shared = (said + [0])[:4] if 3 <= len(said) <= 4 else (0, 0, 0, 0)
    if not (0 < chosen <= experts and mixing >= 0 and shared in (0, 1)):
        raise ValueError(f"its mixture of experts is said in a way this program does not know (the file's 'moe': {said}): it was written by a later one")
    return experts, chosen, mixing, bool(shared)


VALUE_MOST = 2**15 - 1  # the limit of a value, either way
MIXED_BELOW = 2**24  # what a mixed value stays below, either way: the cores narrow whole numbers below it
# How far a score lies under the best is brought to 128ths by a shift of the scores' grid less 7, and the table of
# exp is read by what comes out. The difference is below 2^24 (two scores, each within the stream's limit): shifted
# up it stays within 64 bits with a sign for a grid down to COARSEST_SCORES, and shifted down the half added
# before it does for one up to FINEST_SCORES. Past either the number read by would not be how far under the best
# the score is, and need not be one the table has.
COARSEST_SCORES, FINEST_SCORES = 7 - (62 - 24), 7 + 62


# -- room for what a step shifts ----------------------------------------------------------------------------------
# A step puts a number on the next grid by a shift reckoned from the file's grids: down, with half of the last place
# added first, or up, which is a multiplication. Whatever a file says, the shift is one a core does in 64 bits with
# a sign (-62 to 63 places: it writes 1 shifted by one less, or by as many the other way), and a number shifted up
# stays within them. How many bits a number has, either way, is what the step before it leaves:
OF_A_TOKEN = WIDE.bit_length()  # a number of a token's row: a weight, as much as one comes to multiplied out
OF_A_STREAM = 31  # a number of a position's stream
OVER_A_ROOT = 31  # a stream's number times 12 bits of its root's reciprocal, 12 bits dropped
WEIGHED = 46     # a head's values weighed by what its keys count for: a value within its limit, and weights that add up to
#                  under 2^31 (2^17, and half of the last place for every key looked at)
CURVED = 30      # a curve's value times an up's, each within the limit of a value
LET_THROUGH = 31  # what attention gave, 16 bits, times the 16 a gate's sigmoid has
A_VALUE = 15     # a number within the limit of a value
ENTERED = 23     # a column summed with the same column of the positions before it, cut off at a stream's limit
ENTERED_CURVED = 39  # ... times the 16 bits of its sigmoid
GATE_MOST = 2**16  # a gate's share, or a stream's, from the sigmoid's table
STREAM_MOST = 2**23 - 1  # the stream's limit either way, as the spec has it: what an expert makes is cut off by it (``expert_most``)
JOINING = 17     # a value on its way into a stream beside another: shifted up, the two and the stream still add up within 64 bits
ASKED_MOST = 2**25 - 1  # what a router beside a dense step reads is cut off at this either way
HALVED_MOST = 17  # how many times a position's inner values are halved at most: so much is taken off a row's shift again
# A gain, either way. Where a row goes to its gains as the division leaves it, a number of the row (32 bits), 12 bits
# of its root's reciprocal and the gain are multiplied before anything is rounded: with a gain of 2^19 that is
# 2^62, and the half that rounds it still has room in 64 bits.
GAIN_MOST = 2**19


def room_after(name: str, streams: int) -> int:
    """What a product's sums need room for besides their own shift, by the product's name (``runs.refuse_without_room``'s
    ``times``): in a model of one stream, a layer's last product of each step is added to the stream as the step
    leaves it, a number of its own size at most."""
    layer, _, short = name.partition(".")
    return 2 if streams == 1 and layer.isdigit() and short in ("o", "down") else 1


BACK = 15 + FINER  # the places a stream's share of what a step made is shifted down by, in a model of several streams


def shared_after(name: str, streams: int) -> tuple[int, int]:
    """What a product's sums are multiplied by at most once they are shifted, and the places that is then shifted
    down by, by the product's name (``runs.refuse_without_room``'s ``shared`` and ``back``): in a model of several
    streams, what a layer's last product of each step makes goes back to each stream times that stream's share of
    it, which the sigmoid's table gives. (A model of several streams has no rows with a shift of their own for a
    position to take from: ``of`` refuses one.)"""
    layer, _, short = name.partition(".")
    return (GATE_MOST, BACK) if streams > 1 and layer.isdigit() and short in ("o", "down") else (1, 0)


def expert_most(reach: int) -> int:
    """What an expert makes is cut off at this either way before it is counted: the stream's limit, ``FINER`` bits
    finer, and ``reach`` bits past it.

    Whatever a file says, the chosen experts added up have room in 64 bits, and so has what goes back to a stream:
    each is under 2^37 here; together they count for 2^16 and one part in 2048 more at most (a part is taken by a
    12-bit reciprocal of the parts' sum), and an expert every position goes through for 2^16 more, which makes
    under 2^55; that is shifted down by 16 places where it goes back to several streams (22 where there is one),
    and times a stream's share, 2^16 at most, it is under 2^55 again."""
    return STREAM_MOST << (FINER + reach)


def refuse_shift_without_room(what: str, bits: int, by: int) -> None:
    """A number of up to ``bits`` bits either way that a step shifts by ``by``: refused where a core cannot do the
    shift, or the number shifted up would pass 64 bits. ``what``: the step, and where the file says its grids."""
    if not -62 <= by <= 63:
        raise ValueError(f"{what}: a shift of {by} places, and a core shifts by -62 to 63: the file is not a model's")
    if (by < 0 and bits - by > 62) or (by > 0 and 2**bits + 2 ** (by - 1) > 2**63 - 1):  # (shifted down, half of the last place is added first)
        raise ValueError(f"{what}: a number of up to {bits} bits has no room to be shifted by {by} places in 64 bits: the file is not a model's")


def largest_of(arrays, name: str, row=None) -> int:
    """The largest gain, either way, of those a file has under a name (of one row of them, with ``row``); where the
    file has none by that name, the largest a gain may be. A larger one is refused."""
    if name not in arrays.keys():
        return GAIN_MOST
    gains = np.asarray(arrays[name])
    gains = (gains if row is None else gains[row]).astype(np.int64)
    most = max(-int(gains.min()), int(gains.max())) if gains.size else 0
    if most > GAIN_MOST:
        raise ValueError(f"{name}: a gain of {most} either way, and the steps that take a gain have room for {GAIN_MOST}: the file is not a model's")
    return most


def a_gain(name: str) -> bool:
    """Whether an array of a file, by its name, is gains: a model's ("G_attn"), a layer's ("3.q.gain"), or those of
    what is read some other way ("hc.G", "3.table.key.G"). (Their scales, "G_attn.f", are grids.)"""
    own = name.split(".", 1)[1] if name.split(".", 1)[0].isdigit() and "." in name else name
    return own.startswith("G_") and not own.endswith(".f") or own.endswith((".gain", ".G"))


def refuse_gains(arrays) -> None:
    """Every gain a file has is one the steps that take it have room for (``GAIN_MOST``), whichever step that is;
    and what a layer that keeps a matrix adds to how fast it fades ("fade.A") is a number of 32 bits, as a core
    keeps it."""
    for name in arrays.keys():
        if a_gain(name):
            largest_of(arrays, name)
        elif name.endswith(".fade.A"):
            held = np.asarray(arrays[name]).astype(np.int64)
            if held.size and not -(2**31) <= int(held.min()) <= int(held.max()) < 2**31:
                raise ValueError(f"{name}: a number past the 32 bits a core keeps it in: the file is not a model's")


def refuse_gained_without_room(what: str, gain: int, by, times: int = 1) -> None:
    """A value within its limit times a gain, shifted by ``by`` (one shift, or several: one for each column):
    ``gain``, the largest of the gains either way (``largest_of``); ``times``, what else multiplies it before the
    shift."""
    several = [int(one) for one in (by if isinstance(by, (tuple, list)) else (by,))]
    for one in several:  # (as whole numbers of any size: a shift reckoned from far grids is not one 64 bits hold)
        if not -62 <= one <= 63:
            raise ValueError(f"{what}: a shift of {one} places, and a core shifts by -62 to 63: the file is not a model's")
    refuse_without_room(what, VALUE_MOST * gain * times, np.array(several, dtype=np.int64))


def refuse_root_without_room(what: str, bare: int) -> None:
    """A row over the root of its squares goes onto the grid ``bare`` by a shift of 17 - j + a - bare, where the row
    was brought down by ``a`` bits first (0 to 18) and its sum of squares up by ``j`` pairs of bits (0 to 7): both
    ends of that are shifts a core does, with room."""
    for by in (17 - 7 - bare, 17 + 18 - bare):
        refuse_shift_without_room(what, OVER_A_ROOT, by)


def of_rows(what: str, grids, own, reach: int, taken: int = 0, times: int = 1, refuse=None) -> np.ndarray:
    """Each row's shift after its sum: the row's own grid, as the file says it, and the step's own shift together
    (``own``: one for all rows, or one each). ``reach``: the most a row's sum can be, either way. ``taken``: how much
    a position takes off the shift again at most (its inner values halved so many times). ``times``: as
    ``runs.refuse_without_room``'s. A row whose sum has no room to be shifted so is refused, with the file.
    ``refuse``: what holds the rows against their room: a core's own way of doing what
    ``runs.refuse_without_room`` does, or none, for that."""
    # (a grid so far that the sum wraps round in 64 bits comes out as far the other way, never among the shifts a core does)
    by = np.asarray(grids).astype(np.int64) + np.asarray(own, dtype=np.int64)
    for less in {0, taken}:
        (refuse or refuse_without_room)(what, reach, by - less, times=times)
    return by


def of_tokens(grids, first: int) -> np.ndarray:
    """Each token's shift: its row's own grid (the file's "embed.f") less the grid the stream starts on. A token
    whose row has no room for it is refused, with the file."""
    grids = np.asarray(grids).astype(np.int64)
    for grid in (int(grids.min()), int(grids.max())) if grids.size else ():  # (as whole numbers of any size: a difference of two far grids is not one that 64 bits bring back near)
        refuse_shift_without_room("a token's row (the file's 'embed.f' and 'resid.f')", OF_A_TOKEN, grid - int(first))
    return grids - np.int64(first)


# What a description of shifts holds that is no shift: a grid scores are kept to (held to its own limits, by
# ``refuse_scores_grid``), and how a model is made.
NO_SHIFTS = frozenset({"fine", "kind", "reach", "layer", "streams", "rows", "bits", "inner", "normed_back"})


def _every_shift(of, under=""):
    """Every shift a description holds, with where it stands in it: its own, and those of what it holds."""
    if isinstance(of, (bool, type(None), str)):
        return
    if isinstance(of, (int, np.integer)):
        yield under, int(of)
    elif isinstance(of, dict):
        for name, held in of.items():
            yield from _every_shift(held, f"{under}[{name!r}]")
    elif isinstance(of, (tuple, list, np.ndarray)):
        for place, held in enumerate(of):
            yield from _every_shift(held, f"{under}[{place}]")
    elif is_dataclass(of):
        for each in fields(of):
            if each.name not in NO_SHIFTS:
                yield from _every_shift(getattr(of, each.name), f"{under}.{each.name}" if under else each.name)
    else:
        raise TypeError(f"{under}: {type(of).__name__} is nothing a description of shifts holds")


# The shifts of a row that goes to its gains as the division leaves it, rounded once, one for each column: the step
# that rounds it takes any shift (one past 62 places leaves nothing, or the limit), so a file may say any scale for
# a column's gain. They are handed to a core in 32 bits. Where the router of a dense step beside experts reads the
# stream (``ONCE_ASKED``), the core adds the row's own places to a column's in those 32 bits before it rounds: 29, less
# those of the root (none at the least), and the row's (18 at most, of a row of 32 bits): ``ASKED_OWN`` at most.
ONCE_ASKED, ASKED_OWN = ".beside.asked[", 29 + 18
ROUNDED_ONCE = ("each_attn[", "each_mlp[", "each_last[", "each_back_attn[", "each_back_mlp[", ".beside.asked[", ".beside.read[", ".beside.dense[", ".beside.experts[")


def refuse_shifts_past_a_core(of) -> None:
    """Whatever grids a file says, every shift reckoned from them is one a core does (-62 to 63 places), and one the
    32 bits a core is handed it in hold as it is. (Those of ``ROUNDED_ONCE``: any that 32 bits hold, with
    what the core adds to it there.)"""
    for where, by in _every_shift(of):
        if any(once in where for once in ROUNDED_ONCE):
            if not -(2**31) <= by < 2**31 - (ASKED_OWN if ONCE_ASKED in where else 0):
                raise ValueError(f"the file's grids make a shift of {by} places (the steps' {where}), past the 32 bits a core is handed it in: the file is not a model's")
        elif not -62 <= by <= 63:
            raise ValueError(f"the file's grids make a shift of {by} places (the steps' {where}), and a core shifts by -62 to 63: the file is not a model's")


def refuse_floors(arrays) -> None:
    """What stands under a root beside a row's squares comes as two numbers: it, and its root rounded up, which
    counts as part of the row for how far the row is doubled or brought down. The steps that take a root are
    written for that pair: a number that is not below nothing, and beside it its root."""
    for name in arrays.keys():
        if not (name.startswith("floor_") or name.endswith(".floor")):
            continue
        pairs = np.asarray(arrays[name])
        if pairs.ndim < 1 or pairs.shape[-1] != 2:
            raise ValueError(f"{name}: what stands under a root comes with its root, two numbers, and this is of shape {pairs.shape}: the file is not a model's")
        for under, root in ((int(a), int(b)) for a, b in pairs.reshape(-1, 2)):
            if under < 0 or root < 0 or not max(root - 1, 0) ** 2 <= under <= root**2:
                raise ValueError(f"{name}: {root} is not the root, rounded up, of the {under} that stands under it: the file is not a model's")


def _refuse_read_without_room(what: str, grids: str, bare: int, by, gain: int) -> None:
    """A row over its root and then by its gains, as ``norm`` does it. ``by``: the shift after the gains, or several (one for each column)."""
    refuse_root_without_room(f"{what} over its root (the file's {grids})", bare)
    refuse_gained_without_room(f"{what} with its gains (the file's {grids})", gain, by)


def _refuse_layer_without_room(n: int, of: "OfLayer", width: int, arrays, once: bool) -> None:
    """Every shift of a layer's own steps has room (the products' rows are looked at where their sums' reach is known).
    ``once``: the stream goes to its gains as the division leaves it, rounded once by a step that takes any shift."""
    said = f"layer {n}: "
    for which, by in (("query", of.by_gain_cq), ("key", of.by_gain_ck)):
        refuse_gained_without_room(f"{said}a small {which} of length one with its gains (the file's 'choose.{which[0]}.gain.f' and 'choose_{which[0]}.f')",
                                   largest_of(arrays, f"{n}.choose.{which[0]}.gain"), by)
    refuse_without_room(f"{said}a small query against a group's key (the file's 'choose_q.f', 'choose_k.f' and 'choose.f')", width * VALUE_MOST * VALUE_MOST, of.by_choose)
    if of.matrix is not None:
        x = of.matrix
        for which, by in zip(("queries", "keys", "values"), x.to_table, strict=True):
            refuse_shift_without_room(f"{said}its {which} summed over positions, onto the grid of the sigmoid's table (the file's '{which[0]}_sum.f')", ENTERED, by)
        refuse_shift_without_room(f"{said}its values through their sigmoid (the file's 'v_sum.f' and 'value.f')", ENTERED_CURVED, x.by_value)
        refuse_shift_without_room(f"{said}its gate onto the grid of the sigmoid's table (the file's 'z.f')", A_VALUE, x.gate_to_table)
        refuse_gained_without_room(f"{said}what it read, with its gain and its gate (the file's 'read.gain.f', 'z.f' and 'o_in.f')",
                                   largest_of(arrays, f"{n}.read.gain"), x.by_given, GATE_MOST)
        # A column of the matrix summed against a query of length one is shifted by 25 and ``finer_read`` places, less
        # how often the matrix has been halved (COARSEST times at most): down where what is read is coarse, up where
        # it is fine and the matrix stands coarse. Each end has room. (Summed against a key it is shifted down by 17
        # places less the halvings: half of the last of those is under 2^31, and a sum that has room here, so many
        # times 2^31, is 2^31 short of 2^63 at least.)
        if "kept" not in arrays.keys():
            raise ValueError(f"{said}it keeps a matrix, and the file does not say such layers' sizes (its 'kept'): the file is not a model's")
        column = MATRIX_MOST * length_one_most(kept_sizes(arrays)[0][2])
        for halved in (0, COARSEST):
            refuse_without_room(f"{said}a column of its matrix summed against a query, the matrix halved {halved} times (the file's 'value.f', 'read.f' and 'kept')",
                                column, 25 + x.finer_read - halved)
    for step, bare, by, each, gains, grids in (("attention", of.bare_attn, of.by_attn, of.each_attn, "G_attn", "'x_attn.f', 'G_attn.f' and 'g_attn.f'"),
                                               ("feed-forward step", of.bare_mlp, of.by_mlp, of.each_mlp, "G_mlp", "'x_mlp.f', 'G_mlp.f' and 'g_mlp.f'")):
        if not once:
            _refuse_read_without_room(f"{said}the stream before its {step}", grids, bare, (by, *(each or ())), largest_of(arrays, gains, n))
    for which, by in (("attention", of.stream_in), ("feed-forward step", of.stream_mid)):
        refuse_shift_without_room(f"{said}the stream before what its {which} makes is added (the file's 'resid.f')", OF_A_STREAM, by)
    refuse_shift_without_room(f"{said}the values its keys give, weighed (the file's 'v.f' and 'o_in.f')", WEIGHED, of.by_mixed)
    refuse_shift_without_room(f"{said}its curve's value times its up (the file's 'curve.f', 'up.f' and 'down_in.f')", CURVED, of.by_inner)
    refuse_shift_without_room(f"{said}what its attention gave, through its gate (the file's 'v.f' and 'o_in.f')", LET_THROUGH, of.by_let)
    for which, by in (("query", of.by_gain_q), ("key", of.by_gain_k)):
        refuse_gained_without_room(f"{said}a head's {which} of length one with its gains (the file's '{which[0]}.gain.f' and '{which[0]}.f')",
                                   largest_of(arrays, f"{n}.{which[0]}.gain"), by)
    if of.mixture is not None and of.mixture.shared is not None:
        refuse_shift_without_room(f"{said}its shared expert's curve's value times its up (the file's 'shared_curve.f', 'shared_up.f' and 'shared_down_in.f')",
                                  CURVED, of.mixture.shared.by_inner)


def refuse_scores_grid(what: str, fine: int) -> None:
    """Scores kept to 2^-``fine`` whose grid is past what the step that reads the table of exp by them can shift
    by: the file is refused. ``what``: whose scores, for the words."""
    if not COARSEST_SCORES <= fine <= FINEST_SCORES:
        raise ValueError(f"{what} are kept {fine} bits fine, and how far a score is under the best is reckoned for scores from {COARSEST_SCORES} to {FINEST_SCORES} bits fine: "
                         f"the file is not a model's")


def mixed_said(arrays) -> int:
    """In blocks of how many columns a model's values are mixed before a product takes them ("values.mix"): 0 for a
    model whose values are taken as they are. The mixing is sums and differences that double their reach up to the
    block, so a block is a power of two, and small enough for a block of 16-bit values to add up below 2^24."""
    if "values.mix" not in arrays.keys():
        return 0
    said = np.asarray(arrays["values.mix"])
    if said.dtype.kind not in "iu" or said.shape != (1,):
        raise ValueError(f"the block its values are mixed in (the file's 'values.mix') is one whole number, and the file's is {said.dtype} of shape {said.shape}: "
                         f"the file is not a model's")
    block = int(said[0])
    if block < 1 or block & (block - 1):
        raise ValueError(f"its values are mixed in blocks of {block} columns (the file's 'values.mix'), and a block is a power of two: the file is not a model's")
    if block * (2**15 - 1) >= MIXED_BELOW:
        raise ValueError(f"a block of {block} 16-bit values can add up past 2^24")
    return block


def signs_said(arrays, block: int, widest: int) -> np.ndarray | None:
    """The sign each column of a position's values is given before they are mixed ("mix.signs"), for a model that
    mixes them in blocks of ``block`` columns; None for one that does not. A core reads a sign for every column of
    the values a product takes: so there is one, +1 or -1, for each of the widest product's columns
    (``widest``). A file with fewer, or with other numbers, is refused: the signs would be read past their end,
    or the values made more of than a 16-bit number."""
    if not block:
        return None
    if "mix.signs" not in arrays.keys():
        raise ValueError("its values are mixed and the file has no signs for their columns ('mix.signs'): the file is not a model's")
    signs = np.asarray(arrays["mix.signs"])
    if signs.dtype.kind not in "iu" or signs.ndim != 1 or len(signs) < widest:
        raise ValueError(f"mix.signs: a sign for each of the widest product's {widest} columns is read, and the file's are "
                         f"{signs.dtype} of shape {signs.shape}: the file is not a model's")
    if not ((signs == 1) | (signs == -1)).all():  # (as the file has them: brought to another kind of number first, one that is no sign can come out as one)
        raise ValueError(f"mix.signs: a sign is +1 or -1, and the file's go from {int(signs.min())} to {int(signs.max())}: the file is not a model's")
    return signs


def refuse_part_of_a_block(name: str, cols: int, block: int) -> None:
    """A product whose values are mixed in blocks of ``block`` columns and are not a whole number of blocks is
    refused: the mixing is done in place, block by block, and the last one would reach past the values."""
    if block and cols % block:
        raise ValueError(f"{name}: its values are mixed in blocks of {block} columns, and its {cols} columns are not a whole number of them: the file is not a model's")


@dataclass(frozen=True)
class At:
    """A layer's own sizes where it looks back: heads of queries, a head's width, heads of keys and values, how many
    of a head's columns are turned by the position (the first ones), which of the file's tables of turnings they are
    turned by (what follows "cos" and "sin" in its name: nothing for the first), how many positions the layer looks
    at, itself among them (0: every one before it), and whether a value is taken from the key's sum."""

    heads: int
    head: int
    kv_heads: int
    turned: int
    table: str = ""
    window: int = 0
    v_from_k: bool = False

    @property
    def across(self) -> int:
        """What a position's queries, and what attention gives it, take: the heads' widths together."""
        return self.heads * self.head

    @property
    def kept(self) -> int:
        """Numbers a job remembers of one position's keys, and as many of its values."""
        return self.kv_heads * self.head

    @property
    def sizes(self) -> tuple:
        """All of it but which table it is turned by (a model laid out in a file has the table, not its name)."""
        return (self.heads, self.head, self.kv_heads, self.turned, self.window, self.v_from_k)


def said_once(arrays) -> At:
    """A layer's sizes as the file says them once for its model ("shape", and "head" where a head's width is not
    the model's over its heads, or not all of it is turned): every layer's, where the file says none layer by
    layer."""
    _, width, heads, kv_heads = (int(n) for n in arrays["shape"])
    head, turned = (int(n) for n in arrays["head"]) if "head" in arrays.keys() else (width // heads,) * 2
    return At(heads, head, kv_heads, turned)


def layouts(arrays) -> tuple[At, ...]:
    """Every layer's own sizes: as the file says them once for all its layers ("shape", and "head" where a head's
    width is not the model's over its heads, or not all of it is turned), or layer by layer ("layout": a model
    whose layers differ in them). A file that says a layer in more numbers than are known here is refused."""
    layers = int(arrays["shape"][0])
    if "layout" not in arrays.keys():
        return (said_once(arrays),) * layers
    rows = [[int(n) for n in row] for row in arrays["layout"]]
    if len(rows) != layers or any(len(row) != 7 for row in rows):
        raise ValueError("its layers' own sizes are said in a way this program does not know (the file's 'layout'): it was written by a later one")
    return tuple(At(row[0], row[1], row[2], row[3], f".{row[4]}" if row[4] else "", row[5], bool(row[6])) for row in rows)


def heads_at(order: int, key_heads: int, heads: int) -> list[int]:
    """Which head of values lies at each place: as they are (0); or a key apart (1): place r * Kh + g takes head
    g * R + r, of Kh heads of keys and R heads of values to each, which is how a matrix's columns lie where they
    could not be put in the model's own order."""
    return list(range(heads)) if order == 0 else [place % key_heads * (heads // key_heads) + place // key_heads for place in range(heads)]
FADE = 10  # in a layer that keeps a matrix: what a head's fading is made of is summed to 2^-10
# ... and what it reads can be on a grid at most 26 bits finer than a value's: past that, a matrix's column summed
# against a query and brought to that grid does not fit 64 bits (the reference's FINEST_READ, where it is worked out)
FINEST_READ = -26
COARSEST = 12  # how many times a head's matrix can have been halved (the cores' ``coarsest``)
MATRIX_MOST = 2**31  # a number of a matrix is one of 32 bits


def length_one_most(wide: int) -> int:
    """The most the sizes of a row of ``wide`` numbers brought to length one add up to: what a column of a matrix
    is summed against. Each is ``VALUE_MOST`` at most. And numbers whose squares add up to 2^30 add up to 2^15
    times the root of how many they are at most; a core's row is that long within one part in 64 (the root's
    reciprocal is kept to 12 bits, the root itself to 11), and each of its numbers is up to 20 more than its part
    of such a row: what is dropped before the squares are added up is under one of numbers the largest of which
    has 13 bits or more (8, on 2^-15), and the two roundings after leave 8 and 1 at most. (The cores themselves,
    asked over half a million rows made to be the worst of 2 to 1,024 numbers, came to one part in a thousand
    past the root of the width times 2^15.)"""
    return min(wide * VALUE_MOST, (math.isqrt(wide - 1) + 1) * (2**15 + 2**9) + 20 * wide) if wide > 0 else 0


@dataclass(frozen=True)
class OfMatrix:
    """The shifts of a layer that keeps a matrix, besides its products'. For the query's, the key's and the
    value's columns in turn: ``by_taps`` is what is added to a column's own grid ("N.taps.f") to give the shift
    after it is summed with the positions before; ``to_table`` brings that sum to the grid the sigmoid's table
    is read by. ``by_value``: the value past the curve, onto the grid it is kept on. ``finer_read``: how many
    bits finer a value's grid is than the grid of what is read. ``gate_to_table``: the gate, to the table's grid.
    ``by_given``: what was read, brought to length one, times its gain and the gate past the curve, onto the grid
    the last product takes. ``gate_alone``: the gate is summed on the table's own grid and goes through the
    sigmoid alone, whose 16 bits multiply what was read (the file's "kept.gate"); else through the curve."""

    by_taps: tuple
    to_table: tuple
    by_value: int
    finer_read: int
    gate_to_table: int
    by_given: int
    gate_alone: bool = False


@dataclass(frozen=True)
class OfShared:
    """The shifts of the expert every position goes through. ``products``: its gate, up and down, as a layer's
    (what is added to each row's own grid); its down's sums come ``FINER`` bits finer than the stream.
    ``share``: the same for the row its score is summed against. ``by_inner``: its own curve times its up, on the
    grid its down takes."""

    products: dict
    share: int
    by_inner: int


@dataclass(frozen=True)
class OfMixture:
    """The shifts of a feed-forward step that is a mixture of experts. ``route``: what is added to each of the
    router's rows' own grids; ``fine``: the grid its scores are then on, which the experts' weights are read by.
    ``products``: an expert's gate, up and down (on the layer's own grids: the curve between them shifts by the
    layer's ``by_inner``), the down's sums ``FINER`` bits finer than the stream. ``joined``: what the experts
    made, each times what it counts for (of 2^16), added up, onto the stream's grid. ``shared``: of the expert
    every position goes through, where there is one. ``reach``: how many bits past the stream's limit (as finely
    as its sums are kept) what an expert makes is cut off (``REACH``)."""

    route: int
    fine: int
    products: dict
    joined: int
    shared: OfShared | None = None
    reach: int = REACH


@dataclass(frozen=True)
class OfBeside:
    """The shifts of a feed-forward step that is a dense step beside a mixture of experts (``BESIDE``). The router
    and the experts read the stream themselves, over its root, through gains of their own: ``asked`` and ``read``
    are, for each column, the shift after those gains (onto the grid of what the router reads, kept to ``ASKED``
    bits, and onto the 16-bit grid an expert reads). ``route``: what is added to each of the router's rows' own
    grids once its sum against that reading is taken, as it is; ``fine``: the grid its scores are then on.
    ``products``: an expert's gate, up and down on the experts' own grids; the down's sums come as they are and are
    rounded once by its shift less the position's own halvings, onto the grid of what the experts make, ``FINER``
    bits finer. ``by_inner``: nothing (a position's inner values are on a grid of its own). ``joined``: what the
    chosen experts made, each times what it counts for (of 2^16), added up, onto that grid. ``dense`` and
    ``experts``: for each column, what is added to the row's own shift once what that half made, over its root,
    took its gain: onto the grid of what the step makes. ``reach``: as a mixture's."""

    fine: int
    asked: tuple
    route: int
    read: tuple
    products: dict
    joined: int
    dense: tuple
    experts: tuple
    reach: int = REACH


@dataclass(frozen=True)
class Normed:
    """What a kind of layer that brings every head's query and key to length one, over a root with a small number,
    has besides: whether a head's value is brought to length one as well (else it is its matrix's sum, on its
    grid), and whether what attention gives goes through a gate summed beside the query."""

    values: bool
    lets: bool


# The kinds of such layers, each by its number in a file: Gemma 4's, and Muse Glimmer's. What a core does with a
# layer it reads from here, not from the number.
NORMED_AS = {NORMED: Normed(values=True, lets=False), NORMED_LET: Normed(values=False, lets=True)}


@dataclass(frozen=True)
class OfLayer:
    """A layer's shifts. ``products``: for each product by name, what is added to each row's own grid (its
    ".f") to give that row's shift: the grid its values come on less the grid its sums go to. Normalising a
    row: ``bare`` puts the row over its root on its grid, ``by`` then takes the gains. ``by_scores``: a query
    against a key; ``by_mixed``: the values weighed; ``by_inner``: the curve times the up, on the grid the
    down takes. ``stream_in`` and ``stream_mid``: the stream, before each of the layer's two sums is added
    to it. ``fine``: the grid of attention's scores in this layer."""

    products: dict
    bare_attn: int
    by_attn: int
    bare_mlp: int
    by_mlp: int
    by_scores: int
    by_mixed: int
    by_inner: int
    stream_in: int
    stream_mid: int
    fine: int
    # What mixes the layer's positions (``ATTENTION`` in a file that says nothing). With a gate (``GATED``): the
    # shifts after the gains a head's query and key take once brought to length one, and after the gate multiplies
    # what attention gave (which is then on the values' own grid: ``by_mixed`` only takes the weights' 16 bits off).
    kind: int = ATTENTION
    by_gain_q: int = 0
    by_gain_k: int = 0
    by_let: int = 0
    lets: bool = False  # what attention gives goes through a gate summed beside the query (``products`` then has "let")
    # Of a layer that looks only at positions chosen for it (``chosen_said``, in a model whose file has the grids to
    # choose by): the shifts after the gains a position's small queries and its small key take once brought to
    # length one, and after a query's sum with a group's key. (``products`` then has "choose.q" and "choose.k".)
    by_gain_cq: int = 0
    by_gain_ck: int = 0
    by_choose: int = 0
    matrix: OfMatrix | None = None  # of a layer that keeps a matrix (``MATRIX``)
    mixture: OfMixture | None = None  # of a feed-forward step that is a mixture of experts (``products``' gate, up and down are then an expert's without its finer sums: no step takes them)
    beside: OfBeside | None = None  # of a dense step beside a mixture of experts (``products``' gate, up and down are the dense step's, its down summing onto a grid of what that half makes)
    # Where a normalisation's gains have a scale each: for each column, the shift ``by_attn`` (``by_mlp``) is for all in
    # a file that gives one scale (None there).
    each_attn: tuple | None = None
    each_mlp: tuple | None = None
    # Of a layer of normalised attention (``NORMED_AS``): whether a head's value is brought to length one, and what
    # is then added to its own shift over its root (``by_gain_q``, ``by_gain_k`` likewise, with the gains' scale).
    values_normed: bool = False
    by_value: int = 0
    # Where what a step makes is normalised before it is added (``Shifts.normed_back``): for each column, what is
    # added to the row's own shift once it took its gain (``products``' "o" and "down" then sum onto a grid of what is made).
    each_back_attn: tuple | None = None
    each_back_mlp: tuple | None = None


@dataclass(frozen=True)
class OfMixing:
    """The shifts where the several streams of a position are mixed into what a step reads (one of these to each
    place: two to a layer, one before the scores). ``bare`` puts each stream over its root on its grid, ``by``
    then takes its gains. ``products``: the narrow product ("down"), the wide one ("up", from the narrow one's
    grid to the grid the sigmoid's table is read by) and, but for the last place, the one that says how much
    goes back to each stream ("back", to the table's grid): what is added to each row's own grid. ``to_table``:
    the narrow product, to the table's grid, for the curve it is put through (the number times its sigmoid,
    of 2^16: taken off again by ``by_curve``). ``read``: each normalised number times its weight (of 2^16), the
    streams added up, onto the grid of what the step reads; the division by the number of streams is in it."""

    bare: int
    by: int
    products: dict
    to_table: int
    by_curve: int
    read: int


@dataclass(frozen=True)
class OfTable:
    """The shifts of what a model adds to its streams from a table read by its tokens, before the layer ``layer``.
    ``products``: the key's and the value's sums of a position's rows (what is added to each row's own grid). For
    the keys, the streams they are asked with, and what was added brought to length one again ("key", "asked",
    "again"): ``bare`` puts each stream's worth over its root on its grid, ``by`` then takes its gains. ``told``:
    a stream's sum of products with its key, times the 15-bit root of the width, onto 2^-22: its root with the
    sign is then on the grid the sigmoid's table is read by. ``added``: the table's 16 bits times the value, onto
    the grid of what is added. ``by_taps``: what is added to each column's own grid ("N.table.taps.f") to give the
    shift after the column is summed over positions; ``to_table`` brings that sum to the table's grid for its
    curve (the number times its sigmoid, of 2^16: ``by_curve``). ``to_stream``: what is added, and the curved
    sums, each onto the stream's grid before that layer."""

    layer: int
    products: dict
    bare: dict
    by: dict
    told: int
    added: int
    by_taps: int
    to_table: int
    by_curve: int
    to_stream: tuple


@dataclass(frozen=True)
class Shifts:
    """A model's shifts. ``first``: the grid the stream starts on, which a token's own grid ("embed.f") is taken
    down to. ``bare_last`` and ``by_last``: normalising before the scores. ``scores``: what is added to each
    token's grid (the scores' rows') to give that row's shift.

    Of a model that keeps several streams to a position (``streams`` of them; 1 otherwise): ``mixings``, the
    shifts of mixing them at each place (``OfMixing``), in place of every normalisation; ``finer``, how many bits
    finer than the stream a step gives what it makes (its last product's shift, and a mixture's ``joined``, have
    that taken off already); and ``back``, the shift after that is multiplied by what goes back to a stream (of
    2^15), onto the stream's grid. ``table``: of what such a model reads from a table by its tokens (``OfTable``;
    None where it reads none)."""

    layers: tuple
    first: int
    bare_last: int
    by_last: int
    scores: int
    streams: int = 1
    mixings: tuple = ()
    finer: int = 0
    back: int = 0
    table: OfTable | None = None
    each_last: tuple | None = None  # (as a layer's ``each_attn``)
    rows: int = 0  # how the stream over its root goes to its gains: on a grid of its own (0), or as the division leaves it, rounded once (1)
    bits: int = 24  # how many bits a position's stream is kept to
    inner: int = 0  # what goes into a feed-forward step's last product: on a grid of the layer's (0), or of each position's own (1; ``by_inner`` is then nothing)
    normed_back: int = 0  # whether what a step makes is normalised before it is added to the stream (the file's "back" 1: see ``OfLayer.each_back_attn``)


def streams_said(arrays) -> int:
    """How many streams a model keeps to a position ("streams"; 1 for a model that says nothing). A number that
    is not a power of two, or said in more than one number, is refused: their mean is taken by a shift."""
    if "streams" not in arrays.keys():
        return 1
    said = [int(n) for n in arrays["streams"]]
    if len(said) != 1 or said[0] < 2 or said[0] & (said[0] - 1):
        raise ValueError(f"its streams to a position are said in a way this program does not know (the file's 'streams': {said}): it was written by a later one")
    return said[0]


def gate_is_a_sigmoid(arrays) -> bool:
    """Whether a layer that keeps a matrix puts its gate through a sigmoid ("kept.gate" 1) and not through the
    curve (0, or nothing said). Another number is refused."""
    said = [int(n) for n in arrays["kept.gate"]] if "kept.gate" in arrays.keys() else [0]
    if said not in ([0], [1]):
        raise ValueError(f"the gate of its layers that keep a matrix is put through something this program does not know (the file's 'kept.gate': {said}): it was written by a later one")
    return said == [1]


ENTERING = 1  # the way known of entering a layer a model carries for guessing at tokens to come (the file's "enter.kind"; the spec's)


@dataclass(frozen=True)
class OfEntering:
    """The shifts of what enters a layer a model carries for guessing at tokens to come: a token's row and the
    streams of the position before, each brought to length one with gains and summed by a matrix of its own.
    ``first``: the grid a token's row is taken on (the one the model's streams begin on), which a token's own grid
    ("embed.f") is taken down to. ``bare`` and ``by``, of the token's row and of the streams: the shift that puts
    it over its root on its grid, and the one that then takes its gains. ``products``: what is added to each of
    the two matrices' rows' own grids to give their shifts, onto the grid the layer's streams begin on."""

    first: int
    bare: tuple
    by: tuple
    products: dict


def entering_said(arrays) -> OfEntering | None:
    """Of the numbers of a layer a model carries for guessing at tokens to come: the shifts of what enters it
    (``OfEntering``); None for a model. Entering said another way than the one known ("enter.kind"), or its own
    streams read on another grid than the layer leaves them on, is refused."""
    if "enter.kind" not in arrays.keys():
        return None
    kind = [int(n) for n in arrays["enter.kind"]]
    if kind != [ENTERING]:
        raise ValueError(f"what enters this layer for guessing is said in a way this program does not know (the file's 'enter.kind': {kind}): it was written by a later one")
    comes, bare, gains, kept = ([int(n) for n in arrays["enter." + what]] for what in ("in.f", "x.f", "G.f", "g.f"))
    begins, leaves = int(arrays["resid.f"][0]), int(arrays["resid.f"][2])
    if len(comes) != 3 or comes[2] != leaves:
        raise ValueError(f"the layer for guessing says its own streams enter on the grid {comes[2:]}, and it leaves them on {leaves}: the file was written by another program")
    enters = OfEntering(comes[0], tuple(bare), tuple(x + gain - g for x, gain, g in zip(bare, gains, kept, strict=True)), {"token": kept[0] - begins, "stream": kept[1] - begins})
    if len(enters.bare) != 2:
        raise ValueError(f"the layer for guessing says {len(enters.bare)} grids for what enters it (the file's 'enter.x.f'): a token's row and the streams, two, is what is known")
    for which, gains, x, by in zip(("a token's row", "the streams"), ("enter.token.G", "enter.stream.G"), enters.bare, enters.by, strict=True):
        _refuse_read_without_room(f"what enters the layer for guessing: {which}", "'enter.x.f', 'enter.G.f' and 'enter.g.f'", x, by, largest_of(arrays, gains))
    refuse_shifts_past_a_core(enters)
    return enters


GROUPS_MOST = 1 << 18  # groups of positions a text has at most, where positions are chosen (a group's score is told from the next by more than this)


def chosen_said(arrays):
    """Of a model whose attention looks only at positions chosen for it: at how many, in groups of how many, by how
    many small queries, how wide, and whether its file has the grids to choose by (one written from texts too
    short for anything to be chosen has none); None for any other model."""
    if "chosen" not in arrays.keys():
        return None
    said = [int(n) for n in arrays["chosen"]]
    if len(said) != 4 or min(said) < 1 or said[0] % said[1]:
        raise ValueError(f"its attention looks at positions chosen as {said} says (the file's 'chosen'): a budget, in whole groups of so many, by so many small queries, so wide, is what is known")
    return (*said, "choose.f" in arrays.keys())


def positions_said(arrays, turnings: int, chooses: bool = False) -> int:
    """How many positions a text can have at most: as many as the table of turnings has rows (``turnings``).
    Where attention looks only at positions chosen for it, no more than what it always looks at, unless the core
    asking chooses (``chooses``) and the file has the grids to choose by: up to there the choosing changes
    nothing, and past it a core that does not choose would compute another model. A core that chooses reads as
    many groups as their scores can be told apart."""
    said = chosen_said(arrays)
    if said is None:
        return turnings
    budget, group, _, _, has_grids = said
    return min(turnings, GROUPS_MOST * group) if chooses and has_grids else min(turnings, budget + group - 1)


@dataclass(frozen=True)
class Computed:
    """What a core computes of what a file may say in more than one way. A file that says anything else is refused
    by that core, whatever its layers are: read as the first forms it would give other numbers, with no word.

    ``kinds``: what may mix a layer's positions. ``forms``: for each step that has several forms, the numbers of
    those computed (a file that says nothing is in the first), and the stream's widths in bits. Then whether it
    computes layers of sizes of their own (the file's "layout"), in which kinds of layer one may look at its last
    positions only (``windows``), and whether values taken from the key's sum and scores bent towards a limit
    before they are given out ("cap")."""

    kinds: tuple = (ATTENTION, GATED, MATRIX)
    forms: dict = field(default_factory=lambda: {"inner": (0,), "rows": (0,), "back": (0,), "feed": (0,), "resid.bits": (24,)})
    own_sizes: bool = False
    windows: tuple = ()
    floors: bool = False  # the stream read with the original's small number under the root (the file's "floor_attn", "floor_mlp", "floor_last")
    scales: bool = False  # ... and through gains with a scale to each column (a row of them in "G_attn.f", "G_mlp.f", "G_last.f")
    values_from_keys: bool = False
    capped: bool = False


EARLIEST = Computed()  # what every core of this arithmetic computes: the first form of each step


def of(arrays, computed: Computed = EARLIEST) -> Shifts:
    """``arrays``: a model's file opened (name -> numbers). ``computed``: what the core that asks computes; a file
    that says something else raises ``ValueError``."""
    def grid(kind, at=0):
        return int(arrays[kind + ".f"][at])

    count = int(arrays["shape"][0])
    kinds = [int(kind) for kind in arrays["kinds"]] if "kinds" in arrays else [ATTENTION] * count
    if any(kind not in computed.kinds for kind in kinds):
        raise ValueError("its layers mix their positions in ways this program does not know (the file's 'kinds'): it was written by a later one")
    for key, known in computed.forms.items():
        if key in arrays and int(arrays[key][0]) not in known:
            raise ValueError(f"one of its steps is in a form this program does not know (the file's '{key}'): it was written by a later one")
    if "cap" in arrays and not computed.capped:  # (its scores read as they are would be other chances than the model's)
        raise ValueError("its scores are bent towards a limit before they are given out (the file's 'cap'), which this program does not do: it was written by a later one")
    refuse_floors(arrays)
    refuse_gains(arrays)
    at = layouts(arrays)
    if "layout" in arrays and not computed.own_sizes:
        raise ValueError("its layers have sizes of their own (the file's 'layout'), which this core does not compute")
    if any(layer.window and kind not in computed.windows for layer, kind in zip(at, kinds)):
        raise ValueError("some of its layers look at their last positions only (the file's 'layout'), which this core does not compute")
    if any(layer.v_from_k for layer in at) and not computed.values_from_keys:
        raise ValueError("some of its layers take their values from the key's sum (the file's 'layout'), which this core does not compute")
    fine = [int(n) for n in arrays["score.f"]] if "score.f" in arrays else [SCORE] * count
    for n, grid_of_scores in enumerate(fine):
        refuse_scores_grid(f"layer {n}: its attention's scores (the file's 'score.f')", grid_of_scores)
    mixed = mixture_said(arrays)
    beside = "feed" in arrays and int(arrays["feed"][0]) == BESIDE  # (a number no core computes was refused above)
    if mixed is not None or beside:  # (what the chosen experts count for is read from the same table, by their scores)
        for n in range(count):
            refuse_scores_grid(f"layer {n}: its router's scores (the file's 'route.f')", grid("route", n))
    streams = streams_said(arrays)
    finer = FINER if streams > 1 else 0  # what a step makes comes that much finer where it goes back to several streams
    a_sigmoid = gate_is_a_sigmoid(arrays)
    chosen = chosen_said(arrays)
    if chosen is not None and any(layer.window for layer in at):  # (which positions a layer looks at is said one way or the other)
        raise ValueError("its layers look at positions chosen for them and at their last ones only: no program computes both")
    rows, bits, inner, normed_back = (int(arrays[key][0]) if key in arrays else first for key, first in (("rows", 0), ("resid.bits", 24), ("inner", 0), ("back", 0)))
    if beside:
        # Every file there is with such a step is a Gemma 4's: the stream of 32 bits read as the division leaves it,
        # with the small number under the root and a scale to each column; what a step makes normalised before it is
        # added; a position's inner values on a grid of its own; the chosen experts weighted by the softmax of their
        # own scores, with none that every position goes through. Any of it said otherwise has been set against nothing.
        if mixed is None:
            raise ValueError("its feed-forward step is a dense step beside a mixture of experts (the file's 'feed'), and the file does not say how many experts (its 'moe')")
        if not (rows and normed_back and inner and streams == 1 and mixed[2:] == (0, False) and all(f"floor_{which}" in arrays for which in ("mlp", "route", "experts"))):
            raise ValueError("a dense step beside a mixture of experts is computed where the stream's rows go to their gains as the division leaves them with a small number "
                             "under the root, what a step makes is normalised before it is added, a position's inner values are on a grid of its own, and the chosen experts "
                             "count for the softmax of their own scores: this file says otherwise")
    if normed_back and ((mixed is not None and not beside) or streams > 1):  # (what the experts make is added as it is; several streams have a way back of their own)
        raise ValueError("what its steps make is normalised before it is added, in a model with a mixture of experts or several streams: no program computes both")
    if any(kind in NORMED_AS for kind in kinds) != bool(normed_back) or (any(kind in NORMED_AS for kind in kinds) and len(set(kinds)) > 1):
        # (every file there is has both, in all its layers: one without the other, or beside layers of another kind, has been set against nothing)
        raise ValueError("layers of normalised attention, and steps whose making is normalised before it is added, are computed together and in every layer: "
                         "this file has one without the other, or layers of another kind among them")
    if any(kind in NORMED_AS for kind in kinds) and (chosen is not None or streams > 1):
        raise ValueError("layers of normalised attention in a model with positions chosen for a layer or several streams: no program computes both")
    if any(layer.v_from_k and not (kind in NORMED_AS and NORMED_AS[kind].values) for layer, kind in zip(at, kinds)):
        raise ValueError("a layer takes its values from the key's sum (the file's 'layout') and is not one that brings its values to length one: no program computes that")
    if inner and ((mixed is not None and not beside) or streams > 1):  # (an expert's values, and what goes back to several streams, are on a layer's grid)
        raise ValueError("its feed-forward steps are mixtures of experts, or go back to several streams, with values on a grid of each position's own: no program computes both")
    floors = any(f"floor_{which}" in arrays for which in ("attn", "mlp", "last"))

    def scale(kind, n):
        """A normalisation's gains' scale: one number (and None), or 0 and a number for each column."""
        f = arrays[kind + ".f"][n]
        return (0, tuple(int(each) for each in f)) if getattr(f, "ndim", 0) else (int(f), None)

    scaled = {kind: scale(kind, n)[1] is not None for kind, n in (("G_attn", 0), ("G_mlp", 0), ("G_last", 0)) if kind + ".f" in arrays}
    if floors and not computed.floors:
        raise ValueError("its stream is read with a small number under the root (the file's 'floor_attn', 'floor_mlp', 'floor_last'), which this core does not compute")
    if any(scaled.values()) and not computed.scales:
        raise ValueError("its stream is read through gains with a scale to each column (the file's 'G_attn.f', 'G_mlp.f', 'G_last.f'), which this core does not compute")
    if bits != 24 and ((mixed is not None and not beside) or "table" in arrays):  # (what the experts make, and a table's rows, are cut off at 24 bits where they join the stream)
        raise ValueError(f"a stream kept to {bits} bits in a model with a mixture of experts or a table read by tokens: no program computes both")
    if streams > 1 and (rows or bits != 24 or floors or any(scaled.values())):  # (several streams are mixed where one is read: nothing of this is theirs)
        raise ValueError("it keeps several streams to a position, and says how one stream is read: no program computes both")
    layers = []
    for n in range(count):
        before, middle, after = (grid("resid", 2 * n + i) for i in range(3))
        g = {kind: grid(kind, n) for kind in ("g_attn", "g_mlp", "q", "k", "v", "o_in", "gate", "up", "curve")}
        # what goes into the feed-forward step's last product: on a grid the layer has for it, or on the product's own
        # (the curve's and the up's together), from which each position's halvings are still to be taken
        g["down_in"] = g["curve"] + g["up"] if inner else grid("down_in", n)
        each = {}
        if streams == 1:  # the row on its own grid (in a file that has one: else nothing stands between the root and the gains), and the gains' scale
            g.update({kind: grid(kind, n) if kind + ".f" in arrays else 0 for kind in ("x_attn", "x_mlp")})
            for which in ("attn", "mlp"):
                g["G_" + which], columns = scale("G_" + which, n)
                if columns is not None:
                    each["each_" + which] = tuple(g["x_" + which] + column - g["g_" + which] for column in columns)
        g.update({kind: 0 for kind in ("x_attn", "x_mlp", "G_attn", "G_mlp") if kind not in g})
        # what each step's last product sums onto: the stream's grid after the step, or (where it is normalised before
        # it is added) a grid of what the step makes; then, for each column, what is added to the row's own shift once
        # it took its gain there
        made = (grid("made_attn", n), grid("made_mlp", n)) if normed_back else (middle, after)
        if normed_back:
            each.update(each_back_attn=tuple(int(column) - middle for column in arrays["G_back_attn.f"][n]),
                        each_back_mlp=tuple(int(column) - after for column in arrays["G_back_mlp.f"][n]))
        products = {"q": g["g_attn"] - g["q"], "k": g["g_attn"] - g["k"], "v": g["g_attn"] - g["v"], "o": g["o_in"] - made[0] - finer,
                    "gate": g["g_mlp"] - g["gate"], "up": g["g_mlp"] - g["up"],
                    "down": g["down_in"] - (grid("beside_dense", n) if beside else made[1]) - finer}  # (beside a mixture: onto a grid of what the dense half makes)
        own = {"by_mixed": 16 + g["v"] - g["o_in"]}
        if kinds[n] in NORMED_AS:  # a query and a key are summed onto grids of their own, and reach "q.f" and "k.f" over their roots, with their gains
            how = NORMED_AS[kinds[n]]
            products.update(q=g["g_attn"] - grid("q_sum", n), k=g["g_attn"] - grid("k_sum", n))
            own.update(kind=kinds[n], by_gain_q=int(arrays[f"{n}.q.gain.f"][0]) - g["q"], by_gain_k=int(arrays[f"{n}.k.gain.f"][0]) - g["k"], values_normed=how.values)
            if how.values:  # a value likewise, with no gain (the key's sum itself, where the layer has no product for it); else its sum is on "v.f" as it comes
                if at[n].v_from_k:
                    del products["v"]
                else:
                    products.update(v=g["g_attn"] - grid("v_sum", n))
                own.update(by_value=-g["v"])
            if how.lets:  # the gate's sums are on the grid its sigmoid's table is read by; what attention gives stays on the values' grid until the gate
                products.update(let=g["g_attn"] - GATE)
                own.update(by_mixed=16, lets=True, by_let=16 + g["v"] - g["o_in"])
        if kinds[n] == GATED:  # queries and keys are summed onto grids of their own and reach "q.f" and "k.f" only with their gains
            products.update(q=g["g_attn"] - grid("q_sum", n), k=g["g_attn"] - grid("k_sum", n), let=g["g_attn"] - GATE)
            own = {"by_mixed": 16, "kind": GATED, "by_gain_q": UNIT + int(arrays[f"{n}.q.gain.f"][0]) - g["q"], "by_gain_k": UNIT + int(arrays[f"{n}.k.gain.f"][0]) - g["k"],
                   "by_let": 16 + g["v"] - g["o_in"], "lets": True}
            if chosen is not None and chosen[4]:  # the small queries and the small key, likewise; and a query against a group's key
                small = {short: grid("choose_" + short, n) for short in "qk"}
                products.update({"choose.q": g["g_attn"] - grid("choose_q_sum", n), "choose.k": g["g_attn"] - grid("choose_k_sum", n)})
                own.update(by_gain_cq=UNIT + int(arrays[f"{n}.choose.q.gain.f"][0]) - small["q"], by_gain_ck=UNIT + int(arrays[f"{n}.choose.k.gain.f"][0]) - small["k"],
                           by_choose=small["q"] + small["k"] - grid("choose", n))
        if kinds[n] == MATRIX:
            sums = [(grid(short, n), grid(short + "_sum", n)) for short in "qkv"]
            products.update(z=g["g_attn"] - grid("z", n), write=g["g_attn"] - GATE, fade=g["g_attn"] - FADE)
            finer_read = grid("value", n) - grid("read", n)
            if finer_read < FINEST_READ:
                raise ValueError(f"layer {n}: what it reads is kept {-finer_read} bits finer than its values; past {-FINEST_READ} the sums it is read by do not fit 64 bits")
            if a_sigmoid:  # the gate is summed onto the table's own grid, and the table's 16 bits multiply what was read
                products.update(z=g["g_attn"] - GATE)
            own = {"by_mixed": 0, "kind": MATRIX, "matrix": OfMatrix(
                tuple(entering - summed for entering, summed in sums), tuple(summed - GATE for _, summed in sums),
                16 + grid("v_sum", n) - grid("value", n), finer_read, 0 if a_sigmoid else grid("z", n) - GATE,
                UNIT + int(arrays[f"{n}.read.gain.f"][0]) + (16 if a_sigmoid else grid("z", n)) - g["o_in"], a_sigmoid)}
        by_mixed = own.pop("by_mixed")
        if beside:
            mine = {kind: grid("expert_" + kind, n) for kind in ("gate", "up", "curve")}
            reads, on = grid("g_experts", n), grid("beside_experts", n)

            def columns(kind, less):
                """For each column, a normalisation's gains' scale (one for all, or a row of them) less a grid."""
                one, each = scale(kind, n)
                return tuple(column - less for column in each) if each is not None else (one - less,) * int(arrays["shape"][1])

            own["beside"] = OfBeside(grid("route", n), columns("G_route", grid("g_route", n)), grid("g_route", n) - grid("route", n), columns("G_experts", reads),
                                     {"gate": reads - mine["gate"], "up": reads - mine["up"], "down": mine["curve"] + mine["up"] - on - FINER}, 16 + FINER,
                                     columns("G_beside_dense", made[1]), columns("G_beside_experts", made[1]))
        elif mixed is not None:
            shared = None
            if mixed[3]:  # on grids of its own
                mine = {kind: grid("shared_" + kind, n) for kind in ("gate", "up", "curve", "down_in")}
                shared = OfShared({"gate": g["g_mlp"] - mine["gate"], "up": g["g_mlp"] - mine["up"], "down": mine["down_in"] - after - FINER},
                                  g["g_mlp"] - SHARE, mine["curve"] + mine["up"] - mine["down_in"])
            own["mixture"] = OfMixture(g["g_mlp"] - grid("route", n), grid("route", n),
                                       {"gate": products["gate"], "up": products["up"], "down": g["down_in"] - after - FINER}, 16 + FINER - finer, shared)
        # A query against a key is summed over a head's columns, two values within the limit of one in each, and the
        # sum shifted onto the scores' grid: it has room for that in 64 bits, as a product's sums have for theirs.
        by_scores = g["q"] + g["k"] + 3 - fine[n]
        refuse_without_room(f"layer {n}: a query against a key (the file's 'q.f', 'k.f' and 'score.f')", at[n].head * VALUE_MOST * VALUE_MOST, by_scores)
        layers.append(OfLayer(
            products,
            g["x_attn"], g["x_attn"] + g["G_attn"] - g["g_attn"], g["x_mlp"], g["x_mlp"] + g["G_mlp"] - g["g_mlp"],
            by_scores, by_mixed, g["curve"] + g["up"] - g["down_in"],
            before - middle, middle - after, fine[n], **each, **own))
        _refuse_layer_without_room(n, layers[-1], int(arrays["shape"][1]), arrays, bool(rows))
    if streams == 1:
        x_last, (one, columns) = grid("x_last") if "x_last.f" in arrays else 0, scale("G_last", 0)
        last = Shifts(tuple(layers), grid("resid"), x_last, x_last + one - grid("g_last"), grid("g_last") - LOGIT,
                      each_last=None if columns is None else tuple(x_last + column - grid("g_last") for column in columns), rows=rows, bits=bits, inner=inner, normed_back=normed_back)
        if not rows:
            _refuse_read_without_room("the stream before the scores", "'x_last.f', 'G_last.f' and 'g_last.f'", last.bare_last,
                                      (last.by_last, *(last.each_last or ())), largest_of(arrays, "G_last", 0))
        refuse_shifts_past_a_core(last)
        return last
    halvings = streams.bit_length() - 1
    mixings = []
    for place in range(2 * count + 1):
        bare, kept, low = (grid("hc." + kind, place) for kind in ("x", "g", "low"))
        read = grid("g_last") if place == 2 * count else grid(("g_attn", "g_mlp")[place % 2], place // 2)
        mixings.append(OfMixing(bare, bare + grid("hc.G", place) - kept, {"down": kept - low, "up": low - GATE, **({"back": kept - GATE} if place < 2 * count else {})},
                                low - GATE, 16, 16 + halvings + kept - read))
    table = None
    if "table" in arrays.keys():
        at = int(arrays["table"][0])
        t = {kind: grid(f"table.{kind}") for kind in ("key_sum", "key_x", "key", "value", "asked_x", "asked", "added", "again_x", "again", "summed")}
        gains = {kind: int(arrays[f"{at}.table.{kind}.G.f"][0]) for kind in ("key", "asked", "again")}
        stream = grid("resid", 2 * at)
        table = OfTable(at, {"key": grid("table") - t["key_sum"], "value": grid("table") - t["value"]},
                        {kind: t[kind + "_x"] for kind in gains}, {kind: t[kind + "_x"] + gains[kind] - t[kind] for kind in gains},
                        t["key"] + t["asked"] + 15 - 2 * SHARE, 16 + t["value"] - t["added"], t["again"] - t["summed"], t["summed"] - SHARE, 16,
                        (t["added"] - stream, t["summed"] - stream))
    for place, of in enumerate(mixings):
        said = f"where the streams are mixed, place {place}: "
        _refuse_read_without_room(said + "a stream", "'hc.x.f', 'hc.G.f' and 'hc.g.f'", of.bare, of.by, largest_of(arrays, "hc.G", place))
        refuse_shift_without_room(said + "the narrow product's sums onto the grid of the sigmoid's table (the file's 'hc.low.f')", A_VALUE, of.to_table)
        refuse_shift_without_room(said + "the streams weighed and added up (the file's 'hc.g.f' and the grid the step reads on)", 31 + streams.bit_length(), of.read)
    if table is not None:
        said, width = f"what is read from a table before layer {table.layer}: ", int(arrays["shape"][1])
        for kind in table.bare:
            _refuse_read_without_room(f"{said}its {kind}", f"'table.{kind}_x.f', '{table.layer}.table.{kind}.G.f' and 'table.{kind}.f'", table.bare[kind], table.by[kind],
                                      largest_of(arrays, f"{table.layer}.table.{kind}.G"))
        root = abs(int(arrays[f"{table.layer}.table.root"][0]))
        refuse_without_room(said + "a key against what was asked (the file's 'table.key.f', 'table.asked.f' and its 'table.root')", width * VALUE_MOST * VALUE_MOST * root, table.told)
        refuse_shift_without_room(said + "a value by its share (the file's 'table.value.f' and 'table.added.f')", LET_THROUGH, table.added)
        refuse_shift_without_room(said + "what was summed over positions onto the grid of the sigmoid's table (the file's 'table.summed.f')", A_VALUE, table.to_table)
        for by in table.to_stream:
            refuse_shift_without_room(said + "what goes into the stream (the file's 'table.added.f', 'table.summed.f' and 'resid.f')", JOINING, by)
    several = Shifts(tuple(layers), grid("resid"), 0, 0, grid("g_last") - LOGIT, streams, tuple(mixings), finer, BACK if streams > 1 else 15, table)
    refuse_shifts_past_a_core(several)
    return several
