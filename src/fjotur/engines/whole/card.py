"""The whole-number model computed where PyTorch computes: a graphics card, in whole-number types.

The same steps as the processor's core (``forward.c``) and the reference, in 64-bit whole numbers; only the
sums of products go through 32-bit floating point, each kept below 2^24 where that is exact:

- the weights' sums take 8-bit values per run of columns: a run's sum of 8-bit against 8-bit stays below 2^24
  for runs up to 1024 columns, so each run is one exact product, then times its step and added in whole numbers;
  where the model mixes its values first, that is one more product, of a block's values against +1 and -1;
- attention's scores are sums of 16-bit against 16-bit over a head: each number as two halves, four products,
  of so many of a head's columns at a time that the largest of the four stays below 2^24 (``SCORED``), added up
  in whole numbers where a head is wider than that;
- attention's mixing is sums of weights against 16-bit values over the positions: a row's weights add up to
  barely more than 2^16 whatever the number of positions, so against half a value the sum stays below 2^24.

A job's memory is of a fixed size (room for so many tokens, and one place more that takes what is not wanted),
and attention looks over a fixed stretch of it with the positions not to be seen hidden. Hidden positions count
for exactly nothing, since everything is whole numbers; so a pass can be filled out to a fixed number of
positions, and look over more places than have been read, without changing the scores of the real ones, and a
card can record the pass once for each size and play it back, which is what makes it fast there (started one
by one from Python, the steps cost more to start than to compute). What is read is read at most so many
positions at a time, one pass after another: what a pass takes of the card's memory does not grow with the text.

The weights are 8-bit numbers, and the card's library multiplies floating point: they are kept as 32-bit
floating point (four bytes a weight), or as they are (one byte a weight) and turned into floating point for
as long as a pass over many positions needs them, or both ways. A pass over one position reads every weight
once and little else, so what a weight takes is most of what it costs; where the card's own kernels are used
(``card_fused``) the sums are taken straight from the bytes: one position's by a kernel, more by the card
maker's product of bytes (``card_bytes``), and floating point is then only the way to go without that product.

The model's sums take 8-bit values ("values.run"), as on every core.
"""

from __future__ import annotations

import dataclasses
import functools
import gc
import time
import warnings
import weakref

import numpy as np

from .. import makers
from . import card_chosen, card_matrix
from . import chance as by_chance
from . import curves
from . import runs as by_runs
from . import shifts as by_grids
from . import table as by_tokens
from .card_own import by_eights
from .forward import run_of, shapes_with_runs, table_mapped, written_as_a_models
from .sizes import refuse_unless_sized
from .stored import where_they_lie

TOP, STREAM, LIMIT = 2**15 - 1, 2**23 - 1, 2**24
TABLE_KINDS = ("key", "asked", "again")  # what is brought to length one in the step of a table read by the tokens, in the file's order
NARROW = 127


def megabytes(count) -> str:
    """So many bytes, for a person to read: in MiB, to a tenth."""
    return f"{count / 2**20:,.1f} MiB"


RUNS_SUMMED = 5  # the kinds of runs (``runs.KINDS``, the first so many) this core has kernels for: a matrix of a later kind is refused, not summed as another
MADE = 2**31 - 1  # what a step makes is cut off at, where it is normalised before it is added to the stream
# Columns of a head whose scores are summed in one product of halves: half a number is at most 255, so a sum over
# this many columns is at most 258 x 255 x 255 = 16,776,450, under 2^24, and one column more would pass it.
SCORED = (LIMIT - 1) // (255 * 255)
# What a router beside a dense step reads of the stream has more bits than a sum in floating point holds, so its
# sums are taken a byte of the reading at a time: a byte is at most 255 and a weight at most 128 either way, so a sum
# over this many columns is at most 514 x 255 x 128 = 16,776,960, under 2^24, and one column more would pass it.
ASKED_MOST = 2 ** (by_grids.ASKED - 1) - 1
ROUTED = (LIMIT - 1) // (255 * 128)
# What a card's core computes of a file's forms (``shifts.Computed``): layers of one size or each of its own; a
# stream of 24 bits or of 32, read with or without the original's small number under the root, through gains with
# one scale or one to each column, the row on a grid of its own before them or as the division leaves it; what
# a feed-forward step's last product takes on a grid of the layer's or of each position's own; and attention whose
# queries, keys and values are each brought to length one (a value being its key's sum where the layer has no
# matrix for it), with what each step makes normalised before it is added; scores bent towards a limit before
# they are given out (the file's "cap": ``BentThere``); and a feed-forward step that is a dense step with a mixture
# of experts beside it (the file's "feed": ``OnCard._beside``).
COMPUTES = dataclasses.replace(by_grids.EARLIEST, kinds=(*by_grids.EARLIEST.kinds, *by_grids.NORMED_AS), own_sizes=True, windows=(by_grids.ATTENTION, *by_grids.NORMED_AS),
                               floors=True, scales=True, values_from_keys=True, capped=True,
                               forms={**by_grids.EARLIEST.forms, "rows": (0, 1), "resid.bits": (24, 32), "inner": (0, 1), "back": (0, 1),
                                      "feed": (by_grids.DENSE_OR_MIXTURE, by_grids.BESIDE)})
READINGS = ("attn", "mlp", "last")  # the normalisations a single stream is read through: before a layer's two steps, and before the scores
MIXING = (("q", True), ("k", True), ("v", True), ("o", False))  # the products of what mixes a layer's positions, and whether each has a bias
FEED = (("gate", False), ("up", False), ("down", False))  # those of a feed-forward step: a layer's own, or each of its experts'
# A kept pass is of one of a few sizes, so that requests of every length are served by the same few recordings
# (each takes most of a second to make): one position; a few, filled out to FILLED_TO; or AT_ONCE of them, which is
# the most a pass computes at once (more is read as several passes). Where every position's scores are wanted
# (they are large) a pass is of ALL_SCORES_UP_TO at most. And it looks over the first of LOOKS_OVER that holds
# what has been read, or over all there is room for.
FILLED_TO, AT_ONCE, ALL_SCORES_UP_TO = 64, 256, 64
# A pass costs by the size it is made for, not by what it reads: on one card 19 layers of a mixture of experts
# whose weights lie in runs (every product there reads a row's weights once for each position of the pass) took
# 14 ms for one position and 105 for two filled out to 64. So a few positions also have passes of their own, of
# the first of A_FEW that holds them. Making one takes most of a second, on any model; what it then saves each
# time differs by twenty times and more between models (88 ms a pass of two there; a few ms on a 1.5B model,
# whose larger pass costs little more than its pass of one). So no count of uses says when to make it: such a
# pass is made once the passes that were filled out for want of it have together taken as much longer than a
# pass of one as making it takes (``OnCard._size_of``), which at the worst is about twice what knowing ahead
# would have cost, and a turn of a few tokens that does not come again has cost nothing more.
A_FEW = (2, 4, 8, 16)
# Looking back is the one step of a pass that costs by how far it looks and by how many jobs share the pass; the
# rest hardly costs more for 128 jobs than for 16. Looking over 512 places where jobs had read 70 made a pass of
# 128 jobs 176 ms on one card; over the first of these that holds them, 50 (1.5B). So the steps are close.
LOOKS_OVER = (64, 128, 256, 512, 1024, 2048)
PIECE = 16  # weights kept as bytes lie in rows filled out to a whole number of these: a kernel adds one piece at a time
WEIGHTS = ("floats", "bytes", "both")  # how a card keeps weights
NOT_16_BITS = "a value that entered a product was not a 16-bit number, which every step of a model's leaves it: the file is not a model's"


class NotSixteenBits(Exception):
    """A value that entered a product in a pass was not a 16-bit number: the pass's results are refused."""


LEFT_FREE = 256 << 20  # bytes of the card's own memory that are not taken: past them a piece is not held and a recording not kept
NOT_LENT = 64 << 20  # while the driver says the card has this much free, it is the card's own it is counting
WORTH_BACK = 128 << 20  # bytes PyTorch holds unused that are worth handing back to a card that is nearly full
FLOATS_AT_ONCE = 128 << 20  # bytes of floating point made of weights kept as bytes at a time: a large product is taken some rows at a time
DRAWN_AT_ONCE = 16  # rows of scores whose tokens are drawn by chance at a time (``Card.drawn``), so that the sums take no more for a large pass
NARROWED_AT_ONCE = 8  # ... and of those chosen by more than a temperature: such a row is taken as 64-bit numbers twice over (its scores, and what its tokens stand by)
FEW_ON_CARD = 1024  # the most "best few" found on the card; asked for more than that, a row is handed to the processor's chooser
# Of a model that bends its scores, every token that scores as the last of the best few does comes along with them
# (which of the equals stay is said by their scores before bending): so many at most, or the row goes to the processor's chooser
NEAR_ON_CARD = 4 * FEW_ON_CARD
# Each size is recorded once and kept (about 0.1 GiB a size on a 1.5B model). Five to eight jobs in a pass of sixteen
# cost what sixteen cost: with a pass of eight recorded too, eight jobs write half as much again in a second (1.5B on
# one card: 259 -> 398 tokens a second together; 0.5B: 586 -> 769), and what each writes is what it writes alone.
# Larger passes, because a pass's cost is mostly not by the job: on the same card 16 / 32 / 64 / 128 jobs took
# 25 / 23 / 30 / 50 ms a pass (jobs that had read about 70 tokens).
TOGETHER = (4, 8, 16, 32, 64, 128, 256)  # one position of each of several jobs is computed in one pass of this many jobs, the fewest that hold them
SEATED = 512  # jobs that sit side by side at most: more than a pass takes, so that jobs taking turns in passes keep their places
FEWEST = 16  # places made at first for jobs of one size of memory; twice as many each time more jobs come than there are places
KEPT = 16  # recordings kept at most, the latest used; and no more of them than the card's share of memory for them holds
# Of those, the passes of a few positions give way first: what one reads a larger pass reads too, while a pass
# of one, of FILLED_TO or of AT_ONCE has nothing to stand in for it and is made again when it is wanted. Only
# while fewer than KEPT_FEW of them are kept does a new one take the place of another kind of pass (measured
# without this, on a card and a 1.5B model: jobs of five kinds taking turns made 71 passes where they had made
# 37, two thirds of the difference being passes made again that a pass of a few positions had put out).
KEPT_FEW = 4
# Of a card's memory, what is said to be for its passes before any has been made (``Card.room_bytes``): three tenths.
# From one card of 12 GiB and two models, no more: the passes of 20 layers of a 27B model, prompts of 4,000 tokens
# among them, came to 3.5 GiB there (2.35 kept by PyTorch's count, 1.17 taken beside it); those of a 1.5B model to
# 1.0, and 0.6 with 64 jobs sharing a pass. (Since then a layer's small steps have been made one step each and
# its passes hold about half of that: the share is the most that is said, and has not been set again.)
FOR_PASSES = (3, 10)
# The lengths of text a card remembers what a read of takes, of the models that have been on it (``Card.room_bytes``).

# That share is what is said where no model is on the card yet, and the most that is said for any. A model that is
# opened on it says what its own passes will come to (``OnCard.passes_to_come``): three tenths of a card kept for
# the passes of a mixture of small experts was layers the card could have held.
# What the card takes beside each recording that is kept, by the driver's count and not PyTorch's: so much a pass,
# about. It goes by the recording and by how many layers it runs through, not by what the pass holds: on one card
# of 12 GiB, 9 to 19 MiB a pass for 12 to 32 dense layers of four models, 22 for 12 layers of a mixture of
# experts, 28 for 16 layers of one with several streams (33 for its passes of many positions). It is taken once
# for each pass kept: made again after it had to go, a pass takes no more (jobs of every kind three times over
# left it where it was). A card that holds more layers of a mixture than that takes more; what its passes have
# come to is then what it says (``Card.room_bytes``).
BESIDE_A_PASS = 32 << 20
# How much more than this core's sum for it a pass not made yet is taken to hold where a layout is made by it, in
# hundredths: those looking back over 2,052 places held 12 to 13% more than their sums (Qwen4, a 9060 XT, 2026-12-25).
NOT_MADE_YET = 113
# A pass goes through its layers one after another in the same room: what one held over some layers, it holds over
# others (12 to 18 layers of Qwen4 held the same), but for a part of fewer than these, which was not looked at.
SAME_FROM_LAYERS = 4
KEPT_AT_LEAST = 4 << 30  # bytes the recordings of a card may hold together, or as many as its models say theirs come to where that is more
HOLDS_AT_LEAST = 22 << 20  # bytes a kept pass holds whatever its size, about (the smallest took 22 MiB each on the card these were measured on, or 2)
# Bytes a pass of the layers holds (``OnCard._said``): for each of a position's inner numbers of the feed-forward step
# (of a model of experts, of the experts chosen for it); for each place each head of a position looks at; where
# what a job remembers is gathered for the pass, for each number it remembers of a place; and whatever its size. By
# whether the file is in the first form of each of its steps (``in_the_first_forms``): the first were set by six
# such models; the others by the one model in later forms that has been on a card (Gemma 4 31B, layers 30 to 39 of
# it and 33 to 36, an RTX 4070 Ti, 2026-12-16: passes of 256 positions over 256 to 8,192 places, of 64 over 64 to
# 2,048 and of 1 over 64 to 4,096, every layer then having all the places before it), the least that none of
# those passes held more than. Its smallest passes held 152 to 156 MiB whatever they looked over: reckoned at 22,
# they were three times over their sums, and every pass not made yet was then taken to be (a job that wrote a
# token before it read a long text had no room for the read on a card with 4 GiB free). The sum is over what was
# held by up to 2.4 times in the middle (a pass of 64 over 1,024 places): room kept for nothing, which is the
# cheaper way to be wrong.
HELD = {True: (52, 128, 4, 40, None), False: (196, 196, 8, 84, 160 << 20)}  # (None: what any kept pass holds at the least, ``HOLDS_AT_LEAST``)
# Places a layer's attention takes at a time where it has more than twice as many before it and they are gathered for
# the pass (``OnCard._attend_in_stretches``): what the pass holds of them is then no more than of so many, however
# long the text. About what a layer that looks at its last 1,024 positions has before it at once.
STRETCH = 1024
STREAMS_HOLD = 12  # bytes a pass holds for each number of a position's several streams beside what any pass holds, about (one model on one card)
# Bytes a pass holds for each number of a job's matrices in a layer that keeps a matrix, where the layer's steps are the
# library's operations (``card_matrix``): the matrices as 64-bit numbers, several times over while a position changes
# them. By the device's own count after every operation, at a real model's sizes (32 heads of 128 x 128): 5.0 to 5.6
# times, on a Mac's graphics processor; what an operation holds while it works is not in that, so more is said.
MATRIX_BY_LIBRARY = 8 * 8
# Bytes a pass holds where the places attention looks at are chosen by the library's operations (``card_chosen``):
# for each of a position's small queries and each group there is before it, the products of the halves, their sum,
# and that shifted, limited and summed; and for each number of the groups' keys (one job's, or every job's of a
# pass they share, put one under another), its halves in floating point and what they are made by. As measured on
# a Mac's graphics processor at Qwen4's sizes (2026-12-19: 30 to 32 of the first, 12 to 13 of the second; a
# position alone is nearly all the second), and not yet on any card.
CHOOSING_BY_LIBRARY, KEYS_BY_LIBRARY = 36, 14
SLOWEST, FASTEST = curves.SLOWEST, curves.FASTEST  # the logarithms of a rate the table of what a matrix keeps goes from and to, in 2^-11 (the spec's)
ALL_OR_NONE = "a layer that keeps a matrix does not keep it as it stood at each token, so all of them or none"
OR_OF_SUCH_A_PASS = " (or those of a pass read to be taken back)"
MOST_TAKEN_BACK = 64  # positions a pass is asked to keep to be given back one by one, at most: as the processor's core (``forward.MOST_TAKEN_BACK``)


# The forms a file says by a number, the first of each, and what another one changes (``not_the_first_forms``).
FIRST_FORMS = (("rows", 0, "how the stream over its root is given its gains"), ("resid.bits", 24, "the bits the stream is kept in"),
               ("inner", 0, "the grid a feed-forward step's last product takes its values on"), ("back", 0, "how what a step makes goes back to the stream"))


def not_the_first_forms(arrays) -> list:
    """What a file keeps and reads its stream by, and gives a feed-forward step's last product its values by, that
    is not the first form of its kind, each in words (none: all of it is)."""
    said = lambda key, first: int(arrays[key][0]) if key in arrays else first  # noqa: E731
    others = [f"{what} is another than the first (the file's '{key}' is {said(key, first)}, not {first})" for key, first, what in FIRST_FORMS if said(key, first) != first]
    others += [f"a number is kept under the root where the stream is read for {which} ('floor_{which}')" for which in READINGS if f"floor_{which}" in arrays]
    return others + [f"the stream read for {which} has a gain for each column of each row ('G_{which}.f')" for which in READINGS
                     if f"G_{which}.f" in arrays and np.ndim(arrays[f"G_{which}.f"]) > 1]


def in_the_first_forms(arrays) -> bool:
    """Whether a file keeps and reads its stream, and gives a feed-forward step's last product its values, in the
    first form of each: what the kernels made of runs of small steps were written for and set against."""
    return not not_the_first_forms(arrays)


# What a model goes without on a card whose kernels are not written for something about it (``OnCard.goes_without``).
RUNS_OF_STEPS, WHERE_IT_LIES = "the kernels made of runs of small steps, and the products of the card's own they reach", "the kernels that look back where what jobs remember lies"
BY_EIGHTS = "the way of looking back that reads eight numbers at a time"


OTHER_THAN_ONCE = "its layers are not of the sizes the file says once for its model"


def not_the_sizes_kernels_take(at, once) -> list:
    """What of a model's layers the card's own kernels are not told, each in words (none: they take them all): they
    are of one size for every layer, the one the file says once for its model (``once``: ``shifts.said_once``;
    where what a job remembers lies is reckoned by it), take a position to look at every place up to its own, and
    sum a head's scores in one piece."""
    windows = sum(bool(layer.window) for layer in at)
    unlike = (["its layers are not all of one size"] if any(dataclasses.replace(layer, window=0, turned=0, table="") != dataclasses.replace(at[0], window=0, turned=0, table="") for layer in at) else
              ["its layers do not all turn the same columns of a head by the position"] if any((layer.turned, layer.table) != (at[0].turned, at[0].table) for layer in at) else [])
    sizes = lambda layer: (layer.heads, layer.head, layer.kv_heads, layer.turned)  # noqa: E731
    return (unlike
            + ([OTHER_THAN_ONCE] if not unlike and sizes(at[0]) != sizes(once) else [])  # (layers that differ are said above)
            + ([f"{windows} of its {len(at)} layers look at their last positions only"] if windows else [])
            + ([f"a head is {max(layer.head for layer in at)} numbers wide, and its scores are summed in one piece of {SCORED} at most"]
               if max(layer.head for layer in at) > SCORED else []))


class AsTheyLie:
    """On a card, the scores of a model that gives them out as its steps end in them (``chance.AsTheyAre``, where
    the scores lie)."""

    @staticmethod
    def given(scores):
        """The scores as the model gives them out: these."""
        return scores

    @staticmethod
    def raw(scores):
        """The scores before bending, for a choice that stands equals by them: there are none."""
        return None


AS_THEY_LIE = AsTheyLie()


class BentThere:
    """On a card, the scores of a model that bends them towards a limit before it gives them out (``chance.Bent``,
    where the scores lie): the model's table on the device (64-bit), read by each score's size. Whole numbers
    throughout: a size past the table is bent to the table's last, and a score under 0 as its size is."""

    def __init__(self, table) -> None:
        self.table = table

    def given(self, scores):
        """Rows of 64-bit scores as the model gives them out: bent (other numbers than ``scores``, which stay)."""
        sizes = scores.abs().clamp_(max=len(self.table) - 1)
        bent = self.table[sizes]
        del sizes
        return bent.mul_(scores.sign())

    @staticmethod
    def raw(scores):
        """The scores before bending, for a choice that stands equals by them: as they came."""
        return scores


class RowsOnAGrid:
    """The stream over its root is put on a 16-bit grid the normalisation has for it, and that is multiplied by
    the gains (``OnCard._norm``)."""

    @staticmethod
    def gained(core, h, gain, bare, by, floor):
        return core._norm(h, gain, bare, by, floor)


class RowsAsTheyAre:
    """The stream over its root is multiplied by the gains as the division leaves it, and rounded once, onto the
    grid after the gains (``by``: what is added to the row's own count of bits after the point)."""

    @staticmethod
    def gained(core, h, gain, bare, by, floor):
        z, f = core._divided(h, *core._with_floor(h, floor), wide=core.wide)
        return core._onto(z * gain, f + by, TOP)


# How a stream over its root goes to its gains, by the number a model's file says ("rows").
ROWS = (RowsOnAGrid, RowsAsTheyAre)


class ALayersGrid:
    """What a feed-forward step's last product takes (the gate through its curve, times the up), on a 16-bit grid
    the layer has for it (``by``: the shift onto it): cut off at that grid's limit. No position has a shift of its own."""

    @staticmethod
    def of(core, product, by):
        return core.card.t.clamp(core._shift(product, by), -TOP, TOP), None


class APositionsGrid:
    """... on a 16-bit grid of each position's own: halved (rounded once) as many times as brings the position's
    largest within 15 bits. Gives the values, and for each position how many times: the last product's sums are
    put on their grid a position by its own shift, that much less."""

    @staticmethod
    def of(core, product, by):
        t = core.card.t
        halved = (product.abs().amax(dim=-1, keepdim=True) >= core.always["inner_fits"]).long().sum(dim=-1, keepdim=True)
        return t.clamp(core._shift(product, halved), -TOP, TOP), halved


# How the last product of a feed-forward step is given its values, by the number a model's file says ("inner").
INNERS = (ALayersGrid, APositionsGrid)


def softmax_of_chosen(core, scores, picked, fine):
    """The chosen experts' weights: the softmax of their own scores."""
    return core._softmax(core.card.t.gather(scores, 1, picked), fine)


def softmax_of_all(core, scores, picked, fine):
    """The chosen experts' weights: what each has of the softmax over every expert, as it is."""
    return core.card.t.gather(core._softmax(scores, fine), 1, picked)


# How a position's chosen experts are weighted, by the number a model's file says (the reference's ``MIXINGS``):
# every expert's score and which were chosen in, what each chosen one counts for (of 2^16) out.
MIXINGS = (softmax_of_chosen, softmax_of_all)


def recorded_on_the_card(compute, maker):
    """A pass kept as the card's own recording of it (a CUDA graph on NVIDIA's): played back, the card does again
    what it did, on the same memory, without Python starting each step. Gives what plays it, the bytes it keeps,
    and the bytes making it took of the card at most (over what was taken when it began: the runs before the
    recording take the pass's memory once, the recording takes it again for itself). ``maker``: whose runtime
    records it (``makers``): the one the card is reached by, which the core does not choose."""
    maker.give_back()
    maker.wait()
    began = maker.held()
    for _ in range(2):  # whatever the first runs set up is not part of the recording
        compute()
    ran_in = maker.held() - began  # (PyTorch gives nothing back by itself: what it holds now is the most they took)
    # Nothing else may be given back to the card while it records: an older recording collected in the middle
    # spoils this one. So what can be collected is collected first, and nothing is while it records.
    gc.collect()
    maker.give_back()
    maker.wait()
    before = maker.held()  # a recording keeps for itself the memory its pass took
    graph = maker.new_recording()
    collecting = gc.isenabled()
    gc.disable()
    try:
        with maker.recording_into(graph):
            out = compute()
    finally:
        if collecting:
            gc.enable()

    def play():
        graph.replay()
        return out

    holds = max(maker.held() - before, 0)
    return play, holds, max(ran_in, maker.held() - began, holds)


def computed_again(compute):
    """A pass "kept" by computing it again each time: nothing faster, but the same fixed sizes, filling out and
    memory as a recording has, anywhere PyTorch runs. It holds nothing, and nothing is told of what it takes."""
    return compute, 0, 0


class HeldAsTheReference:
    """What a matrix kept in runs and a product's rows are held against as a piece is held, done as ``runs`` does
    it: what a card's core goes by where it is given nothing else. (``forward.Checked`` does the same by the
    compiled library, where that can be had: a layer's matrices are gone through several times over by small
    operations here, which on a model of many of them is seconds of every start.)"""

    def past_limits(self, *given):
        return by_runs.refuse_past_limits(*given)

    def without_room(self, *given):
        return by_runs.refuse_without_room(*given)


class Card:
    """What computes: a device of PyTorch's. ``kept``: how a pass of a fixed size is kept to be played again
    (``recorded_on_the_card``, ``computed_again``), or None for passes computed at their own size, step by step;
    on a card they are recorded, if not said otherwise. ``recordings``: the bytes of the card's memory that what
    is kept may take together (the one in use is kept whatever it takes). ``fused``: whether runs of small steps
    are made one kernel each (``card_fused``; a card's own compiler makes them, so only there, and there if not
    said otherwise). ``together``: the bytes of the card's memory that jobs sharing passes may take with what they
    remember (they sit side by side there, as many as fit, and the others take turns); if not said, whatever the
    card has: a job that sits down moves what it remembers there, and takes no more for it. ``weights``: kept as "floats" (four bytes each), as "bytes" (one each; turned into floating
    point for each pass over several positions that has no product of bytes to go by) or "both"; if not said, bytes
    where the kernels are, which read them as they are, and floats elsewhere. ``products``: what gives the kernels'
    sums of products of bytes for several positions (``card_bytes.ByteProducts``, or anything with its ``of``), or
    None for none; if not said, the card maker's, where it can be called (and a word where it cannot: the sums
    are the same without it, and slower). ``own``: what gives one position's sums by a kernel written by hand
    (``card_own.OwnKernels``, or anything with its ``product_of_one``), or None for none; if not said, those
    kernels, where this PyTorch and card can make them. ``stored``: what gives a model's weights where they lie in
    its file of numbers, given the file (``stored.where_they_lie``: they then go from the file to the card
    without being read through it first); None: they are read through the file. ``clock``: what tells the time, in
    seconds (what passes take says which are worth keeping). ``maker``: whose runtime the device is reached by
    (``makers``); if not said, the one ``makers.for_device`` gives for it. ``checks``: what holds a matrix kept
    in runs and a product's rows against a core's limits as a piece is held (anything with ``past_limits`` and
    ``without_room``, as ``forward.Checked``); if not said, ``HeldAsTheReference``."""

    # What ``room_bytes`` goes by, besides what ``free`` finds (said here, so that a card made any way has them):
    others_first = None  # bytes others used when this process came to the card, its own runtime among them
    beside = 0  # bytes this process holds beside what PyTorch counts, for the passes it keeps, as far as was seen
    beside_most = 0  # the most the card has taken beside PyTorch's count for the passes kept on it
    passes_said = 0  # the most a model opened on it has said its passes come to (0: none has been opened)
    _beside_seen = None  # bytes the driver counted beside PyTorch's when last looked

    def __init__(self, device: str = "cuda", kept=..., recordings: int | None = None, fused: bool | None = None, weights: str | None = None,
                 together: int | None = None, products=..., own=..., stored=where_they_lie, clock=time.perf_counter, maker=None, checks=None) -> None:
        import torch

        self.t, self.device, self.recordings, self.together, self.products, self.own = torch, torch.device(device), recordings, together, products, own
        self.maker = makers.for_device(self.device, torch) if maker is None else maker
        self.stored = stored
        self.checks = HeldAsTheReference() if checks is None else checks
        self.clock = clock  # seconds, by which what passes take is told apart (``OnCard._size_of``)
        self.fused = self.maker.fuses if fused is None else fused
        self.weights = ("bytes" if self.fused else "floats") if weights is None else weights
        if self.weights not in WEIGHTS:
            raise ValueError(f"weights are kept as one of {', '.join(WEIGHTS)}; not as {self.weights!r}")
        self.kept = (functools.partial(recorded_on_the_card, maker=self.maker) if self.maker.records else None) if kept is ... else kept
        self.others = None  # bytes of the card's own memory that other programs use, as last told (``free``)
        self._weights = None  # the table tokens are drawn by, on this device, once one is drawn
        self.unshown = 0  # bytes others were found to use that the driver had not shown (``free``); 0 while its word is followed
        self.memory_bytes = None  # bytes the card has in all, as last told (``free``)
        told = self.maker.memory(self.device)
        if told is not None:  # what others use before anything is put there: what a layout made now can go by
            left, self.memory_bytes = told
            self.others = self.others_first = self.memory_bytes - left  # this process's own runtime among it: it is not lent either
        self.maker.exact()

    def free(self, settled: bool = False):
        """Bytes of the card's own memory this process can still take, or None where that cannot be told; below
        nothing where it has taken more than the card has. Asked before anything large is put there: a driver
        may lend the system's memory when the card's runs out instead of refusing, and everything then goes on,
        many times slower, with no word.

        So it is not what the driver calls free (which, once it lends, never runs out) but the card's own total
        less what others use of it and what this process uses. What others use is told from the driver's figure
        while the card still has some of its own to give, and kept from then on. What this process uses: what
        its tensors take, the memory PyTorch holds unused counting as free (it gives that out again). ``settled``:
        for something large, which may not fit the pieces PyTorch holds: those are handed back to the card first,
        and what it still holds after that does not count.

        What PyTorch holds unused is the card's memory taken all the same: where that and what others use come
        to nearly all the card has, it is handed back here, whoever asks. Otherwise the driver lends for what is
        taken next, though the tensors themselves fit.

        A driver may also not show all that others use. Seen on one card with another program on it: some of
        that program's memory was called free until this process had filled the rest, and then nothing was, at
        once (and it was called free again as soon as some was given back); it may be memory the system had put
        aside. So where the driver calls nothing free while by its own word until then there was room, others
        are taken to use what that comes to, from then on: until the driver shows about as much itself, and its
        word can be followed again."""
        maker = self.maker
        if settled:
            maker.give_back()
        told = maker.memory(self.device)
        if told is None:
            return None
        left, total = told
        self.memory_bytes = total
        held, used = maker.held(self.device), maker.used(self.device)
        if not settled and held - used >= WORTH_BACK and held + (self.others or 0) + LEFT_FREE > total:
            maker.give_back()
            left, held = maker.memory(self.device)[0], maker.held(self.device)
        shown = max(total - left - held, 0)  # what others use, by the driver's word now
        # (What this process takes beside PyTorch's count is in that figure too, and stays there: nothing here is
        # changed by it. For what is said of the card's room it is told apart as far as it can be: what was seen
        # to come while a pass was being kept is this process's, ``pass_kept``; what goes is taken to be this
        # process's as well, so that others are never said to use less than they do.)
        if self._beside_seen is not None and shown < self._beside_seen:
            self.beside = max(self.beside - (self._beside_seen - shown), 0)
        self._beside_seen = shown
        if left < NOT_LENT:
            if self.others is not None and shown > self.others:  # nothing free, where by what was shown there was room
                self.unshown = max(self.unshown, shown)
        elif shown + NOT_LENT >= self.unshown:
            self.unshown = 0  # the driver shows it now (about: its figures move by some tens of MB)
        if self.others is None or (left >= NOT_LENT and total - left >= held):
            self.others = shown
        self.others = max(self.others, self.unshown)
        return total - self.others - (held if settled else used)

    def recordings_most(self) -> int:
        """The bytes the recordings may hold together: as given, else as many as were said for them where that is more
        than ``KEPT_AT_LEAST``. (A limit of its own under what a read's passes come to had some of them made again at
        every read, with room for them on the card.)"""
        return max(KEPT_AT_LEAST, self.passes_said) if self.recordings is None else self.recordings

    def room_bytes(self, taking: int | None = None, keeping: int | None = None) -> int | None:
        """The most this process can hold here of weights and what jobs remember: the card's own memory, less what
        others use of it, less what is never taken (``LEFT_FREE``), less what its passes take. By what was last
        found: the card is not asked now, so this never waits for what it computes. None where nothing has been
        told (not a card).

        ``taking``: where what is said for the passes is to be no less than so many bytes: what a read of some
        length takes of a model, by its own word (``OnCard.reading_takes``). The passes that are kept give way to the
        one being made, but that one the read cannot do without, and where it is more than the share said for
        the passes, a card filled by the figure below turns every such read away. Unlike that figure, this one
        falls where a pass is found to take more to make than the model's sum had said: a layout made before
        then asks for memory the card has not, and its jobs are told so.

        ``keeping``: what all the passes of such a read come to (``OnCard.passes_to_come`` of its length), where that
        is less than is said for any length: no more is then kept back. A layer more than leaves room for them all
        costs far more than it gains: a read goes through its passes in turn, and with room for all but one of them
        each was made again at every read (30 layers of Qwen4 read 240 tokens a second, 31 read 170 to 185). Only on
        cards on which it was found to be enough (``Maker.room_by_length``).

        It is what a layout is made by, once, before anything is put on the card, and it is not to fall as the
        card is used: a layout made by a larger figure goes on asking for memory the card no longer has. So:

        What others use is what they used when this process came, and more only where they are seen to use more.
        What this process itself comes to take beside PyTorch's count as it keeps passes (the driver's own memory
        for each recording: 16 to 57 MB each on the card it was looked at on, and not given back when the
        recording goes) is not others', though the driver's figures show it with theirs.

        What its passes take is said before any is made: what the models that have been opened on it said
        theirs come to (``OnCard.passes_to_come``; of several models the most any said: their passes give way
        to one another), and no more than a share of the card (``FOR_PASSES``), which is also what is said
        while no model has been opened. What a model said is remembered when it is gone: a layout is made
        after the device has tried the model and let it go again, and it is that model the layout puts here.
        The passes kept give way to what jobs remember, so this is not the least the card could do with; it is
        what lets a card that has read prompts of every length go on without making its passes anew at every
        turn. Passes that come to hold more than was said (other kinds than were said for) lower nothing: they
        go when the room is wanted. What the card has taken beside its recordings does not go, so where that
        has come to more than was said for it (``BESIDE_A_PASS`` for each of ``KEPT``), the figure is less by
        the difference, and stays so. (So the figure rises once, when the first model is opened whose passes
        are smaller than the share, and falls only as a model says more or the card takes more beside.)"""
        if self.memory_bytes is None or self.others is None:
            return None
        first = self.others if self.others_first is None else self.others_first
        others = max(first, self.others - self.beside)
        said = self.memory_bytes * FOR_PASSES[0] // FOR_PASSES[1]
        self.passes_said = max([self.passes_said, *(model.passes_to_come() for model in self.__dict__.get("models", ()))])
        if self.passes_said:
            said = min(said, self.passes_said)
        if keeping is not None and self.maker.room_by_length:
            said = min(said, keeping)
        if taking is not None:
            said = max(said, taking)
        return max(self.memory_bytes - others - LEFT_FREE - said - max(self.beside_most - BESIDE_A_PASS * KEPT, 0), 0)

    def beside_now(self) -> int | None:
        """Bytes of the card that are taken and that PyTorch does not hold, by the driver's count now: what others
        use, and what this process takes beside its tensors. None where that cannot be told (not a card)."""
        told = self.maker.memory(self.device)
        if told is None:
            return None
        left, total = told
        return max(total - left - self.maker.held(self.device), 0)

    def pass_kept(self, beside_before: int | None) -> None:
        """A model says, having kept a pass: ``beside_before`` is what ``beside_now`` gave before the pass was
        made. What came beside PyTorch's count meanwhile is taken to be the recording's (others seldom take
        memory in that moment; if they did, they are said to use that much less until it goes). Remembered for
        ``room_bytes``, and the most it has come to."""
        now = self.beside_now()
        if now is not None and beside_before is not None:
            self.beside += max(now - beside_before, 0)
            self._beside_seen = now
            self.beside_most = max(self.beside_most, self.beside)

    def drawn(self, rows, how: list, positions: list, bends=AS_THEY_LIE) -> list[int]:
        """The token chosen from each row of scores that lie on this device (rows x tokens), as ``how`` says for
        each: a temperature and a seed, or a choice asked for more (``chance.narrowed``). The token ``chance.one``
        chooses from the same row. For those asked for more, what was written is taken off the scores here, and
        the best few are found here (by numbers no two tokens share, so that which of equals stays is not the
        card's to say); what goes to the machine is those few, of which it draws.

        ``bends``: how the model gives these scores out (``AS_THEY_LIE``, or its ``BentThere``). Of a model that
        bends them a token is chosen from the bent ones, with what was written taken off those; and bending makes
        equals of scores that were not, so of tokens whose bent scores are equal the one with the better score
        before stands first, as ``chance`` has it. A bent score, the score before and a place do not go into one
        64-bit number: the best few of such a row are found by their bent scores, every token that scores as the
        last of them does comes along, and the machine puts those in order (``chance.of_the_near``)."""
        if all(len(each) == 2 for each in how):
            return self._drawn_plainly(rows, how, positions, bends)
        t, tokens = self.t, [None] * len(how)
        plain = [at for at, each in enumerate(how) if len(each) == 2]
        if plain:
            for at, token in zip(plain, self._drawn_plainly(rows[plain], [how[at] for at in plain], [positions[at] for at in plain], bends)):
                tokens[at] = token
        asked = [at for at, each in enumerate(how) if len(each) != 2]
        vocab = rows.shape[1]
        if vocab > 1 << by_chance._PLACE:
            raise ValueError(f"a row of {vocab} scores: the best few are told apart for rows of up to {1 << by_chance._PLACE}")
        places = t.arange(vocab, dtype=t.int64, device=self.device)
        for start in range(0, len(asked), NARROWED_AT_ONCE):
            some = asked[start:start + NARROWED_AT_ONCE]
            before = rows[some].to(t.int64)
            scores, raw = bends.given(before), bends.raw(before)  # (a penalty comes off a score as it is given out)
            del before

            def by_the_processor(row, some=some, scores=scores, raw=raw):
                temperature, seed, top_k, top_p, _ = how[some[row]]
                return by_chance.one(scores[row].cpu().numpy(), by_chance.narrowed(temperature, seed, top_k, top_p), positions[some[row]],
                                     raw=None if raw is None else raw[row].cpu().numpy())

            off = [(row, *how[at][4]) for row, at in enumerate(some) if how[at][4] is not None and len(how[at][4][0])]
            if off:  # every row's tokens written already, in one go
                which = t.from_numpy(np.concatenate([np.full(len(written), row, dtype=np.int64) for row, written, _ in off])).to(self.device)
                written = t.from_numpy(np.concatenate([np.asarray(written, dtype=np.int64) for _, written, _ in off])).to(self.device)
                amounts = t.from_numpy(np.concatenate([np.asarray(amounts, dtype=np.int64) for _, _, amounts in off])).to(self.device)
                scores.index_put_((which, written), -amounts, accumulate=True)
            best, few, plainly = [], [], []
            for row, at in enumerate(some):
                temperature, _, top_k, top_p, _ = how[at]
                if not temperature:
                    best.append(row)
                elif top_k is not None and top_k < vocab and top_k <= FEW_ON_CARD:
                    few.append(row)
                elif top_k is None and top_p is None:
                    plainly.append(row)
                else:  # a share of the whole row's chance, or very many "best few": the row goes to the processor's chooser
                    tokens[at] = by_the_processor(row)
            if best:  # the best of what is left, the first of equals
                lower = scores[best]
                top = lower == lower.amax(dim=-1, keepdim=True)
                if raw is not None:  # (of equals the better by the score before bending: no such score is as low as what the others are given here)
                    stood = t.where(top, raw[best], -(1 << 62))
                    top = stood == stood.amax(dim=-1, keepdim=True)
                first = t.where(top, places, vocab).amin(dim=-1).tolist()
                for row, token in zip(best, first):
                    tokens[some[row]] = token
            if plainly:
                drew = self._drawn_plainly(scores[plainly], [how[some[row]][:2] for row in plainly], [positions[some[row]] for row in plainly])
                for row, token in zip(plainly, drew):
                    tokens[some[row]] = token
            if few and raw is None:
                most = max(how[some[row]][2] for row in few)
                keys = t.topk(by_chance.standing_keys(scores[few], places), most, dim=-1).values.cpu().numpy()  # the best first; no two alike
                for row, own in zip(few, keys):
                    temperature, seed, top_k, top_p, _ = how[some[row]]
                    place = by_chance.among_the_few(own[:top_k], temperature, by_chance.drawn(seed, positions[some[row]]), top_p)
                    tokens[some[row]] = place
            elif few:
                lower = scores[few]
                last = t.topk(lower, max(how[some[row]][2] for row in few), dim=-1).values  # each row's best scores, the best first
                least = last.gather(1, t.tensor([[how[some[row]][2] - 1] for row in few], dtype=t.int64, device=self.device))  # the last of its few
                counts = (lower >= least).sum(dim=-1).tolist()  # with every token that scores as that one does
                for row, count in zip(few, counts):
                    if count > NEAR_ON_CARD:
                        tokens[some[row]] = by_the_processor(row)
                near = [at for at, count in enumerate(counts) if count <= NEAR_ON_CARD]
                if near:
                    # by a row's keys its best so many are those tokens, whatever stands among its equals
                    keys = t.topk(by_chance.standing_keys(lower[near], places), max(counts[at] for at in near), dim=-1).values
                    there = (1 << by_chance._PLACE) - 1 - (keys & ((1 << by_chance._PLACE) - 1))
                    stood = raw[[few[at] for at in near]].gather(1, there).cpu().numpy()
                    keys, there = keys.cpu().numpy(), there.cpu().numpy()
                    for at, own, their, before in zip(near, keys, there, stood):
                        row, count = few[at], counts[at]
                        temperature, seed, top_k, top_p, _ = how[some[row]]
                        tokens[some[row]] = by_chance.of_the_near(their[:count], own[:count] >> by_chance._PLACE, before[:count], temperature,
                                                                 by_chance.drawn(seed, positions[some[row]]), top_k, top_p)
        return tokens

    def _drawn_plainly(self, rows, how: list, positions: list, bends=AS_THEY_LIE) -> list[int]:
        """The token drawn from each row of scores that lie on this device (rows x tokens): the token
        ``chance.chosen`` draws from the same row, by the same whole numbers, added up here so that the scores
        need not leave the device (a row is some hundred thousand numbers; what goes to the machine and back for
        it is two). ``how``: each row's temperature and seed, as ``chance`` takes them; ``positions``: each row's
        place in its text. So many rows at a time: a row's sums take four times what its scores do, about.
        ``bends``: how the model gives these scores out; the draw is from the scores as given (every token that
        weighs stays, and equals weigh alike: the scores before bending say nothing here)."""
        t, tokens = self.t, []
        if self._weights is None:  # with one more at the end, of no weight: for all that is further under the best than anything weighs
            self._weights = t.from_numpy(np.append(by_chance.weights(), 0)).to(self.device)
        table, unit = self._weights, 2 << by_chance.TEMPERATURE
        for start in range(0, len(how), DRAWN_AT_ONCE):
            some = slice(start, start + DRAWN_AT_ONCE)
            scores = bends.given(rows[some].to(t.int64))
            heat = t.tensor([temperature for temperature, _ in how[some]], dtype=t.int64, device=self.device).unsqueeze(1)
            under = (scores.amax(dim=1, keepdim=True) - scores).mul_(unit).add_(heat)
            under = t.div(under, 2 * heat, rounding_mode="floor").clamp_(max=len(table) - 1)  # (of whole numbers not under 0: exact)
            running = table[under].cumsum_(dim=1)
            del under
            at = [(by_chance.drawn(seed, position) * total) >> 64
                  for (_, seed), position, total in zip(how[some], positions[some], running[:, -1].tolist(), strict=True)]
            tokens += t.searchsorted(running, t.tensor(at, dtype=t.int64, device=self.device).unsqueeze(1), right=True).squeeze(1).tolist()
        return tokens

    # What a model reads from a table by its tokens: this core computes that step (``OnCard._table_step``), and on a
    # real card its numbers were the processor's core's. It does not say so to whoever lays a model out: a pool
    # chooses its layout by itself, and none whose line begins on a card has read a long text on real machines.
    # It is said once one has.
    computes_table = False

    # A layer that keeps a matrix, where the card's own kernels are not there (a maker that compiles none, or a card
    # on which they could not be made): this core computes it by the library's operations (``card_matrix``), far
    # slower, with the processor's core's numbers. On since it ran on a real card (2026-12-20). Switched off, such
    # a model is refused there in words, as it was before.
    matrix_without_kernels = True

    # A model whose attention chooses the places it looks at, where the card's own kernels are not there: this core
    # keeps the groups' keys and scores the groups by the library's operations (``card_chosen``), and looks back
    # over every place of a text with the others hidden, which is the same numbers and slower the longer the text.
    # On since the same day. Switched off, a text ends there where choosing would begin, as it did before.
    choosing_without_kernels = True

    def open(self, arrays, beside=None, mapped_from=None):
        """``beside``: the file the numbers are in; a card keeps nothing of its own next to it, and takes the
        model's weights from where they lie in it. ``mapped_from``: the same file, as a processor's core takes it.
        A table read by the tokens, kept as the file has it, stays in the file: the rows a pass reads are found
        and read there by the machine (``forward.table_mapped``), and go to the card with the tokens."""
        lying = self.stored(beside) if self.stored is not None and beside is not None else None
        model = self._opened(arrays, lying)
        model.table_numbers = table_mapped(arrays, beside if mapped_from is None else mapped_from)
        self.__dict__.setdefault("models", weakref.WeakSet()).add(model)  # the models on this card: what it says of its room goes by their passes
        self.passes_said = max(self.passes_said, model.passes_to_come())  # ... and by those of the ones that have been on it
        return model

    def guessing(self, arrays, model, numbers, beside=None):
        """The layer a model carries for guessing at tokens to come, from the layer's own numbers by name
        (``beside``: the file they are in), nothing of it on the card yet: a model of one layer with one piece more,
        what enters it. ``model``: the model it is of, as this card opened it, and ``numbers`` that model's by name.
        The layer reads the model's token table and the weights its scores are taken against where the model holds
        them (``OnCard``'s ``tables``). Raises ``ValueError`` for numbers that are no such layer, or not one of a
        model laid out as this one is. The model then says its passes with the layer's (``passes_to_come``)."""
        if by_grids.entering_said(arrays) is None:
            raise ValueError("its file does not say what enters it ('enter.kind'): no layer for guessing, or one written before that was said")
        if model.bends is not by_chance.AS_THEY_ARE or "cap" in arrays.keys():  # (no such model has such a layer: nothing to set it against)
            raise ValueError("a layer for guessing of a model that bends its scores before it gives them out is not computed yet")
        lying = self.stored(beside) if self.stored is not None and beside is not None else None
        layer = self._opened(arrays, lying, tables=(model, numbers))
        model.guessed_by = weakref.ref(layer)
        self.passes_said = max(self.passes_said, model.passes_to_come())
        return layer

    def _opened(self, arrays, lying, tables=None):
        if not self.fused:
            return OnCard(arrays, self, lying, tables)
        from .card_fused import Fused

        if self.products is ...:
            self.products, why = self.maker.byte_products(self.device)
            if self.products is None:
                warnings.warn(f"the card maker's product of bytes cannot be called here ({why}): sums over several positions go by floating "
                              "point (the same sums, more slowly)", stacklevel=3)
        if self.own is ...:
            self.own = self.maker.own_kernels(self.device)
        at = by_grids.layouts(arrays)
        # (the kernels made of runs of small steps are of one size for every layer, of the first form of each step,
        # take a position to look at every place up to its own, and sum a head's scores in one piece)
        why = not_the_sizes_kernels_take(at, by_grids.said_once(arrays)) + not_the_first_forms(arrays)
        if why:
            model = OnCard(arrays, self, lying, tables)
            model.goes_without[RUNS_OF_STEPS] = tuple(why)  # said, not only done: a model made slow here is not found out by its speed alone
            return model
        return Fused(arrays, self, self.products, self.own, lying, tables)

    def close(self) -> None:
        pass


class _Back:
    """What a job keeps of a pass to give its last positions back by. What it remembers that stands only as it is
    was copied as it stood before position ``start``; ``given`` is what the pass read from there on, up to
    position ``end``. No position before ``first`` is given back. ``at``: the position that memory stands at now:
    ``end`` after the pass, ``start`` once the copy was put back, and less than the job has read for as long as
    positions it kept are still to be read again (``Memory.owed``)."""

    __slots__ = ("start", "first", "end", "given", "at")

    def __init__(self, start: int, first: int, end: int, given) -> None:
        self.start, self.first, self.end, self.given, self.at = start, first, end, given, end


def kept_of(window: int, size: int) -> int:
    """How many positions' keys and values a layer has places for in a job's memory for ``size`` positions: every
    one, where it looks at every position (``window`` 0); where it looks at its last ``window`` only, those
    before the position that is read (``window`` - 1) and as many more as a pass reads at the most, however
    long the text. A position then lies at the place its number leaves when divided by the places there are,
    as on the processor's core (``forward.kept_at_most``): what a pass writes goes over the positions that
    nothing still to be read looks at, and a job can be taken back as many positions as a pass reads."""
    return min(size, window - 1 + AT_ONCE) if window else size


class Memory:
    """What one job remembers of a part of the model: each layer's keys and values, 16-bit. It may read ``room``
    tokens at most; it holds memory for ``size`` of them and one place more, which starts small and doubles when
    the job reads past it (``hold``). Most jobs read a small part of what they may: memory for all of it, for
    every job, is what a card runs out of first when many write at once.

    It lies in one place on the card: in tensors of the job's own (``kept``), or, while the job sits beside others
    that share passes, in its place among them (``kept`` is then None: ``_Seats``).

    A layer that looks at its last positions only has places for those and a pass's more (``kept_of``), a
    position at the place its number leaves when divided by them: the earliest it still has is in ``oldest``."""

    def __init__(self, model: OnCard, room: int, first: int, last: int, reads_tokens: bool, gives_scores: bool) -> None:
        self.model, self.room, self.first, self.last = model, room, first, last
        self.reads_tokens, self.gives_scores, self.read = reads_tokens, gives_scores, 0
        # where each layer of the part lies among those of its sort: the ones that look back, the ones that keep a matrix
        keeping = [model.kinds[n] == by_grids.MATRIX for n in range(first, last)]
        self.looking = {first + at: sum(not kept for kept in keeping[:at]) for at, kept in enumerate(keeping) if not kept}
        self.keeping = {first + at: sum(keeping[:at]) for at, kept in enumerate(keeping) if kept}
        self.size = min(room, LOOKS_OVER[0])
        self.kept = self._made(self.size)
        # What the layers that keep a matrix remember: every head's matrix (32-bit, a value's column after another),
        # how much of it counts and how coarse it stands, and what the last positions' queries, keys and values were
        # summed to (16-bit). The same room however long the text: made once, and never made anew.
        self.matrices = self._made_once()
        # What the layers that look back keep for choosing, in a model whose attention looks only at chosen positions
        # (``OnCard.chooses``): the key of every group of positions read whole (room for as many as the job may read
        # make), and the small keys of the group not yet whole, added up. Made once, and kept as it stands only.
        self.chosen = self._made_for_choosing()
        # A part with the layer a table is read before, as ``forward.Job`` has it: what the table's step added at the
        # last positions, brought to length one (so many positions x the stream's width, the earliest first; on the
        # card, and kept as it stands only), and the last tokens read, by which the next positions' rows are found
        # (in the machine's own memory: the rows are found there).
        reads = model.table_before
        self.reads_table = reads is not None and first <= reads[0] < last
        self.table_tail = self.table_last = self._last_through = None
        if self.reads_table:
            if not reads_tokens:
                raise ValueError(f"a part from layer {first} with the layer a table is read before ({reads[0]}): the rows are found by the tokens, so such a part reads them (it starts the model)")
            t = model.card.t
            self.table_at, self._no_token = reads[0], reads[3]
            with t.inference_mode(False):
                self.table_tail = t.zeros((reads[1], model.stream_width), dtype=t.int16, device=model.card.device)
            self.table_last = np.full(reads[2], reads[3], dtype=np.int64)
            self._last_through, self._last_from = self.table_last.copy(), 0  # the last tokens before the last part read, then that part's; and where it began
        self.reads_to = None  # (a job brought here without those keys reads no further than this: ``forward.Job.reads_to``)
        # The earliest position it has of each layer that looks at its last positions only, where that is not the
        # first of all: such a layer's places are written over as the job reads on (``writes_to``), and a job
        # brought from elsewhere may come with its last positions only (``put``).
        self.oldest: dict[int, int] = {}
        # What gives back the last positions of a pass read for that (``OnCard.part``'s ``to_take_back``): a copy of
        # what stands only as it is, in tensors made when a pass first asks; and which pass it is of (``_Back``:
        # None once the job has read on).
        self._stood, self.back = None, None

    def writes_to(self, upto: int) -> None:
        """The positions up to ``upto`` are about to be written: of a layer that keeps its last positions only,
        over the positions as many places before, which it has no more. Said before a pass begins: one that
        fails half way has written in the layers it came through. (Going back writes nothing, and what is lost
        stays lost.)"""
        for number in self.looking:
            window = int(self.model.at[number].window)
            if window and upto - kept_of(window, self.size) > self.oldest.get(number, 0):
                self.oldest[number] = upto - kept_of(window, self.size)

    def _stands_only(self) -> list:
        """What it remembers that stands only as it is: a pass changes it where it lies, and how it stood before is
        in it no more. Every matrix with its share, its coarseness and its last positions; and, where positions
        are chosen, the keys of each layer's group not yet whole, added up; and what a table gave the last positions."""
        return [*self.matrices, *self.chosen[1:], *([self.table_tail] if self.reads_table else [])]

    def last_at(self, read: int):
        """The last tokens as they were when the job had read ``read`` tokens: a position of the last part it read
        (or where that began), or none at all."""
        if not read:
            return np.full(len(self.table_last), self._no_token, dtype=np.int64)
        through = self._last_through[:len(self.table_last) + read - self._last_from]
        return through[-len(self.table_last):].copy()

    def read_on(self, last_before, tokens, began: int) -> None:
        """A part over ``tokens`` went through, from ``began`` tokens read, the last tokens before it ``last_before``."""
        self._last_through, self._last_from = np.concatenate([last_before, np.asarray(tokens, dtype=np.int64)]), began
        self.table_last[:] = self._last_through[-len(self.table_last):]

    def most_to_take_back(self) -> int:
        """Bytes of the card's memory the job comes to spend on giving positions back, over what it remembers before
        any pass asks: the copy of what stands only as it is. (What such a pass read is kept too, a few positions'
        tokens or stream, in the machine's own memory.)"""
        return sum(kept.numel() * kept.element_size() for kept in self._stands_only())

    def room_to_give_back(self) -> None:
        """Have the tensors a copy of what stands only as it is goes to. If the card has no memory for them the job
        is as it was, and that is said."""
        if self._stood is not None:
            return
        model, t = self.model, self.model.card.t
        refusal = "the card has no memory of its own left for a job to keep what gives positions back"
        if not model._has_room_for(self.first, self.last, self.size, self.most_to_take_back()):
            raise MemoryError(refusal)
        try:
            with t.inference_mode(False):  # (written to outside a pass, as what they are copies of)
                self._stood = [t.empty_like(kept) for kept in self._stands_only()]
        except t.OutOfMemoryError:
            raise MemoryError(refusal) from None

    def keep_as_it_stands(self) -> None:
        for copy, kept in zip(self._stood, self._stands_only(), strict=True):
            copy.copy_(kept)

    def stand_as_kept(self) -> None:
        for copy, kept in zip(self._stood, self._stands_only(), strict=True):
            kept.copy_(copy)

    def owed(self):
        """What it read at the positions it has still to be brought through where its memory stands only as it is:
        the last of what it has read, kept of a pass it gave some positions back of (the copy made before that pass
        was put back, and these are the positions after it that stay). None where there are none. Everything else
        it remembers of them is as the pass left it."""
        back = self.back
        if back is None or back.at >= self.read:
            return None
        return back.given[back.at - back.start:self.read - back.start]

    def _made_for_choosing(self) -> list:
        model = self.model
        if not model.chooses or not self.looking:
            return []
        t, device, (_, group, _, wide) = model.card.t, model.card.device, model.chooses
        with t.inference_mode(False):
            return [t.zeros((len(self.looking), self.room // group + 1, wide), dtype=t.int16, device=device), t.zeros((len(self.looking), wide), dtype=t.int64, device=device)]

    def lies_chosen(self):
        """Where what its layers that look back keep for choosing lies: for each of them, the address of its groups'
        keys and of the sum of its group not yet whole (such layers x 2)."""
        return np.array([[kept.data_ptr() + slot * kept[0].numel() * kept.element_size() for kept in self.chosen] for slot in range(len(self.looking))],
                        dtype=np.int64).reshape(-1, 2)

    @property
    def kept(self):
        """Each layer's keys and values, in tensors of the job's own; None while it sits in a place among others."""
        return self._kept

    @kept.setter
    def kept(self, made) -> None:
        # Where it lay is forgotten with it: what is noted of the old tensors (their addresses) must not be what
        # keeps them. It did once: a job that had grown held both sizes until its next pass, and a card on which
        # many grew at once was full of memory nobody remembered anything in.
        self._kept, self._lies = made, None

    def _made(self, size: int) -> list:
        """Memory for ``size`` positions and one place more: each layer's keys and values, lying in one piece of
        the card's memory. A piece to a layer's keys and one to its values was 56 small pieces a job for a model
        of 28 layers; when the job grew, the ones it left stayed with PyTorch among others still in use and could
        not be handed back to the card, and a card with gigabytes free in such pieces had no room for a pass."""
        t, model = self.model.card.t, self.model
        # (each layer's in the layer's own size: its remembered heads and a head's width; one after another in the piece)
        shapes = [(2, model.at[number].kv_heads, kept_of(int(model.at[number].window), size) + 1, model.at[number].head) for number in self.looking]
        with t.inference_mode(False):  # it may be made in the middle of a pass, and is written to outside one
            whole = t.zeros(sum(int(np.prod(shape)) for shape in shapes), dtype=t.int16, device=model.card.device)
        made, begins = [], 0
        for shape in shapes:
            layer = whole[begins:begins + int(np.prod(shape))].view(shape)
            made.append((layer[0], layer[1]))
            begins += int(np.prod(shape))
        return made

    def _made_once(self) -> list:
        if not self.keeping:
            return []
        t, device = self.model.card.t, self.model.card.device
        with t.inference_mode(False):
            return [t.zeros((len(self.keeping), *shape), dtype=getattr(t, kind), device=device) for shape, kind in self.model.kept_shapes()]

    def hold(self, positions: int) -> None:
        """Have memory for this many positions (no more than the job may read): where it has less, twice what it
        has, and twice again, until they fit. What it remembers goes with it, into tensors of its own; it leaves
        its seat and its place beside other jobs, which are of the size it had. If the card has no memory for it
        the job is as it was, and that is said.

        The card need not hold what it had and what it gets side by side: where it has room for the larger
        memory once but not beside the smaller, a job whose memory is in tensors of its own has it put aside in
        the host's memory while the larger is made, and brought back from there. (Whoever lays a model out on a
        card counts what a job remembers at the length it may read, once: half as much again, for the moment
        the last doubling takes, was a prompt turned away in the middle of being read on a card that had been
        said to hold it.)"""
        if positions <= self.size:
            return
        if positions > self.room:
            raise ValueError("no room left for these positions")
        size = self.size
        while size < positions:
            size = min(2 * size, self.room)
        model, each, had = self.model, self._bytes_for(size), self._bytes_for(self.size)
        t = model.card.t

        # (with room left for the passes these jobs share to work in: a card full of what jobs remember computes nothing)
        beside = model._has_room_for(self.first, self.last, size, each)
        # (a place among other jobs is not the job's to give up: only what lies in tensors of its own is put aside)
        if not beside and not (self.kept is not None and model._has_room_for(self.first, self.last, size, each - had)):
            # (with what was weighed, in figures: a refusal that names none cannot be told from a card that is merely full)
            aside = "" if self.kept is None else f"; nor is there room with the {megabytes(had)} it has put aside in the host's memory while that is made"
            raise MemoryError(f"the card has no memory of its own left for a job to remember {size} positions: " + model._short_of(self.first, self.last, size, each) + aside)
        lies = model.seats.where(self)  # what it remembers, where it lies now: in its own tensors or in its place
        # (with the positions of a pass it may still remember again, having given them back: ``take_back``)
        # (Of a layer that keeps its last positions only too: while it had a place for every position each lay at
        # its own number, and has so far; once it has not, it has as many places in the new memory as in the old,
        # and has read past them all.)
        upto = self.read if self.back is None else max(self.read, self.back.end)
        if not beside:  # what it had goes to the host and off the card, before the larger is made
            lies = [(keys[:, :upto].to("cpu", copy=True), values[:, :upto].to("cpu", copy=True)) for keys, values in lies]
            self.kept = None
            model.card.maker.give_back()
        try:
            made = self._made(size)
        except t.OutOfMemoryError:
            lost = "" if beside else self._put_back(lies, upto)
            raise MemoryError(f"the card has no memory left for a job to remember {size} positions{lost}") from None
        self._brought(lies, made, upto)
        model.seats.forget(self)  # its place is of the size it had
        self.kept, self.size = made, size

    def _put_back(self, lies: list, upto: int) -> str:
        """The larger memory could not be made once what the job had was put aside (the card's memory went to
        another meanwhile, or lay in pieces): the job has what it had again, of the size it was, from the host.
        Where the card has no room even for that, the job stands at nothing read, with the memory a job starts
        with; and where not for that either, nothing of it is on the card and it reads nothing more. What was
        lost is said (nothing, where the job is as it was)."""
        model, t = self.model, self.model.card.t
        model._forget_recordings()  # (the card is fuller than it was reckoned: what is kept only to be faster goes first)
        model.card.maker.give_back()
        try:
            self.kept = self._made(self.size)
            self._brought(lies, self.kept, upto)
            return ""
        except t.OutOfMemoryError:
            pass
        self.size, self.back = min(self.room, LOOKS_OVER[0]), None
        self.stands_at_nothing()
        try:
            self.kept = self._made(self.size)
            return "; what it remembered could not be put back on the card either: it stands at nothing read"
        except t.OutOfMemoryError:
            self.kept, self.size, self.room = [], 0, 0
            self.forget()
            return "; nothing of the job could be put back on the card: it is gone from it, and reads nothing more"

    @staticmethod
    def _brought(lies: list, made: list, upto: int) -> None:
        """What a job remembers of its first ``upto`` positions, from where it lies into the memory made for it."""
        for (keys, values), (k, v) in zip(lies, made):
            k[:, :upto].copy_(keys[:, :upto])
            v[:, :upto].copy_(values[:, :upto])

    def lies(self):
        """Where what it remembers lies in the card's memory, for a pass that reads and writes it there: for each
        layer the address of its keys and of its values (layers x 2), and how many bytes apart its remembered
        heads lie. (Of the tensors of its own: a job that sits in a place among others has none.)"""
        if self._lies is None:
            self._lies = np.array([[keys.data_ptr(), values.data_ptr()] for keys, values in self.kept], dtype=np.int64).reshape(-1, 2)
        return self._lies, (self.size + 1) * self.model.head * 2

    def lies_kept(self):
        """Where what its layers that keep a matrix remember lies: for each of them, the address of its matrices, of
        its shares, of its coarseness and of its last positions (such layers x 4)."""
        each = [[kept.data_ptr() + slot * kept[0].numel() * kept.element_size() for kept in self.matrices] for slot in range(len(self.keeping))]
        return np.array(each, dtype=np.int64).reshape(-1, 4)

    def _bytes_for(self, size: int) -> int:
        return self.model.remembers(self.first, self.last, size)

    @property
    def nbytes(self) -> int:
        """Bytes of the card's memory what it remembers takes, wherever it lies."""
        return (self._bytes_for(self.size) + sum(kept.numel() * kept.element_size() for kept in self.chosen)
                + (self.table_tail.numel() * self.table_tail.element_size() if self.reads_table else 0)
                + (self.most_to_take_back() if self._stood is not None else 0))

    def take_back(self, tokens: int) -> None:
        """Forget the last ``tokens`` read. (Fewer than none: tokens just taken back and not read over since are
        remembered again.) Where the part has layers whose memory stands only as it is (a matrix; a group's keys
        added up), all of them or none; all of them is starting again, from nothing. Or those of a pass read to be
        taken back (``OnCard.part``'s ``to_take_back``), any number of times until the job reads on: the copy made
        before that pass is put back, and the positions after it that stay are read again when the job next reads,
        or is looked at (``owed``). As ``forward.Job.take_back``, which brings them to a matrix again at once."""
        keep, back = max(self.read - tokens, 0), self.back
        if keep == self.read:
            return
        if tokens > 0:
            self._still_has(keep, f"cannot take back {tokens} of the {self.read} tokens read")
        if back is not None and back.first <= keep <= back.end:
            if keep < back.at:
                self.stand_as_kept()
                back.at = back.start
        elif self.keeping and 0 < keep < self.read:
            raise ValueError(f"cannot take back {tokens} of the {self.read} tokens read: {ALL_OR_NONE}{OR_OF_SUCH_A_PASS}")
        elif self.reads_table and 0 < keep < self.read:
            raise ValueError(f"cannot take back {tokens} of the {self.read} tokens read: what a table gave the last positions is kept as it stands only, "
                             f"so all of them or none{OR_OF_SUCH_A_PASS}")
        elif self.chosen and 0 < keep < self.read:
            raise ValueError(f"cannot take back {tokens} of the {self.read} tokens read: the keys positions are chosen by are kept as they stand only, "
                             f"so all of them or none{OR_OF_SUCH_A_PASS}")
        if self.reads_table:  # the last tokens as they were at that position (nothing read: none before the next)
            self.table_last[:] = self.last_at(keep)
        self.read = keep
        if not self.read:
            self.stands_at_nothing()

    def stands_at_nothing(self) -> None:
        """It has read nothing (any more), and begins again: the keys its positions are chosen by are made from the
        first position on, and every position it reads from here on is kept, whatever it was brought here without."""
        self.read, self.reads_to, self.oldest = 0, None, {}
        if self.reads_table:  # (what the table gave the last positions counts for nothing at the first: ``OnCard._table_step``)
            self.table_last[:] = self._no_token

    def goes_back_to(self) -> int:
        """As ``forward.Job.goes_back_to``: the earliest position, short of the first, that the job can be taken back
        to and read on from. 0, any, but where a layer that looks at its last positions only no longer has the
        first (it was written over as the job read on, or the job was brought here without it): then one whose
        every layer has the earliest place it looks at."""
        return max((oldest + int(self.model.at[number].window) - 1 for number, oldest in self.oldest.items() if oldest), default=0)

    def _still_has(self, at: int, doing: str) -> None:
        """Refuse to stand at ``at`` tokens read where a layer no longer has what a job that has read so many looks
        at. As ``forward.Job._still_has``."""
        least = self.goes_back_to()
        if 0 < at < least:
            raise ValueError(f"{doing}: its layers that look at their last positions only keep those and {AT_ONCE - 1} more (or were brought here "
                             f"with fewer), and what a job that has read {at} tokens looks at is not among them (it goes back to {least} "
                             f"tokens read at the least, or to none)")

    def past_what_it_reads(self, more: int) -> None:
        """As ``forward.Job.past_what_it_reads``."""
        if self.reads_to is not None and self.read + more > self.reads_to:
            raise ValueError(f"no room left for these positions: it was brought here without the keys its positions are chosen by, so it reads "
                             f"{self.reads_to} at most (what such a model always looks at), and has read {self.read}")

    def stands_at(self, read: int) -> None:
        self.read, self.back = read, None  # (it stands there, and nothing of a pass here gives positions back)
        if self.reads_table:
            self._last_through, self._last_from = self.table_last.copy(), read

    def a_position_takes(self) -> int:
        """As ``forward.Job.a_position_takes``: bytes it remembers of each position read."""
        return self.model.a_position_takes(self.looking)

    def marked_and_given_back_take(self) -> int:
        """Bytes giving positions back and a mark of the job (``marked``) come to at most, over what it remembers by
        position: on the card the copy of what stands only as it is, the mark's copy of that copy and of how it
        stood; in the machine's own memory what the pass read at the positions it may give back, the mark's too."""
        return self.model.marked_and_given_back_take(self.most_to_take_back(), self.reads_tokens)

    def marked(self):
        """As ``forward.Job.marked``: where the job stands, to be put there again (``back_to``) whatever it reads
        meanwhile. Of a job whose layers all look back: what they remember of a position lies by position, and is
        written over when a position is read again. What stands only as it is (a group's keys added up, where
        positions are chosen) is copied, with what the last pass kept to give positions back by: the mark's own
        copies, on the card, since the job's are written over by its next pass read for that."""
        if self.keeping or self.reads_table:
            raise ValueError("a job of layers that look back is marked: where one keeps a matrix, or a table is read, what stands only as it is would be copied whole")
        back = self.back
        return (self.read, self.reads_to, [kept.clone() for kept in self._stands_only()],
                None if back is None else (back.start, back.first, back.end, back.given.copy(), back.at, [kept.clone() for kept in self._stood]),
                dict(self.oldest))  # (and the earliest it has of a layer it was brought here with the last positions of)

    @staticmethod
    def mark_takes(mark) -> int:
        """Bytes a mark holds (``marked``), on the card and in the machine's own memory."""
        _, _, stands, back, _ = mark
        copies = [*stands, *(back[5] if back is not None else ())]
        return sum(kept.numel() * kept.element_size() for kept in copies) + (back[3].nbytes if back is not None else 0)

    def back_to(self, mark) -> None:
        """As ``forward.Job.back_to``: put the job where it stood when ``mark`` was taken, having read no further
        than that since but for positions past it, which are forgotten."""
        read, reads_to, stands, back, oldest = mark
        self._still_has(read, f"cannot go back to the {read} tokens read when it was marked")
        for kept, had in zip(self._stands_only(), stands, strict=True):
            kept.copy_(had)
        if back is None:
            self.back = None
        else:
            start, first, end, given, at, stood = back
            self.room_to_give_back()
            for kept, had in zip(self._stood, stood, strict=True):
                kept.copy_(had)
            self.back = _Back(start, first, end, given)
            self.back.at = at
        # (what was written over since the mark stays so: the earliest it has now, not the earliest it had then)
        self.oldest = {number: max(self.oldest.get(number, 0), oldest.get(number, 0)) for number in {*self.oldest, *oldest}} if read else {}
        self.read, self.reads_to = read, reads_to

    def stands_as(self, other: "Memory") -> None:
        """As ``forward.Job.stands_as``: come to stand as ``other`` does, a job of the same part of the same model
        with the same room. What it remembers of every position read is copied, and what its last pass kept to give
        positions back by. Of jobs whose layers all look back, as ``marked``."""
        if (other.model, other.first, other.last, other.room, other.reads_tokens, other.gives_scores) != (
                self.model, self.first, self.last, self.room, self.reads_tokens, self.gives_scores):
            raise ValueError("a job comes to stand as another of the same part and with the same room does")
        mark = other.marked()
        self.hold(other.size)
        seats = self.model.seats
        seats.back_to(self)
        self.oldest = dict(other.oldest)
        upto = other.read if other.back is None else max(other.read, other.back.end)
        for (keys, values), (k, v) in zip(seats.where(other), self.kept, strict=True):
            k[:, :upto].copy_(keys[:, :upto])
            v[:, :upto].copy_(values[:, :upto])
        for kept, had in zip(self.chosen[:1], other.chosen[:1]):  # the keys of the groups read whole (the group not yet whole: with the mark)
            kept.copy_(had)
        self.back_to(mark)

    def forget(self) -> None:
        """The job is gone: where it sat among recorded passes is free again, with nothing brought back."""
        self._stood, self.back = None, None
        self.model.seats.forget(self)
        self.model.jobs.discard(self)

    def layer(self, number: int):
        """What layer ``number`` remembers of the tokens read, as ``forward.Job.layer`` gives it, to the byte: keys and
        values, each tokens x numbers a token (of every token read, or, where the job was brought here with only the
        last positions of a layer that looks at those, from the earliest it has); or, of a layer that keeps a matrix,
        every head's matrix, share and coarseness and what the last positions were summed to. Of a layer that looks
        at its last positions only: from the earliest it still has (``oldest``), each from the place its number
        leaves when divided by the places there are."""
        self.model.reads_what_it_owes(self)
        self.model.seats.back_to(self)
        of_table = [self.table_tail.cpu().numpy(), self.table_last.copy()] if self.reads_table and number == self.table_at else []  # (after the layer's own: what the table's step remembers)
        if number in self.keeping:
            return [kept[self.keeping[number]].cpu().numpy() for kept in self.matrices] + of_table
        chosen_by = []  # (after its keys and values, as the processor's core gives them: the groups' keys, and the sum of the group not yet whole)
        if self.chosen:
            groups, filling = self.chosen
            chosen_by = [groups[self.looking[number], :self.read // self.model.chooses[1]].cpu().numpy(), filling[self.looking[number]].cpu().numpy()]
        oldest, t = self.oldest.get(number, 0), self.model.card.t
        keys, values = self.kept[self.looking[number]]
        still = t.arange(oldest, self.read, device=keys.device) % (keys.shape[1] - 1)
        return [kept.index_select(1, still).permute(1, 0, 2).reshape(self.read - oldest, -1).cpu().numpy() for kept in (keys, values)] + chosen_by + of_table

    def put(self, number: int, *given) -> None:
        """Take what a layer remembered elsewhere (as ``layer`` gives it, and then how many tokens had been read). Of
        a layer that looks at its last positions only, those may be all that comes: the ones the next position looks
        at, or more, up to every position read."""
        *given, read = given
        t, model = self.model.card.t, self.model
        if self.reads_table and number == self.table_at:
            *given, tail, last = given
            self.table_tail.copy_(t.from_numpy(np.ascontiguousarray(tail, dtype=np.int16).reshape(tuple(self.table_tail.shape)).copy()).to(model.card.device))
            self.table_last[:] = np.asarray(last, dtype=np.int64)
        if number in self.keeping:
            for kept, mine in zip(self.matrices, given, strict=True):
                kept[self.keeping[number]] = t.from_numpy(np.array(mine)).reshape(kept.shape[1:]).to(kept.dtype).to(model.card.device)
            return
        self.hold(read)
        self.model.seats.back_to(self)
        if self.chosen:
            *given, groups, filling = given
            whole, device = read // model.chooses[1], model.card.device
            self.chosen[0][self.looking[number], :whole] = t.from_numpy(np.ascontiguousarray(groups, dtype=np.int16).reshape(whole, self.chosen[0].shape[-1]).copy()).to(device)
            self.chosen[1][self.looking[number]] = t.from_numpy(np.ascontiguousarray(filling, dtype=np.int64).copy()).to(device)
        window = int(model.at[number].window)
        for kept, mine in zip(self.kept[self.looking[number]], given, strict=True):
            mine = t.from_numpy(np.ascontiguousarray(mine, dtype=np.int16).reshape(-1, model.at[number].kv_heads, model.at[number].head).copy())
            came = len(mine)
            if not (min(read, window - 1) if window else read) <= came <= read:
                raise ValueError(f"layer {number} came with {came} of the {read} positions read: " + (
                    f"it looks at its last {window}, so the last {min(read, window - 1)} at least" if window else "it looks at every one, so all of them"))
            lie = min(came, kept.shape[1] - 1)  # (as many as it has places for: the last of them)
            at = t.arange(read - lie, read, device=kept.device) % (kept.shape[1] - 1)
            kept.index_copy_(1, at, mine[came - lie:].permute(1, 0, 2).to(model.card.device))
        if lie < read:
            self.oldest[number] = read - lie
        else:
            self.oldest.pop(number, None)


class _Seats:
    """A recording is of one memory: the tensors it read and wrote when it was made. So recorded passes are made
    on memory of their own. A pass of one job is made on a seat (one for each part of the model and size of
    memory: one job at a time computes), and a job's memory is copied there when it is the job's turn and back
    out when another's comes. A pass of several jobs, one position of each, is made on places side by side, and
    a job that sits in one has its memory there and nowhere else: it moves in, and moves out into tensors of its
    own when it leaves (to grow, to compute alone, to be looked at from outside, or put out for another where
    there are fewer places than jobs). So jobs sitting side by side take the card's memory once."""

    def __init__(self) -> None:
        self.kept: dict[tuple, tuple[list, Memory | None]] = {}
        self.side_by_side: dict[tuple, tuple[list, list]] = {}  # the places' tensors (one more place than jobs), and who sits in each
        self.moved = 0  # times a job was put out of its place for another: more jobs take turns in passes than have places
        self.aside = 0  # times places were made with what goes into them waiting in the machine's own memory: the card did not hold both

    def taken(self, but=None) -> int:
        """Bytes the places side by side take, of every size of memory (``but``: not counting that one's)."""
        return sum(keys.numel() * 2 + values.numel() * 2 for key, (places, _) in self.side_by_side.items() if key != but for keys, values in places)

    def empty(self, but=None) -> list:
        """The sizes whose places nobody sits in (``but``: not that one)."""
        return [key for key, (_, who) in self.side_by_side.items() if key != but and all(sitting is None for sitting in who)]

    def _place_of(self, memory: Memory):
        """The places a job sits among, who sits in them, and which is its own; or None."""
        places, who = self.side_by_side.get((memory.first, memory.last, memory.size), ((), ()))
        return next(((places, who, at) for at, sitting in enumerate(who) if sitting is memory), None)

    def seat(self, memory: Memory) -> list:
        key = (memory.first, memory.last, memory.size)
        self._from_its_place(memory)
        if key not in self.kept:
            self.kept[key] = ([(keys.clone(), values.clone()) for keys, values in memory.kept], None)
        seat, sitting = self.kept[key]
        if sitting is not memory:
            if sitting is not None:
                self._copy(seat, sitting.kept)
            self._copy(memory.kept, seat)
            self.kept[key] = (seat, memory)
        return seat

    def back_to(self, memory: Memory) -> None:
        """Bring what the job's seat or place holds back into the job's own memory (before it is looked at from outside)."""
        key = (memory.first, memory.last, memory.size)
        seat, sitting = self.kept.get(key, (None, None))
        if sitting is memory:
            self._copy(seat, memory.kept)
            self.kept[key] = (seat, None)
        self._from_its_place(memory)

    def where(self, memory: Memory) -> list:
        """What the job remembers, where it lies: its own tensors (brought up to date from its seat), or the
        rows of its place (the job stays there)."""
        found = self._place_of(memory)
        if found is not None:
            places, _, at = found
            return [(keys[at], values[at]) for keys, values in places]
        self.back_to(memory)
        return memory.kept

    def sized_for(self, memories: list, most: int) -> int:
        """How many places jobs of this size are to have for these to sit: those there are; or, where the jobs
        not sitting yet are more than the places free, twice as many, and again, up to ``most``. (Past that,
        jobs take turns.)"""
        first = memories[0]
        who = self.side_by_side.get((first.first, first.last, first.size), (None, []))[1]
        sitting = sum(1 for memory in memories if any(seated is memory for seated in who))
        needed = sum(1 for seated in who if seated is not None) + len(memories) - sitting
        size = len(who) or min(FEWEST, most)
        while size < needed and size < most:
            size = min(2 * size, most)
        return max(size, len(who))

    def together(self, memories: list, count: int):
        """The places' tensors, and the place each of these jobs sits in: those not sitting there yet move into
        a free place, or that of a job that is not among these (which moves out, into memory of its own).
        ``count``: how many places there are to be: made now, or made anew with more room and everything that
        was in them (``sized_for``; whoever kept a recording of the old ones has to drop it)."""
        first = memories[0]
        key = (first.first, first.last, first.size)
        for memory in memories:
            if self._place_of(memory) is None:
                self.back_to(memory)  # from the seat, if it is there
        have = len(self.side_by_side.get(key, ((), ()))[1])
        if count > have:
            try:
                self._more_places(first, count, [memory for memory in memories if memory.kept is not None])
            except MemoryError:
                if len(memories) > have:
                    raise  # (no more than there are places for: they take turns in those)
        places, who = self.side_by_side[key]
        for memory in memories:
            if memory.kept is None:
                continue
            free = next((at for at, sitting in enumerate(who) if sitting is None), None)
            if free is None:
                free = next(at for at, sitting in enumerate(who) if not any(sitting is other for other in memories))
                self.moved += 1
                self._from_its_place(who[free])
            for (keys, values), (k, v) in zip(places, memory.kept):
                keys[free].copy_(k)
                values[free].copy_(v)
            who[free], memory.kept = memory, None  # its place is its memory now
        return places, [next(at for at, sitting in enumerate(who) if sitting is memory) for memory in memories]

    def _more_places(self, first: Memory, count: int, coming: list) -> None:
        """Places for ``count`` jobs like ``first``, with everything that was in the places there were. Where the
        card does not hold the new places beside what is to go into them (the memory of the jobs coming, the
        places there were), that waits in the machine's own memory meanwhile: sitting down takes no memory on
        the card but one place more, so it is not for want of it that jobs cannot sit. If the places cannot be
        made even so, everything is as it was, and that is said."""
        model, key = first.model, (first.first, first.last, first.size)
        t, device = model.card.t, model.card.device
        old, who = self.side_by_side.get(key, (None, []))
        have, need = len(who), (count + 1) * first.nbytes

        def short():
            free = model.card.free(settled=True)
            return free is not None and need + LEFT_FREE > free

        waiting = []
        if short():
            self.aside += 1
            for memory in coming:
                memory.kept = [(keys.cpu(), values.cpu()) for keys, values in memory.kept]
                waiting.append(memory)
            if old is not None and short():
                self.side_by_side[key] = ([(keys.cpu(), values.cpu()) for keys, values in old], who)
            old = None  # the card's memory for them is free once nothing here names them
            gc.collect()
        shapes = [(count + 1, model.at[number].kv_heads, kept_of(int(model.at[number].window), first.size) + 1, model.at[number].head)
                  for number in range(first.first, first.last)]
        try:
            with t.inference_mode(False):
                made = [tuple(t.zeros(shape, dtype=t.int16, device=device) for _ in range(2)) for shape in shapes]
        except t.OutOfMemoryError:
            made = None
        if made is None:  # as it was: what waited goes back to the card, where it fitted before
            if key in self.side_by_side:
                self.side_by_side[key] = ([(keys.to(device), values.to(device)) for keys, values in self.side_by_side[key][0]], who)
            for memory in waiting:
                memory.kept = [(keys.to(device), values.to(device)) for keys, values in memory.kept]
            raise MemoryError(f"the card has no memory left for {count} jobs to sit side by side")
        if have:
            for (keys, values), (k, v) in zip(self.side_by_side[key][0], made):
                k[:have].copy_(keys[:have])
                v[:have].copy_(values[:have])
        self.side_by_side[key] = (made, who + [None] * (count - have))

    def forget(self, memory: Memory) -> None:
        """The job is gone from its seat and its place, with nothing brought back."""
        key = (memory.first, memory.last, memory.size)
        seat, sitting = self.kept.get(key, (None, None))
        if sitting is memory:
            self.kept[key] = (seat, None)
        who = self.side_by_side.get(key, ((), []))[1]
        for at, sitting in enumerate(who):
            if sitting is memory:
                who[at] = None

    def _from_its_place(self, memory: Memory) -> None:
        """A job that sits in a place moves out: into tensors of its own, made now."""
        found = self._place_of(memory)
        if found is None:
            return
        places, who, at = found
        try:
            made = memory._made(memory.size)
        except memory.model.card.t.OutOfMemoryError:
            raise MemoryError("the card has no memory left for a job to leave its place beside the others") from None
        for (keys, values), (k, v) in zip(places, made):
            k.copy_(keys[at])
            v.copy_(values[at])
        memory.kept, who[at] = made, None

    @staticmethod
    def _copy(source: list, to: list) -> None:
        for (keys, values), (k, v) in zip(source, to):
            k.copy_(keys)
            v.copy_(values)


def _turning(rows, at):
    """What a layer's heads are turned by at each position of a pass: by the layer's own table of turnings, where it
    is not the model's first (``shifts.At.table``)."""
    if not at.table:
        return rows.cos, rows.sin
    t, a = rows.model.card.t, rows.model.always
    return tuple(t.cat([turn, turn], -1) for turn in (a["cos" + at.table].index_select(0, rows.seen), a["sin" + at.table].index_select(0, rows.seen)))


def at_a_time(places: int) -> int:
    """How many of the ``places`` a layer has before it its attention takes at a time, where they are gathered for
    the pass: all of them, or a stretch where there are more than two (``STRETCH``)."""
    return places if places <= 2 * STRETCH else STRETCH


def looked_over(window: int, positions: int, looks_over: int) -> int:
    """How many places a pass of ``positions`` one after another in a text has before a layer that looks at its
    last ``window`` (0: at every one), of the ``looks_over`` the job remembers: no more than the first of them
    and the last can see between them. (Of positions each of a text of its own, ``positions`` is 1.)"""
    return min(looks_over, window + positions - 1) if window else looks_over


def _looked_at(model, t, first, last, positions: int, looks_over: int):
    """For each number of positions a layer of ``model`` looks at (its window; 0: every one): the places a pass
    has before such a layer, and where its positions may not look among them.

    ``first``, ``last``: tensors of the place the first of the pass's positions stands at and of the last place
    each position looks at (its own), the first as many as there are texts in the pass (1, or one to a position),
    the last one to a position. A layer that looks at every place has them all, ``looks_over``; one that looks
    at its last so many has only the stretch that its first position's earliest and its last position's own lie
    in (``looked_over``): what lies before it no position of the pass is shown, and what lies after it is after
    them all. Where the stretch begins is reckoned from ``first`` with the card's own steps, never as a number
    of this program: a recorded pass is played wherever the job then stands.

    Gives window -> (places: texts x how many, or None where they are the first ``looks_over``; hidden: positions x
    how many, true where a position may not look: the places after its own, and, of a layer that looks at its
    last so many, the ones that many before it or more, its own place counting as one of them)."""
    each = {}
    for window in sorted({int(layer.window) for layer in model.at}):
        over = looked_over(window, positions, looks_over)
        if over == looks_over:
            places, among = None, t.arange(looks_over, device=last.device)[None, :]
        else:
            places = among = t.clamp(first - (window - 1), min=0, max=looks_over - over)[:, None] + t.arange(over, device=last.device)[None, :]
        ahead = among - last[:, None]  # positions x places: how far each place is after the position's own
        each[window] = (places, (ahead > 0) | (ahead <= -window) if window else ahead > 0)
    return each


def _has_them(over: int, places: int) -> None:
    """A pass gives a layer ``over`` places of the ``places`` it has: no more than there are (a layer that keeps
    its last positions only has them for a pass of the most positions there is, ``kept_of``; a larger pass would
    be given some of them twice, for positions written over)."""
    if over > places:
        raise ValueError(f"a pass looks over {over} places of a layer that has {places}")


def _reads_within(job, to: int, looks_over: int | None = None) -> None:
    """Before a pass reads and writes a job's memory where it lies: the positions it reads on to are places the
    job has, and (a pass of the job's alone) no position looks over more places than it has."""
    if to > job.size:
        raise ValueError(f"a pass reads on to {to} positions of a job that remembers {job.size}")
    if looks_over is not None:
        _has_them(looks_over, job.size)


def _key_of(model, gain, by):
    """What makes a group's key of the sum of its positions' small keys, for ``card_chosen.group_keys``: the sum
    brought to length one, with the gains, turned as the group's first position is."""
    t, a = model.card.t, model.always

    def made(summed, firsts):
        at = t.clamp(firsts, max=model.positions - 1)
        cos, sin = (t.cat([turn, turn], -1) for turn in (a["cos"].index_select(0, at), a["sin"].index_select(0, at)))
        return model._small_turned(model._length_one(summed, gain, by), cos, sin)
    return made


def _hidden_but(t, looks, last, places: int):
    """Positions x ``places``, true where a position does not look: everywhere but at the places listed for it
    (``looks``, positions x some) up to the ``last`` of them that counts."""
    looks = looks[:, :int(last.max()) + 1]  # (a list is as long as the text; what counts of it, a few more than are chosen)
    counts = t.arange(looks.shape[1], device=looks.device)[None, :] <= last[:, None]
    hidden = t.ones((looks.shape[0], places + 1), dtype=t.bool, device=looks.device)
    return hidden.scatter(1, t.where(counts, looks, t.full_like(looks, places)), False)[:, :places]  # (what does not count: the one place more)


class _OfOneJob:
    """The positions of a pass as one job's: one after another in its text, all remembered in the same memory.
    ``kept``: each layer's keys and values, written at the real positions' places (what is not real goes to the
    one place more); ``start``: how many tokens were read before; ``count``: how many of the ``n`` positions
    are real; ``looks_over``: how many places attention looks over; ``matrices``: what the job's layers that
    keep a matrix remember (every such layer's matrices, shares, coarseness and last positions: ``Memory.matrices``);
    ``chosen``: what it remembers for choosing the places its attention looks at (``Memory.chosen``)."""

    def __init__(self, model, kept, start, count, n, looks_over, matrices=(), chosen=()):
        t, a = model.card.t, model.always
        self.model, self.kept, self.n, self.looks_over, self.matrices, self.start, self.count, self.chosen = model, kept, n, looks_over, matrices, start, count, chosen
        each = t.arange(n, device=start.device)
        self.stand = at = start + each  # the positions' places in the text
        self.real = each < count
        if kept:
            self.seen = seen = t.clamp(at, max=model.positions - 1)
            self.cos, self.sin = (t.cat([turn, turn], -1) for turn in (a["cos"].index_select(0, seen), a["sin"].index_select(0, seen)))
            # A position looks at the places up to its own (one that is not real, at whatever there is).
            self.looked_at = _looked_at(model, t, start.reshape(1), t.clamp(at, max=looks_over - 1), n, looks_over)

    turning = _turning

    def hiding(self, at):
        """Where each position may not look, as attention in a layer of these sizes takes it."""
        return self.looked_at[at.window][1]

    def asking(self, q, at):
        """Heads x positions x head, as attention takes what asks: remembered heads x heads sharing one x positions x head
        (``at``: the layer's own sizes)."""
        return q.reshape(at.kv_heads, at.heads // at.kv_heads, self.n, at.head)

    def write(self, number, k, v):
        """Write the positions' keys and values (remembered heads x positions x head) where layer ``number`` of the
        pass remembers them."""
        t, (keys, values) = self.model.card.t, self.kept[number]
        # (the layer's own places: a position at what its number leaves divided by them, which is its number where
        # the layer has a place for every position; what is not real at the one place more)
        places = keys.shape[1] - 1
        place = t.where(self.real, self.stand % places, self.stand * 0 + places)
        keys.index_copy_(1, place, k.to(t.int16))
        values.index_copy_(1, place, v.to(t.int16))

    def before(self, at) -> int:
        """How many places a layer of these sizes has before it in this pass."""
        return self.looked_at[at.window][1].shape[-1]

    # The steps by which attention chooses its places, of the job's own memory as it is: by the library's
    # operations (``card_chosen``), and what the job remembers afterwards written back into it.
    def placed(self, number):
        """Each position's place in its text (-1: it only fills the pass out), and whether it is real."""
        return self.model.card.t.where(self.real, self.stand, self.stand * 0 - 1), self.real

    def group_keys(self, number, small, gain, by) -> None:
        """The positions' small keys joined to their groups in the job's memory of the ``number``-th layer that looks back."""
        model, (keys, sums), group = self.model, self.chosen, self.model.chooses[1]
        stood = int(self.start) // group  # the group it stands in: only the groups from there on can be made whole in this pass
        mine = keys[number, stood:stood + card_chosen.slots(self.n, group)]
        summed, made = card_chosen.group_keys(model.card.t, small, sums[number][None], mine[None], self.start * 0, self.count, self.start, group, _key_of(model, gain, by))
        sums[number].copy_(summed[0])
        mine.copy_(made[0])

    def groups_scored(self, number, q, whole, groups, by):
        """The whole number each position orders the job's groups by: of as many groups as any of the positions has
        whole (no fewer than are chosen), which are all that count."""
        model = self.model
        groups = min(groups, max(int(whole.max()), model.chooses[0] // model.chooses[1]))
        # (queries and keys are of 16 bits, as a head's are: their products are summed as a head's scores are)
        return card_chosen.groups_scored(model.card.t, q, self.chosen[0][number, :groups], whole, by, model.GROUPS_BITS, STREAM, model._shift,
                                         lambda q, keys: model._asked_of(q[None], keys[None])[0])

    def hiding_but(self, at, looks, last):
        """As ``hiding``, of positions that look only at the places listed for them."""
        return _hidden_but(self.model.card.t, looks, last, self.before(at))

    def remember(self, number, k, v, at):
        """Write them, and give what attention in a layer of these sizes looks over, as it is remembered (16
        bits): remembered heads x places x head (the places ``hiding`` is of)."""
        self.write(number, k, v)
        (keys, values), places = self.kept[number], self.looked_at[at.window][0]
        if places is None:
            _has_them(self.looks_over, keys.shape[1] - 1)
            return keys[:, :self.looks_over], values[:, :self.looks_over]
        _has_them(places.shape[1], keys.shape[1] - 1)
        places = places[0] % (keys.shape[1] - 1)
        return keys.index_select(1, places), values.index_select(1, places)

    def back(self, mixed, at):
        """What attention gives, as positions x the layer's heads' widths together."""
        return mixed.reshape(at.heads, self.n, at.head).swapaxes(0, 1).reshape(self.n, at.across)

    # The steps of a layer that keeps a matrix which go position by position, of the job's own memory as it is: by
    # the library's operations (``card_matrix``), and what the job remembers afterwards written back into it.
    def summed_back(self, number, entering, held):
        """Every column of the positions' queries, keys and values summed with the same column of the positions
        before it in the job's text, in the ``number``-th of the job's layers that keep a matrix."""
        own = self.stand * 0  # (every position is the one job's, whose positions of the pass begin at the first)
        return card_matrix.summed_back(self.model.card.t, entering, self.matrices[3][number][None], own, own, self.stand, held["taps"], held["by_taps"], STREAM)

    def matrix_kept(self, number, k, q, value, written, keeps, finer_read):
        """What each position reads of the job's matrices in that layer, the matrices changed by the positions in order."""
        mine = [kept[number] for kept in self.matrices[:3]]
        read, *after = card_matrix.matrix_kept(self.model.card.t, k, q, value, written, keeps, *(each[None] for each in mine), self.start * 0, self.count, self.start,
                                               finer_read, turns=self.n)
        for each, now in zip(mine, after):
            each.copy_(now[0])
        return read

    def tail_kept(self, number, entering):
        """The job's last positions of that layer remembered, for the positions that come after them."""
        tails = self.matrices[3][number]
        tails.copy_(card_matrix.tail_kept(self.model.card.t, entering, tails[None], self.start * 0, self.count, self.start)[0])


class _OfSeveralJobs:
    """The positions of a pass as one of each of several jobs: each at its own place in its own text, remembered
    in its own memory. To attention each job's remembered heads are heads of their own, with one position.
    ``kept``: each layer's keys and values for every job sitting together (jobs and one more x remembered heads
    x places x head); ``seat``: which of them each position is of; ``start``: how many tokens each has read.
    ``matrices``: for each job, in the positions' order, what its layers that keep a matrix remember
    (``Memory.matrices``); fewer than the positions where the last of them are not real. ``chosen``: likewise,
    what each remembers for choosing the places its attention looks at (``Memory.chosen``)."""

    def __init__(self, model, kept, seat, start, count, n, looks_over, matrices=(), chosen=()):
        t, a = model.card.t, model.always
        self.model, self.kept, self.n, self.looks_over, self.matrices, self.count, self.chosen = model, kept, n, looks_over, matrices, count, chosen
        self.real = real = t.arange(n, device=start.device) < count
        self.seat = t.where(real, seat, seat * 0 + (kept[0][0].shape[0] - 1))  # what is not real: the one more, at its place more
        self.start = start
        self.seen = seen = t.clamp(start, max=model.positions - 1)
        self.cos, self.sin = (t.cat([turn, turn], -1) for turn in (a["cos"].index_select(0, seen), a["sin"].index_select(0, seen)))
        own = t.clamp(start, max=looks_over - 1)
        self.looked_at = _looked_at(model, t, own, own, 1, looks_over)  # each: (jobs x places, jobs x places)

    turning = _turning

    def hiding(self, at):
        """For each (job, remembered head of the layer): the places it may not look at."""
        hidden = self.looked_at[at.window][1]
        return hidden.repeat_interleave(at.kv_heads, 0).reshape(self.n * at.kv_heads, 1, 1, hidden.shape[1])

    def before(self, at) -> int:
        return self.looked_at[at.window][1].shape[-1]

    def asking(self, q, at):
        return q.swapaxes(0, 1).reshape(self.n * at.kv_heads, at.heads // at.kv_heads, 1, at.head)

    def write(self, number, k, v):
        t, (keys, values) = self.model.card.t, self.kept[number]
        places = keys.shape[2] - 1  # (the layer's own, as ``_OfOneJob.write``)
        place = t.where(self.real, self.start % places, self.start * 0 + places)
        at = (self.seat[:, None], t.arange(keys.shape[1], device=keys.device)[None, :], place[:, None])  # (each job's, every remembered head of the layer)
        keys.index_put_(at, k.swapaxes(0, 1).to(t.int16))
        values.index_put_(at, v.swapaxes(0, 1).to(t.int16))

    def remember(self, number, k, v, at):
        self.write(number, k, v)
        (keys, values), places = self.kept[number], self.looked_at[at.window][0]
        if places is None:
            _has_them(self.looks_over, keys.shape[2] - 1)
            over = (self.n * keys.shape[1], self.looks_over, keys.shape[3])  # (the layer's own remembered heads and head's width)
            return (keys[:, :, :self.looks_over].index_select(0, self.seat).reshape(over),
                    values[:, :, :self.looks_over].index_select(0, self.seat).reshape(over))
        t = self.model.card.t
        _has_them(places.shape[1], keys.shape[2] - 1)
        over = (self.n * keys.shape[1], places.shape[1], keys.shape[3])
        of = (self.seat[:, None, None], t.arange(keys.shape[1], device=keys.device)[None, :, None], (places % (keys.shape[2] - 1))[:, None, :])  # (each job's, every remembered head, its own stretch)
        return keys[of].reshape(over), values[of].reshape(over)

    def back(self, mixed, at):
        return mixed.reshape(self.n, at.across)

    # The steps by which attention chooses its places: each job's own memory, by the library's operations
    # (``card_chosen``). A job has one position here, so the one group it stands in.
    def placed(self, number):
        return self.model.card.t.where(self.real, self.start, self.start * 0 - 1), self.real

    def group_keys(self, number, small, gain, by) -> None:
        model, t, group = self.model, self.model.card.t, self.model.chooses[1]
        stood = [int(read) // group for read in self.start[:len(self.chosen)].tolist()]
        mine = [keys[number, at:at + 1] for (keys, _), at in zip(self.chosen, stood)]  # (the group a job stands in is the only one its position can make whole)
        spare = self.n - len(self.chosen)
        sums = t.stack([sums[number] for _, sums in self.chosen])
        each = t.arange(self.n, device=small.device)
        summed, made = card_chosen.group_keys(
            t, small, t.cat([sums, sums.new_zeros((spare, sums.shape[1]))]), t.cat([t.stack(mine), mine[0].new_zeros((spare, *mine[0].shape))]), each, self.real.to(t.int64),
            self.start, group, _key_of(model, gain, by))
        for at, ((_, sums), kept) in enumerate(zip(self.chosen, mine)):
            sums[number].copy_(summed[at])
            kept.copy_(made[at])

    def groups_scored(self, number, q, whole, groups, by):
        model, t = self.model, self.model.card.t
        groups = min(groups, max(int(whole.max()), model.chooses[0] // model.chooses[1]))
        # (jobs side by side hold memory of one size, which each has room for: every one has that many groups' keys)
        keys = t.stack([keys[number, :groups] for keys, _ in self.chosen])
        keys = t.cat([keys, keys.new_zeros((self.n - len(self.chosen), *keys.shape[1:]))])
        return card_chosen.groups_scored(t, q, keys, whole, by, model.GROUPS_BITS, STREAM, model._shift, lambda q, keys: model._asked_of(q[:, None], keys)[:, 0])

    def hiding_but(self, at, looks, last):
        hidden = _hidden_but(self.model.card.t, looks, last, self.before(at))
        return hidden.repeat_interleave(at.kv_heads, 0).reshape(self.n * at.kv_heads, 1, 1, hidden.shape[1])

    # The steps of a layer that keeps a matrix which go position by position: each job's own memory of the layer
    # one under another for the pass, by the library's operations (``card_matrix``), and written back into each.
    def _of_each(self, number, which):
        """What every job of the pass remembers of the ``number``-th such layer, one under another: its matrices,
        shares, coarseness or last positions (``which``); nothing for the positions that are not real."""
        t = self.model.card.t
        mine = t.stack([kept[which][number] for kept in self.matrices])
        return t.cat([mine, mine.new_zeros((self.n - len(self.matrices), *mine.shape[1:]))])

    def _to_each(self, number, which, now) -> None:
        for at, kept in enumerate(self.matrices):
            kept[which][number].copy_(now[at])

    def summed_back(self, number, entering, held):
        """Every column of each job's position summed with the same column of the positions before it in that job's text."""
        each = self.model.card.t.arange(self.n, device=entering.device)  # (a position each, which is its job's first of the pass)
        return card_matrix.summed_back(self.model.card.t, entering, self._of_each(number, 3), each, each, self.start, held["taps"], held["by_taps"], STREAM)

    def matrix_kept(self, number, k, q, value, written, keeps, finer_read):
        """What each job's position reads of that job's matrices in the layer, the matrices changed by it."""
        t = self.model.card.t
        read, *after = card_matrix.matrix_kept(t, k, q, value, written, keeps, *(self._of_each(number, which) for which in range(3)), t.arange(self.n, device=k.device),
                                               self.real.to(t.int64), self.start, finer_read, turns=1)
        for which, now in enumerate(after):
            self._to_each(number, which, now)
        return read

    def tail_kept(self, number, entering):
        """Each job's position of that layer remembered among its last, for the positions that come after."""
        t = self.model.card.t
        self._to_each(number, 3, card_matrix.tail_kept(t, entering, self._of_each(number, 3), t.arange(self.n, device=entering.device), self.real.to(t.int64), self.start))


class _OfOneJobWhereItLies:
    """The positions of a pass as one job's, what the job remembers read and written where it lies. ``at``: where
    (layers x keys-and-values x remembered heads: the address of each remembered head's first place); ``room``:
    the place more of that memory, which what is not real is written to; ``start``, ``count``, ``n``,
    ``looks_over``: as ``_OfOneJob`` has them (no real position looks at more places than ``looks_over``).
    Nothing of the job's memory is named here but by those numbers: a pass kept on them is any job's."""

    def __init__(self, model, at, room, start, count, n, looks_over, kept_at=None, chosen_at=None):
        t, a = model.card.t, model.always
        self.model, self.at, self.n, self.looks_over = model, at, n, looks_over
        self.kept_at, self.chosen_at, self.start, self.count = kept_at, chosen_at, start, count
        each = t.arange(n, device=start.device)
        place = start + each  # the positions' places in the text
        self.each, self.text = each, place
        self.real = each < count
        self.place = t.where(self.real, place, place * 0 + room)
        # for each (remembered head, position); one that is not real looks at the first place and no further
        self.last = t.where(self.real, t.clamp(place, max=looks_over - 1), place * 0).repeat(model.kv_heads)
        self.seen = seen = t.clamp(place, max=model.positions - 1)
        self.cos, self.sin = (t.cat([turn, turn], -1) for turn in (a["cos"].index_select(0, seen), a["sin"].index_select(0, seen)))

    asking, back, turning = _OfOneJob.asking, _OfOneJob.back, _turning

    def write(self, number, k, v):
        """The positions' keys and values (remembered heads x positions x head) to where layer ``number`` remembers them."""
        m = self.model
        to = lambda heads: (heads[:, None] + self.place[None, :] * (m.head * 2)).reshape(-1)  # noqa: E731  (each remembered head's place for each position)
        m.lies.remembered(k.reshape(-1, m.head), v.reshape(-1, m.head), to(self.at[number, 0]), to(self.at[number, 1]))

    def where(self, number):
        """Where what layer ``number`` remembers lies (each remembered head's keys, its values), the last place each
        (remembered head, position) looks at, and how many places any looks at, at most."""
        return self.at[number, 0], self.at[number, 1], self.last, self.looks_over

    def keeping(self, number):
        """For the ``number``-th of the pass's layers that keep a matrix, what its kernels are told (``card_own``): for
        each position, where its job's last positions lie, the first position of the pass that is its job's and
        its place in its text; for the job, where its matrices, shares, coarseness and last positions lie, where
        its positions begin, how many are real and how many tokens it had read."""
        matrices, shares, coarseness, tails = self.kept_at[number]
        return {"tail_at": tails.expand(self.n), "first": self.each * 0, "place": self.text, "matrix_at": matrices, "share_at": shares, "coarser_at": coarseness,
                "tails": tails, "begins": self.start * 0, "more": self.count, "start": self.start}

    def summed_back(self, number, entering, held):
        """Every column of the positions' queries, keys and values summed with the same column of the positions
        before it in its job's text, in the ``number``-th of the pass's layers that keep a matrix."""
        where = self.keeping(number)
        return self.model.lies.summed_back(entering, where["tail_at"], where["first"], where["place"], held["taps"], held["by_taps"])

    def matrix_kept(self, number, k, q, value, written, keeps, finer_read):
        """What each position reads of its job's matrices in that layer, the matrices changed by the positions in order."""
        where = self.keeping(number)
        return self.model.lies.matrix_kept(k, q, value, written, keeps, where["matrix_at"], where["share_at"], where["coarser_at"], where["begins"], where["more"],
                                           where["start"], finer_read)

    def tail_kept(self, number, entering):
        """Each job's last positions of that layer remembered, for the positions that come after them."""
        where = self.keeping(number)
        self.model.lies.tail_kept(entering, where["tails"], where["begins"], where["more"], where["start"], self.model.matrices[4])

    def choosing(self, number):
        """For the ``number``-th of the pass's layers that look back, what choosing is told: for the job, where its
        groups' keys and the sum of its group not yet whole lie, where its positions begin, how many are real and
        how many tokens it had read; for each position, where its job's groups' keys lie, its place in its text
        (-1: it only fills the pass out) and whether it is real."""
        keys, sums = self.chosen_at[number]
        return {"keys_at": keys, "sum_at": sums, "begins": self.start * 0, "more": self.count, "start": self.start,
                "keys_of": keys.expand(self.n), "place": self.model.card.t.where(self.real, self.text, self.text * 0 - 1), "real": self.real}

    def listed(self, looks, last):
        """The places each position looks at and the last of them that counts, as the kernel takes them: for each (remembered head, position)."""
        heads = self.model.kv_heads
        return looks.repeat(heads, 1), last.repeat(heads)

    def placed(self, number):
        """Each position's place in its text (-1: it only fills the pass out), and whether it is real."""
        where = self.choosing(number)
        return where["place"], where["real"]

    def group_keys(self, number, small, gain, by) -> None:
        """The positions' small keys joined to their groups where each job remembers them, in the ``number``-th of
        the pass's layers that look back."""
        model, where = self.model, self.choosing(number)
        model.lies.group_keys(small, where["sum_at"], where["keys_at"], where["begins"], where["more"], where["start"], gain, model.always["cos"], model.always["sin"],
                              model.chooses[1], model.turned, by)

    def groups_scored(self, number, q, whole, groups, by):
        """The whole number each position orders its job's groups by, positions x ``groups``."""
        return self.model.lies.groups_scored(q, self.choosing(number)["keys_of"], whole, groups, by, self.model.GROUPS_BITS)


class _OfSeveralJobsWhereTheyLie:
    """The positions of a pass as one of each of several jobs, each job's memory read and written where it lies,
    of whatever size it is. ``at``: layers x keys-and-values x (jobs x remembered heads), the address of each
    job's each remembered head's first place (for a position that only fills the pass out: memory nobody
    reads); ``start``: how many tokens each has read."""

    def __init__(self, model, at, start, count, n, looks_over, kept_at=None, chosen_at=None):
        t, a = model.card.t, model.always
        self.model, self.at, self.n, self.looks_over, self.kept_at, self.chosen_at = model, at, n, looks_over, kept_at, chosen_at
        self.each = t.arange(n, device=start.device)
        self.real = real = self.each < count
        self.place = t.where(real, start, start * 0)
        self.last = t.where(real, t.clamp(start, max=looks_over - 1), start * 0).repeat_interleave(model.kv_heads)  # for each (job, remembered head)
        self.seen = seen = t.clamp(start, max=model.positions - 1)
        self.cos, self.sin = (t.cat([turn, turn], -1) for turn in (a["cos"].index_select(0, seen), a["sin"].index_select(0, seen)))

    asking, back, turning = _OfSeveralJobs.asking, _OfSeveralJobs.back, _turning
    summed_back, matrix_kept, tail_kept = _OfOneJobWhereItLies.summed_back, _OfOneJobWhereItLies.matrix_kept, _OfOneJobWhereItLies.tail_kept

    def write(self, number, k, v):
        m = self.model
        to = lambda heads: (heads.reshape(self.n, m.kv_heads).T + self.place[None, :] * (m.head * 2)).reshape(-1)  # noqa: E731  (as k lies: remembered heads x jobs)
        m.lies.remembered(k.reshape(-1, m.head), v.reshape(-1, m.head), to(self.at[number, 0]), to(self.at[number, 1]))

    def where(self, number):
        return self.at[number, 0], self.at[number, 1], self.last, self.looks_over

    def keeping(self, number):
        """As ``_OfOneJobWhereItLies.keeping``: every position is a job of its own here, with one position (none, if
        it only fills the pass out)."""
        matrices, shares, coarseness, tails = self.kept_at[number]
        return {"tail_at": tails, "first": self.each, "place": self.place, "matrix_at": matrices, "share_at": shares, "coarser_at": coarseness,
                "tails": tails, "begins": self.each, "more": self.real.long(), "start": self.place}

    def choosing(self, number):
        """As ``_OfOneJobWhereItLies.choosing``: every position is a job of its own here, with one position (none, if
        it only fills the pass out)."""
        keys, sums = self.chosen_at[number]
        return {"keys_at": keys, "sum_at": sums, "begins": self.each, "more": self.real.long(), "start": self.place,
                "keys_of": keys, "place": self.model.card.t.where(self.real, self.place, self.place * 0 - 1), "real": self.real}

    def listed(self, looks, last):
        heads = self.model.kv_heads
        return looks.repeat_interleave(heads, 0), last.repeat_interleave(heads)

    placed, group_keys, groups_scored = _OfOneJobWhereItLies.placed, _OfOneJobWhereItLies.group_keys, _OfOneJobWhereItLies.groups_scored


class _TableOfOneJob:
    """What a pass of one job reads from the table and what it remembers of that step. ``read``: its positions'
    rows (as many as the pass is made for, by the table's width); ``tail``: what the step added at the job's last
    positions, brought to length one (the earliest first), which this pass writes anew; ``start``: how many
    tokens the job read before (none: the tail counts for nothing); ``count``: how many of the positions are real."""

    def __init__(self, t, read, tail, start, count) -> None:
        self.t, self.read, self.tail, self.start, self.count = t, read, tail, start, count

    def over(self, again) -> None:
        """``again``: what the step added at each of the pass's positions, brought to length one."""
        self.reach, self.n = self.tail.shape[0], again.shape[0]
        self.all = self.t.cat([self.tail.long() * (self.start > 0), again])  # the positions before the pass, then its own

    def before(self, back: int):
        """... at the position ``back`` before each of the pass's."""
        return self.all[self.reach - back:self.reach - back + self.n]

    def remember(self) -> None:
        """The last real positions' are what the job remembers for its next pass."""
        if self.reach:
            last = self.count + self.t.arange(self.reach, device=self.all.device)
            self.tail.copy_(self.all.index_select(0, last).to(self.tail.dtype))


class _TableOfSeveralJobs:
    """The same for a pass of one position of each of several jobs: ``tail`` is jobs x positions back x the stream's
    width, and ``start`` how many tokens each had read."""

    def __init__(self, t, read, tail, start) -> None:
        self.t, self.read, self.tail, self.start = t, read, tail, start

    def over(self, again) -> None:
        self.reach = self.tail.shape[1]
        self.all = self.t.cat([self.tail.long() * (self.start > 0)[:, None, None], again[:, None, :]], 1)

    def before(self, back: int):
        return self.all[:, self.reach - back]

    def remember(self) -> None:
        if self.reach:
            self.tail.copy_(self.all[:, 1:].to(self.tail.dtype))


class OnCard:
    """A model's numbers on the card, a piece at a time: a layer (its number), the token table ("table"), or
    what turns the stream into scores ("scores").

    A layer a model carries for guessing at tokens to come is opened the same way, from its own numbers with the
    model's tables beside them (``tables``): a model of one layer, with one piece more, what enters it ("entering",
    ``enter``). As the processor's core has it (``forward.Whole``)."""

    in_stretches = True  # attention by the library's steps takes many places a stretch at a time (``_attend_in_stretches``)

    tied = False  # the scores keep their own copy of the weights they are taken against, in the form products want
    guessed_by = None  # of a model: the layer for guessing opened for it on this card, if one was and is still there (a weak reference)
    bends = by_chance.AS_THEY_ARE  # how its scores are given out: as its steps end in them, or bent by the table its file has (``chance.Bent``)

    def __init__(self, arrays, card: Card, stored=None, tables=None) -> None:
        """``stored``: what gives the weights where they lie in the file of ``arrays`` (``get(name)``, as
        ``stored.Stored`` has it), or None: they are read through ``arrays``. ``tables``: for a layer for guessing
        whose ``arrays`` are its own alone, the model it is of, as this card opened it, and that model's numbers by
        name. The layer then reads the token table and the weights the scores are taken against where the model
        holds them on the card: the same tensors, nothing of them a second time, so the model holds its table and
        its scores for as long as this holds its own (``hold`` refuses otherwise)."""
        self.a, self.card, self.stored, self.tables = arrays, card, stored, tables
        written = written_as_a_models(arrays)  # (before any number of the file is read)
        t = card.t
        keys = set(arrays.keys())
        self.run = run_of(arrays)  # (a model whose sums took 16-bit values is refused there)
        # A model whose feed-forward step is a mixture of experts: how many a layer has, how many a position goes
        # through, how those are weighted, and whether every position goes through one more
        self.experts, self.chosen, mixing, self.shared = by_grids.mixture_said(arrays) or (0, 0, 0, False)
        if mixing >= len(MIXINGS):
            raise ValueError(f"a mixture of {self.experts} experts, {self.chosen} to a position, weighted the way numbered {mixing}: a card's core does not compute that")
        self.counted = MIXINGS[mixing]
        self._feed = self._mixture if self.experts else self._dense
        self.mix = by_grids.mixed_said(arrays)
        self.layers, self.width, self.heads, self.kv_heads = (int(n) for n in arrays["shape"])
        # A head's width and how many of its columns are turned by the position: the width over the heads, all of them turned, unless the file says ("head")
        self.head, self.turned = (int(n) for n in arrays["head"]) if "head" in keys else (self.width // self.heads,) * 2
        if self.run * NARROW * NARROW >= LIMIT:
            raise ValueError(f"a run of {self.run} columns of 8-bit values against 8-bit weights can pass 2^24")
        # Each layer's own sizes where it looks back: the same in every layer ("shape", "head") or each layer's own
        # ("layout"), which the steps below take a layer at a time.
        self.at = by_grids.layouts(arrays)
        self.alike = all(at == self.at[0] for at in self.at)
        # (each of a score's four sums of halves is taken in floating point, of ``SCORED`` columns at most: ``_attend``)
        normed = [by_grids.NORMED_AS[int(kind)] for kind in arrays["kinds"] if int(kind) in by_grids.NORMED_AS] if "kinds" in keys else []  # (what such layers bring to length one)
        # The matrices kept in runs of small whole numbers (name -> kind; ``runs``): they stay packed on the card
        self.in_runs = by_runs.refuse_unless_computed(arrays, self.run, self.mix, RUNS_SUMMED)
        self.reaches: dict = {}  # matrices kept in runs (as one: their names) -> the most each row's weights come to together (``runs.refuse_past_limits``)
        self.shapes = shapes_with_runs(written, self.in_runs)
        refuse_unless_sized(arrays, self.shapes, self.mix)
        if tables:
            self.shapes["embed.w"] = (int(tables[0].vocab), self.width)
        # A model whose attention looks only at positions chosen for it (at how many, in groups of how many, by how many
        # small queries, how wide): chosen here where the card's own kernels are there to keep the groups' keys where
        # jobs remember them, and the file has the grids to choose by. Otherwise a text ends where choosing would begin.
        # (the card's own kernels are told one size for every layer, and the last place a position looks at, not the
        # first, and sum a head's scores as the first kinds of attention have them, of a head no wider than
        # ``SCORED``: a model whose layers differ, or look at their last positions only, or bring each head's
        # query, key and value to length one, or have wider heads, goes by the library's steps)
        self.first_forms = in_the_first_forms(arrays)  # (what a pass holds goes by it: ``_said``)
        to_length_one = "query, key and value" if any(how.values for how in normed) else "query and key"
        elsewhere = not_the_sizes_kernels_take(self.at, by_grids.said_once(arrays)) + ([f"it has layers that bring each head's {to_length_one} to length one"] if normed else [])
        every_place = not elsewhere
        # What the card has kernels for and this model goes without, and why: each thing about it they were not written for.
        self.goes_without: dict = {WHERE_IT_LIES: tuple(elsewhere)} if elsewhere and hasattr(card.own, "remembered") else {}
        odd = sorted({at.head for at in self.at if not by_eights(at.head)}) if every_place and hasattr(card.own, "remembered") else []
        if odd:
            self.goes_without[BY_EIGHTS] = (f"a head is {' or '.join(map(str, odd))} numbers wide, which is not so many whole eights, 1,024 at most",)
        said, own = by_grids.chosen_said(arrays), card.own if card.own is not None and card.own is not ... and every_place else None
        plainly = every_place and not hasattr(card.own, "remembered") and card.choosing_without_kernels  # (by the library's operations: ``card_chosen``)
        self.chooses = said[:4] if said is not None and said[4] and (plainly or (hasattr(own, "remembered") and hasattr(own, "group_keys"))) else None
        self.chooses_alone = plainly and self.chooses is not None
        if self.chooses and not self.turned <= self.chooses[3] <= 1024:
            raise ValueError(f"positions are chosen by keys {self.chooses[3]} wide, where {self.turned} columns are turned by the position and the card's kernel takes 1024 at most")
        self.vocab, self.positions = self.shapes["embed.w"][0], by_grids.positions_said(arrays, self.shapes["cos"][0], chooses=self.chooses is not None)
        self.inner = self.shapes["0.e0.gate.w" if self.experts else "0.gate.w"][0]  # the inner size of a feed-forward step: an expert's, or the layer's
        # ... and the inner numbers a position has in one at a time: those of every expert it goes through
        self.fed = self.chosen * self.inner + (self.shapes["0.shared.gate.w"][0] if self.shared else 0) if self.experts else self.inner
        self.head_key = "head" if "head.w" in keys or "head" in self.in_runs else "embed"  # the scores' own weights, where the model has them
        if tables:
            self.head_key = tables[0].head_key
        self.shifts = by_grids.of(arrays, COMPUTES)  # every shift its steps take, as the model's grids give them: none is added up here
        self.enters = by_grids.entering_said(arrays)  # of a layer for guessing at tokens to come: the shifts of what enters it (None: a model)
        if tables and (self.enters is None or tables[0].width != self.width or tables[0].run != self.run or tables[0].mix != self.mix):
            raise ValueError("its file does not say what enters it ('enter.kind'), or it is not of a model laid out as this one is: no layer for guessing of this model")
        # What the model reads from a table by its tokens, before one of its layers, as the processor's core says it:
        # the layer, how many positions back that step's sums reach (which a job of that layer remembers), how
        # many tokens before a position's own its rows are found by, and the end-of-text token; and how many
        # numbers a position reads. The rows are found and read by the machine (``_rows``): a pass is given them.
        self.table_before, self.table_wide, self.table_numbers, self._by_tokens = None, 0, None, None
        if self.shifts.table is not None:
            at, size, _, end, taps = (int(n) for n in arrays["table"])
            self.table_before, self.table_wide = (at, (taps - 1) * size, size - 1, end), int(self.shapes[f"{at}.table.key.w"][1])
        # A dense step with the experts beside it: the experts are then read and weighted that step's own way, and a
        # position has in one at a time the inner numbers of the dense step or of every expert it goes through.
        self.beside = self.shifts.layers[0].beside is not None
        curves.of_layers(arrays, self.layers, self.beside, self.shared)  # (a kernel reads them by a value, with nothing said of their length)
        if self.beside:
            if any(f"{n}.route" in self.in_runs for n in range(self.layers)):  # (the reference multiplies such rows out; no file has had them)
                raise ValueError("the router of a dense step beside a mixture of experts is kept in runs of small whole numbers: this core sums it against 8-bit rows")
            self._feed, self.fed = self._beside, max(self.fed, self.shapes["0.gate.w"][0])
        self.streams = self.shifts.streams  # how many streams a position keeps beside one another (1 in most models)
        self.stream_width = self.width * self.streams  # what a position's stream takes, as parts of the model hand it on
        # The stream's limit, and whether its rows are past 24 bits where they are normalised; how a row over its root
        # goes to its gains, and how a feed-forward step's last product is given its values: as the file says each.
        self.most, self.wide = 2 ** (self.shifts.bits - 1) - 1, self.shifts.bits > 24
        self.to_gains, self.inner_on = ROWS[self.shifts.rows], INNERS[self.shifts.inner]
        if self.enters is not None and not in_the_first_forms(arrays):  # (what enters is read as the first form reads: such a layer has been set against nothing)
            raise ValueError("a layer for guessing whose stream is kept or read in another form than the first (the file's 'rows', 'resid.bits', 'inner', "
                             "'floor_attn', a scale to each column): a card's core computes no such layer")
        self.kinds = [of.kind for of in self.shifts.layers]  # what mixes each layer's positions
        # The scores a pass gives are the ones the steps end in, and the best token is said of those. A model that
        # bends them before it gives them out has its table here: for whoever gives scores out, and, on the card
        # with what turns the stream into scores, for a token drawn there (``Card.drawn``).
        if "cap" in keys:
            self.bends = by_chance.bending(np.asarray(arrays["cap"]))
        # A layer's matrices are of the sizes the file says for it: read by sizes they are not of, a head's rows
        # would be cut where another head's begin, with no word.
        for number, (at, kind) in enumerate(zip(self.at, self.kinds)):
            if kind == by_grids.MATRIX:
                continue
            rows = {"q": at.across, "k": at.kept} if at.v_from_k else {"q": at.across, "k": at.kept, "v": at.kept}
            if any(self.shapes[f"{number}.{short}.w"][0] != count for short, count in rows.items()) or self.shapes[f"{number}.o.w"][1] != at.across:
                raise ValueError(f"layer {number} is said to have {at.heads} heads of {at.head} columns, {at.kv_heads} of them remembered (the file's 'layout', or its 'shape' "
                                 "and 'head'), and its matrices are not of those sizes")
        # Where layers keep a matrix: heads of keys, heads of values, a key's width and a value's (the same in every
        # such layer), and how many positions each column is summed over (itself the last)
        keeping = [n for n, kind in enumerate(self.kinds) if kind == by_grids.MATRIX]
        sizes, heads_out = by_grids.kept_sizes(arrays) if keeping else ((0, 0, 0, 0), 0)
        self.matrices = (*sizes, self.shapes[f"{keeping[0]}.taps.w"][1] if keeping else 0)
        key_heads, value_heads, key_wide, wide, taps = self.matrices
        # the heads of values in the order the last product of such a layer takes them: a number for each place, where it is not the heads' own
        self.heads_out = by_grids.heads_at(heads_out, key_heads, value_heads) if heads_out else None
        if keeping and (value_heads % key_heads or any(self.shapes[f"{n}.taps.w"] != (2 * key_heads * key_wide + value_heads * wide, taps) for n in keeping)):
            raise ValueError(f"layers that keep a matrix: {value_heads} heads of values to {key_heads} of keys, or columns summed over positions that are not the queries', keys' and values'")
        # Each layer's table of turnings has a row for every position and a column for every pair of the columns the
        # layer turns: one that has fewer would be read past its end on the card, with no word.
        turned_by = curves.turnings(arrays, self.at)
        signs = by_grids.signs_said(arrays, self.mix, max((shape[-1] for name, shape in self.shapes.items() if name.endswith(".w") and len(shape) >= 2), default=0))
        whole = lambda value: t.from_numpy(np.asarray(value).astype(np.int64)).to(card.device)  # noqa: E731
        self.whole = whole
        self.always = {**{turn + table: whole(pair[at]) for table, pair in turned_by.items() for at, turn in enumerate(("cos", "sin"))}, "exp": whole(curves.given(arrays, "exp")),
                       "rows_fit": whole([2 ** (14 + 2 * i) for i in range(5)]), "sum_fits": whole([2 ** (20 - 2 * i) for i in range(7)]),
                       "totals": whole([2 ** (12 + i) for i in range(30)]),
                       "past": whole([0])}  # how many values that entered a product were not 16-bit numbers (``_entering``)
        if self.streams == 1:  # the gains of each normalisation (several streams are mixed where one is normalised: their gains are each piece's own)
            self.always.update({name: whole(arrays[name]) for name in ("G_attn", "G_mlp", "G_last")})
            # ... and, where the gains have a scale each, every column's shift after them (a layer's, or the one before the scores)
            each = {"attn": [of.each_attn for of in self.shifts.layers], "mlp": [of.each_mlp for of in self.shifts.layers], "last": [self.shifts.each_last]}
            self.always.update({"each_" + which: whole(rows) for which, rows in each.items() if rows[0] is not None})
        # The original's small number under each normalisation's root, and its root rounded up (whole numbers, as the file has them).
        self.floors = {which: [[int(n) for n in pair] for pair in arrays["floor_" + which]] for which in READINGS if "floor_" + which in arrays}
        if self.wide:  # how far a row of up to 32 bits is brought down
            self.always["rows_fit_wide"] = whole([2 ** (14 + 2 * i) for i in range(9)])
        if self.inner_on is APositionsGrid:  # how many times a position's inner values are halved (a product of two 16-bit numbers has at most 31 bits)
            self.always["inner_fits"] = whole([2 ** (15 + bit) for bit in range(17)])
        # what a gate lets through (and a shared expert counts for, and several streams are weighted by), and under what a row of small numbers is doubled
        if self.shared or self.streams > 1 or any(kind != by_grids.ATTENTION for kind in self.kinds):
            self.always["rows_small"] = whole([2 ** (13 - i) for i in range(14)])
            if self.shared or self.streams > 1 or any(of.lets or of.kind == by_grids.MATRIX for of in self.shifts.layers):
                self.always["sigmoid"] = whole(curves.given(arrays, "sigmoid"))
        # Where what a step makes is normalised before it is added: each layer's gains for what its two steps make,
        # every column's shift after them, and the small number under each root with its root rounded up.
        self.floors_back = {}
        if self.shifts.normed_back:
            for step in ("attn", "mlp"):
                self.always["G_back_" + step] = whole(arrays["G_back_" + step])
                self.always["each_back_" + step] = whole([getattr(of, "each_back_" + step) for of in self.shifts.layers])
                self.floors_back[step] = [tuple(int(n) for n in pair) for pair in arrays["floor_back_" + step]]
            self.always["rows_fit_wide"] = whole([2 ** (14 + 2 * i) for i in range(9)])  # (what a step makes has up to 32 bits)
        # Where experts stand beside a dense step: the gains the router and the experts read the stream through and
        # those of what each half makes, every column's shift after each, and the number under each of the four roots.
        self.floors_beside = {}
        if self.beside:
            for which, each in (("route", "asked"), ("experts", "read"), ("beside_dense", "dense"), ("beside_experts", "experts")):
                self.always["G_" + which] = whole(arrays["G_" + which])
                self.always["each_" + which] = whole([getattr(of.beside, each) for of in self.shifts.layers])
                self.floors_beside[which] = [tuple(int(n) for n in pair) for pair in arrays["floor_" + which]]
        if keeping:  # what a head's fading is read by, and how far a row of up to 32 bits is brought down
            self.always["soft"], self.always["keep"] = whole(curves.given(arrays, "soft")), whole(curves.given(arrays, "keep"))
            self.always["rows_fit_wide"] = whole([2 ** (14 + 2 * i) for i in range(9)])
            if self.heads_out is not None:
                self.always["heads.out"] = whole(self.heads_out)
        if self.mix:
            h = np.ones((1, 1), dtype=np.float32)
            while h.shape[0] < self.mix:
                h = np.block([[h, h], [h, -h]])
            self.always["h"] = t.from_numpy(h).to(card.device)
            self.always["signs"] = t.from_numpy(signs.astype(np.float32)).to(card.device)
            self.always["signs.as_bytes"] = self.always["signs"].to(t.int8)  # (as a kernel of the card's own reads them)
        self.kept: dict = {}  # piece -> its tensors by name
        self.seats = _Seats()
        self.share = card.together  # bytes of the card's memory the places side by side may take together, where the card was told
        self.recorded: dict = {}  # what kind of pass and of which size -> what plays it again
        # What says when a pass of a few positions is worth making (``_size_of``): by layers, what a part of one
        # position last took; by the name of such a pass not kept, how much longer than that the parts took
        # that were filled out for want of it, together; what making the small pass last played took; and the
        # pass the part now running is filled out for want of. Seconds, by the card's clock.
        self.one: dict = {}
        self.lost: dict = {}
        self.making_takes = None
        self.rode = None
        self.made = self.forgot = 0  # passes made to be kept; times all that was kept was dropped for want of the card's memory
        # What passes turned out to take, as the card told it when they were kept: by a pass's name, the bytes it
        # holds and the bytes making it took at most (the same each time it is made, so kept when it is let go);
        # and, by kind of pass ("layers", "scores"), how far over the core's own sum the worst of them was: in
        # what it held, and in what it took to make. A pass not made yet is reckoned that much over its sum.
        self.took: dict = {}
        self.over: dict = {}
        self.short_at: dict = {}  # a pass several jobs share -> the most the card had free when there was no memory to make it
        # What reads and writes what jobs remember where it lies (``card_own.OwnKernels``, or anything with its
        # ``looked_back``, ``remembered`` and ``at``): with it a pass is told each job's memory by address, and no
        # job is moved anywhere to share one. Without it, jobs sit side by side and a pass gathers what they remember.
        self.lies = own if own is not None and hasattr(own, "remembered") else None
        if self.lies is not None:
            self.always["exp_32"] = self.always["exp"].to(t.int32).contiguous()
            self._check_written()
            if self.chooses:
                self._check_choosing()
        # Layers that keep a matrix: by the card's own kernels where jobs' memory is read where it lies, and by the
        # library's operations (``card_matrix``) where it is not, which is slower by far (a position after
        # another, in many steps each), in passes that are not recorded.
        if keeping and self.lies is not None and not hasattr(self.lies, "matrix_kept"):
            raise ValueError("it has layers that keep a matrix (the file's 'kinds'), and what reads the jobs' memory where it lies here has no step for those")
        if keeping and self.lies is None and not self.card.matrix_without_kernels:
            raise ValueError("it has layers that keep a matrix (the file's 'kinds'): a card's core computes those by the card's own kernels, reading what a job "
                             "remembers where it lies, and they are not there (going without them is switched off: ``Card.matrix_without_kernels``)")
        self.matrix_alone = bool(keeping) and self.lies is None
        if keeping and self.lies is not None and self.matrices[3] > 1024:
            raise ValueError(f"its matrices are {self.matrices[3]} numbers wide: the card's kernel takes a thread to each, 1024 at most")
        self.nowhere: dict = {}  # a part of the model -> memory nobody reads, for the positions that only fill a pass out
        self.jobs = weakref.WeakSet()  # the jobs there are: how many may come to share a pass is what room is kept for one

    # -- pieces

    def _runs(self, cols: int) -> tuple[int, int]:
        """How many runs ``cols`` columns make, and of how many columns each (the last filled out with nothing; a
        single run is as long as the columns there are)."""
        return (1, cols) if cols <= self.run else (-(-cols // self.run), self.run)

    def _weights(self, name: str):
        """A product's weights or the table's, as they lie in the file (rows x columns of bytes): mapped from it
        where they can be, read through it where not."""
        lying = self.stored.get(name) if self.stored is not None else None
        return np.ascontiguousarray(self.a[name] if lying is None else lying, dtype=np.int8)

    def _there(self, numbers):
        """Numbers of the machine's, on the card: a copy of them even where the card is the machine itself (what
        is mapped from a file is not kept beyond this)."""
        return self.card.t.from_numpy(numbers).to(self.card.device, copy=True)

    def _as_one(self, name) -> tuple:
        """The matrices a product is of, by name: one; or several of one shape that are kept alike (a layer's
        experts'), whose rows then lie one matrix's after another's as those of one taller matrix, of which a
        position takes its own matrix's. Kept alike: all 8 bits a weight, or all in runs of one kind."""
        names = (name,) if isinstance(name, str) else tuple(name)
        if len({(self.in_runs.get(each), self.shapes[each + ".w"]) for each in names}) > 1:
            raise ValueError(f"{names[0]} and the others of its layer are not of one shape and kept one way (8 bits a weight, or in runs of one kind): "
                             "a card's core takes a layer's experts as one matrix")
        return names

    def _lying_as_one(self, names: tuple, part: str, kind):
        """What several matrices' files have under ``part``, one after another, as numbers of ``kind``."""
        each = [self._weights(f"{name}.{part}") if part == "w" else self.a[f"{name}.{part}"] for name in names]
        return np.ascontiguousarray(each[0] if len(each) == 1 else np.concatenate(each), dtype=kind)

    def _lying_in_runs(self, names: tuple) -> dict:
        """The arrays of matrices kept in runs (several as one) as their files have them, by what follows a
        matrix's name; refused where a core's sums have no room for them. What each row's weights come to is kept
        (``reaches``)."""
        kind = self.in_runs[names[0]]
        types = {"small": np.uint8, "run.scale": np.int8, "run.less": np.uint8, "block.scale": np.int32, "block.less": np.int32}
        lying = {part: self._lying_as_one(names, part, types[part]) for part in by_runs.parts_of(kind)}
        self.reaches[names] = self.card.checks.past_limits(names[0], kind, self.shapes[names[0] + ".w"][1], lying["block.scale"], lying.get("run.scale"),
                                                           lying.get("run.less"), lying.get("block.less"))
        return lying

    def _reach(self, names: tuple):
        """The most a row's sum of a product of these matrices can be, either way: each row's where they are kept
        in runs (by their scales), else one number for all (so many 8-bit weights)."""
        if names[0] not in self.in_runs:
            return self.shapes[names[0] + ".w"][1] * 128 * by_runs.value_most(self.mix)
        if names not in self.reaches:
            self._lying_in_runs(names)
        return self.reaches[names] * by_runs.VALUE_MOST

    def _packed(self, name) -> dict:
        """A matrix kept in runs of small whole numbers (or several as one: ``_as_one``), on the card as its file
        has it: the small numbers still packed, a run's scale and offset a byte each, a super-block's scales 32
        bits. (Unpacked to a byte a weight it would take the card twice the memory or more, which is what keeping
        it so was for.)"""
        names = self._as_one(name)
        kind, t = self.in_runs[names[0]], self.card.t
        lying = self._lying_in_runs(names)
        made = {part: self._there(lying.pop(part)) for part in by_runs.parts_of(kind)}
        made["kind"] = kind
        if "run.less" in made:  # (the library has no shifts of unsigned bytes beyond these; an offset is read as a whole number)
            made["run.less"] = made["run.less"].to(t.int16)
        return made

    def _ending(self, names: tuple, more: int, bias: bool, by=None, reach=None) -> dict:
        """What is done to each row's sum of a product of these matrices: the bias, then the shift (and half of it,
        where every row's shift is downward); and how many rows one of the matrices has. ``by``: the rows' own
        grids, where they are not this file's to say (the model's, of a product a layer for guessing takes there),
        and ``reach`` then what its rows' sums can be (``_reach``, there). A row whose sum has no room for its
        bias and shift in 64 bits is refused."""
        by = (self._lying_as_one(names, "f", np.int64) if by is None else np.asarray(by).astype(np.int64)) + more
        added = self._lying_as_one(names, "b", np.int64) if bias else None
        self.card.checks.without_room(names[0], self._reach(names) if reach is None else reach, by, added, by_grids.room_after(names[0], self.streams), *by_grids.shared_after(names[0], self.streams))
        down = bool((by > 0).all())
        made = {"by": self.whole(by), "half": self.whole(1 << (by - 1) if down else np.zeros_like(by)), "down": down, "rows": len(by) // len(names)}
        if bias:
            made["b"] = self.whole(added)
        return made

    def _product_in_runs(self, name, more: int, bias: bool, packed: dict | None = None) -> dict:
        """A product of such a matrix (``packed``: as another piece already has it on the card), and what is done to each row's sum."""
        runs = self._packed(name) if packed is None else packed  # (first: what its rows' sums can be is reckoned as it is read)
        return {**self._ending(self._as_one(name), more, bias), "run": by_runs.VALUES_RUN, "runs": runs}

    def _unpacked(self, kind: int, packed):
        """A kind's small numbers (super-blocks x bytes, as the file packs them) as whole numbers a byte each: super-blocks x runs x a run's length."""
        t = self.card.t

        def halves(of):  # 32 bytes hold two runs of 32: the low halves the first, the high halves the second
            pairs = of.reshape(-1, 4, 32)
            return t.stack([pairs & 15, pairs >> 4], 2).reshape(-1, 8, 32)

        if kind == 0:
            return halves(packed).to(t.int8)
        if kind == 1:  # the fifth bits first: bit j of byte i is the fifth bit of number i of run j
            fifth = t.stack([(packed[:, :32] >> bit) & 1 for bit in range(8)], 1)
            return (halves(packed[:, 32:]) + 16 * fifth).to(t.int8)
        if kind == 2:  # low four bits, then top pairs: each half of the super-block as four stretches of 32 numbers; a number is its six bits less 32
            low, high = packed[:, :128].reshape(-1, 2, 64), packed[:, 128:].reshape(-1, 2, 32)
            first, second = low[:, :, :32], low[:, :, 32:]
            six = t.stack([(first & 15) | ((high & 3) << 4), (second & 15) | (((high >> 2) & 3) << 4), (first >> 4) | (((high >> 4) & 3) << 4), (second >> 4) | (((high >> 6) & 3) << 4)], 2)
            return (six.reshape(-1, 16, 16).to(t.int16) - 32).to(t.int8)
        if kind == 4:  # top bits, then low pairs: each half's 32 bytes of pairs are its four stretches of 32 numbers, a pair a stretch; a number is its three bits less 4
            top, low = packed[:, :32], packed[:, 32:].reshape(-1, 2, 32)
            three = t.stack([((low[:, half] >> (2 * pair)) & 3) | (((top >> (4 * half + pair)) & 1) << 2) for half in range(2) for pair in range(4)], 1)
            return (three.reshape(-1, 16, 16).to(t.int16) - 4).to(t.int8)
        return packed.view(t.int8).reshape(-1, 1, 32)

    def _totals_in_runs(self, held: dict, narrow, step, rows=None):
        """Each row's sum of weights kept in runs against each position's narrowed values, exactly: positions x rows.

        ``narrow``: runs of 32 columns x positions x 32; ``step``: as many x positions x 1. ``rows``: positions x
        as many, the rows each position is summed against, where it is not all of them (a position against its
        own expert's). Some rows at a time (or, where each has rows of its own, some positions): their small
        numbers are unpacked, and every run of them is summed against its columns of the values by the library's
        product of matrices. A run's sum is at most 128 x 127 x 32, far below 2^24, so 32-bit floating point
        holds it exactly. All that follows is whole numbers: the run's scale, the values' step, a super-block's
        runs added up, the super-block's scale; and for the offsets the step times the sum of a run's values,
        the same for every row."""
        t = self.card.t
        kind = held["kind"]
        run, to_a_block, size, scaled, offsets = by_runs.KINDS[kind]
        value_runs, positions, _ = narrow.shape
        blocks = held["small"].shape[1] // size
        share = by_runs.VALUES_RUN // run  # runs of the weights to a run of the values
        # the values a run of the weights' at a time: weight runs x its columns x positions
        values = narrow.reshape(value_runs, positions, share, run).permute(0, 2, 3, 1).reshape(value_runs * share, run, positions)
        steps = step.reshape(value_runs, positions)
        by = steps.repeat_interleave(share, 0).T.reshape(positions, 1, blocks, to_a_block)
        taken = (narrow.sum(-1).long() * steps).T.reshape(positions, 1, blocks, to_a_block) if offsets else None

        def ended(sums, some, of):
            """``sums``: some positions x rows x the weights' runs; ``of``: what is kept under a name for those
            rows, as whole numbers: 1 or as many positions x rows x what a row has of it."""
            if scaled:
                sums = sums * of("run.scale")
            total = ((sums.reshape(*sums.shape[:2], blocks, to_a_block) * by[some]).sum(-1) * of("block.scale")).sum(-1)
            if offsets:  # (whole numbers a card multiplies one by one: its products of matrices are of floating point only)
                less = of("run.less")
                total = total - ((less.reshape(*less.shape[:2], blocks, to_a_block) * taken[some]).sum(-1) * of("block.less")).sum(-1)
            return total

        out = []
        if rows is None:
            count = held["small"].shape[0]
            some = max(1, FLOATS_AT_ONCE // (16 * value_runs * share * max(positions, run)))  # rows at a time: their sums as 64-bit numbers, a run's and a position's each
            for first in range(0, count, some):
                last = min(first + some, count)
                q = self._unpacked(kind, held["small"][first:last].reshape(-1, size)).reshape(last - first, blocks * to_a_block, run)
                sums = t.bmm(q.permute(1, 0, 2).float(), values).long()  # weight runs x rows x positions
                out.append(ended(sums.permute(2, 1, 0), slice(None), lambda part: held[part][first:last].long()[None]))
            return out[0] if len(out) == 1 else t.cat(out, 1)
        each = rows.shape[1]
        some = max(1, FLOATS_AT_ONCE // (8 * each * value_runs * share * run))  # positions at a time: each one's rows unpacked, and as floating point
        for first in range(0, positions, some):
            last = min(first + some, positions)
            mine = rows[first:last].reshape(-1)
            q = self._unpacked(kind, held["small"].index_select(0, mine).reshape(-1, size)).reshape(last - first, each, blocks * to_a_block, run)
            sums = t.matmul(q.permute(0, 2, 1, 3).float(), values[:, :, first:last].permute(2, 0, 1)[..., None])[..., 0].long()  # positions x weight runs x rows
            out.append(ended(sums.permute(0, 2, 1), slice(first, last), lambda part: held[part].index_select(0, mine).long().reshape(last - first, each, -1)))
        return out[0] if len(out) == 1 else t.cat(out, 0)

    def _rows_multiplied_out(self, held: dict, rows):
        """Some rows of a matrix kept in runs as their weights multiplied out (a token's row of a table kept so): as many x columns."""
        kind = held["kind"]
        run, to_a_block, size, scaled, offsets = by_runs.KINDS[kind]
        count = rows.shape[0]
        q = self._unpacked(kind, held["small"].index_select(0, rows).reshape(-1, size)).reshape(count, -1, to_a_block, run).long()
        by = held["block.scale"].index_select(0, rows).long()[:, :, None]
        if scaled:
            by = by * held["run.scale"].index_select(0, rows).long().reshape(count, -1, to_a_block)
        out = q * by[:, :, :, None]
        if offsets:
            out = out - (held["block.less"].index_select(0, rows).long()[:, :, None] * held["run.less"].index_select(0, rows).long().reshape(count, -1, to_a_block))[:, :, :, None]
        return out.reshape(count, -1)

    def _product(self, name, more: int, bias: bool, at_once: bool = True) -> dict:
        """A product's weights as one small matrix per run of columns (as floating point, runs x run x rows, which
        is how the library takes them after the values; as bytes, runs x rows x run with each row filled out to
        whole pieces, which is how a kernel reads a row; or both), and what is done to each row's sum: the bias,
        then the shift (and half of it, where every row's shift is downward).

        The weights go to the card as they lie in the file and are laid out there, a run at a time: laying them out
        is only moving bytes, which the card does in no time and the machine takes longer over than over reading
        them. For as long as that takes they are on the card twice. ``at_once``: whether the card has the memory
        for that; where not, each run is put together on the machine and sent by itself."""
        names = self._as_one(name)  # (one matrix, or several as one taller one)
        if names[0] in self.in_runs:
            return self._product_in_runs(names, more, bias)
        t, kept, device = self.card.t, self.card.weights, self.card.device
        w = self._lying_as_one(names, "w", np.int8)
        outs, cols = w.shape
        runs, run = self._runs(cols)
        wide = run + -run % PIECE
        made = {**self._ending(names, more, bias), "run": run}
        as_it_lies = self._there(w) if at_once else None
        as_bytes = at_once and (runs, wide) == (1, cols)  # one run of whole pieces: laid out as bytes is as it lies
        if kept != "bytes":
            made["w"] = t.zeros((runs, run, outs), dtype=t.float32, device=device)
        if kept != "floats":
            made["bytes"] = as_it_lies.reshape(1, outs, cols) if as_bytes else t.zeros((runs, outs, wide), dtype=t.int8, device=device)
        if "w" in made or ("bytes" in made and not as_bytes):
            for r in range(runs):  # rows x the run's columns; the last run may have fewer, and the rest of it stays nothing
                part = as_it_lies[:, r * run:(r + 1) * run] if at_once else self._there(np.ascontiguousarray(w[:, r * run:(r + 1) * run]))
                if "w" in made:
                    made["w"][r, :part.shape[1]] = part.T
                if "bytes" in made and not as_bytes:
                    made["bytes"][r, :, :part.shape[1]] = part
        return made

    def _sums(self, held, narrow, rows=None):
        """A product's rows against the values, by the card's library: runs x positions x rows, whole numbers.
        Weights kept only as bytes are made floating point for it, no more of them at a time than said.
        ``rows``: positions x as many, the rows each position is summed against, where it is not all of them."""
        t = self.card.t
        if rows is not None:
            return self._sums_of_each(held, narrow, rows)
        if "w" in held:
            return t.matmul(narrow, held["w"]).long()
        kept, run, values = held["bytes"], held["run"], narrow.swapaxes(1, 2)
        runs, rows, _ = kept.shape
        some = max(1, FLOATS_AT_ONCE // (4 * runs * run))  # the bytes lie row by row, so the rows come first here and the positions after
        sums = [t.matmul(kept[:, first:first + some, :run].float(), values) for first in range(0, rows, some)]
        return (sums[0] if len(sums) == 1 else t.cat(sums, 1)).swapaxes(1, 2).to(t.int64, memory_format=t.contiguous_format)

    def _sums_of_each(self, held, narrow, rows):
        """Each position's values against rows of its own: runs x positions x as many rows. Some positions at a
        time, each one's rows of the weights gathered for it as floating point; a run's sum is exact there as it
        is where every position takes every row."""
        t = self.card.t
        runs, positions, run = narrow.shape
        each = rows.shape[1]
        some = max(1, FLOATS_AT_ONCE // (4 * runs * run * each))
        out = []
        for first in range(0, positions, some):
            mine, values = rows[first:first + some].reshape(-1), narrow[:, first:first + some]
            count = values.shape[1]
            if "w" in held:  # runs x run x rows: for each position, its rows' columns of that
                weights = held["w"].index_select(2, mine).reshape(runs, run, count, each).permute(0, 2, 1, 3)
                out.append(t.matmul(values[:, :, None, :], weights)[:, :, 0])
            else:  # runs x rows x a row filled out to whole pieces
                weights = held["bytes"].index_select(1, mine)[:, :, :run].reshape(runs, count, each, run).float()
                out.append(t.matmul(weights, values[..., None])[..., 0])
        return (out[0] if len(out) == 1 else t.cat(out, 1)).long()

    def hold(self, piece) -> None:
        if piece in self.kept:
            return
        if piece == "entering" and (self.enters is None or not self.tables):
            raise ValueError("nothing enters a model as a layer for guessing: its file says none of it, or it was not opened as one")
        free, room = self.card.free(settled=True), self.room_for(piece)
        if free is not None and room + LEFT_FREE > free:
            raise MemoryError(f"the card has {free / 2**30:.2f} GiB of its own memory free, and this piece of the model takes {room / 2**30:.2f}")
        at_once = free is None or room + self._twice(piece) + LEFT_FREE <= free  # room for a product's weights twice while they are laid out
        if piece == "entering":
            # What enters a layer for guessing: the two matrices, the gains of what each sums, what stands under each
            # root, and every token's shift onto the grid its row is read on, which is the model's and not this layer's.
            of = self.enters
            self.kept[piece] = {
                "token": self._product("enter.token", of.products["token"], False, at_once), "stream": self._product("enter.stream", of.products["stream"], False, at_once),
                "token.gain": self.whole(self.a["enter.token.G"]), "stream.gain": self.whole(self.a["enter.stream.G"]),
                "floor": tuple(tuple(int(n) for n in row) for row in self.a["enter.floor"]),
                "by": self.whole(by_grids.of_tokens(self.tables[1]["embed.f"], of.first))}
        elif self.tables and piece in ("table", "scores"):
            theirs = self.tables[0].kept.get(piece)
            if theirs is None:
                raise ValueError("the model this layer is of does not hold " + ("its token table" if piece == "table" else "what its scores are taken against")
                                 + ", which the layer reads there")
            if piece == "table":  # (nothing of its own: what enters the layer reads the model's rows by a shift of its own, kept with that)
                self.kept[piece] = {}
            else:  # the model's product, its weights where the model keeps them, by this layer's own shifts
                head = {**theirs["head"], **self._ending((self.head_key,), self.shifts.scores, False, by=self.tables[1][self.head_key + ".f"], reach=self.tables[0]._reach((self.head_key,)))}
                self.kept[piece] = {"head": head, **self._mixings_held(piece, at_once)}
        elif piece == "table":
            table = {"runs": self._packed("embed")} if "embed" in self.in_runs else {"w": self._there(self._weights("embed.w"))}
            self.kept[piece] = {**table, "by": self.whole(by_grids.of_tokens(self.a["embed.f"], self.shifts.first))}
        elif piece == "scores":
            if self.head_key == "embed" and "embed" in self.in_runs:  # against the token table itself, kept in runs: the same numbers, not another copy of them
                self.hold("table")
                self.kept[piece] = {"head": self._product_in_runs("embed", self.shifts.scores, False, self.kept["table"]["runs"])}
            else:
                self.kept[piece] = {"head": self._product(self.head_key, self.shifts.scores, False, at_once)}
            self.kept[piece].update(self._mixings_held(piece, at_once))
            if self.bends is not by_chance.AS_THEY_ARE:
                self.kept[piece]["bent"] = self.whole(self.bends.table)
        else:
            n = piece
            held = {short: self._product(f"{n}.{short}", more, bias, at_once) for short, bias, more in self._products(n)}
            held["curve"] = self.whole(self.a[f"{n}.curve"])
            if self.experts:  # every expert's gates as one product, their ups as another, their downs as a third
                held["experts"] = {short: self._product(names, more, bias, at_once) for short, names, bias, more in self._experts(n)}
            if self.beside:  # the experts' own curve; and the router's rows as they are, in pieces of columns, with each row's shift
                held["experts.curve"] = self.whole(self.a[f"{n}.experts.curve"])
                held["route"] = {"w": self._in_pieces(self.a[f"{n}.route.w"]),
                                 "by": self.whole(by_grids.of_rows(f"{n}.route", self.a[f"{n}.route.f"], self.shifts.layers[n].beside.route,
                                                                   self.shapes[f"{n}.route.w"][1] * by_grids.ASKED_MOST * 127))}
            if self.shared:
                held["shared.curve"] = self.whole(self.a[f"{n}.shared.curve"])
            for name in self._gains(n):
                held[name] = self.whole(self.a[f"{n}.{name}"])
            if self.kinds[n] in by_grids.NORMED_AS:  # under the root of each head's query and key (and value, where it is brought to length one): the small number, and its root rounded up
                held["floors"] = {short: tuple(int(number) for number in self.a[f"{n}.{short}.floor"]) for short in ("qkv" if self.shifts.layers[n].values_normed else "qk")}
            if self.kinds[n] == by_grids.MATRIX:  # each column's weights over positions (bytes) and its shift; the number under the root of what is read
                own, (key_heads, heads, key_wide, wide, _) = self.shifts.layers[n].matrix, self.matrices
                held["taps"] = self._there(np.ascontiguousarray(self.a[f"{n}.taps.w"], dtype=np.int8))
                held["by_taps"] = self.whole(by_grids.of_rows(f"{n}.taps", self.a[f"{n}.taps.f"], np.repeat(own.by_taps, (key_heads * key_wide,) * 2 + (heads * wide,)),
                                                              self.shapes[f"{n}.taps.w"][1] * by_runs.VALUE_MOST * 127))
                held["floor"] = tuple(int(number) for number in self.a[f"{n}.read.floor"])
            held.update(self._mixings_held(piece, at_once))
            if self.table_before is not None and n == self.table_before[0]:
                held["table"] = self._table_held(n, at_once)
            self.kept[piece] = held

    def _table_held(self, n: int, at_once: bool) -> dict:
        """What is read from a table before layer ``n``, on the card: the two products a position's rows go
        through; each stream's gains for its key, for the stream it is asked with and for what was added; what
        stands under each of those three roots (None: nothing); each column's weights over positions (bytes) and
        its shift."""
        own, under = self.shifts.table, f"{n}.table"
        floors = self.a[under + ".floor"] if under + ".floor" in self.a.keys() else np.zeros((3, 2))
        return {"key": self._product(under + ".key", own.products["key"], False, at_once), "value": self._product(under + ".value", own.products["value"], False, at_once),
                **{kind + ".gain": self.whole(np.asarray(self.a[f"{under}.{kind}.G"]).reshape(self.streams, self.width)) for kind in TABLE_KINDS},
                "floors": {kind: tuple(int(number) for number in row) if int(row[0]) else None for kind, row in zip(TABLE_KINDS, floors)},
                "taps": self._there(np.ascontiguousarray(self.a[under + ".taps.w"], dtype=np.int8)),
                "by_taps": self.whole(by_grids.of_rows(under + ".taps", self.a[under + ".taps.f"], own.by_taps, self.shapes[under + ".taps.w"][1] * by_runs.VALUE_MOST * 127)),
                "root": int(self.a[under + ".root"][0]), "taps_count": int(self.a["table"][4]), "apart": int(self.a["table"][1])}

    def _products(self, layer: int) -> list:
        """The products of a layer that every position goes through, by name; whether each has a bias; and what is
        added to its rows' own grids to give their shifts. By what mixes the layer's positions, and by what its
        feed-forward step is: one gate, up and down; or a router and, where every position goes through one
        expert as well, that expert's and the row it is counted by (the other experts': ``_experts``)."""
        of = self.shifts.layers[layer]
        more = [("z", False), ("write", False), ("fade", True)] if self.kinds[layer] == by_grids.MATRIX else [("let", False)] if of.lets else []  # (a gate is summed beside the query)
        if self.chooses and self.kinds[layer] == by_grids.GATED:  # what its positions are chosen by: the small queries' and the small key's sums
            more = [*more, ("choose.q", False), ("choose.k", False)]
        # (a layer whose values are its keys' sums has no product for them)
        mixing = [(short, bias, of.products[short]) for short, bias in (*MIXING, *more) if short != "v" or not self.at[layer].v_from_k]
        if of.mixture is None:
            feed = [(short, bias, of.products[short]) for short, bias in FEED]
        else:
            feed, shared = [("route", False, of.mixture.route)], of.mixture.shared
            if shared is not None:
                feed += [("share", False, shared.share)] + [(f"shared.{short}", bias, shared.products[short]) for short, bias in FEED]
        return [(short, bias and f"{layer}.{short}.b" in self.shapes, by) for short, bias, by in (*mixing, *feed)]

    def _mixed_at(self, piece) -> tuple:
        """The places where several streams are mixed that are a piece's to keep, each under the name the piece keeps
        it by: a layer's two, and the one before the scores."""
        if self.streams == 1 or piece in ("table", "entering"):
            return ()
        return (("last", 2 * self.layers),) if piece == "scores" else (("first", 2 * piece), ("second", 2 * piece + 1))

    def _mixings(self, piece) -> list:
        """The products that mix several streams at a piece's places: the name the piece keeps each by, its
        matrix's name in the file, and what is added to its rows' own grids."""
        return [(f"{called}.{short}", f"hc{place}.{short}", more) for called, place in self._mixed_at(piece)
                for short, more in self.shifts.mixings[place].products.items()]

    def _mixings_held(self, piece, at_once: bool) -> dict:
        """... on the card, with each stream's gains at each place (streams x width)."""
        held = {called: self._product(name, more, False, at_once) for called, name, more in self._mixings(piece)}
        for called, place in self._mixed_at(piece):
            held[f"{called}.gain"] = self.whole(np.asarray(self.a["hc.G"][place]).reshape(self.streams, self.width))
            if "hc.floor" in self.a.keys():  # what stands under the root of each stream's normalisation (a file written before it was kept has none)
                held[f"{called}.floor"] = tuple(int(n) for n in self.a["hc.floor"][place])
        return held

    def _experts(self, layer: int) -> list:
        """The products of a layer's experts, each of all the experts' matrices as one: by name (gate, up, down),
        the matrices' names, whether they have a bias, and what is added to their rows' grids. None where the
        layer's feed-forward step is not a mixture."""
        of = self.shifts.layers[layer].mixture or self.shifts.layers[layer].beside  # (beside a dense step: on the experts' own grids)
        if of is None:
            return []
        return [(short, tuple(f"{layer}.e{expert}.{short}" for expert in range(self.experts)), bias and f"{layer}.e0.{short}.b" in self.shapes, of.products[short])
                for short, bias in FEED]

    def _gains(self, layer: int) -> tuple:
        """What a layer has in whole numbers besides its products and its curve, by name: the gains a head's query and
        key take (attention with a gate); what each head adds to its fading and the gains of what is read (a matrix kept)."""
        kind = self.kinds[layer]
        gains = () if kind == by_grids.ATTENTION else ("fade.A", "read.gain") if kind == by_grids.MATRIX else ("q.gain", "k.gain")  # (every kind that brings a head's query and key to length one)
        return (*gains, "choose.q.gain", "choose.k.gain") if self.chooses and self.kinds[layer] == by_grids.GATED else gains

    def kept_shapes(self) -> tuple:
        """What a layer that keeps a matrix remembers for a job, as shapes and kinds of number: every head's matrix (a
        value's column after another), its share, how coarse it stands, and what the last positions' queries, keys and
        values were summed to. As ``forward.Job`` has them, to the byte."""
        key_heads, heads, key_wide, wide, taps = self.matrices
        return (((heads, wide, key_wide), "int32"), ((heads,), "int64"), ((heads,), "int64"), ((taps - 1, 2 * key_heads * key_wide + heads * wide), "int16"))

    def remembers(self, first: int, last: int, size: int) -> int:
        """Bytes a job of layers ``first`` to ``last`` remembers in, with memory for ``size`` positions: by the position
        where a layer looks back, the same whatever was read where it keeps a matrix."""
        keeping = sum(self.kinds[n] == by_grids.MATRIX for n in range(first, last))
        fixed = sum(int(np.prod(shape)) * int(kind[3:]) // 8 for shape, kind in self.kept_shapes()) if keeping else 0
        looking = [self.at[n] for n in range(first, last) if self.kinds[n] != by_grids.MATRIX]
        return sum(2 * at.kv_heads * (kept_of(int(at.window), size) + 1) * at.head * 2 for at in looking) + keeping * fixed

    def made_once(self, first: int, last: int, room: int) -> int:
        """Bytes a job of layers ``first`` to ``last`` that may read ``room`` positions holds besides, made when it is
        opened and never anew: where positions are chosen, for each layer that looks back its groups' keys (for as
        many groups as the job may read) and the sum of the group not yet whole; and what a table gave the last
        positions, where the part has the layer it is read before."""
        looking = sum(self.kinds[n] != by_grids.MATRIX for n in range(first, last))
        for_choosing = looking * ((room // self.chooses[1] + 1) * self.chooses[3] * 2 + self.chooses[3] * 8) if self.chooses else 0
        before = self.table_before
        return for_choosing + (before[1] * self.stream_width * 2 if before is not None and first <= before[0] < last else 0)

    def a_job_holds(self, room: int) -> list[int]:
        """Bytes of the card a job that may read ``room`` positions comes to hold of each layer of the model, once
        it has read them all: its keys and values (``remembers``, with memory for all it may read: what a job's
        memory grows to, ``Memory.hold``), and what is made once (``made_once``). A job of some of the layers
        holds what those come to together: it is what ``job`` weighs when one is opened and ``Memory`` when it
        grows, layer by layer. Not in it: the passes the job is read by, which are the card's and not the job's."""
        return [self.remembers(n, n + 1, room) + self.made_once(n, n + 1, room) for n in range(self.layers)]

    # How many positions a job at rest can be taken back from the furthest it has read, where a layer keeps its last
    # positions only: what such a layer keeps beyond those it looks at (``kept_of``).
    @property
    def kept_beyond(self) -> int:
        return AT_ONCE

    def last_only(self, first=0, last=None):
        """As ``forward.Passes.last_only``: the layers of a part that look at their last positions only, of which
        a job here keeps those and a pass's more."""
        return [number for number in range(first, self.layers if last is None else last)
                if self.kinds[number] != by_grids.MATRIX and int(self.at[number].window)]

    def keeps_last(self, first=0, last=None):
        """Those layers, each with the most positions a job here keeps of it however long its text."""
        return {number: int(self.at[number].window) - 1 + AT_ONCE for number in self.last_only(first, last)}

    def let_go(self, piece) -> None:
        self.kept.pop(piece, None)
        self.recorded.clear()  # a recording reads the tensors it was made on
        if not self.kept:  # nothing of the model is left here: what PyTorch keeps of the card's memory to use again
            gc.collect()   # goes back to the card (measured: 2.2 GiB of a 1.5B model stayed with this process without it)
            self.card.maker.give_back()

    def _tensors(self, held):
        for value in held.values():
            if isinstance(value, dict):
                yield from self._tensors(value)
            elif hasattr(value, "element_size"):
                yield value

    def held(self, piece) -> int:
        theirs = {id(value) for value in self._tensors(self.kept.get("table", {}))} if piece == "scores" else set()  # the table's numbers are the table's
        if self.tables:  # (and the model's are the model's)
            theirs |= {id(value) for of in ("table", "scores") for value in self._tensors(self.tables[0].kept.get(of, {}))}
        return sum(value.numel() * value.element_size() for value in self._tensors(self.kept.get(piece, {})) if id(value) not in theirs)

    def _twice(self, piece) -> int:
        """Bytes of the card's memory a piece takes over its own while it is brought there: its largest product's
        weights as they lie in the file, which are on the card beside what is laid out of them."""
        if piece == "table":
            return 0
        if piece == "entering":
            products = [("enter.token",), ("enter.stream",)]
        elif piece == "scores":
            products = [] if self.tables else [(self.head_key,)]
        else:  # (a layer's experts' matrices go to the card as one)
            products = [(f"{piece}.{short}",) for short, _, _ in self._products(piece)] + [names for _, names, _, _ in self._experts(piece)]
            if self.table_before is not None and piece == self.table_before[0]:
                products += [(f"{piece}.table.key",), (f"{piece}.table.value",)]
        products += [(name,) for _, name, _ in self._mixings(piece)]
        # (a matrix kept in runs is not laid out again)
        return max((0 if names[0] in self.in_runs else sum(int(np.prod(self.shapes[name + ".w"])) for name in names) for names in products), default=0)

    def room_for(self, piece) -> int:
        def packed(name):
            """The bytes of a matrix kept in runs as the card has it: its arrays as they are, but for a run's offsets, read as 16-bit numbers."""
            each = {"small": 1, "run.scale": 1, "run.less": 2, "block.scale": 4, "block.less": 4}
            return sum(int(np.prod(self.shapes[f"{name}.{part}"])) * each[part] for part in by_runs.parts_of(self.in_runs[name]))

        def product(name, bias, theirs=False):
            """``name``: a matrix's, or those of several that go as one. ``theirs``: its weights are another
            piece's (the token table's), and are not counted here."""
            names = (name,) if isinstance(name, str) else name
            outs, cols = sum(self.shapes[each + ".w"][0] for each in names), self.shapes[names[0] + ".w"][1]
            if names[0] in self.in_runs:
                return (0 if theirs else sum(packed(each) for each in names)) + 16 * outs + (8 * outs if bias else 0)
            runs, run = self._runs(cols)
            each = (4 * run if self.card.weights != "bytes" else 0) + (run + -run % PIECE if self.card.weights != "floats" else 0)
            return runs * outs * each + 16 * outs + (8 * outs if bias else 0)

        if piece == "entering":  # the two matrices, the gains of a token's row and of the streams, every token's shift
            return product("enter.token", False) + product("enter.stream", False) + 8 * (self.width + self.stream_width) + 8 * self.vocab
        if piece == "table":
            if self.tables:  # (the model's, read where the model holds it)
                return 0
            return (packed("embed") if "embed" in self.in_runs else self.vocab * self.width) + 8 * self.vocab
        # where several streams are mixed: the products, and each stream's gains
        mixed = sum(product(name, False) for _, name, _ in self._mixings(piece)) + 8 * self.stream_width * len(self._mixed_at(piece))
        if piece == "scores":
            if self.tables:  # (the weights are the model's: each score's shift, and half of it)
                return mixed + 16 * self.vocab
            return mixed + product(self.head_key, False, theirs=self.head_key == "embed") + (8 * len(self.bends.table) if self.bends is not by_chance.AS_THEY_ARE else 0)
        more = mixed + 8 * sum(self.shapes[f"{piece}.{name}"][0] for name in self._gains(piece))
        if self.kinds[piece] == by_grids.MATRIX:
            columns, taps = self.shapes[f"{piece}.taps.w"]
            more += columns * taps + 8 * columns
        if self.table_before is not None and piece == self.table_before[0]:  # three sets of gains, the weights over positions and their shifts, the two products
            columns, taps = self.shapes[f"{piece}.table.taps.w"]
            more += 3 * 8 * self.stream_width + columns * taps + 8 * columns + product(f"{piece}.table.key", False) + product(f"{piece}.table.value", False)
        if self.shared:
            more += 8 * self.shapes[f"{piece}.shared.curve"][0]
        more += sum(product(names, bias) for _, names, bias, _ in self._experts(piece))
        if self.beside:  # the experts' curve, and the router's rows as floating point in whole pieces with a shift to each
            more += 8 * self.shapes[f"{piece}.experts.curve"][0] + 4 * self.experts * ROUTED * -(-self.width // ROUTED) + 8 * self.experts
        return 8 * self.shapes[f"{piece}.curve"][0] + more + sum(product(f"{piece}.{short}", bias) for short, bias, _ in self._products(piece))

    def a_position_takes(self, looking) -> int:
        """Bytes a job remembers of each position read, of these layers that look back (their numbers): a position's
        keys and values in each layer's own size, and where positions are chosen its share of its group's key (rounded up)."""
        chosen_by = -(-2 * self.chooses[3] // self.chooses[1]) if self.chooses else 0
        return sum(2 * 2 * self.at[number].kv_heads * self.at[number].head + chosen_by for number in looking)

    def marked_and_given_back_take(self, stands_only: int, reads_tokens: bool) -> int:
        most = max(A_FEW[-1], MOST_TAKEN_BACK) * (8 if reads_tokens else 8 * self.stream_width)
        return 3 * stands_only + 2 * most

    def a_jobs_sizes(self) -> tuple[int, int]:
        """As ``forward.Passes.a_jobs_sizes``, of a job that is handed its stream: said from the model's shapes,
        with no job made for it (one takes the card's memory, and may be refused)."""
        keeping = sum(kind == by_grids.MATRIX for kind in self.kinds)
        looking = [number for number, kind in enumerate(self.kinds) if kind != by_grids.MATRIX]
        stands_only = (keeping * sum(int(np.prod(shape)) * int(kind[3:]) // 8 for shape, kind in self.kept_shapes()) if keeping else 0) + (
            len(looking) * self.chooses[3] * 8 if self.chooses else 0)
        return self.a_position_takes(looking), self.marked_and_given_back_take(stands_only, False)

    def job(self, room: int, first: int = 0, last: int | None = None, reads_tokens: bool | None = None, gives_scores: bool | None = None) -> Memory:
        last = self.layers if last is None else last
        reads_tokens = first == 0 if reads_tokens is None else reads_tokens
        gives_scores = last == self.layers if gives_scores is None else gives_scores
        if (reads_tokens and first != 0) or (gives_scores and last != self.layers) or not 0 <= first <= last <= self.layers:
            raise ValueError(f"no such part of a model of {self.layers} layers: {first} to {last}, tokens in {reads_tokens}, scores out {gives_scores}")
        size = min(room, LOOKS_OVER[0])  # what a job starts with (``Memory``): it too is given only where room is left for passes
        remembered = self.remembers(first, last, size) + self.made_once(first, last, room)
        if not self._has_room_for(first, last, size, remembered, coming=1):
            raise MemoryError("the card has no memory of its own left for another job: " + self._short_of(first, last, size, remembered, coming=1))
        made = Memory(self, room, first, last, reads_tokens, gives_scores)
        self.jobs.add(made)
        return made

    def _short_of(self, first: int, last: int, size: int, remembered: int, coming: int = 0) -> str:
        """What a job was turned away for, in figures (those ``_has_room_for`` weighed): whoever reads the refusal
        sees what took the card's room. What the job would remember; each pass room is kept for, and whether
        that is what the pass holds, what it took when it was last made, or this core's sum for one never made
        (raised by as much as the worst made so far was over its sum); and of the card's memory, what this
        process holds and for what, and what others use. The parts the card told come to the whole of it, so
        that memory nothing here accounts for shows as the difference."""
        def of(name):
            if name[0] == "scores":
                called = f"the scores of {name[1]}"
            elif name[0] == "together":
                called = f"{name[2]} jobs' layers over {name[3]} places"
            else:
                called = f"{name[4]} positions over {name[5]} places"
            if name in self.recorded:
                return f"{called}: kept, {megabytes(self.recorded[name]['bytes'])}"
            if name in self.took:
                return f"{called}: {megabytes(self._to_make(name))}, as making it took"
            over = self.over.get("scores" if name[0] == "scores" else "layers", (1.0, 1.0))[1]
            return f"{called}: {megabytes(self._to_make(name))}, reckoned" + (f" at {over:.2f} times this core's sum" if over > 1.0 else "")

        wanted, choosing = self._passes_wanted(first, last, size, coming)
        card, free = self.card, self.card.free(settled=True)
        said = (f"it would remember {megabytes(remembered)}, and {megabytes(self._room_to_work(first, last, size, coming))} more is kept free for its passes "
                f"({'; '.join(of(name) for name in wanted)}; choosing tokens: {megabytes(choosing)}) beside the {megabytes(LEFT_FREE)} never taken, "
                f"where {megabytes(free)} is free. This model holds {megabytes(sum(self.held(piece) for piece in self.kept))} of weights here, "
                f"its jobs remember {megabytes(sum(job.nbytes for job in self.jobs))} and its passes that are kept hold "
                f"{megabytes(sum(held['bytes'] for held in self.recorded.values()))}")
        if card.memory_bytes is not None:  # (a card that tells its memory: what this process holds of it in all, and others)
            said += (f"; of the card's {megabytes(card.memory_bytes)} this process holds {megabytes(card.maker.held(card.device))} in all"
                     f" and others use {megabytes(card.others or 0)}")
        return said

    def _room_to_work(self, first: int, last: int, size: int, coming: int = 0) -> int:
        """Bytes that what jobs remember leaves free on the card, for passes to work in. A job of layers ``first``
        to ``last`` whose memory is to be of ``size`` positions gets it only if there is then still room for:
        a pass of one job reading a prompt (a job that comes, or reads on, needs one); where the jobs are of the
        whole model and there are several, the pass they share, all of them together (those there are and
        ``coming``), looking back as far as the one that has read most; and, each time that is played, choosing
        their tokens. What the passes that are kept hold counts towards the first two: they are those passes, or
        give way to them (``_kept``). Without this, what jobs remember fills the card to the last, the pass they
        need next cannot be made, and all of them fall to passes of fewer or of one: far worse than one job
        turned away, which can go elsewhere."""
        wanted, choosing = self._passes_wanted(first, last, size, coming)
        # Those of them that are kept hold their memory already; the others are still to be made, and what is kept
        # of other passes gives way to them.
        to_make = sum(self._to_make(name) for name in wanted if name not in self.recorded)
        gives_way = sum(held["bytes"] for name, held in self.recorded.items() if name not in wanted)
        return max(to_make - gives_way, 0) + choosing

    def _passes_wanted(self, first: int, last: int, size: int, coming: int = 0) -> tuple[list, int]:
        """The passes room is kept for (``_room_to_work``), by the names they are kept under, and the bytes
        choosing their tokens takes."""
        alike = [other.size for other in self.jobs if (other.first, other.last) == (first, last)]
        count, ends = len(alike) + coming, last == self.layers
        furthest = max([size, *alike])  # a pass looks back as far as the one of its jobs that has read most
        # (as far as the pass that is made does, ``_through_played_back``: where what a job remembers is read where
        # it lies and positions are chosen, over the chosen and no more however much the job remembers. Room kept
        # for a pass over every place there, which is never made, turned a long read away on a card that had it:
        # the card says what a read takes by the pass that is made, ``reading_takes``.)
        looks = self._looks_over(furthest) if self.lies is not None else furthest
        wanted, choosing = [self._of_one(first, last, first == 0, furthest, AT_ONCE, looks), *([("scores", 1)] if ends else [])], self._choosing(1) if ends else 0
        if first == 0 and ends and count > 1:  # (jobs of a part of the model do not share passes)
            together = next((rows for rows in TOGETHER if rows >= count), TOGETHER[-1])
            wanted, choosing = [*wanted, self._of_several(furthest, together, looks), ("scores", together)], self._choosing(together)
        return wanted, choosing

    def _has_room_for(self, first: int, last: int, size: int, remembered: int, coming: int = 0) -> bool:
        """Whether the card has ``remembered`` bytes of its own for what a job of these layers is to remember of
        ``size`` positions (one that comes, ``coming``; or one that reads on), with room left for the passes the
        jobs then need. Where it has not as it stands: places nobody sits in any more go first; then passes that
        are kept and that those jobs do not need next (``_to_go`` says in what order), until it has. They are a
        way to be faster, made again when they are wanted; a job turned away for them could go nowhere on this
        card however long it waited (after a few long prompts what was kept of their passes stood in the way of
        every job that came). None goes where all of them together would not be enough."""
        def short():
            free = self.card.free(settled=True)
            return free is not None and remembered + self._room_to_work(first, last, size, coming) + LEFT_FREE > free

        if not short():
            return True
        self._without_empty_places()
        if not short():
            return True
        wanted, choosing = self._passes_wanted(first, last, size, coming)
        others = self._to_go(but=wanted)
        still_to_make = sum(self._to_make(name) for name in wanted if name not in self.recorded)
        if remembered + still_to_make + choosing + LEFT_FREE > self.card.free(settled=True) + sum(self.recorded[name]["bytes"] for name in others):
            return False
        for name in others:
            del self.recorded[name]
            self.forgot += 1
            gc.collect()
            if not short():
                return True
        return not short()

    # -- what a pass takes of the card: told by the card once the pass has been kept, reckoned before that

    def _of_one(self, first: int, last: int, reads_tokens: bool, memory: int, positions: int, looks_over: int) -> tuple:
        """The name one job's pass is kept under: the part of the model, how many positions it is of and how far
        it looks back; and, where what the job remembers is read out of a seat and not where it lies, the size
        of that memory."""
        return (first, last, reads_tokens, "where it lies" if self.lies is not None else memory, positions, looks_over)

    def _of_several(self, memory: int, size: int, looks_over: int) -> tuple:
        """The name a pass of ``size`` jobs' layers is kept under (their scores are ``("scores", size)``)."""
        return ("together", "where they lie" if self.lies is not None else memory, size, looks_over)

    def _said(self, name: tuple) -> int:
        """Bytes the pass of this name holds once kept, by a sum of this core's own: what stands in for the
        card's word until the pass has been made. For the layers: what the steps of a layer keep of each position
        while they work (the widest are the feed-forward step's inner numbers, several times over; more times
        where they are those of the experts chosen for the position), what each head keeps of every place while
        it looks back, and, where what the jobs remember is gathered for the pass and not read where it lies,
        that as the steps take it. For scores: so much a score.

        The numbers in it were set by the passes of six models on one card (dense, keeping matrices, mixtures of
        experts, one with several streams; passes of one job of 1, 64 and 256 positions over 64 to 8,192 places,
        and of 4, 16 and 64 jobs of the smallest), so that none held more than this says: those of 64 positions
        or jobs and more held 0.66 to 0.99 of it, the smallest as little as a tenth. The two mixtures had
        experts of one size, and one model had several streams: for those the numbers are one model's. A model in
        later forms of its steps holds more of each, by one model's passes (``HELD``). On other models and cards
        the sum is only where to start: ``_takes``."""
        if name[0] == "scores":
            return HOLDS_AT_LEAST + 18 * self.vocab * name[1]
        positions, looks_over, jobs = (name[2], name[3], name[2]) if name[0] == "together" else (name[4], name[5], 1)
        # Of the layer that has the most before it: one that looks at its last positions only has no more places
        # than its positions can see between them (``looked_over``; positions of several jobs are each of a text
        # of its own), whatever the text's length.
        places = [looked_over(int(at.window), 1 if name[0] == "together" else positions, looks_over) for at in self.at]
        as_they_lie = 0
        if self.in_stretches and self.lies is None:  # (and of many places, a stretch at a time: ``_attend_in_stretches``)
            # (several jobs' are first brought together as they are remembered, 16 bits a number, keys and values)
            as_they_lie = 4 * jobs * max((at.kept * over for at, over in zip(self.at, places) if at_a_time(over) < over), default=0) if name[0] == "together" else 0
            places = [at_a_time(over) for over in places]
        kept, asks = max(at.kept * over for at, over in zip(self.at, places)), max(at.heads * (over + 1) for at, over in zip(self.at, places))
        fed, fed_of_experts, looked_at, remembered, at_least = HELD[self.first_forms]
        gathered = 0 if self.lies is not None else remembered * jobs * kept
        key_heads, heads, key_wide, wide, _ = self.matrices  # (where layers keep a matrix: a position's sums, values and what it reads, several times over)
        several = STREAMS_HOLD * positions * self.stream_width if self.streams > 1 else 0  # (the streams normalised, narrowed, and a weight for every number of each)
        by_library = MATRIX_BY_LIBRARY * jobs * heads * wide * key_wide if self.matrix_alone else 0  # (a job's matrices of one layer, while a position changes them)
        if self.chooses_alone:  # (the groups scored for every position: as many groups as the places looked over make)
            _, group, queries, small = self.chooses
            by_library += (CHOOSING_BY_LIBRARY * positions * queries + KEYS_BY_LIBRARY * jobs * small) * (looks_over // group)
        return ((HOLDS_AT_LEAST if at_least is None else at_least) + (fed_of_experts if self.experts else fed) * self.fed * positions + looked_at * positions * asks + gathered + as_they_lie
                + 40 * positions * (key_heads * key_wide + heads * wide) + several + by_library)

    def passes_to_come(self, positions: int | None = None) -> int:
        """Bytes this model's passes come to on the card once a job has read the longest text the model can
        (``positions``: one of so many, where it is for no longer ones that the model is laid out), a
        piece at a time, and written after it: the passes of ``AT_ONCE`` positions that look back over each
        length there is (the first of ``LOOKS_OVER`` that holds what was read, then each size the job's memory
        grows to), and the pass of one position; what each holds (``_takes``: as it was found where it has been
        made, else by this core's sum); and what the card takes beside every recording it keeps
        (``BESIDE_A_PASS``, for as many as are kept, ``KEPT``: that is taken for each whatever it holds, and is
        not given back when it goes). It does not depend on how many of the model's layers are here: a pass
        goes through them one after another in the same room. What a card says for its passes before any is
        made (``Card.room_bytes``).

        Not in it: the passes of a few positions a talk of short turns makes at each length, and the passes
        several jobs share. They are kept while the card has room and go, the ones used longest ago first, when
        it has not (``_has_room_for``, ``_kept_give_way``); the ``KEPT`` that are kept are the latest used, not
        the largest, so room for the sixteen largest would be layers the card could have held and would spare
        no pass being made again."""
        size = self.positions if positions is None else min(positions, self.positions)
        grown = [LOOKS_OVER[0]]
        while grown[-1] < size:  # (what a job remembers in grows so, past the length read: ``Memory.hold``)
            grown.append(min(2 * grown[-1], self.positions))
        size = grown[-1]
        over = sorted({min(places, size) for places in (*LOOKS_OVER, *grown) if places >= min(AT_ONCE, size)})
        looks = list(dict.fromkeys(self._looks_over(places) if self.lies is not None else places for places in over))
        names = [self._of_one(0, self.layers, True, size, min(AT_ONCE, size), places) for places in looks] + [self._of_one(0, self.layers, True, size, 1, looks[-1])]
        # A model whose layer for guessing was opened here says that layer's too: it reads every position the model
        # reads, in passes of its own, kept beside the model's (they do not give way to one another).
        layer = self.guessed_by() if self.guessed_by is not None else None
        holds = self._takes if positions is None else self._to_hold
        return sum(holds(name) for name in names) + BESIDE_A_PASS * KEPT + (layer.passes_to_come(positions) if layer is not None else 0)

    def _to_hold(self, name: tuple) -> int:
        """What a layout keeps for the pass of this name, of the layers whatever their number: what it held where it was
        made, over these layers or some others; else this core's sum for it, and ``NOT_MADE_YET`` of it."""
        if name in self.took:
            return self.took[name][0]
        alike = [held for other, (held, _) in self.took.items() if other[0] not in ("scores", "together") and other[3:] == name[3:]
                 and other[1] - other[0] >= min(SAME_FROM_LAYERS, self.layers)]
        return max(alike) if alike else max(self._takes(name), self._said(name) * NOT_MADE_YET // 100)

    def reading_takes(self, positions: int) -> int:
        """Bytes of the card one job cannot do without, beside the weights and what it remembers, to read a text
        of ``positions`` (longer than the model reads: its longest) and write after it: the most any one of that
        read's passes takes to make (``_to_make``) of the pass of ``AT_ONCE`` positions that looks back over all
        the job then remembers, and the pass of one that does; what the scores of one job take beside it, and
        choosing a token by them; and what the card takes beside every recording it keeps (``BESIDE_A_PASS``,
        for ``KEPT``). The passes that are kept give way to one that is being made
        (``_has_room_for``), so it is the largest of them and not what they all come to (``passes_to_come``,
        which is what a card that keeps every one of them has taken). It does not depend on how many of the
        model's layers are here. With the model's layer for guessing, that layer's too: its passes are made
        beside the model's."""
        size, memory = min(positions, self.positions), LOOKS_OVER[0]
        while memory < size:  # (what a job remembers in grows so: ``Memory.hold``)
            memory = min(2 * memory, self.positions)
        looks = self._looks_over(memory) if self.lies is not None else memory
        most = max(self._to_make(self._of_one(0, self.layers, True, memory, count, looks)) for count in (min(AT_ONCE, memory), 1))
        # (and what the model ends in, beside that pass: the scores of one job and choosing its token. A job is given
        # its memory only where there is room for these too, ``_passes_wanted``: said without them, a card filled
        # by this figure turned away the very job it was filled for.)
        ending = self._to_make(("scores", 1)) + self._choosing(1)
        layer = self.guessed_by() if self.guessed_by is not None else None
        return most + ending + BESIDE_A_PASS * KEPT + (layer.reading_takes(positions) if layer is not None else 0)

    def _takes(self, name: tuple) -> int:
        """Bytes the pass of this name holds once it is kept. What it held when it was made, where it has been (a
        pass holds the same each time it is made). Else this core's sum for it, raised by as much as the worst
        pass of its kind made so far held over its own sum: never lowered, since room kept for nothing costs a
        job its place, and room not kept costs every job its pass."""
        if name in self.took:
            return self.took[name][0]
        said, over = self._said(name), self.over.get("scores" if name[0] == "scores" else "layers", (1.0, 1.0))[0]
        return said if over <= 1.0 else int(said * over) + 1

    def _to_make(self, name: tuple) -> int:
        """Bytes it takes of the card at most to make the pass of this name and keep it: as the card told it when
        it was last made; else this core's sum for it, raised by as much as the worst pass of its kind made so
        far took to make over its own sum; and no less than it will hold."""
        if name in self.took:
            return self.took[name][1]
        said, over = self._said(name), self.over.get("scores" if name[0] == "scores" else "layers", (1.0, 1.0))[1]
        return max(self._takes(name), said if over <= 1.0 else int(said * over) + 1)

    # -- the steps, on tensors that are already there

    def _shift(self, n, by):
        """n / 2^by to the nearest whole number, halves upward; ``by`` may be negative and may differ per element."""
        t = self.card.t
        if isinstance(by, int):
            return (n + (1 << (by - 1))) >> by if by > 0 else n * (1 << -by)
        down, up = t.clamp(by, min=0), t.clamp(-by, min=0)
        half = t.where(by > 0, (by * 0 + 1) << t.clamp(down - 1, min=0), by * 0)
        return ((n + half) >> down) << up

    def _halves(self, n):
        """A 16-bit number as 256 * high + low, low from 0 to 255, both as floating point."""
        high = n >> 8
        return high.float(), (n - high * 256).float()

    def _in_runs(self, v):
        """The values (mixed, where the model mixes them) as floating point in runs of columns: runs x positions x run."""
        t, a = self.card.t, self.always
        count, cols = v.shape
        if self.mix:  # sums and differences of a block's values, each with its column's sign: whole numbers below 2^24, exact
            v = t.matmul((v.float() * a["signs"][:cols]).reshape(count, cols // self.mix, self.mix), a["h"]).reshape(count, cols)
        else:
            v = v.float()
        runs, run = self._runs(cols)
        if runs * run != cols:
            v = t.cat([v, t.zeros((count, runs * run - cols), dtype=t.float32, device=v.device)], 1)
        return v.reshape(count, runs, run).swapaxes(0, 1)

    def _entering(self, v):
        """``v`` as it enters a product: 16-bit numbers. One that is not is counted and taken as nothing, as the
        rule has it (``entering`` among the steps that round): whoever takes the pass's results refuses them
        (``_refuse_what_was_not_16_bits``)."""
        past = (v > TOP) | (v < -TOP - 1)
        self.always["past"] += past.sum()
        return v.masked_fill(past, 0)

    def _refuse_what_was_not_16_bits(self) -> None:
        """Raise ``NotSixteenBits`` if a value that entered a product since this was last asked was not a 16-bit
        number: the sums after it were taken with nothing in its place, and are no pass's results."""
        said = self.always["past"]
        if int(said.item()):
            said.zero_()
            raise NotSixteenBits

    def _narrowed(self, v):
        """The values as 8-bit ones per run of columns, and each run's step. Runs x positions x run, floating point."""
        t = self.card.t
        runs = self._in_runs(self._entering(v))
        largest = runs.abs().amax(dim=-1, keepdim=True)
        # The step is divided in whole numbers. Divided in floating point by 127 it was the same step, but not the
        # same quotient on every device: a card's library may multiply by one over a number that is the same for
        # all (CUDA's does), and the last place of that is not a processor's.
        step = t.clamp(t.div(largest.long() + 126, 127, rounding_mode="floor"), min=1).float()  # a run of nothing has a step all the same
        if not self.mix:
            return t.floor((2.0 * runs + step + 0.5) / (2.0 * step)), step.long()
        # Mixed values and their steps are too large for the half-step to be enough room: the division's result is
        # set right in whole numbers by what is left over.
        twice, top = (2.0 * step).long(), (2.0 * runs + step).long()
        narrow = t.floor((2.0 * runs + step) / (2.0 * step)).long()
        left = top - narrow * twice
        narrow = narrow + (left >= twice).long() - (left < 0).long()
        return narrow.float(), step.long()

    def _product_of(self, narrowed, held, limit=TOP, which=None, less=None):
        """A product's rows against the positions' narrowed values, ended: positions x rows. ``which``: for each
        position, the one of the matrices kept there one under another whose rows it is summed against (a
        position against its own expert); None where every position takes every row. ``less``: for each position
        (positions x 1), how much less its sums are shifted than the rows' shifts say, where the values of each are
        on a grid of its own; None where they are on one grid."""
        t = self.card.t
        narrow, step = narrowed
        rows = None if which is None else which[:, None] * held["rows"] + t.arange(held["rows"], device=which.device)
        total = self._totals_in_runs(held["runs"], narrow, step, rows) if "runs" in held else (self._sums(held, narrow, rows) * step).sum(dim=0)
        of = (lambda each: each) if rows is None else (lambda each: each[rows])  # a row's own numbers: every row's, or those of each position's rows
        if "b" in held:
            total = total + of(held["b"])
        if less is not None:  # (a row's shift less a position's can be upward: nothing is known of it beforehand)
            out = self._shift(total, of(held["by"]) - less)
        else:
            out = (total + of(held["half"])) >> of(held["by"]) if held["down"] else self._shift(total, of(held["by"]))
        return out if limit is None else t.clamp(out, -limit, limit)

    def _norm(self, h, gain, bare, by, floor=None):
        """``bare``: the shift that puts a row over its root on its grid; ``by``: the one after the gains. ``floor``:
        a number that stands under the root beside the row's squares and its root rounded up (which counts as part
        of the row for how far the row is brought down), where a model adds one and a row can be small."""
        t = self.card.t
        largest, under = self._with_floor(h, floor)
        return t.clamp(self._shift(self._over_root(h, largest, bare, under=under, wide=self.wide) * gain, by), -TOP, TOP)

    def _with_floor(self, h, floor):
        """Each row's largest number, either way, and what stands under its root beside its squares (None: nothing).
        ``floor``: a number and its root rounded up, which counts as part of the row; or None."""
        t = self.card.t
        largest = h.abs().amax(dim=-1, keepdim=True)
        return (largest, None) if floor is None else (t.clamp(largest, min=floor[1]), t.full_like(largest, floor[0]))

    def _reads(self, h, which, layer):
        """What a step reads of a single stream: the normalisation before a layer's first half ("attn"), its second
        ("mlp"), or the scores ("last", ``layer`` 0), each row over its root with what the file has under it, and
        through its gains, in the form the file says (``ROWS``). Not narrowed."""
        a, of = self.always, self.shifts if which == "last" else self.shifts.layers[layer]
        by = a["each_" + which][layer] if "each_" + which in a else getattr(of, "by_" + which)  # one shift after the gains, or a column its own
        floor = self.floors[which][layer] if which in self.floors else None
        return self.to_gains.gained(self, h, a["G_" + which][layer], getattr(of, "bare_" + which), by, floor)

    def _for_each_expert(self, narrowed):
        """The positions' narrowed values, each position's once for each expert it goes through."""
        return tuple(part.repeat_interleave(self.chosen, 1) for part in narrowed)

    def _experts_added(self, made, counts, most: int):
        """What each position's experts made, cut off at ``most`` either way, each as much as it counts, added up."""
        return (self.card.t.clamp(made, -most, most).reshape(-1, self.chosen, self.width) * counts[:, :, None]).sum(dim=1)

    def _onto(self, n, by, most):
        """n / 2^by to the nearest whole number (halves upward), cut off at +-most, whatever ``by`` is (a tensor: it
        may differ per element, and has no bound a file could not pass, a gain's own scale being part of it). More
        than 62 leaves nothing; under 0 the number is doubled -by times, and one that would pass the limit is the
        limit: the spec's ``onto``, a step for a step."""
        t = self.card.t
        down, up = t.clamp(by, 0, 62), t.clamp(-by, 0, 62)
        half = t.where(by > 0, t.ones_like(by) << t.clamp(down - 1, min=0), t.zeros_like(by))
        n = (n + half) >> down
        room = t.full_like(up, most) >> up  # the largest number that is within the limit doubled so many times
        return t.clamp(t.where(n > room, room * 0 + most, t.where(n < -room, room * 0 - most, n << up)), -most, most)

    def _length_one(self, h, gain, by):
        """Each row brought to length one (to 2^-UNIT) and multiplied by its gains: a head's query or key, where a
        layer normalises those. Its numbers may all be small, so a row is doubled first until its largest has 14
        bits (the stream's rows never are). ``by``: the shift after the gains."""
        t, a = self.card.t, self.always
        largest = h.abs().amax(dim=-1, keepdim=True)
        up = (largest < a["rows_small"]).long().sum(dim=-1, keepdim=True)
        return t.clamp(self._shift(self._over_root(h << up, largest << up, by_grids.UNIT) * gain, by), -TOP, TOP)

    def _read_to_length_one(self, h, floor):
        """Each row of what a layer that keeps a matrix read (numbers of up to 32 bits) over the root of the sum of
        its squares and of a number that stands beside them (``floor``: it and its root rounded up, which counts as
        part of the row for how far the row is doubled or brought down), to 2^-UNIT."""
        t, a = self.card.t, self.always
        largest = t.clamp(h.abs().amax(dim=-1, keepdim=True), min=floor[1])
        up = (largest < a["rows_small"]).long().sum(dim=-1, keepdim=True)
        return self._over_root(h << up, largest << up, by_grids.UNIT, under=t.full_like(up, floor[0]) << (2 * up), wide=True)

    def _once_over_root(self, h, floor, gain, by, most, wide=False):
        """Each row over the root of the sum of its squares and of ``floor`` (a number and its root rounded up, which
        counts as part of the row for how far the row is doubled or brought down; nothing and nothing where the
        file has none), each number by its gain (``gain`` None: by none), as the division leaves it, rounded once:
        onto the grid ``by`` bits past the row's own (a number, or one to each column), cut off at ``most``. No
        grid stands between the root and the gain. A row of small numbers is doubled first until its largest has
        14 bits; ``wide``: its numbers have up to 32 bits (else 24). The spec's ``over_its_root`` (lifted) and
        ``onto``, a step for a step, and the processor's ``once_over_root``.

        Whole numbers throughout: a row's number times 12 bits of the root's reciprocal and a gain of 12 bits
        has at most 31 + 13 + 12 bits, and nothing here is summed in floating point."""
        t, a = self.card.t, self.always
        largest = t.clamp(h.abs().amax(dim=-1, keepdim=True), min=floor[1])
        up = (largest < a["rows_small"]).long().sum(dim=-1, keepdim=True)
        z, f = self._divided(h << up, largest << up, t.full_like(up, floor[0]) << (2 * up), wide)
        return self._onto(z if gain is None else z * gain, f + by, most)

    def _over_root(self, h, largest, bare, under=None, wide=False):
        """Each row over the root of the sum of its squares, to 2^-bare. ``largest``: the row's largest number, either
        way. ``under``: a number added to each row's sum of squares; ``wide``: the numbers have up to 32 bits (else 24)."""
        t = self.card.t
        z, f = self._divided(h, largest, under, wide)
        return t.clamp(self._shift(z >> 12, f - 12 - bare), -TOP, TOP)

    def _divided(self, h, largest, under=None, wide=False):
        """Each row over the root of the sum of its squares, as the division leaves it: the row's numbers times 12
        bits of the root's reciprocal, and how many bits of them are after the point (positions x 1: a row its own
        count). ``largest``, ``under``, ``wide``: as ``_over_root`` takes them."""
        t, a = self.card.t, self.always
        lift = 2 * (largest >= a["rows_fit_wide" if wide else "rows_fit"]).long().sum(dim=-1, keepdim=True)  # so that the row fits 14 bits
        m = h >> lift
        total = (m * m).sum(dim=-1, keepdim=True)
        if under is not None:
            total = total + (under >> (2 * lift))
        top, low = total >> 14, total & (2**14 - 1)
        j = (top < a["sum_fits"]).long().sum(dim=-1, keepdim=True)  # so that 22 bits of the sum are used
        u = (top << (2 * j)) + (low >> (2 * (7 - j)))
        root = t.floor(t.sqrt(u.float())).long()  # u is below 2^22: the root is within one, and is set right
        root = t.where(root * root > u, root - 1, root)
        root = t.clamp(t.where((root + 1) * (root + 1) <= u, root + 1, root), min=1)
        q = t.clamp(2**22 // root, max=4096)  # 2^22 over the root: 12 bits
        return h * q, 29 - j + lift

    def _turn(self, v, cos, sin):
        """Columns turned by the position, the first half of them against the second."""
        t, half = self.card.t, v.shape[-1] // 2
        return t.clamp(self._shift(v * cos + t.cat([-v[..., half:], v[..., :half]], -1) * sin, 14), -TOP, TOP)

    def _turned(self, v, cos, sin, turned=None):
        """A head's first columns turned by the position (all of them, unless the file says how many: ``turned``, a
        layer's own; the model's where none is given); the rest pass as they are."""
        turned = self.turned if turned is None else turned
        if not turned:
            return v
        if turned == v.shape[-1]:
            return self._turn(v, cos, sin)
        return self.card.t.cat([self._turn(v[..., :turned], cos, sin), v[..., turned:]], -1)

    def _asked_of(self, q, keys):
        """Every query against every key: the sum, over a head's columns, of a query's numbers times a key's (16
        bits each, either way), to the last unit. ``q``: remembered heads x heads sharing one x positions x head;
        ``keys``: remembered heads x places x head. Gives remembered heads x heads sharing one x positions x places.

        Each number goes as two halves (256 * high + low, low from 0 to 255, high from -128 to 127), so a sum is
        four products in floating point. A term of the largest of them, low against low, is at most 255 x 255,
        and ``SCORED`` columns of that stay below 2^24, where floating point is exact; the other three are
        smaller. So a head's columns are taken ``SCORED`` at a time and the pieces added up in whole numbers
        (a head no wider is one piece)."""
        t, sums = self.card.t, None
        for asked, offered in zip(q.split(SCORED, dim=-1), keys.split(SCORED, dim=-1)):
            (qh, ql), (kh, kl) = self._halves(asked), tuple(part.swapaxes(1, 2)[:, None] for part in self._halves(offered))
            piece = t.matmul(qh, kh).long() * 65536 + (t.matmul(qh, kl).long() + t.matmul(ql, kh).long()) * 256 + t.matmul(ql, kl).long()
            sums = piece if sums is None else sums + piece
        return sums

    def _attend(self, q, keys, values, layer, hidden):
        """``q``: remembered heads x heads sharing one x positions x head; ``keys``, ``values``: remembered heads x
        places looked over x head; ``hidden``: positions x places, true where a position may not look. Gives
        remembered heads x heads sharing one x positions x head."""
        t, a = self.card.t, self.always
        by_scores, fine, by_mixed = self._shifts(layer)
        scores = t.clamp(self._shift(self._asked_of(q, keys), by_scores), -STREAM, STREAM)
        scores = t.where(hidden, -(2**40), scores)
        index = t.clamp(self._shift(scores.amax(dim=-1, keepdim=True) - scores, fine - 7), max=2560)  # how far under the best, in 128ths
        weights = self._shares(t.where(hidden, 0, a["exp"][index]))
        # A row's weights add up to no more than 2^16 / (1 - 2^-11), no weight is negative, and half a value is at
        # most 255: the sum stays below 2^24 whatever the number of positions. What is hidden weighs nothing.
        vh, vl = (part[:, None] for part in self._halves(values))
        spread = weights.float()
        mixed = t.matmul(spread, vh).long() * 256 + t.matmul(spread, vl).long()
        return t.clamp(self._shift(mixed, by_mixed), -TOP, TOP)

    def _attend_in_stretches(self, q, keys, values, layer, hidden, stretch: int):
        """As ``_attend``, of keys and values as they are remembered (16 bits), ``stretch`` places at a time: what
        is held while it works is of so many places, not of all there are before the layer. The same numbers
        come out. A position's weights are its scores under the best of them all, over the sum of them all, so
        the places are gone over three times: for the best score of each row; for the sum of what each place
        then weighs; and for the values, weighed and added up (each stretch's sum is a whole number below 2^24,
        as the sum of them all is, so adding the stretches' sums is adding whole numbers)."""
        t, a = self.card.t, self.always
        by_scores, fine, by_mixed = self._shifts(layer)
        stretches = [(begin, min(begin + stretch, keys.shape[1])) for begin in range(0, keys.shape[1], stretch)]

        def scores_of(begin, end):
            scores = t.clamp(self._shift(self._asked_of(q, keys[:, begin:end].long()), by_scores), -STREAM, STREAM)
            return t.where(hidden[..., begin:end], -(2**40), scores)

        best = None
        for begin, end in stretches:
            most = scores_of(begin, end).amax(dim=-1, keepdim=True)
            best = most if best is None else t.maximum(best, most)

        def weighing(begin, end):
            index = t.clamp(self._shift(best - scores_of(begin, end), fine - 7), max=2560)  # how far under the best, in 128ths
            return t.where(hidden[..., begin:end], 0, a["exp"][index])

        total = None
        for begin, end in stretches:
            part = weighing(begin, end).sum(dim=-1, keepdim=True)
            total = part if total is None else total + part
        k_ = (total >= a["totals"]).long().sum(dim=-1, keepdim=True)  # (as ``_shares``: each over the row's sum, to 16 bits, by a 12-bit reciprocal)
        by = 2**23 // (total >> k_)
        mixed = None
        for begin, end in stretches:
            spread = ((weighing(begin, end) * by) >> (k_ + 7)).float()
            vh, vl = (part[:, None] for part in self._halves(values[:, begin:end].long()))
            piece = t.matmul(spread, vh).long() * 256 + t.matmul(spread, vl).long()
            mixed = piece if mixed is None else mixed + piece
        return t.clamp(self._shift(mixed, by_mixed), -TOP, TOP)

    def _shares(self, e):
        """Each of a row's numbers over the row's sum, to 16 bits, by a 12-bit reciprocal."""
        total = e.sum(dim=-1, keepdim=True)
        k_ = (total >= self.always["totals"]).long().sum(dim=-1, keepdim=True)
        return (e * (2**23 // (total >> k_))) >> (k_ + 7)

    def _softmax(self, scores, fine):
        """Each score's part of the softmax over its row, to 16 bits; the scores are whole numbers of 2^-fine. As
        attention's weights are made: how far each is under the best, in 128ths, read from the table of exp."""
        t = self.card.t
        return self._shares(self.always["exp"][t.clamp(self._shift(scores.amax(dim=-1, keepdim=True) - scores, fine - 7), max=2560)])

    def _shifts(self, layer):
        """What looking back shifts by in a layer: the scores, how finely they are kept, the values added up."""
        of = self.shifts.layers[layer]
        return of.by_scores, of.fine, of.by_mixed

    def _looked_back(self, q, rows, number, layer, k, v, looks=None):
        """What the positions get from looking back in ``layer`` (the ``number``-th of the pass), their own keys
        and values written where the pass remembers them first. ``looks``: the places each looks at and the last
        of them that counts (``_places_chosen``), where that is not every place up to its own."""
        if self.lies is None:
            at = self.at[layer]
            keys, values = rows.remember(number, k, v, at)
            # (of the places a position's attention chose, where it chooses: every place the pass looks over is
            # gone through, the others hidden, which gives what going through the chosen alone does)
            hidden = rows.hiding(at) if looks is None else rows.hiding_but(at, *looks)
            # A layer with many places before it takes them a stretch at a time (the library's steps: a core
            # whose own kernels attend takes them as they are handed over).
            if self.in_stretches and at_a_time(rows.before(at)) < rows.before(at):
                return self._attend_in_stretches(q, keys, values, layer, hidden, at_a_time(rows.before(at)))
            return self._attend(q, keys.long(), values.long(), layer, hidden)
        rows.write(number, k, v)
        key_at, value_at, last, row = rows.where(number)
        if looks is not None:
            looks = rows.listed(looks[0].to(self.card.t.int32), looks[1])
            return self.lies.looked_back(q, key_at, value_at, looks[1], self.always["exp_32"], row, *self._shifts(layer), looks=looks[0])
        return self.lies.looked_back(q, key_at, value_at, last, self.always["exp_32"], row, *self._shifts(layer))

    GROUPS_BITS = 18  # a group's score is told from the next by 2^18 (``shifts.GROUPS_MOST``)

    def _small_turned(self, v, cos, sin):
        """A small query or key turned by the position: its first columns, as many as a head has turned; the rest
        pass as they are. By the plain steps (``OnCard._turn``), whatever a core made of this one turns a head by:
        these are a few numbers a position, and the plain steps are there before any other is set up."""
        if v.shape[-1] == self.turned:
            return OnCard._turn(self, v, cos, sin)
        return self.card.t.cat([OnCard._turn(self, v[..., :self.turned], cos, sin), v[..., self.turned:]], -1)

    def _places_chosen(self, x, held, of, rows, number, n):
        """In a layer that looks only at positions chosen for it: the positions' small keys joined to their groups
        where each job remembers them (every pass, so that the groups' keys are there when a text grows past what
        is always looked at); and, in a pass that looks over more places than that, which places each position
        looks at and the last of them that counts (a position that only fills the pass out: its first). None in a
        pass no position of which chooses. The steps are the reference's (``integer_spec.Choosing``)."""
        t = self.card.t
        budget, group, queries, wide = self.chooses
        rows.group_keys(number, self._product_of(x, held["choose.k"]), held["choose.k.gain"], of.by_gain_ck)
        # (no list is longer than the chosen and the group not yet whole: rows that read memory where it lies look
        # over no more; those that gather it look over the whole text, of which the list names as many)
        row = self._looks_over(rows.looks_over)
        if row <= budget:
            return None
        q = self._length_one(self._product_of(x, held["choose.q"]).reshape(n, queries, wide), held["choose.q.gain"], of.by_gain_cq)
        cos, sin = rows.cos[:, None, :], rows.sin[:, None, :]  # (a position's small queries are all turned as the position is)
        q = self._small_turned(q, cos, sin)
        place, real = rows.placed(number)
        whole = t.div(place + 1, group, rounding_mode="floor")  # the groups whole once each position is read (none, for one that only fills the pass out)
        groups = max(self.positions // group, budget // group)
        order = rows.groups_scored(number, q, whole, groups, of.by_choose)
        best = t.topk(order, budget // group, dim=1).indices  # (no two alike: the same groups however they are found)
        # (where a position's list counts there are more whole groups than are chosen, and the scores put each before
        # those not yet whole; one that is not whole is none of its places, whatever it was scored: the first group
        # stands for it. Looked at in what was chosen and not in the scores: those are a number for every group a
        # text can have, and a second such table is room of the card's that no job then has)
        best = best.masked_fill(best >= whole[:, None], 0)
        each = t.arange(row, device=place.device)
        chosen = (best[:, :, None] * group + each[None, None, :group]).reshape(n, budget)
        listed = t.cat([chosen, whole[:, None] * group + (each[None, budget:] - budget)], 1)
        chooses = (whole * group > budget)[:, None]
        looks = t.where(chooses, listed, each[None, :].expand(n, row))
        last = t.where(chooses[:, 0], budget + place - whole * group, t.clamp(place, min=0, max=row - 1))
        return looks, t.where(real, last, last * 0)

    def _check_written(self) -> None:
        """What writes keys and values where it is told, against writing them plainly: into memory of two sizes
        lying apart, at each one's first place, its last and one between, for every remembered head, numbers at
        their limits among them. A model is not served by something that writes anything else, or anywhere
        else: nothing would say so afterwards."""
        t, device = self.card.t, self.card.device
        made = t.Generator(device="cpu").manual_seed(13)
        sizes = (5, 70)
        memories = [[t.full((self.kv_heads, size + 1, self.head), -3, dtype=t.int16, device=device) for _ in range(2)] for size in sizes]  # each one's keys and values
        want = [[kept.clone() for kept in memory] for memory in memories]
        units = [(job, head, place) for job, size in enumerate(sizes) for head in range(self.kv_heads) for place in (0, size // 2, size)]
        k, v = (t.randint(-TOP, TOP + 1, (len(units), self.head), generator=made).to(device) for _ in range(2))
        k[0], v[0], k[-1], v[-1] = TOP, -TOP, -TOP, TOP
        to = lambda which: t.tensor([memories[job][which].data_ptr() + (head * (sizes[job] + 1) + place) * self.head * 2 for job, head, place in units],  # noqa: E731
                                    dtype=t.int64, device=device)
        self.lies.remembered(k, v, to(0), to(1))
        for unit, (job, head, place) in enumerate(units):
            want[job][0][head, place], want[job][1][head, place] = k[unit].to(t.int16), v[unit].to(t.int16)
        if not all(t.equal(got, wanted) for memory, wants in zip(memories, want) for got, wanted in zip(memory, wants)):
            raise RuntimeError("on this card the kernel that writes what is remembered does not write what it is told, where it is told")

    def _check_choosing(self) -> None:
        """What keeps the groups' keys where a job remembers them, and what scores a position's groups, against the
        same steps taken plainly: a job whose positions begin in the middle of a group and end in the middle of
        another, numbers at their limits among them; groups scored alike, and positions with no group whole. A
        model is not served by kernels that give anything else: nothing would say so afterwards."""
        t, device, a = self.card.t, self.card.device, self.always
        _, group, queries, wide = self.chooses
        made = t.Generator(device="cpu").manual_seed(17)
        gain = t.randint(-2000, 2001, (wide,), generator=made).to(device)
        by, start, count = 9, group + 2, 2 * group + 1  # (it had read a group and two positions; it reads to one position into the fourth group)
        small = t.randint(-TOP, TOP + 1, (start + count, wide), generator=made).to(device)
        small[group:2 * group] = TOP
        keys = t.full((4, wide), -3, dtype=t.int16, device=device)
        sums = t.zeros(wide + 1, dtype=t.int64, device=device)
        sums[:wide], sums[wide] = small[group:start].sum(0), -3
        whole = lambda number: t.tensor([number], dtype=t.int64, device=device)  # noqa: E731
        self.lies.group_keys(small[start:].contiguous(), whole(sums.data_ptr()), whole(keys.data_ptr()), whole(0), whole(count), whole(start), gain, a["cos"], a["sin"],
                             group, self.turned, by)
        want = t.full_like(keys, -3)
        for number in (1, 2):  # the groups made whole in the pass: each one's sum of length one, with the gains, turned as its first position is
            one = self._length_one(small[number * group:(number + 1) * group].sum(0)[None], gain, by)
            cos, sin = (t.cat([turn, turn], -1) for turn in (a["cos"][number * group][None], a["sin"][number * group][None]))
            want[number] = self._small_turned(one, cos, sin)[0].to(t.int16)
        if not t.equal(keys, want) or not t.equal(sums[:wide], small[3 * group:].sum(0)) or int(sums[wide]) != -3:
            raise RuntimeError("on this card the kernel that keeps the keys positions are chosen by does not keep what the plain steps give, where it is told")
        groups, by_choose = 9, 7
        q = t.randint(-TOP, TOP + 1, (4, queries, wide), generator=made).to(device)
        kept = t.randint(-TOP, TOP + 1, (groups, wide), generator=made).to(t.int16).to(device)
        kept[3], q[2] = kept[5], 0  # (two groups scored alike; a position that scores every group nothing)
        full = t.tensor([0, 4, groups, groups], dtype=t.int64, device=device)
        order = self.lies.groups_scored(q, whole(kept.data_ptr()).expand(4).contiguous(), full, groups, by_choose, self.GROUPS_BITS)
        each = t.clamp(self._shift(t.matmul(q.double(), kept.double().T).long(), by_choose), -STREAM, STREAM).clamp(min=0).sum(dim=1)
        number = t.arange(groups, device=device)
        plain = t.where(number[None, :] < full[:, None], each * (1 << self.GROUPS_BITS) + ((1 << self.GROUPS_BITS) - 1 - number), -1)
        if not t.equal(order, plain):
            raise RuntimeError("on this card the kernel that scores the groups positions are chosen among does not give what the plain steps give")

    def _lying(self, jobs: list, first: int, last: int):
        """Where what each of these jobs remembers lies, as a pass is told it: layers x keys-and-values x (jobs x
        remembered heads), addresses."""
        heads = np.arange(self.kv_heads, dtype=np.int64)
        each = [job.lies() for job in jobs]
        return np.stack([base[:, :, None] + heads * apart for base, apart in each], axis=2).reshape(-1, 2, len(jobs) * self.kv_heads)

    def _lying_chosen(self, jobs: list):
        """Where what each of these jobs' layers that look back keep for choosing lies: such layers x (groups' keys,
        the sum of the group not yet whole) x jobs, addresses. (Nothing, in a model that chooses no positions.)"""
        return np.stack([job.lies_chosen() for job in jobs], axis=2) if self.chooses else np.zeros((0, 2, len(jobs)), dtype=np.int64)

    def _looks_over(self, places: int) -> int:
        """How many places a pass looks over, given how many its furthest position would look at if it looked at
        every one: where positions are chosen, never more than the chosen and the group not yet whole."""
        return min(places, self.chooses[0] + self.chooses[1]) if self.chooses else places

    def _lying_kept(self, jobs: list):
        """Where what each of these jobs' layers that keep a matrix remember lies: such layers x (matrices, shares,
        coarseness, last positions) x jobs, addresses."""
        return np.stack([job.lies_kept() for job in jobs], axis=2)

    def _nowhere(self, first: int, last: int) -> Memory:
        """Memory of layers ``first`` to ``last`` that nobody reads: where a pass writes for the positions that only
        fill it out, and what it runs on when it is made to be kept (as many places as the largest pass has
        positions, which is as far as such a position looks)."""
        if (first, last) not in self.nowhere:
            self.nowhere[first, last] = made = Memory(self, AT_ONCE, first, last, first == 0, last == self.layers)
            made.hold(AT_ONCE)
        return self.nowhere[first, last]

    def through(self, first, last, reads_tokens, given, rows, by_table=None):
        """Layers ``first`` to ``last`` over a pass's positions. ``given``: the tokens, or the stream (positions x
        width), of as many positions as the pass is made for; ``rows``: whose the positions are and where they
        remember (``_OfOneJob``, ``_OfSeveralJobs``): only attention and the turning by position differ by
        that. ``by_table``: where the part has the layer a table is read before, what the positions read from it
        and what the jobs remember of that step (``_TableOfOneJob``, ``_TableOfSeveralJobs``). Gives the stream
        the layers leave. Nothing here is made on the processor or sized by what is read, so a card can record it."""
        t, a = self.card.t, self.always
        n = given.shape[0]
        if reads_tokens:
            table = self.kept["table"]
            read = self._rows_multiplied_out(table["runs"], given) if "runs" in table else table["w"].index_select(0, given).long()
            h = t.clamp(self._shift(read, table["by"].index_select(0, given)[:, None]), -self.most, self.most)
            if self.streams > 1:  # every stream of a position starts as the token's row
                h = h.repeat(1, self.streams)
        else:
            h = given
        gone = {True: 0, False: 0}  # layers of the pass gone through that keep a matrix, and that look back: where the pass remembers each
        for layer in range(first, last):
            held = self.kept[layer]
            of = self.shifts.layers[layer]
            if self.table_before is not None and layer == self.table_before[0]:
                h = self._table_step(h, held["table"], by_table)
            # what the layer's first half reads, narrowed once for the products that take it (and, of several streams, how much of what it makes goes back to each)
            x, back = self._read(h, held, "first", 2 * layer) if self.streams > 1 else (self._narrowed(self._reads(h, "attn", layer)), None)
            number = gone[of.kind == by_grids.MATRIX]
            gone[of.kind == by_grids.MATRIX] += 1
            if of.kind == by_grids.MATRIX:
                mixed = self._matrix_kept(x, held, of.matrix, rows, number, n)
                h = self._joined(h, of.stream_in, self._product_of(self._narrowed(mixed), held["o"], None), back, layer, "attn")
                h = self._fed_forward(h, held, of, layer)
                continue
            at = self.at[layer]  # the layer's own heads, head's width, remembered heads, columns turned and table of turnings
            q, k = self._product_of(x, held["q"]), self._product_of(x, held["k"])
            v = k if at.v_from_k else self._product_of(x, held["v"])  # (a value is its key's sum where the layer has no matrix for it)
            q, k, v = q.reshape(n, at.heads, at.head), k.reshape(n, at.kv_heads, at.head), v.reshape(n, at.kv_heads, at.head)
            gated = of.kind == by_grids.GATED
            if gated:  # each head's query and key brought to length one, with their gains
                q, k = self._length_one(q, held["q.gain"], of.by_gain_q), self._length_one(k, held["k.gain"], of.by_gain_k)
            let = self._product_of(x, held["let"]) if of.lets else None  # a gate summed beside them, of the same values
            if of.kind in by_grids.NORMED_AS:
                # each head's row of each over the root of its squares and the layer's small number, a query and a
                # key by their gains and a value by none (or as its sum left it, on its grid), each rounded once
                # onto its 16-bit grid
                under = held["floors"]
                if of.values_normed:
                    v = self._once_over_root(v, under["v"], None, of.by_value, TOP)
                q = self._once_over_root(q, under["q"], held["q.gain"], of.by_gain_q, TOP)
                k = self._once_over_root(k, under["k"], held["k.gain"], of.by_gain_k, TOP)
            cos, sin = rows.turning(at)
            q = rows.asking(self._turned(q.swapaxes(0, 1), cos, sin, at.turned), at)
            k = self._turned(k.swapaxes(0, 1), cos, sin, at.turned)
            looks = self._places_chosen(x, held, of, rows, number, n) if gated and self.chooses else None
            mixed = rows.back(self._looked_back(q, rows, number, layer, k, v.swapaxes(0, 1), looks), at)
            if let is not None:  # what attention gave (still on the values' grid) times what its gate lets through, of 2^16
                mixed = t.clamp(self._shift(mixed * a["sigmoid"][let + TOP], of.by_let), -TOP, TOP)
            h = self._joined(h, of.stream_in, self._product_of(self._narrowed(mixed), held["o"], None), back, layer, "attn")
            h = self._fed_forward(h, held, of, layer)
        return h

    def _signed_root(self, n):
        """The root of a whole number, with its sign, as the reference takes it (``integer_spec.signed_root``): of the
        top 22 bits of what is under the root (an even number of bits dropped, half as many put back), set right
        by comparing. Floating point of 32 bits holds 22 bits exactly and its root is below 2^11, where a device's
        root that is a few last places off is at most one whole number off, which the comparing sets right: so
        the root is the same on a card without floating point of 64 bits, and on one whose root is not rounded
        as another's."""
        t = self.card.t
        size = n.abs()
        dropped = sum((size >= 2 ** (22 + 2 * pair)).long() for pair in range(20))  # pairs of bits
        cut = size >> (2 * dropped)
        root = t.floor(t.sqrt(cut.float())).long()
        root = t.where(root * root > cut, root - 1, root)
        root = t.where((root + 1) * (root + 1) <= cut, root + 1, root)
        return (root << dropped) * t.sign(n)

    def _table_step(self, h, held, table):
        """The streams with what the table adds, before the layer it is read before: the reference's steps
        (``integer_spec.Table``), as the processor's core takes them (``table_step``). The positions' rows through
        two products, a key for every stream and a value for all; each stream, and its key, brought to length one
        with its gains; the root, with its sign, of their sum of products says through the sigmoid's table how
        much of the value that stream is given; and what was given, brought to length one again, is summed with
        the same of the positions before, through the curve. Both are added to the stream."""
        t, sigmoid, of, width, streams = self.card.t, self.always["sigmoid"], self.shifts.table, self.width, self.streams
        n, floors = h.shape[0], held["floors"]
        narrowed = self._narrowed(table.read)
        keys, value = self._product_of(narrowed, held["key"]), self._product_of(narrowed, held["value"])

        def each_normed(rows, kind):  # each stream's, with that stream's gains
            return t.cat([self._norm(rows[:, s * width:(s + 1) * width], held[kind + ".gain"][s], of.bare[kind], of.by[kind], floors[kind]) for s in range(streams)], 1)

        told = (each_normed(keys, "key") * each_normed(h, "asked")).reshape(n, streams, width).sum(dim=-1)
        share = sigmoid[t.clamp(self._signed_root(self._shift(told * held["root"], of.told)), -TOP, TOP) + TOP]
        added = t.clamp(self._shift(share[:, :, None] * value[:, None, :], of.added), -TOP, TOP).reshape(n, streams * width)
        table.over(each_normed(added, "again"))
        taps, weights = held["taps_count"], held["taps"].long()
        summed = sum(table.before((taps - 1 - tap) * held["apart"]) * weights[:, tap] for tap in range(taps))
        summed = t.clamp(self._shift(summed, held["by_taps"]), -TOP, TOP)
        curved = self._shift(summed * sigmoid[t.clamp(self._shift(summed, of.to_table), -TOP, TOP) + TOP], 16)
        table.remember()
        return t.clamp(h + self._shift(added, of.to_stream[0]) + self._shift(curved, of.to_stream[1]), -STREAM, STREAM)

    def _fed_forward(self, h, held, of, layer):
        """The stream after a layer's second half: what its feed-forward step makes of the positions (by one gate,
        up and down, or by a mixture of experts: ``_feed``), added."""
        x, back = self._read(h, held, "second", 2 * layer + 1) if self.streams > 1 else (self._narrowed(self._reads(h, "mlp", layer)), None)
        return self._joined(h, of.stream_mid, self._feed(x, held, of, h, layer), back, layer, "mlp")

    def _joined(self, h, by, made, back, layer, step):
        """The stream brought to the grid after a step, with what the step made added. Of several streams (``back``:
        how much goes back to each, of 2^15, positions x streams): what was made comes finer than the stream and,
        times what goes back, is rounded once onto the stream's grid for each stream. Where the model normalises
        what a step makes before it is added (``layer``'s ``step``, "attn" or "mlp"): what was made, cut off at 32
        bits, over the root of its squares and the layer's small number, each column by its gain, rounded once
        onto the stream's grid by that column's own shift."""
        t, a = self.card.t, self.always
        if back is not None:
            made = self._shift(back[:, :, None] * made[:, None, :], self.shifts.back).reshape(h.shape[0], -1)
        if self.shifts.normed_back:
            made = self._once_over_root(t.clamp(made, -MADE, MADE), self.floors_back[step][layer], a["G_back_" + step][layer], a["each_back_" + step][layer], self.most, wide=True)
        return t.clamp(self._shift(h, by) + made, -self.most, self.most)

    def _read(self, h, held, called, place):
        """Several streams (positions x their widths together) mixed at a place into what the step there reads,
        narrowed; and how much of what the step makes goes back to each stream (None at the last place). The steps
        are the reference's (``integer_spec.SeveralStreams``): each stream brought to length one with its gains;
        a narrow product of all of them, through the curve; a wide product that the sigmoid's table turns into a
        weight (of 2^16) for every number of every stream; the weighted streams added up and rounded once."""
        t, sigmoid, of, width = self.card.t, self.always["sigmoid"], self.shifts.mixings[place], self.width
        gain = held[f"{called}.gain"]
        normed = t.cat([self._norm(h[:, s * width:(s + 1) * width], gain[s], of.bare, of.by, held.get(f"{called}.floor")) for s in range(self.streams)], 1)
        narrowed = self._narrowed(normed)
        low = self._product_of(narrowed, held[f"{called}.down"])
        low = self._shift(low * sigmoid[t.clamp(self._shift(low, of.to_table), -TOP, TOP) + TOP], of.by_curve)
        weights = sigmoid[self._product_of(self._narrowed(low), held[f"{called}.up"]) + TOP]
        read = t.clamp(self._shift((weights * normed).reshape(-1, self.streams, width).sum(dim=1), of.read), -TOP, TOP)
        back = sigmoid[self._product_of(narrowed, held[f"{called}.back"]) + TOP] if f"{called}.back" in held else None
        return self._narrowed(read), back

    def _through_one(self, x, gate, up, curve, by_inner, down, which=None):
        """What a gate, an up and a down make of the positions: the gate through its curve times the up, and the
        down's sums of that (not cut off). ``which``: as ``_product_of`` takes it, for each of the three."""
        gate, up = self._product_of(x, gate, which=which), self._product_of(x, up, which=which)
        if self.inner_on is ALayersGrid:  # on the layer's grid (what it gives, asked for as one step), or on each position's own
            inner, less = self._multiplied(gate, up, by_inner, curve), None
        else:
            inner, less = self.inner_on.of(self, curve[gate + TOP] * up, by_inner)
        return self._product_of(self._narrowed(inner), down, None, which=which, less=less)

    def _dense(self, x, held, of, h=None, layer=None):
        """A feed-forward step that is one gate, one up and one down every position goes through."""
        return self._through_one(x, held["gate"], held["up"], held["curve"], of.by_inner, held["down"])

    def _in_pieces(self, rows):
        """A router's rows (8-bit, experts x width) as floating point in pieces of ``ROUTED`` columns, the last
        filled out with nothing: pieces x columns x experts, which is how the library takes them after a reading."""
        t = self.card.t
        experts, width = rows.shape
        pieces = -(-width // ROUTED)
        made = t.zeros((pieces * ROUTED, experts), dtype=t.float32, device=self.card.device)
        made[:width] = self._there(np.ascontiguousarray(rows, dtype=np.int8)).float().T
        return made.reshape(pieces, ROUTED, experts)

    def _asked(self, h, layer):
        """What the router beside a dense step reads of each position's stream: the row over its root (with the
        number the file has under it), each column by its gain as the division leaves it, rounded once and cut
        off at ``ASKED`` bits. The spec's ``DenseBesideExperts.route``, a step for a step."""
        z, f = self._divided(h, *self._with_floor(h, self.floors_beside["route"][layer]), wide=self.wide)
        return self._onto(z * self.always["G_route"][layer], f + self.always["each_route"][layer], ASKED_MOST)

    def _routed(self, asked, route):
        """Every expert's score for each position (positions x experts, cut off at 16 bits): what the router read
        against each of its rows, exactly (``_summed``), by each row's shift."""
        return self.card.t.clamp(self._shift(self._summed(asked, route), route["by"]), -TOP, TOP)

    def _summed(self, asked, route):
        """What a router read of each position against each of its rows, as whole numbers add up: positions x experts.

        A reading has ``ASKED`` bits and a sum in floating point holds 24, so the reading goes a byte at a time
        (the lower ones from 0 to 255; what is above them carries the sign) against the rows in pieces of
        ``ROUTED`` columns: no such sum passes 2^24, so each is exact, and they are added up as whole numbers."""
        t = self.card.t
        count, width = asked.shape
        pieces = route["w"].shape[0]
        if pieces * ROUTED != width:
            asked = t.cat([asked, t.zeros((count, pieces * ROUTED - width), dtype=asked.dtype, device=asked.device)], 1)
        bytes_of, total = -(-by_grids.ASKED // 8), 0
        for place in range(bytes_of):
            part = asked >> (8 * place) if place == bytes_of - 1 else (asked >> (8 * place)) & 255
            sums = t.matmul(part.float().reshape(count, pieces, 1, ROUTED), route["w"])  # positions x pieces x 1 x experts
            total = total + (sums.long().sum(dim=(1, 2)) << (8 * place))
        return total

    def _read_by_experts(self, h, layer):
        """What the experts beside a dense step read of each position's stream: the row over its root, through the
        experts' own gains, on a 16-bit grid (as the stream's own readings are made in such a model). Not narrowed."""
        return self.to_gains.gained(self, h, self.always["G_experts"][layer], None, self.always["each_experts"][layer], self.floors_beside["experts"][layer])

    def _half(self, made, which, layer):
        """What one of the two halves of a dense step beside experts made ("beside_dense" or "beside_experts"), cut
        off at 32 bits, over its root and through its gains, rounded once onto the grid of what the step makes."""
        t, a = self.card.t, self.always
        return self._once_over_root(t.clamp(made, -MADE, MADE), self.floors_beside[which][layer], a["G_" + which][layer], a["each_" + which][layer], MADE, wide=True)

    def _beside(self, x, held, of, h, layer):
        """A feed-forward step that is a dense step with a mixture of experts beside it: positions x width, what
        the two make together (the stream normalises that once more as it joins: ``_joined``).

        The dense step reads what the stream's own normalisation gives it (``x``). The router and the experts
        read the stream itself (``h``), over its root, each through gains of its own: the router a reading of
        ``ASKED`` bits summed exactly against its rows, the experts a 16-bit one, narrowed as any product's
        values. A position goes through its best-scoring experts (of equal scores the lower-numbered), each
        (position, expert) against that expert's rows of the layer's experts kept as one matrix, on the experts'
        own grids and curve, its inner values on a grid of its own; what they make is weighted by the softmax of
        their own scores and added up. Each half is cut off, divided by its root and multiplied by its gains
        before the two are added."""
        t = self.card.t
        own, experts = of.beside, held["experts"]
        dense = self._half(self._through_one(x, held["gate"], held["up"], held["curve"], of.by_inner, held["down"]), "beside_dense", layer)
        scores = self._routed(self._asked(h, layer), held["route"])
        picked = self._chosen(scores)
        counts = self.counted(self, scores, picked, own.fine)  # positions x experts gone through: what each counts for, of 2^16
        mine = self._for_each_expert(self._narrowed(self._read_by_experts(h, layer)))
        made = self._through_one(mine, experts["gate"], experts["up"], held["experts.curve"], of.by_inner, experts["down"], picked.reshape(-1))
        finest = by_grids.expert_most(own.reach)  # what an expert makes is cut off there
        total = self._experts_added(made, counts, finest)
        return dense + self._half(self._shift(total, own.joined), "beside_experts", layer)

    def _chosen(self, scores):
        """The experts each position goes through, best-scoring first; of equal scores the lower-numbered, which
        nothing else says and every engine has to choose alike. ``scores``: positions x experts. Each expert's
        score is made one number with its place, the lower-numbered the larger, so that no two are equal and no
        step is asked which of two equals it takes first."""
        t = self.card.t
        places = t.arange(self.experts - 1, -1, -1, device=scores.device)
        return t.topk(scores * self.experts + places, self.chosen, dim=-1).indices

    def _mixture(self, x, held, of, h=None, layer=None):
        """A feed-forward step that is a mixture of experts: positions x width, what it adds to the stream.

        A pass is of fixed sizes whatever it reads, so the experts are not taken one after another over the
        positions that chose each: every position goes through as many experts as a position goes through, each
        (position, expert) against that expert's rows of the layer's experts kept as one matrix. A position's
        result is that position's alone, and whole numbers add up the same in any order."""
        t, a = self.card.t, self.always
        mixed, experts = of.mixture, held["experts"]
        # what an expert makes is cut off there: the stream's limit, as finely as its sums are kept (and so many bits past it, where it goes back to several streams)
        finest = by_grids.expert_most(mixed.reach)
        scores = self._product_of(x, held["route"])
        picked = self._chosen(scores)
        counts = self.counted(self, scores, picked, mixed.fine)  # positions x experts gone through: what each counts for, of 2^16
        mine = self._for_each_expert(x)
        made = self._through_one(mine, experts["gate"], experts["up"], held["curve"], of.by_inner, experts["down"], picked.reshape(-1))
        total = self._experts_added(made, counts, finest)
        if mixed.shared is not None:  # the expert every position goes through, counted for the sigmoid of a score of its own
            made = self._through_one(x, held["shared.gate"], held["shared.up"], held["shared.curve"], mixed.shared.by_inner, held["shared.down"])
            total = total + t.clamp(made, -finest, finest) * a["sigmoid"][self._product_of(x, held["share"]) + TOP]
        return self._shift(total, mixed.joined)


    def _times_sigmoid(self, part, to_table: int, by: int, limit: int | None = None):
        """Numbers times their sigmoid (of 2^16, read by the number brought to the table's grid), rounded once, and cut
        off at ``limit`` (None: not)."""
        t = self.card.t
        made = self._shift(part * self.always["sigmoid"][t.clamp(self._shift(part, to_table), -TOP, TOP) + TOP], by)
        return made if limit is None else t.clamp(made, -limit, limit)

    def _multiplied(self, one, other, by: int, table=None, gain=None):
        """Two rows of numbers multiplied, the first read in ``table`` before (None: as it is), and by a gain where
        there is one (its shape the last of theirs), rounded once and cut off at 16 bits."""
        t = self.card.t
        made = (one if table is None else table[one + TOP]) * other
        return t.clamp(self._shift(made if gain is None else made * gain, by), -TOP, TOP)

    def _matrix_kept(self, x, held, own, rows, number, n):
        """What a layer that keeps a matrix gives the product that leaves it, positions x the values' widths together.
        ``x``: the positions' values, narrowed; ``own``: the layer's shifts (``shifts.OfMatrix``); ``rows``: whose
        the positions are, with what their jobs remember; ``number``: which of the pass's layers that keep a matrix.
        The steps are the reference's (``integer_spec.Matrix``); those that go position by position in a job's
        own order are the rows' (``summed_back``, ``matrix_kept``, ``tail_kept``), which read and write what the jobs remember."""
        t, a, sigmoid = self.card.t, self.always, self.always["sigmoid"]
        key_heads, heads, key_wide, wide, taps = self.matrices
        keys = key_heads * key_wide

        entering = t.cat([self._product_of(x, held[short]) for short in "qkv"], 1)
        gate, write, fade = (self._product_of(x, held[short]) for short in ("z", "write", "fade"))
        summed = rows.summed_back(number, entering, held)
        q, k = (self._length_one(self._times_sigmoid(summed[:, which * keys:(which + 1) * keys], own.to_table[which], 16).reshape(n, key_heads, key_wide), 1, 0)
                for which in (0, 1))
        value = self._times_sigmoid(summed[:, 2 * keys:], own.to_table[2], own.by_value, STREAM).reshape(n, heads, wide)
        keeps = a["keep"][t.clamp(a["soft"][fade + TOP] + held["fade.A"], SLOWEST, FASTEST) - SLOWEST]
        read = rows.matrix_kept(number, k, q, value, sigmoid[write + TOP], keeps, own.finer_read)
        rows.tail_kept(number, entering)
        # the gate through the curve (the number times its sigmoid); or through the sigmoid alone, whose 16 bits multiply what was read
        by_table = sigmoid if own.gate_alone else None
        gate = (gate if own.gate_alone else self._times_sigmoid(gate, own.gate_to_table, 16)).reshape(n, heads, wide)
        given = self._multiplied(gate, self._read_to_length_one(read, held["floor"]), own.by_given, by_table, held["read.gain"])
        if self.heads_out is not None:
            given = given.reshape(n, heads, wide).index_select(1, self.always["heads.out"])
        return given.reshape(n, heads * wide)

    def scores_of(self, h):
        """The scores of every token at the positions whose stream (after the last layer) is ``h``."""
        if self.streams > 1:
            x = self._read(h, self.kept["scores"], "last", 2 * self.layers)[0]
        else:
            x = self._narrowed(self._reads(h, "last", 0))
        return self._product_of(x, self.kept["scores"]["head"], STREAM)  # (scores are cut off at 24 bits however wide the stream is)

    def enter(self, tokens, streams, own=False):
        """What enters a layer a model carries for guessing at tokens to come (this is that layer, ``tables``) at
        positions that read ``tokens`` and ``streams``: as ``forward.Whole.enter`` takes and gives them, to the
        number. A token's row of the model's table, brought onto the grid it is read on and to length one with its
        gains, through one matrix; the streams the position before left (the model's, or with ``own`` this
        layer's), all of them brought to length one together, each through another; the two added, for every
        stream, and cut off at the stream's limit."""
        t, device = self.card.t, self.card.device
        held, table = self.kept.get("entering"), self.tables[0].kept.get("table") if self.tables else None
        if held is None or table is None:
            raise ValueError("nothing enters this as a layer for guessing: it is a model, or what enters (or the model's token table) is not held")
        tokens = np.ascontiguousarray(tokens, dtype=np.int64)
        streams = np.ascontiguousarray(streams, dtype=np.int64).reshape(len(tokens), self.stream_width)
        if not len(tokens) or tokens.min() < 0 or tokens.max() >= self.vocab or np.abs(streams).max() > STREAM:
            raise ValueError("not a token, or a stream past its limit")
        of, count = self.enters, len(tokens)
        with t.inference_mode():
            given = t.from_numpy(tokens).to(device)
            read = self._rows_multiplied_out(table["runs"], given) if "runs" in table else table["w"].index_select(0, given).long()
            row = t.clamp(self._shift(read, held["by"].index_select(0, given)[:, None]), -STREAM, STREAM)
            of_token = self._product_of(self._narrowed(self._norm(row, held["token.gain"], of.bare[0], of.by[0], held["floor"][0])), held["token"], None)
            before = self._norm(t.from_numpy(streams).to(device), held["stream.gain"], of.bare[1], of.by[1], held["floor"][2 if own else 1])
            of_stream = self._product_of(self._narrowed(before.reshape(count * self.streams, self.width)), held["stream"], None)
            out = t.clamp(of_token[:, None, :] + of_stream.reshape(count, self.streams, self.width), -STREAM, STREAM)
            try:
                self._refuse_what_was_not_16_bits()
            except NotSixteenBits:
                raise ValueError(NOT_16_BITS) from None
            return out.reshape(count, self.stream_width).to(t.int32).cpu().numpy()

    # -- one pass of a job

    def _rows(self, last, tokens):
        """What tokens read from the model's table, positions x the table's width: found by those tokens and the
        ``last`` ones read before them, and read where the table lies (in the machine's memory, or in its file),
        as ``forward.Whole._rows``. As whole numbers a pass takes."""
        if self._by_tokens is None:  # (its numbers as they were given when the model was opened: mapped from its file, or the arrays' own)
            self._by_tokens = by_tokens.said(self.a, self.table_numbers, self.table_wide)
        return np.ascontiguousarray(by_tokens.read(self._by_tokens, np.asarray(tokens, dtype=np.int64), last), dtype=np.int64)

    def reads_what_it_owes(self, job: Memory) -> None:
        """Bring ``job`` through the positions it kept of a pass it gave some back of (``Memory.owed``), where its
        memory stands only as it is: read again, in a pass of their own. Its next pass does that with the positions
        it then reads, where they are a few together (``part``); this is for what looks at its memory before that,
        or shares a pass with it. A job that owes nothing is left as it is."""
        owed = job.owed()
        if owed is None:
            return
        t = self.card.t
        missing = [piece for piece in (*(["table"] if job.reads_tokens else []), *range(job.first, job.last)) if piece not in self.kept]
        if missing:
            raise ValueError(f"the job kept {len(owed)} positions of a pass it gave some back of, and they are read again before its memory is looked at: "
                             f"the model's pieces {missing} are not held")
        job.read -= len(owed)
        if job.reads_table:  # (the last tokens as they were before the first of them: each pass then reads on from its own)
            job.table_last[:] = job.last_at(job.read)
        try:
            for start in range(0, len(owed), AT_ONCE):
                some = owed[start:start + AT_ONCE]
                self._pass(job, some, len(some), 0)
                job.read += len(some)
        except (t.OutOfMemoryError, MemoryError):
            job.back = None
            job.stands_at_nothing()  # (as a pass that failed leaves such a job: ``part``)
            self._forget_recordings()
            raise MemoryError("the card has no memory left to read again the positions a job kept of a pass it gave some back of: "
                              "it stands at nothing read") from None
        finally:
            self.rode = None
        job.back.at = job.read

    def part(self, job: Memory, tokens=None, hidden=None, wanted: int = 1, scores: bool = False, chance=None, to_take_back: int = 0, left: bool = False, stays: bool = False):
        """One pass of ``job`` through its part of the model: what comes in and goes out as ``forward.Whole.part``.
        A token drawn by ``chance`` is drawn on the card (``Card.drawn``).

        ``stays``, where the part does not end the model: the stream it leaves is given where it lies, a tensor on this
        card, for the part of the next layers here; ``hidden`` may be such a tensor. Both are of 32-bit numbers, as a stream is
        between machines: every number of it is held to that as it is written (``most``), and a step widens what it reads. One
        of another kind is refused and not turned into it. The card may still be computing it when it is given.

        ``left``, where the part ends the model: the stream as the last layer left it is given too, after the rest
        (positions x ``stream_width``; what a layer for guessing at tokens to come reads, ``enter``).

        ``to_take_back``: the job may give back some of the last so many of these positions, one by one
        (``Memory.take_back``), though its layers' memory stand only as it is. For that, what stands so is copied
        before the pass they are read in (a copy on the card: every matrix once), and what that pass read is kept.
        A pass of a few positions is copied before its first; a longer one ends where they begin, so that the
        positions that stay are not read again with all of it. More than ``MOST_TAKEN_BACK`` are not kept so."""
        t, device = self.card.t, self.card.device
        if (tokens is not None) == (hidden is not None) or (tokens is not None) != job.reads_tokens:
            raise ValueError("this part reads " + ("tokens" if job.reads_tokens else "the stream the part before it left"))
        if tokens is not None:
            given = np.ascontiguousarray(tokens, dtype=np.int64)
            if len(given) and (given.min() < 0 or given.max() >= self.vocab):
                raise ValueError("not a token")
        elif isinstance(hidden, t.Tensor):
            if hidden.dtype != t.int32 or hidden.device.type != device.type or device.index not in (None, hidden.device.index):
                raise ValueError(f"the stream given is of {hidden.dtype} on {hidden.device}: from this card it is of 32-bit whole numbers, on {device}")
            # (what a job may give back, or still has to be brought through, is kept in the machine's own memory)
            given = hidden if to_take_back <= 0 and job.owed() is None else hidden.cpu().numpy().astype(np.int64)
            if given.ndim != 2 or given.shape[1] != self.stream_width:
                raise ValueError(f"the stream given is {tuple(given.shape)}: this part of the model reads positions x {self.stream_width}")
        else:
            given = np.ascontiguousarray(hidden, dtype=np.int64)
            if given.ndim != 2 or given.shape[1] != self.stream_width:  # (numbers of another width could be cut into positions all the same: not what was handed on)
                raise ValueError(f"the stream given is {given.shape}: this part of the model reads positions x {self.stream_width}")
            if len(given) and (given.min() < -self.most or given.max() > self.most):
                raise ValueError("the stream given is past what a stream holds")
        n = len(given)
        if n < 1 or job.read + n > job.room or job.read + n > self.positions or not 0 <= wanted <= n:
            raise ValueError("no room left for these positions")
        if left and not job.gives_scores:
            raise ValueError("the stream is given beside the scores where the part ends the model: any other part gives it alone")
        if stays and job.gives_scores:
            raise ValueError("a part that ends the model leaves no stream on the card: no layer comes after it")
        job.past_what_it_reads(n)
        job.hold(job.read + n)
        stands_only = bool(job.keeping or job.chosen or job.reads_table)
        to_give = min(to_take_back, n) if stands_only and to_take_back > 0 else 0  # the last of these it may be asked to give back
        if to_give > MOST_TAKEN_BACK:
            to_give = 0
        if to_give:
            job.room_to_give_back()
        # Positions it kept of a pass it gave some back of are read again here, before the new ones: in one pass
        # with them where that is still a pass of a few (it then costs no pass), else in a pass of their own.
        again = job.owed()
        if again is not None and len(again) + n > A_FEW[-1]:
            self.reads_what_it_owes(job)
            again = None
        ahead = 0 if again is None else len(again)
        if ahead:
            given, n = np.concatenate([again, given]), ahead + n
            job.read -= ahead
            if job.reads_table:
                job.table_last[:] = job.last_at(job.read)
        last_before = job.table_last.copy() if job.reads_table else None  # the last tokens before the first position read here
        copied = job.back is not None and job.back.at == job.back.start == job.read  # the copy it has is of how it stands now
        job.back = None  # it reads on: nothing of the pass before is given back any more
        began_at, made, self.rode = self.card.clock(), self.made, None
        ends, began, done, out, after = job.gives_scores, job.read, 0, [], []
        several = ends and wanted > 1
        unwanted = n - wanted if several else n  # positions before the first whose scores are wanted, where several are
        kept_from = None  # the position of these before which what stands only as it is was copied
        try:
            while done < n:
                scored = done >= unwanted
                take = n if ahead else min(n - done, ALL_SCORES_UP_TO) if scored else min(unwanted - done, AT_ONCE)
                if to_give and kept_from is None and done <= n - to_give < done + take:
                    if take > A_FEW[-1] and n - to_give > done:
                        take = n - to_give - done
                    else:
                        kept_from = done
                        if not (copied and done == 0):
                            job.keep_as_it_stands()
                want = (wanted if ends else 0) if ahead else take if scored else 1 if ends and wanted == 1 and done + take == n else 0
                job.writes_to(job.read + take)
                passed = self._pass(job, given[done:done + take], take, want, *((True,) if left else ()))
                if left:
                    passed, streams = passed
                    after.append(streams)
                out.append(passed)
                job.read += take
                done += take
            passes, out = len(out), out[0] if len(out) == 1 else t.cat(out)
            if left:  # (in the machine's own memory, as all a part leaves)
                after = (after[0] if len(after) == 1 else t.cat(after)).to(t.int32).cpu().numpy()[ahead:]
            drawn = self.card.drawn(out, by_chance.each(chance, len(out)), list(range(job.read - len(out), job.read)), self._bends_there()) if chance and ends else None
            self._refuse_what_was_not_16_bits()
        except (t.OutOfMemoryError, MemoryError, NotSixteenBits) as failed:
            # (a pass whose results are refused leaves the job as one that failed does)
            # What the passes before this one wrote is past what the job has read, and is written over. Not so what
            # stands only as it is: the pass that failed may have changed it in some layers and not in others, and
            # how it stood is kept nowhere that is sure to be of this pass. Such a job has read nothing any more,
            # and that is said.
            # Nor what a layer that keeps its last positions only had of the positions before where the job began,
            # once the passes of this call (the one that failed among them) have written over it.
            written_over = not stands_only and 0 < began < job.goes_back_to()
            job.read = 0 if stands_only or written_over else began
            if not job.read:
                job.stands_at_nothing()
            out = None
            self._forget_recordings()
            raise (ValueError if isinstance(failed, NotSixteenBits) else MemoryError)((NOT_16_BITS if isinstance(failed, NotSixteenBits) else "the card has no memory left for this pass") + (
                "; the job's matrices are no longer what they were: it stands at nothing read" if job.keeping else
                "; what a table gave the job's last positions is no longer what it was: it stands at nothing read" if job.reads_table else
                "; the keys the job's positions are chosen by are no longer what they were: it stands at nothing read" if stands_only else
                "; what its layers that look at their last positions only kept before these is written over: it stands at nothing read" if written_over else "")) from None
        if kept_from is not None:
            job.back = _Back(began + kept_from, job.read - to_give, job.read, given[kept_from:].copy())
        if job.reads_table:
            job.read_on(last_before, given, began)
        if stays:
            return out[ahead:].to(t.int32)  # (not timed: the card may not have done it yet)
        if not ends:
            gives = out.to(t.int32).cpu().numpy()[ahead:]
        elif drawn is not None and not scores:
            gives = drawn
        else:
            rows = out.cpu().numpy()
            chosen = drawn if drawn is not None else [int(row.argmax()) for row in rows]  # (the best: the first of equals, as the reference takes it)
            gives = (chosen, rows.astype(np.int32)) if scores else chosen
        # (what the part leaves is in the machine's own memory by now: the card has done all of it)
        self._timed(job, n, passes, self.card.clock() - began_at, made)
        if left:
            return (*gives, after) if scores else (gives, after)
        return gives

    def _timed(self, job: Memory, n: int, passes: int, seconds: float, made: int) -> None:
        """A part of ``n`` positions took ``seconds``, in ``passes`` passes, ``made`` passes having been made to be
        kept before it. Of a part of one pass that made none: what one position takes is kept; and where the
        positions were filled out for want of a pass of their own (``_size_of``), how much longer they took than
        one position does is added to what that pass has cost by not being there. (A pass of their own takes no
        less than a pass of one, so this is the most it can have cost.)"""
        rode, self.rode = self.rode, None
        if passes != 1 or self.made != made:
            return
        layers = (job.first, job.last, job.reads_tokens)
        if n == 1:
            self.one[layers] = seconds
        elif rode is not None and layers in self.one:
            self.lost[rode] = self.lost.get(rode, 0.0) + max(seconds - self.one[layers], 0.0)

    def _there(self, given):
        """What a pass is given, on the card: it lies there already, or in the machine's memory."""
        return given if isinstance(given, self.card.t.Tensor) else self.card.t.from_numpy(given).to(self.card.device)

    def _pass(self, job: Memory, given, n: int, wanted: int, left: bool = False):
        """One pass over ``n`` positions: the stream they leave, or the scores of the last ``wanted`` of them; with
        ``left``, those scores and then the stream the last layer left at each of the ``n``."""
        t, device = self.card.t, self.card.device
        with t.inference_mode():
            # (a job's layers that keep a matrix, computed by the library's operations: in a pass of its own that is not recorded, so far)
            plain = self.card.kept is None or (self.matrix_alone and bool(job.keeping)) or (self.chooses_alone and bool(job.chosen))
            if plain or job.first == job.last:  # a part with no layer remembers nothing: there is nothing to play back on
                self.seats.back_to(job)  # it may sit among jobs that share passes
                start, count = t.tensor([job.read], device=device), t.tensor([n], device=device)
                if self.lies is not None and job.first != job.last:
                    looks_over = self._looks_over(job.read + n)
                    _reads_within(job, job.read + n, looks_over)
                    rows = _OfOneJobWhereItLies(self, t.from_numpy(self._lying([job], job.first, job.last)).to(device), t.tensor([job.size], device=device),
                                                start, count, n, looks_over, t.from_numpy(self._lying_kept([job])).to(device),
                                                t.from_numpy(self._lying_chosen([job])).to(device))
                else:
                    rows = _OfOneJob(self, job.kept, start, count, n, job.read + n, job.matrices, job.chosen)
                table = _TableOfOneJob(t, t.from_numpy(self._rows(job.table_last, given)).to(device), job.table_tail, start, count) if job.reads_table else None
                h = self.through(job.first, job.last, job.reads_tokens, self._there(given).long(), rows, table)
            else:
                h = self._through_played_back(job, given, n)
            if job.reads_table:  # these are the last tokens it read: the next pass's rows are found by them
                job.table_last[:] = np.concatenate([job.table_last, given])[len(given):]
            if left:
                streams = h[:n].clone()  # (its own: the next pass plays over what this one left)
                h = streams[n - wanted:]
            else:
                h = h[n - wanted if job.gives_scores else 0:n].clone()  # the next pass plays over what this one left
            if not job.gives_scores:
                return h
            rows = h.new_zeros((0, self.vocab)) if not wanted else self.scores_of(h) if plain else self._scores_played_back(h)
            return (rows, streams) if left else rows

    def seated(self, job: Memory, wanted: int = 0) -> int:
        """How many jobs like this one may sit side by side (there may be fewer places yet: they are made as jobs
        come, ``_Seats.sized_for``). A job that sits down moves what it remembers into its place, so sitting
        takes none of the card's memory: as many may sit as a pass or two take turns in. Where the card was told
        how much the places of every size may take together, no more than fit in that; where ``wanted`` jobs do
        not and places of another size stand empty, those are given back first."""
        if self.share is None:
            return SEATED
        key, each = (job.first, job.last, job.size), max(job.nbytes, 1)
        most = (self.share - self.seats.taken(but=key)) // each
        if most < wanted and self.seats.empty(but=key):
            self._without_empty_places(but=key)
            most = (self.share - self.seats.taken(but=key)) // each
        return max(min(SEATED, int(most)), 0)

    def _without_empty_places(self, but=None) -> None:
        """Give back the places of sizes nobody sits in, and what was recorded on them (a recording is of the
        tensors it was made on, which these were)."""
        for key in self.seats.empty(but):
            del self.seats.side_by_side[key]
            self._without_recordings_of(key[2])
        gc.collect()
        self.card.maker.give_back()

    def _without_recordings_of(self, size: int) -> None:
        for recorded in [name for name in self.recorded if name[0] == "together" and name[1] == size]:
            del self.recorded[recorded]

    def in_passes(self, jobs: list) -> list:
        """How jobs that are each to write one more position share passes: lists of them, a pass each. Where a
        pass is told where each job's memory lies and reads it there, as far as that job has read and no
        further, a job that remembers little costs no more beside one that remembers much: all of them in one
        pass. Where a pass gathers what its jobs remember out of places side by side, which are of one size of
        memory, those of one size go together."""
        if self.lies is not None:
            return [list(jobs)]
        alike: dict = {}
        for job in jobs:
            alike.setdefault(job.size, []).append(job)
        return list(alike.values())

    def fits_together(self, job: Memory, wanted: int = 0) -> int:
        """How many jobs like this one a pass can be shared by: as many as the largest pass, or (where they have
        to sit side by side for it) as may sit. ``wanted``: how many are asking."""
        return TOGETHER[-1] if self.lies is not None else min(TOGETHER[-1], self.seated(job, wanted))

    @property
    def moved(self) -> int:
        """Times a job sharing passes was put out of its place side by side for another (what it remembers is
        copied out, and in again at its next turn): more jobs take turns than there are places."""
        return self.seats.moved

    @property
    def aside(self) -> int:
        """Times places were made with what goes into them waiting in the machine's own memory, the card not
        holding both at once."""
        return self.seats.aside

    def _choosing(self, size: int) -> int:
        """Bytes it takes to choose each of ``size`` jobs' token from its scores, each time their pass is played:
        the best of every job at once (three numbers of eight bytes a score), or, drawing by chance, the sums of
        so many jobs at a time (four a score), whichever is more. (By the sizes of what is made for it, not by
        any card: on the card it was measured on, a round took 0.7 to 0.85 of this.)"""
        return max(24 * size, (40 if self.bends is not by_chance.AS_THEY_ARE else 32) * min(size, DRAWN_AT_ONCE)) * self.vocab

    def _bends_there(self):
        """How this model's scores are given out, for scores that lie on the card (its table is held with what turns
        the stream into scores)."""
        return AS_THEY_LIE if self.bends is by_chance.AS_THEY_ARE else BentThere(self.kept["scores"]["bent"])

    def together(self, jobs: list, tokens: list, scores: bool = False, chance=None):
        """One more position of each of several jobs, in one pass: the token each chooses (and, with ``scores``,
        its scores). What ``part`` of each alone gives, to the bit: a job's numbers do not depend on what it
        shares a pass with. ``chance``: for each job, the temperature and seed its token is drawn by (on the
        card: ``Card.drawn``), or None where it takes the best. The jobs are of the whole model; where a pass
        gathers what they remember out of places side by side, they are brought to one size of memory for it."""
        t, device, first = self.card.t, self.card.device, jobs[0]
        # (jobs whose layers keep a matrix, computed by the library's operations: in a pass that is not recorded, so far)
        plain = self.card.kept is None or (self.matrix_alone and bool(first.keeping)) or (self.chooses_alone and bool(first.chosen))
        count, in_place = len(jobs), self.lies is not None
        if count < 2 or count > TOGETHER[-1] or len({id(job) for job in jobs}) != count:
            raise ValueError(f"a pass is shared by 2 to {TOGETHER[-1]} jobs")
        if any(job.read + 1 > min(job.room, self.positions) for job in jobs):
            raise ValueError("no room left for these positions")
        for job in jobs:
            job.past_what_it_reads(1)
        for job in jobs:
            job.hold(job.read + 1)
            job.writes_to(job.read + 1)
        most = max(job.size for job in jobs)
        if not in_place:
            for job in jobs:  # they sit side by side in places of one size: that of the one that remembers most
                job.hold(min(most, job.room))
        if any((job.first, job.last, job.reads_tokens, job.gives_scores) != (0, self.layers, True, True) for job in jobs) or (
                not in_place and any(job.size != first.size for job in jobs)):
            raise ValueError("jobs that share a pass are of the whole model, with room for as many tokens each")
        given = np.asarray(tokens, dtype=np.int64)
        if given.shape != (count,) or given.min() < 0 or given.max() >= self.vocab:
            raise ValueError("not a token")
        for job in jobs:  # (a pass that is shared reads one position of each: what a job owes is read before it)
            self.reads_what_it_owes(job)
        size = next(rows for rows in TOGETHER if rows >= count)
        longest = max(job.read for job in jobs) + 1
        if in_place:  # each where it lies: nobody sits anywhere
            for job in jobs:  # (each looks no further than its own place, whatever the longest of them looks over)
                _reads_within(job, job.read + 1)
            key, looks_over = None, self._looks_over(next((over for over in LOOKS_OVER if over >= longest), most))
            this = self._of_several(most, size, looks_over)
        else:
            key, may = (first.first, first.last, first.size), self.seated(first, count)
            if may < count:
                raise MemoryError(f"what {count} jobs remember does not fit side by side in what the card keeps for it: there is room for {may}")
            looks_over = min(next((over for over in LOOKS_OVER if over >= longest), first.size), first.size)
            places, have = self.seats.sized_for(jobs, may), len(self.seats.side_by_side.get(key, ((), ()))[1])
            if places > have and have:
                self._without_recordings_of(first.size)  # they are of the places there were
            this = self._of_several(first.size, size, looks_over)
        # A pass that is kept already works in memory it holds; one still to be made (or not kept) has to find it,
        # its scores' pass likewise. Choosing the tokens takes its own each time, kept or not.
        kept_already = not plain and this in self.recorded
        working = self._choosing(size) + sum(self._to_make(name) for name in (this, ("scores", size)) if name not in self.recorded)
        refusal = f"the card has no memory of its own left for a pass of {size} jobs looking back over {looks_over} places"

        def short():
            free = self.card.free(settled=not kept_already)  # a pass to be made takes memory in large pieces
            return free is not None and working + LEFT_FREE > free

        if short():
            self._without_empty_places(but=key)  # places nobody sits in any more go first
            if short():  # then what is kept of other passes, where that is enough (not this pass and its scores, where they are kept)
                self._kept_give_way(working, but=(this, ("scores", size)) if kept_already else ())
            if short():
                raise MemoryError(refusal)
        # A pass that could not be made is not tried again until the card has more free than it had then: trying
        # costs the pass several times over, and everything that was kept.
        free = self.card.free()
        if not kept_already and free is not None and free <= self.short_at.get(this, -1):
            raise MemoryError(refusal)
        filled = {"given": np.zeros(size, dtype=np.int64), "start": np.zeros(size, dtype=np.int64)}
        filled["given"][:count], filled["start"][:count] = given, [job.read for job in jobs]
        tabled = first.reads_table  # (jobs of the whole model: all of them read the table, or none)
        if tabled:  # what each job's token reads from the table, by the last tokens that job read
            filled["read"] = np.zeros((size, self.table_wide), dtype=np.int64)
            for at, job in enumerate(jobs):
                filled["read"][at] = self._rows(job.table_last, given[at:at + 1])[0]
        # ... and what the step remembers for each, side by side for the pass (on the card), which writes it anew
        tails = lambda: {"tail": t.zeros((size, *first.table_tail.shape), dtype=t.int16, device=device)} if tabled else {}  # noqa: E731
        table_on = lambda held: _TableOfSeveralJobs(t, held["read"], held["tail"], held["start"]) if tabled else None  # noqa: E731

        def played(held, play):
            """The pass on what it is given, each job's remembered of the table's step brought to it and back."""
            if not tabled:
                return play()
            held["tail"][:count] = t.stack([job.table_tail for job in jobs])
            out = play()
            for at, job in enumerate(jobs):
                job.table_tail.copy_(held["tail"][at])
            return out
        if in_place:
            nowhere = self._nowhere(0, self.layers)
            for job in jobs:
                self.seats.back_to(job)  # (from the seat of a pass of its own, where it has one)
            filled["at"] = self._lying([*jobs, *[nowhere] * (size - count)], 0, self.layers)
            filled["kept_at"] = self._lying_kept([*jobs, *[nowhere] * (size - count)])
            filled["chosen_at"] = self._lying_chosen([*jobs, *[nowhere] * (size - count)])
            # keeping it runs it: of no real position, on memory nobody reads
            blank = lambda: {"at": t.from_numpy(self._lying([nowhere] * size, 0, self.layers)).to(device),  # noqa: E731
                             "kept_at": t.from_numpy(self._lying_kept([nowhere] * size)).to(device),
                             "chosen_at": t.from_numpy(self._lying_chosen([nowhere] * size)).to(device)}
            rows_on = lambda held: _OfSeveralJobsWhereTheyLie(self, held["at"], held["start"], held["count"], size, looks_over, held["kept_at"], held["chosen_at"])  # noqa: E731
        else:
            kept, seats = self.seats.together(jobs, places)
            filled["seat"] = np.zeros(size, dtype=np.int64)
            filled["seat"][:count] = seats
            blank = dict  # keeping it runs it: of no real position, so all it writes goes to the one more's place more
            rows_on = lambda held: _OfSeveralJobs(self, kept, held["seat"], held["start"], held["count"], size, looks_over,  # noqa: E731
                                                  [job.matrices for job in jobs] if self.matrix_alone else (), [job.chosen for job in jobs] if self.chooses_alone else ())
        for job in jobs:
            job.back = None  # they read on, and a pass that is shared keeps nothing to give its position back by
        try:
            with t.inference_mode():
                if plain:
                    now = {**{name: t.from_numpy(value).to(device) for name, value in filled.items()}, "count": t.tensor([count], device=device), **tails()}
                    out = self.scores_of(played(now, lambda: self.through(0, self.layers, True, now["given"], rows_on(now), table_on(now)))[:count])
                else:
                    held = self._kept(
                        this,
                        lambda: {**{name: t.zeros(value.shape, dtype=t.int64, device=device) for name, value in filled.items()}, **blank(),
                                 "count": t.zeros(1, dtype=t.int64, device=device), **tails()},
                        lambda held: self.through(0, self.layers, True, held["given"], rows_on(held), table_on(held)))
                    for name, value in filled.items():
                        held[name].copy_(t.from_numpy(value).to(device))
                    held["count"].fill_(count)
                    out = self._scores_played_back(played(held, held["play"])[:count].clone())
                # the first of equals, as the reference takes it
                chosen = t.where(out == out.amax(dim=-1, keepdim=True), t.arange(self.vocab, device=device), self.vocab).amin(dim=-1).cpu().tolist()
                drawing = [at for at, how in enumerate(chance or ()) if how]
                if drawing:  # each by the number for the position it reads in this pass
                    drawn = self.card.drawn(out if len(drawing) == count else out[drawing], [chance[at] for at in drawing], [jobs[at].read for at in drawing], self._bends_there())
                    for at, token in zip(drawing, drawn):
                        chosen[at] = token
                rows = out.cpu().numpy().astype(np.int32) if scores else None
                self._refuse_what_was_not_16_bits()
        except (t.OutOfMemoryError, MemoryError, NotSixteenBits) as failed:
            self._forget_recordings()
            free = self.card.free()
            if free is not None and not isinstance(failed, NotSixteenBits):
                self.short_at[this] = max(self.short_at.get(this, 0), free)
            lost = [job for job in jobs if job.keeping or job.chosen or job.reads_table]  # (what stands only as it is may have been changed in some layers and not in others: see ``part``)
            for job in lost:
                job.stands_at_nothing()
            raise (ValueError if isinstance(failed, NotSixteenBits) else MemoryError)((NOT_16_BITS if isinstance(failed, NotSixteenBits) else "the card has no memory left for this pass") + (
                "; what the jobs remember that stands only as it is is no longer what it was: they stand at nothing read" if lost else "")) from None
        for at, job in enumerate(jobs):
            if tabled:
                job.read_on(job.table_last.copy(), given[at:at + 1], job.read)
            job.read += 1
        return (chosen, rows) if scores else chosen

    def _forget_recordings(self) -> None:
        self.forgot += bool(self.recorded)
        self.recorded.clear()
        gc.collect()
        self.card.maker.give_back()

    def _kept(self, key, made, compute, few: bool = False):
        """What plays the pass ``key`` again: kept already, or made now. ``made()`` gives the tensors it reads, by
        name; ``compute(held)`` is the pass on them. ``few``: it is a pass of a few positions, which a larger
        pass can stand in for (``KEPT_FEW``)."""
        t = self.card.t
        if key in self.recorded:
            held = self.recorded[key] = self.recorded.pop(key)  # (in the order they were used: ``_to_go``)
            held["used_at"] = self.made
            return held
        while len(self.recorded) >= KEPT:
            going = self._to_go()
            of_few = sum(1 for name in going if self.recorded[name]["few"])
            del self.recorded[going[of_few if few and of_few < min(KEPT_FEW, len(going)) else 0]]
        began_at = self.card.clock()
        held = made()  # before it is kept: they are not what the recording takes
        self.made += 1
        beside = self.card.beside_now()
        try:
            held["play"], held["bytes"], making = self.card.kept(lambda: compute(held))
        except t.OutOfMemoryError:  # once more with the card to itself
            self._forget_recordings()
            held["play"], held["bytes"], making = self.card.kept(lambda: compute(held))
        held["few"], held["made_in"], held["used_at"] = few, self.card.clock() - began_at, self.made
        self.recorded[key] = held
        if held["bytes"] > 0:  # (nothing is no word of the card's: a pass that is only computed again holds nothing)
            kind, making, said = "scores" if key[0] == "scores" else "layers", max(making, held["bytes"]), self._said(key)
            self.took[key] = (held["bytes"], making)
            # The smallest passes hold what any pass does at the least, whatever their size: they say nothing of
            # the parts of the sum that grow, so they raise nothing.
            if said >= 2 * HOLDS_AT_LEAST:
                holding, to_make = self.over.get(kind, (1.0, 1.0))
                self.over[kind] = (max(holding, held["bytes"] / said), max(to_make, making / said))
        while len(self.recorded) > 1 and sum(other["bytes"] for other in self.recorded.values()) > self.card.recordings_most():
            del self.recorded[self._to_go(but=(key,))[0]]
            self.forgot += 1
        self.card.pass_kept(beside)
        if self._past_the_card():  # keeping it took the card past its own memory: others go, and if that is not enough, so does it
            self._kept_give_way(0, but=(key,))
            if self._past_the_card():
                del held
                self._forget_recordings()
                raise MemoryError("the card has no memory of its own left to keep this pass")
        return held

    def _to_go(self, but=()) -> list:
        """The passes kept, in the order they give way: those of a few positions first, the ones used longest ago
        first; of the others, those not used while ``KEPT`` more were made (of texts of another length, or of layers no
        longer here); then those that read a text, the ones used last first; and last those that write (of one position,
        of several jobs, of scores), the ones used longest ago first. A read goes through its passes in turn, always
        the same: were the one used longest ago to go, it would be the one that is needed next, and with room for all
        but one of them each would be made again at every read. What writes is wanted again at the next token.
        Not the ones named in ``but``."""
        names = [name for name in self.recorded if name not in but]
        others = [name for name in names if not self.recorded[name]["few"]]
        left = [name for name in others if self.made - self.recorded[name].get("used_at", 0) >= KEPT]
        reads = [name for name in others if name not in left and name[0] not in ("scores", "together") and name[4] > 1]
        return [name for name in names if self.recorded[name]["few"]] + left + reads[::-1] + [name for name in others if name not in left and name not in reads]

    def _kept_give_way(self, needed: int, but=()) -> None:
        """Passes that are kept go, in the order ``_to_go`` says, until the card has ``needed`` bytes free
        (with what is left free): for a pass that is to be made or played now. Not the ones named in ``but``;
        and none where all of them together would not be enough (they are made again when they are wanted, which
        costs a pass several times over: not to be spent for nothing)."""
        def short():
            free = self.card.free(settled=True)
            return free is not None and needed + LEFT_FREE > free

        others = self._to_go(but)
        if not short() or needed + LEFT_FREE > self.card.free(settled=True) + sum(self.recorded[name]["bytes"] for name in others):
            return
        for name in others:
            del self.recorded[name]
            self.forgot += 1
            gc.collect()
            if not short():
                return

    def _past_the_card(self) -> bool:
        free = self.card.free(settled=True)
        return free is not None and free < LEFT_FREE

    def _through_played_back(self, job: Memory, given, n: int):
        """The layers' pass kept for its size (made now if there is none), played back on the job's memory where
        it lies, or (where nothing reads it there) on the job's seat: the stream it leaves, of which the first
        ``n`` positions are real."""
        t, device = self.card.t, self.card.device
        looks_over = min(next((places for places in LOOKS_OVER if places >= job.read + n), job.size), job.size)
        if self.lies is not None:
            looks_over = self._looks_over(looks_over)
            _reads_within(job, job.read + n, looks_over)
        size = self._size_of(n, lambda size: self._of_one(job.first, job.last, job.reads_tokens, job.size, size, looks_over))
        # (a part with the layer a table is read before: the rows its positions read, and what the step remembers, which the pass writes anew)
        of_table = lambda: {"read": t.zeros((size, self.table_wide), dtype=t.int64, device=device),  # noqa: E731
                            "tail": t.zeros_like(job.table_tail)} if job.reads_table else {}
        blank = lambda: {"given": t.zeros((size,) if job.reads_tokens else (size, self.stream_width), dtype=t.int64, device=device),  # noqa: E731
                         "start": t.zeros(1, dtype=t.int64, device=device), "count": t.zeros(1, dtype=t.int64, device=device), **of_table()}
        table = lambda held: _TableOfOneJob(t, held["read"], held["tail"], held["start"], held["count"]) if "tail" in held else None  # noqa: E731
        if self.lies is not None:
            lying = lambda memory: t.from_numpy(self._lying([memory], job.first, job.last)).to(device)  # noqa: E731
            lying_kept = lambda memory: t.from_numpy(self._lying_kept([memory])).to(device)  # noqa: E731
            lying_chosen = lambda memory: t.from_numpy(self._lying_chosen([memory])).to(device)  # noqa: E731
            nowhere = self._nowhere(job.first, job.last)
            held = self._kept(
                self._of_one(job.first, job.last, job.reads_tokens, job.size, size, looks_over),  # (whatever size the job's memory is: the pass is told where it lies)
                # keeping it runs it: of no real position, on memory nobody reads
                lambda: {**blank(), "room": t.full((1,), nowhere.size, dtype=t.int64, device=device), "at": lying(nowhere), "kept_at": lying_kept(nowhere),
                         "chosen_at": lying_chosen(nowhere)},
                lambda held: self.through(job.first, job.last, job.reads_tokens, held["given"],
                                          _OfOneJobWhereItLies(self, held["at"], held["room"], held["start"], held["count"], size, looks_over, held["kept_at"],
                                                               held["chosen_at"]), table(held)),
                few=1 < size < FILLED_TO)
            self.seats.back_to(job)
            held["at"].copy_(lying(job))
            held["kept_at"].copy_(lying_kept(job))
            held["chosen_at"].copy_(lying_chosen(job))
            held["room"].fill_(job.size)
        else:
            seat = self.seats.seat(job)
            held = self._kept(
                self._of_one(job.first, job.last, job.reads_tokens, job.size, size, looks_over), blank,
                # keeping it runs it: of no real position, so all it writes goes to the place more
                lambda held: self.through(job.first, job.last, job.reads_tokens, held["given"], _OfOneJob(self, seat, held["start"], held["count"], size, looks_over),
                                          table(held)),
                few=1 < size < FILLED_TO)
        if size < FILLED_TO:
            self.making_takes = held["made_in"]
        held["given"].zero_()
        held["given"][:n] = self._there(given)
        held["start"].fill_(job.read)
        held["count"].fill_(n)
        if not job.reads_table:
            return held["play"]()
        held["read"].zero_()
        held["read"][:n] = t.from_numpy(self._rows(job.table_last, given)).to(device)
        held["tail"].copy_(job.table_tail)
        out = held["play"]()
        job.table_tail.copy_(held["tail"])
        return out

    def _size_of(self, n: int, named) -> int:
        """The size of the kept pass that reads ``n`` positions of one job: one; the first of ``A_FEW`` that holds
        them, where that pass is kept, or where the parts filled out for want of it have by now taken as much
        longer than one position takes as making it does (``_timed``; it is made now, and what it cost starts
        again from nothing should it be let go); else the smallest pass kept that holds them, or ``FILLED_TO``,
        as many as that holds; ``AT_ONCE`` for more. ``named(size)``: the name the pass of a size is kept under,
        for this job where it now stands."""
        if n == 1 or n > FILLED_TO:
            return 1 if n == 1 else AT_ONCE
        fits = [size for size in A_FEW if n <= size < FILLED_TO]
        if not fits or named(fits[0]) in self.recorded:
            return fits[0] if fits else FILLED_TO
        own = named(fits[0])
        if self.making_takes is not None and self.lost.get(own, 0.0) >= self.making_takes:
            del self.lost[own]
            return fits[0]
        self.rode = own
        return next((size for size in fits[1:] if named(size) in self.recorded), FILLED_TO)

    def _scores_played_back(self, h):
        """The scores at the positions whose stream is ``h``, by the pass kept for one position or for several."""
        t, count = self.card.t, h.shape[0]
        size = next(rows for rows in (1, *TOGETHER, max(ALL_SCORES_UP_TO, count)) if rows >= count)
        held = self._kept(("scores", size), lambda: {"given": t.zeros((size, self.stream_width), dtype=t.int64, device=h.device)},
                          lambda held: self.scores_of(held["given"]))
        held["given"].zero_()
        held["given"][:count] = h
        return held["play"]()[:count].clone()
