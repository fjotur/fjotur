"""A language model as whole numbers only, in steps 32-bit floating point can carry.

``integer_model.py`` showed that a model computed in whole numbers stays close
to the original when weights have 8 bits, values 16 and the stream 24. It took
liberties a graphics chip cannot: 64-bit products, true division, the stream
added on the fine grid of a sum. This file fixes a model that takes none:

- ``export`` turns the model's files into whole numbers once: 8-bit weights with
  a power-of-two scale per row, the shift after every sum, and the tables (exp,
  the activation per layer, cosine and sine per position).
- ``Reference`` computes that model plainly, in 64-bit integers (the sums in
  64-bit floating point, exact below 2^53; ``check`` replays them in integers).
  It is the definition: an engine is right when it gives these whole numbers.

Every step is one an engine can do with numbers below 2^24: a root is taken of
a number cut to 22 bits and set right by comparing, a division is a
multiplication by a 12-bit reciprocal, shifts that depend on a token are chosen
by comparing against constants, and they depend on that token's own values
only, so a position's result does not depend on what was read with it.

The values going into the model's large sums are 8-bit (``--run N``, "values.run"): every run of N
columns of a position is divided by the smallest whole number that brings its largest value within 127
(``narrowed``), the sum is taken of those, and each run's sum is multiplied back by that number. That number
is at most 259 and it divides a number below 2^17 once per value, not once per weight, so a reciprocal set
right by comparing does it. A run's sum of 8-bit values against 8-bit weights stays below 2^24 for runs up to
1024 columns; multiplied back and added over the runs it does not, exactly as the 16-bit sums never did: an
engine carries that part wider or in pieces. A value multiplied back can be a little past the 16-bit limit
(127 x 259 = 32893), which an engine's bounds have to allow for. (The first form of this model summed the 16-bit
values as they are; no model is written that way any more, and none is computed: ``Reference`` refuses one.)

With ``--mix B`` as well, the values are mixed before they are narrowed: the columns in blocks of B, each block
times a matrix of +1 and -1 (``mixing``; sums and differences only, so whole numbers stay whole), every column
with a fixed sign first. A few large columns are spread over their block that way, and one scale for a long run
(even the whole position) then costs little, which is what a product that only gives whole rows' sums needs. The
weights are mixed the same way when the model is written, with the division by B that undoes it, and put on
8 bits again; so nothing is divided as the model runs. A mixed value can be B times a 16-bit one, and a run's
step that much larger; B is at most 256, so that a mixed value stays below 2^24. The final scores then have weights of their own ("head.w"), apart from the table the
tokens are read from.

A model made from a file that keeps its matrices turned says so instead ("values.turned": the block B; a sign for
every column of the matrices of each width, "turned.widths" and "turned.signs"). Such a file's matrices are the
model's times the signs and the mixing over the root of B, and they are kept as the file has them, in runs of small
whole numbers (``runs``), each said to be kept turned ("NAME.turned"); the sum of such a matrix takes the values
turned (``turned``): signs, mixing, and that over the root of B (a power of four, so the root is a shift), rounded.
That is 16 bits again, since the mixing over its root keeps a position's length, so a run's step and every width
after it are what they were: turned values are narrowed like any others. A row read from a table kept turned
("embed.turned") is mixed and given the signs, on a grid finer by the root's bits; the scores then have weights of
their own. Nothing of this is chosen when a model is written: the block and the signs are the file's.

A layer whose feed-forward step is a mixture of experts ("moe": how many experts, how many a position goes
through, how their weights are made by its number in ``MIXINGS``, and whether there is an expert every position
goes through as well) is written with a router and each expert's gate, up and down
(``Mixture``):

- the router is a product like any other (8-bit weights, the values narrowed as every product's are), an expert
  a row. Which experts a position goes through turns on small differences of the scores, and a router carried
  wider (16-bit values against 16-bit weights) was tried for that: it chose the unchanged model's experts no
  more often (``experiments/moe_router_bits.py``; on granite-3.1-1b-a400m, 32 experts a layer, the one model it has
  been measured on: to be measured again on a model of more experts before an engine's file format counts on
  it). What moves the choices is that the stream the router reads is the whole-number model's own, not how
  finely the router sums it;
- the chosen experts are the best-scoring, and of equal scores the lower-numbered: said here because nothing
  else says it, and two engines have to choose alike;
- their weights come from the table attention's weights come from: the softmax of the chosen experts' own
  scores, or (a model says which) what each chosen expert has of the softmax over every expert, the chosen
  ones' weights then adding up to less than 1;
- a model may have an expert that every position goes through as well: a gate, an up and a down on grids of
  their own, counted for the sigmoid of a score of its own (one more row summed against the position's values;
  the sigmoid is a table read by that score's whole number, on one grid for every layer);
- every expert's values are on the layer's grids (one grid for all the gates of a layer, one curve), so an expert
  that the calibration text seldom reached has the grid the others settled;
- what the chosen experts make is added up in whole numbers on a grid finer than the stream's and rounded once.
  Whole numbers add up the same in any order.

A layer that keeps a matrix (``Matrix``; the models whose layers are of two kinds) is the one place where the
steps are not all within 2^24: its matrices are 32-bit, a head's share of its matrix has 31 bits, and their
products and the sums of a matrix's column against a key or a query take 64. They are a head's own small sums
(128 numbers), not the sums over a model's width that a device takes in floating point.

    uv run --group torch python reference/integer_spec.py --weights DIR --out FILE --run N [--mix B] [--data DIR]

A file says in which form each of these is written, by a number ("inner", "rows", "back", a layer's kind in
"kinds") or the width itself ("resid.bits"); a file that says nothing is in the first form, as every file
written before there was a second is, and a number past those known is refused: the file was written by a
later program. The second forms are what a family needs whose columns differ by hundreds of times in size and
in gain (Gemma 4; ``FORMS`` says which family is written in which):

- the stream in 32 bits, its grid reaching some bits past what the calibration text needed ("resid.bits");
- a normalisation's gains with a power-of-two scale to each column ("G_WHICH.f" a row of them), and the row
  over its root multiplied by them as the division leaves it, rounded once after ("rows": ``ROWS``);
- what a feed-forward step's last product takes on a 16-bit grid of each position's own ("inner": ``INNERS``);
- the original's small number under every root ("floor_WHICH", and a head's "N.q.floor");
- what a step makes brought to length one and multiplied by gains before it is added ("back": ``BACKS``);
- attention whose layers have numbers of their own, every head's query, key and value normalised
  ("layout", ``NormedAttention``).

- the feed-forward step of every layer ("feed"): a dense step, or a mixture of experts where the file has one
  ("moe"); or a dense step and a mixture beside it, each normalised before the two are added
  (``DenseBesideExperts``).

A model that bends its scores towards a limit before it gives them out has a table for that ("cap":
``bent_towards``, ``Reference.bent``); the scores a file's steps end in are the ones before it.
"""

import argparse
import collections
import dataclasses
import decimal
import fractions
import functools
import hashlib
import math
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import integer_model as before  # noqa: E402
import runs  # noqa: E402

F = torch.float64
TOP, STREAM = 2**15 - 1, 2**23 - 1  # the limits of a value and of the stream
SCORE = 10  # attention scores are kept to 2^-10, or less finely in a layer whose scores would not fit then ("score.f")
LOGIT = 12  # the final scores to 2^-12
NARROW = 127  # the limit of an 8-bit value, in a model whose sums take those ("values.run")
PRODUCTS = ("q", "k", "v", "o", "gate", "up", "down")
ATTENTION = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj"}
FEED = {"gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
INTO = {"q": "g_attn", "k": "g_attn", "v": "g_attn", "gate": "g_mlp", "up": "g_mlp", "o": "o_in", "down": "down_in"}  # the grid of what each product is given
FINER = 6  # an expert's sums are kept this many bits finer than the stream they are added to, until they are mixed
ASKED = 26  # what a router beside a dense step reads of the stream is kept to 26 bits (``DenseBesideExperts``)
TEMPERATURE = 10  # a temperature is taken to 2^-10: 1024 is a temperature of 1
HOTTEST = 1 << 20  # the most a temperature is taken as, in those: 1024, where every token near the best weighs about the same
WEIGHT = 40  # a token's weight in a draw is kept to 2^-40 of the best token's: one further under than that is never drawn
TOP_P = 16  # the share of the chance a draw keeps to is taken to 2^-16
PENALTY_MOST = 8  # the most a penalty for having been written is, either way, in scores (2^15 of their units)
MIXINGS = ("softmax of the chosen", "softmax of all, the chosen as they are")  # how a position's chosen experts are weighted, by the number a model's file says ("moe")
SHARE = 11  # the score a shared expert is counted by is kept to 2^-11 (16 either way: its sigmoid is 0 or 1 to seven places beyond that)
SHARED = ("gate", "up", "curve", "down_in")  # the grids of a shared expert's values, apart from the chosen experts' ("shared_gate.f" ...)
KINDS = ("attention", "attention with a gate", "a matrix kept", "attention with every head normalised",
         "attention with every head normalised, a value as its matrix gives it, through a gate of its own")  # what mixes a layer's positions, by the number a model's file says for each layer ("kinds"; a file that says nothing: attention in every layer)
UNIT = 15  # a row brought to length one is kept to 2^-15
# In a layer that keeps a matrix:
FADE = 10  # what a head's fading is made of is summed to 2^-10 (32 either way)
RATE = 11  # the logarithm of the rate a head's matrix fades at is kept to 2^-11
SLOWEST, FASTEST = -22 * 2**RATE, 4 * 2**RATE  # the logarithms the table of what is kept goes from and to: under the first everything is kept (to 31 bits), past the second nothing
KEEPS = 31  # how much of the matrix is kept at a token, and a head's share of its matrix: of 2^31
ONE = 2**KEEPS
MATRIX_FINER = 9  # a matrix's numbers are this many bits finer than a value's grid, before the matrix is ever halved: room for twice what the calibration text's values reached
EDGE = 7  # what a matrix gives for a key, and what is written, are kept this many bits finer than a value's grid: the key times what is written
# is then rounded 13 bits down onto the matrix (a rounding that sends halves upward leans upward by half of the last bit kept, at every position)
KEPT = 2**31 - 1  # the limit of a number of the matrix
SPARE = 3  # the grid of a value kept to 24 bits holds this many bits more than the calibration text reached
ROOM = 2**30  # the most a number of the matrix is when a token begins: what a token writes then never passes the limit
COARSEST = 12  # how many times a head's matrix can have been halved
WRITTEN = 2**31 - 1  # the limit of what is written at a token, before it is divided by the head's share
# What is read can be on a grid at most so much finer than a value's: a matrix's column summed against a query is under 2^50
# (a number of the matrix under 2^31, a query of length one over 128 columns), and is brought up by at most 13 bits to its grid.
FINEST_READ = -(13 + UNIT + MATRIX_FINER + 1 - COARSEST)


def rows_of(value):
    """A matrix as 8-bit whole numbers, each row with its own power-of-two scale."""
    f = torch.floor(torch.log2(127 / value.abs().amax(1).clamp_min(1e-30))).clamp(max=30)
    return torch.floor(value * 2.0 ** f[:, None] + 0.5).clamp(-127, 127).to(torch.int8).numpy(), f.to(torch.int64).numpy()


def in_runs_of_bytes(value):
    """A matrix its source keeps in floating point, as runs of 32 columns each with a scale of its own, 8 bits a
    weight (the kind a source's own 8-bit matrices are kept as): the arrays a model's file has for it.

    One power-of-two scale to a row (``rows_of``) leaves a row whose largest weight is forty times its usual one
    two or three bits for most of its weights: the matrices that mix a model's several streams are such rows, and
    kept so they were three to eight hundredths from the source's. A scale to every 32 weights leaves each of
    them within a 254th of the largest of its own 32."""
    kind = runs.KINDS[3]
    value = value.to(F)
    rows, cols = value.shape
    blocks = value.reshape(rows, cols // kind.run, kind.run)
    d = blocks.abs().amax(-1) / 127.0  # every run's scale: its largest weight is 127 of them
    small = torch.where(d[:, :, None] > 0, torch.floor(blocks / d.clamp_min(1e-300)[:, :, None] + 0.5), torch.zeros_like(blocks)).clamp(-127, 127).to(torch.int8)
    return runs.arrays_of(kind, small.numpy().view(np.uint8).reshape(rows, -1), d.numpy().reshape(-1), None, None, None, rows)


class Written:
    """How a model's matrices become whole numbers a row, each row with its power-of-two scale: 8 bits a weight,
    mixed first where the values are mixed; or, a matrix the model's source keeps in runs of small whole numbers
    with scales of their own, as those (``runs``). Either way a matrix comes as the arrays a model's file has for
    it, by what follows the matrix's name there ("w" and "f"; or what ``runs.PARTS`` lists, and "f").

    Where the source keeps its matrices in runs (its token table is: the sums are then against values in runs of
    32 columns, not mixed), a matrix it keeps in floating point is written in runs too, of 8 bits a weight
    (``in_runs_of_bytes``), if its rows are whole runs: such a source keeps in floating point the matrices it
    would not have rounded far.

    Where the source keeps its matrices turned (``turning``: each is the model's times signs and a mixing of its
    columns, and its runs of small whole numbers are of that), a matrix is written as the source keeps it, and
    said to be kept turned ("turned"): its sums are taken against values turned the same way (``turned``), which
    comes to the model's own. A matrix such a source keeps in floating point, of a width it has signs for, is
    turned likewise before it is written, so that every sum of a value takes the value turned, and it is narrowed
    once. The table is written as it is kept too: a row read from it is turned back."""

    def __init__(self, model, mix, signs):
        self.model, self.mix, self.signs = model, mix, signs
        self.turning = model.source.turning
        if mix and self.turning is not None:
            raise ValueError("the source keeps its matrices turned, a mixing of its own: its values are not mixed another way as well")
        # Whether the source keeps its matrices in runs of small whole numbers: its table of tokens is, unless the
        # source says for itself (one that gives the table changed, no longer the file's runs, over a file kept so).
        in_runs = getattr(model.source, "kept_in_runs", None)
        self.source_in_runs = not mix and (self.turning is not None or (model.source.blocks("embed_tokens.weight") is not None if in_runs is None else in_runs))

    def said(self):
        """What a model's file says of how its values are turned, where they are."""
        if self.turning is None:
            return {}
        widths = sorted(self.turning.signs)
        return {"values.turned": np.array([self.turning.block]), "turned.widths": np.array(widths), "turned.signs": np.concatenate([self.turning.signs[wide] for wide in widths]).astype(np.int8)}

    def kept_turned(self, value):
        """A matrix of plain numbers as a source that keeps its matrices turned would keep it: its columns times
        their signs and mixed, over the root of the block. Summed against turned values it gives what the matrix
        gives against the values."""
        turning = self.turning
        return mixed(value.to(F), turning.block, torch.from_numpy(turning.signs[value.shape[-1]])) / math.sqrt(turning.block)

    def for_mixed(self, value):
        """The weights that give the same sums against mixed values: mixed the same way, over the block's size."""
        return mixed(value.to(F), self.mix, self.signs) / self.mix if self.mix else value

    def of(self, value):
        """A matrix given as plain numbers."""
        return dict(zip(("w", "f"), rows_of(self.for_mixed(value))))

    def named(self, name, by=1.0, against_mixed=True, rows=None):
        """One of the model's own matrices (or the ``rows`` of it: a slice, or the rows' numbers), times ``by``;
        ``against_mixed``: whether its sums are taken against mixed values."""
        kept = self.model.source.turned(name) if self.turning is not None else None
        if kept is not None and kept[1] != against_mixed:  # (its rows are turned and it is read by rows, or its columns are and it is summed by)
            blocks = kept[0] if rows is None else kept[0].rows(rows)
            return {**runs.arrays_of(blocks.kind, blocks.small, blocks.d, blocks.less, blocks.scale, blocks.offset, blocks.shape[0], by), "turned": np.array([1])}
        blocks = self.model.source.blocks(name)
        if blocks is None:
            wide = self.model.shapes[name][-1]
            if name == "embed_tokens.weight" and rows is None and self.source_in_runs and self.turning is None and wide % runs.KINDS[3].run == 0:
                return self.table_in_runs(name, by)
            value = self.model.raw[name]
            if rows is not None:
                value = value[torch.as_tensor(rows) if isinstance(rows, np.ndarray) else rows]
            if self.source_in_runs and value.ndim == 2 and value.shape[1] % runs.KINDS[3].run == 0:
                if self.turning is not None and against_mixed and value.shape[1] in self.turning.signs:
                    return {**in_runs_of_bytes(self.kept_turned(value * by)), "turned": np.array([1])}
                return in_runs_of_bytes(value * by)

            def made(part):
                part = part * by
                return rows_of(self.for_mixed(part) if against_mixed else part)

            # A row is written by itself (its scale is its own, and mixing stays within a row), so a matrix that
            # memory does not hold several times over (a token table: eight bytes a weight, and each step here
            # another of them) is written some rows at a time. The same numbers.
            some = max(1, PIECE // (8 * value.shape[1])) if value.ndim == 2 else len(value)
            if len(value) <= some:
                return dict(zip(("w", "f"), made(value)))
            parts = [made(value[first:first + some]) for first in range(0, len(value), some)]
            return dict(zip(("w", "f"), (np.concatenate(part) for part in zip(*parts))))
        if self.mix and against_mixed:
            raise ValueError(f"{name} is kept in runs with scales of their own: such weights are not mixed (mixing makes every weight of a block out of all of them)")
        if rows is not None:
            blocks = blocks.rows(rows)
        return runs.arrays_of(blocks.kind, blocks.small, blocks.d, blocks.less, blocks.scale, blocks.offset, blocks.shape[0], by)


    def table_in_runs(self, name, by):
        """The token table, which the source gives as plain numbers though its file keeps it in runs, in runs of 8 bits
        a weight: some rows at a time, each read by itself. Whole, it is eight bytes a weight several times over
        (nearly 50 GiB for 202,048 rows of 6,656); every run has a scale of its own, so the numbers are the same."""
        count, wide = self.model.shapes[name]
        some = max(1, PIECE // (8 * wide))
        parts = [in_runs_of_bytes(self.model.source.rows(name, range(first, min(first + some, count))) * by) for first in range(0, count, some)]
        return {what: parts[0][what] if what == "runs" else np.concatenate([part[what] for part in parts]) for what in parts[0]}


PIECE = 1 << 28  # bytes of a matrix (eight bytes a weight) made whole numbers at once: of a larger one, as many rows at a time


def put(out, name, parts):
    """A matrix's arrays into a model's, under its name."""
    out.update({f"{name}.{what}": value for what, value in parts.items()})
    return parts


@dataclasses.dataclass(frozen=True)
class Forms:
    """In which of the forms a file can have them a model's values are written (a file says each, and is read by
    what it says):

    - ``inner``: how a feed-forward step's last product is given its values (a number of ``INNERS``);
    - ``bits``, ``past``: how many bits a position's stream is kept to, and how many bits past what the
      calibration text reached its grid has room for (a stream of 24 bits has none to give);
    - ``a_scale_to_a_column``: the gains of the normalisations the stream is read through, and of those a step
      is added through, have a power-of-two scale each (one to a normalisation leaves the small gains of a row
      whose largest is hundreds of times larger a bit or two of their twelve);
    - ``small``: every normalisation of the stream keeps the original's small number under its root;
    - ``rows``: how the stream over its root goes to its gains (a number of ``ROWS``);
    - ``every_token``: a model is written only if the stream's grid where tokens enter it has room for every
      token's row, not only for the rows of the tokens the calibration text has (``room_for_every_token``)."""

    inner: int = 0
    rows: int = 0
    bits: int = 24
    past: int = 0
    a_scale_to_a_column: bool = False
    small: bool = False
    every_token: bool = False


# The forms a family's models are written in; a family not named here is written as every file so far has been.
FORMS = {before.StepsNormedBack: Forms(inner=1, rows=1, bits=32, past=4, a_scale_to_a_column=True, small=True, every_token=True),
         # (Muse Glimmer: the stream as Gemma 4's, which it is normalised back onto in the same way; a feed-forward
         # step's last product on the layer's grid, the form the engines' fastest products take)
         before.GatedStepsNormedBack: Forms(inner=0, rows=1, bits=32, past=4, a_scale_to_a_column=True, small=True, every_token=True)}


def forms_of(model):
    return FORMS.get(type(model.family), Forms())


def room_for_every_token(row_scales, entry, bits):
    """Refuses a model one of whose tokens has a row past the stream's limit where tokens enter it. That grid
    (``entry``) is chosen on the calibration text's tokens, with the room the form leaves past them; a token the
    text does not have, with a row larger than that, would be cut off there, and at every place of the stream
    after. ``row_scales``: the power-of-two scale of every token's 8-bit row ("embed.f": a row's largest weight
    is at most 127 over 2 to that). What to do about such a row (more room for every place of the stream, at the
    cost of every other row's bits) is asked, not chosen here."""
    fits = int(row_scales.min()) + int(math.floor(math.log2((2 ** (bits - 1) - 1) / 127)))
    if fits < entry:
        raise ValueError(f"token {int(row_scales.argmin())}'s row is about {2.0 ** (entry - fits):,.0f} times what a stream of {bits} bits has room for where tokens enter it "
                         f"(the grid chosen on the calibration text, 2^-{entry}): it would be cut off there")


def bent_towards(limit):
    """The table of a model that bends its scores towards a limit before it gives them out (tanh(score / limit) x
    limit): for every whole number a score's size can be on the scores' grid (2^-12), from 0 up, what it is bent
    to on that grid, as far as the first that is as near the limit as the grid tells apart; every score larger
    is bent to that one. (At a limit of 30: 805 thousand numbers.) A score under 0 is bent as its size is, and
    is under 0.

    The table is the definition: an engine reads it and computes no tanh. Each number is the nearest on the grid,
    halves upward, of the function itself: taken in 64-bit floating point, and where that lands within a
    millionth of halfway between two, taken again in 60 digits, so that the same table is written anywhere."""
    by = limit * 4096.0
    whole = torch.arange(math.ceil(by * 20) + 1, dtype=F)  # (tanh of 20 is 1 to all of 64 bits)
    exact = torch.tanh(whole / by) * by
    table = torch.floor(exact + 0.5)
    with decimal.localcontext() as context:
        context.prec = 60
        wide = decimal.Decimal(repr(float(by)))
        for at in torch.nonzero(((exact - torch.floor(exact)) - 0.5).abs() < 1e-6).flatten().tolist():
            twice = (2 * decimal.Decimal(at) / wide).exp()
            table[at] = int(((twice - 1) / (twice + 1) * wide + decimal.Decimal("0.5")).to_integral_value(decimal.ROUND_FLOOR))
    return table[: int(torch.nonzero(table == table[-1])[0]) + 1].to(torch.int32).numpy()


def gains_as_whole(gains, to_a_column):
    """Gains (normalisations x columns) as 12-bit whole numbers and their power-of-two scales: one scale to a
    normalisation, by its largest gain; or one to each column, by that gain (a gain of nothing, or next to it,
    has the finest scale there is, 2^-30)."""
    if to_a_column:
        f = torch.floor(torch.log2(2047 / gains.abs().clamp_min(2.0**-40))).clamp(max=30)
        return torch.floor(gains * 2.0**f + 0.5).to(torch.int64).numpy(), f.to(torch.int64).numpy()
    f = torch.floor(torch.log2(2047 / gains.abs().amax(1)))
    return torch.floor(gains * 2.0 ** f[:, None] + 0.5).to(torch.int64).numpy(), f.to(torch.int64).numpy()


POSITIONS = 2048  # how many positions a model's table of turnings has where nobody says: a text cannot be longer than the table


def turned_by(model):
    """How a model's layers turn a head's columns by the position: the different ways, in the order the layers
    first have them (each: how many of a head's first columns, the base of the angles, and what a pair's number
    is counted against: ``turnings``), and for every layer which of them is its own (the first, where a layer
    turns nothing)."""
    ways, own = [], []
    for mixer in model.mix:
        turning = step_of(mixer).turning(model, mixer)
        if turning:
            turning = (*turning, turning[0] // 2)[:3]
            if turning not in ways:
                ways.append(turning)
        own.append(ways.index(turning) if turning else 0)
    return ways, own


def turnings_of(model, positions):
    """A model's tables of turnings for texts of ``positions`` positions, by their names in a file (a table to
    each way its layers turn by: the first "cos" and "sin", the rest numbered after, "cos.1" ...); with the ways
    and every layer's own (``turned_by``)."""
    ways, own = turned_by(model)
    tables = {}
    for number, (turned, theta, span) in enumerate(ways):
        tables["cos" + (f".{number}" if number else "")], tables["sin" + (f".{number}" if number else "")] = turnings(turned, theta, positions, span)
    return tables, ways, own


def turnings(part, theta, positions, span=None):
    """The cosine and the sine each position turns a head's first ``part`` columns by (positions x part / 2, to
    2^-14): pair j by the position times theta^(-j / span), ``span`` being the number of pairs unless said."""
    half = part // 2
    angles = torch.arange(positions, dtype=F)[:, None] * (theta ** (-torch.arange(half, dtype=F) / (span or half)))[None]
    return tuple(torch.floor(of(angles) * 2.0**14 + 0.5).to(torch.int16).numpy() for of in (torch.cos, torch.sin))


def export(model, texts, positions=POSITIONS, mix=0, tables=True, out=None):
    """The whole numbers of the model. ``model`` has read the calibration text already. ``tables``: without them,
    the token table and the scores' own weights are not written (a layer that reads another model's has none).
    ``out``: where the arrays go by name, if not a dict made here (for a model too large to hold whole: one
    that writes the large ones away as they come, ``written_as_they_come``)."""
    width, layers, forms = model.width, model.layers, forms_of(model)
    scale = math.sqrt(width)  # the normalisation here divides by the root of the sum, not of the mean: the rest goes into the weights
    for (kind, number), kept in list(model.samples.items()):
        if kind.endswith("before the gain"):
            model.samples[kind + ", unit", number] = [sample / scale for sample in kept]
        if kind == "delta_read":  # the reading divides a query by the root of its width before the matrix is read; here that is done after
            model.samples[kind + ", with keys of length one", number] = [sample * math.sqrt(model.mix[number].key_wide) for sample in kept]
    out = {} if out is None else out

    def grid(kind, number, bits=16):
        return model.grid(kind, number, bits)

    # Constants a model multiplies by go into the weights beside them, once, here: a token's row as it enters the
    # stream, what each step adds to the stream (its last product), and the final scores (their own weights).
    back = 1.0 if model.back_by is None else model.back_by
    signs = torch.from_numpy(signs_of(max(shape[-1] for shape in model.shapes.values() if len(shape) >= 2)))  # the widest product's columns (experts kept in one array: its last axis)
    weights = Written(model, mix, signs)
    for_mixed = weights.for_mixed
    if tables:
        put(out, "embed", weights.named("embed_tokens.weight", 1.0 if model.embed_by is None else model.embed_by, against_mixed=False))
    if mix:
        out["values.mix"], out["mix.signs"] = np.array([mix]), signs.numpy()
    out.update(weights.said())
    # the scores' own weights: the table mixed, or a table of their own, or the table without what a token's row is multiplied by
    if tables and (mix or model.head_name != "embed_tokens.weight" or model.embed_by is not None or model.scores_over is not None):
        put(out, "head", weights.named(model.head_name, 1.0 if model.scores_over is None else 1 / model.scores_over))
    out["resid.f"] = np.array([grid("resid", site, forms.bits) - forms.past for site in range(2 * layers + 1)])
    if forms.bits != 24:
        out["resid.bits"] = np.array([forms.bits])
    if forms.every_token:
        room_for_every_token(out["embed.f"], int(out["resid.f"][0]), forms.bits)
    steps = [step_of(mixer) for mixer in model.mix]  # what mixes each layer's positions
    if any(step.kind != KINDS[0] for step in steps):
        out["kinds"] = np.array([KINDS.index(step.kind) for step in steps])
    # The grids of what each kind of step works with (nothing, in a layer that has no such values). A value kept
    # to 24 bits has bits to spare, and what it reaches on a long text the short calibration texts do not show
    # (a matrix fills as a text goes on): those grids leave room for SPARE bits more.
    for kind in sorted({kind for step in steps for kind in (*step.grids, *step.wide)}):  # (a name can be a 16-bit value in one kind of layer and a wide one in another)
        out[kind + ".f"] = np.array([grid(step.grids[kind], layer, 16) if kind in step.grids else grid(step.wide[kind], layer, 24) - SPARE if kind in step.wide else 0
                                     for layer, step in enumerate(steps)])
    for kind in ("gate", "up", "curve") + (("down_in",) if forms.inner == 0 else ()):  # (a layer has a grid for what its last product takes in the first form alone)
        out[kind + ".f"] = np.array([grid(kind, layer) for layer in range(layers)])
    if forms.inner:
        out["inner"] = np.array([forms.inner])
    if forms.rows:
        out["rows"] = np.array([forms.rows])
    streams = STREAMS_OF[type(model.streams)]
    streams.written(out, model, grid, weights, forms)
    for layer, table in enumerate(model.tables):
        if table:
            if "table" in out:
                raise NotImplementedError("a model that reads more than one table by its tokens is not written as whole numbers")
            TABLE.written(out, model, layer, table, grid, weights)
    if type(model.feed) not in FEED_OF:  # (written as one of the others it would be another model's file)
        raise NotImplementedError(f"a feed-forward step of this kind ({type(model.feed).__name__}) is not written as whole numbers")
    feed = FEED_OF[type(model.feed)]
    mixture = model.feed if isinstance(model.feed, before.Mixture) else None
    feed.told(out, model, grid, forms)
    if any(getattr(mixer, "gate_is_a_sigmoid", False) for mixer in model.mix):
        out["kept.gate"] = np.array([1])  # what a layer that keeps a matrix puts its gate through: 1, a sigmoid (nothing said: the curve)
    chosen = next((mixer.chosen for mixer in model.mix if getattr(mixer, "chosen", None)), None)
    if chosen:  # attention looks only at positions chosen for it: how many positions, in groups of how many, by how many small queries, how wide
        out["chosen"] = np.array([chosen.budget, chosen.group, chosen.heads, chosen.wide])
        # The grids of choosing are chosen on texts long enough for anything to be chosen; a model written from
        # shorter ones has none, and reads no text longer than what is always looked at (``Reference`` says so).
        choosing = [layer for layer, mixer in enumerate(model.mix) if getattr(mixer, "chosen", None)]
        if all((site, layer) in model.samples for layer in choosing for site, _ in GatedAttention.choosing.values()):
            for kind, (site, bits) in GatedAttention.choosing.items():
                out[kind + ".f"] = np.array([grid(site, layer, bits) if layer in choosing else 0 for layer in range(layers)])
    if (mixture and mixture.where.shared) or any(step.gated for step in steps) or streams.finer:
        out["sigmoid"] = torch.floor(torch.sigmoid(torch.arange(-TOP, TOP + 1, dtype=F) / 2.0**SHARE) * 2.0**16 + 0.5).to(torch.int32).numpy()
    if any(step.kind == KINDS[2] for step in steps):
        # How much of its matrix a head keeps at a token is exp(-r), the rate r a number of the head's own times the
        # softplus of what the token's values are summed to. Two tables every layer reads: the logarithm of the
        # softplus, by that sum's whole number; and exp(-exp(t)) by the logarithm of the rate, which is the first
        # table's number and the head's own added up.
        toward = torch.arange(-TOP, TOP + 1, dtype=F) / 2.0**FADE
        out["soft"] = torch.floor(torch.log(torch.nn.functional.softplus(toward)) * 2.0**RATE + 0.5).to(torch.int32).numpy()
        out["keep"] = torch.floor(torch.exp(-torch.exp(torch.arange(SLOWEST, FASTEST + 1, dtype=F) / 2.0**RATE)) * 2.0**KEEPS + 0.5).to(torch.int64).numpy()
        # ... and, where it is not the model's own, the order its heads of values are given to the last product in (``before.ORDERS``)
        out["kept"] = np.array(next(step.sizes(mixer) for step, mixer in zip(steps, model.mix) if step.kind == KINDS[2]) + ([model.heads_out] if model.heads_out else []))
    for layer in range(layers):
        name = f"layers.{layer}."
        steps[layer].written(out, model, layer, weights, back)
        feed.written(out, model, layer, weights, back)
        gate = torch.arange(-TOP, TOP + 1, dtype=F) / 2.0 ** int(out["gate.f"][layer])
        out[f"{layer}.curve"] = torch.floor(model.feed.curve(gate) * 2.0 ** int(out["curve.f"][layer]) + 0.5).clamp(-TOP, TOP).to(torch.int16).numpy()  # the curve the model names, as a table
    tables, ways, own = turnings_of(model, positions)
    out.update(tables)
    if not ways:
        raise NotImplementedError("a model none of whose layers turns by the position is not written as whole numbers")
    part = ways[0][0]
    if len(ways) > 1 and not all(step in OWN_NUMBERS for step in steps):  # (the other kinds of layer are all turned by the first table)
        raise NotImplementedError("layers that turn by the position in more than one way are written only where every layer says its own numbers of attention")
    if any(step in OWN_NUMBERS for step in steps):
        # A layer's own numbers of attention, where layers differ in them: heads that ask, a head's width, heads of
        # keys and values, how many of a head's first columns are turned, by which table of turnings, how many
        # positions a position looks at with itself (0: every one up to itself), whether a value is the key's sum.
        out["layout"] = np.array([[mixer.at.heads, mixer.at.head, mixer.at.kv_heads, 2 * mixer.at.pairs, own[layer], mixer.at.window or 0, int(mixer.at.v_from_k)]
                                  for layer, mixer in enumerate(model.mix)])
    out["exp"] = torch.floor(torch.exp(-torch.arange(2561, dtype=F) / 128) * 2.0**16 + 0.5).to(torch.int32).numpy()
    if model.cap is not None:
        out["cap"] = bent_towards(model.cap)
    out["shape"] = np.array([layers, width, model.heads, model.kv_heads])
    if (model.head, part) != (width // model.heads, width // model.heads):  # a head of a width of its own, or turned only in part
        out["head"] = np.array([model.head, part])
    return out


def record(model, texts, a_layer_at_a_time=False, ends_everywhere=False):
    """The original reads ``texts`` and keeps, at every site, the samples a whole-number model's grids are chosen
    by (``Model.recorded``). ``a_layer_at_a_time``, ``ends_everywhere``: as ``whole_numbers`` says."""
    plain = before.How("as the library computes it")
    model.recording, model.ends_everywhere = True, ends_everywhere
    try:
        if a_layer_at_a_time:
            model.forward_each(texts, plain)
        else:
            for tokens in texts:
                model.forward(tokens, plain)
    finally:
        model.recording = model.ends_everywhere = False
    model.apart_joined()


def whole_numbers(model, texts, run, mix=0, positions=POSITIONS, a_layer_at_a_time=False, recorded=False, out=None, once_made=None, ends_everywhere=False):
    """The whole-number model of ``model`` (an ``integer_model.Model``), its grids chosen on ``texts`` (lists of
    tokens): the sums take 8-bit values scaled per ``run`` columns, mixed in blocks of ``mix`` columns first if
    given; ``positions``: how long a text the model's table of turnings is for; ``a_layer_at_a_time``: the original
    reads the texts a layer at a time (``Model.forward_each``: for an original slow to read, as one kept in a
    GGUF file is; the samples the grids are chosen on are then drawn otherwise, so this is said by whoever
    writes a model and kept to when it is written again). ``ends_everywhere``: the last reading of the stream,
    before the scores, is sampled at every position of the texts. Without it that one grid is chosen on each
    text's last position alone (the only place the original is asked for scores while it reads the texts), and a
    model that gives scores at other positions has there numbers the grid was never shown: on a Gemma 4 with
    experts, written so, a sixth of the positions of other texts had a column of that reading cut off. It is
    another file, so, like the other, said by whoever writes a model; the files written before there was such a
    choice are those without. Every other site's samples are the ones drawn without it
    (``Model.sampled_apart``), so the two files differ in that reading's grids ("g_last.f", and "x_last.f" where a
    file has one) and nowhere else.
    ``recorded``: the model has read these texts for its
    samples already (``record``, here or in a run before: ``Model.take_recorded``), and does not read them again.
    ``out``: where the arrays go, as ``export`` takes it. ``once_made``: called when the arrays are made of the
    original and before they are read back (from there on the original is not asked anything).
    Gives the arrays, how far each layer's attention scores reached on the texts, and how finely each layer keeps them."""
    if not 1 <= run <= 1024:
        raise ValueError("the sums take 8-bit values in runs of 1 to 1024 columns: past that, a run's sum of 8-bit values against 8-bit weights no longer stays below 2^24")
    if not recorded:
        record(model, texts, a_layer_at_a_time, ends_everywhere)
    arrays = export(model, None, positions=positions, mix=mix, out=out)  # (``out``: as ``export`` takes it)
    arrays["values.run"] = np.array([run])
    if once_made is not None:  # (whoever has no room for the original beside what reads the arrays back lets go of it here)
        once_made()
    # Scores that pass the stream's limit are cut off there, and then the best of them no longer stands out. So a
    # layer whose scores reach further on the calibration text (with as much room again) keeps them less finely.
    # A layer's scores depend on the layers before it, so this is measured again with what was just settled,
    # until nothing changes.
    for _ in range(6):
        measuring = Reference(arrays)
        measuring.reach = [0] * model.layers
        measuring.forward_each(texts)  # (a layer's weights made ready once for all the texts; the whole numbers are each text's own either way)
        reach = [found / 2.0 ** int(arrays["q.f"][layer] + arrays["k.f"][layer] + 3) for layer, found in enumerate(measuring.reach)]
        fine = [min(SCORE, math.floor(math.log2(STREAM / (2 * max(far, 1e-9))))) for far in reach]
        if fine == measuring.score_f:
            return arrays, reach, fine
        arrays["score.f"] = np.array(fine)
    raise SystemExit("how finely to keep the attention scores did not settle")


def digest_of(arrays, at_once=1 << 28):
    """A short name for a model's whole numbers: of every array's name and bytes, in the order of the names. (An
    array of more than ``at_once`` bytes is taken some rows at a time: the same bytes, without a second copy of a
    table as large as the memory.)"""
    seen = hashlib.sha256()
    for key in sorted(arrays):
        value = arrays[key]
        seen.update(key.encode())
        if value.nbytes <= at_once or value.ndim < 2:
            seen.update(np.ascontiguousarray(value).tobytes())
            continue
        rows = max(1, at_once // (value.nbytes // len(value)))
        for first in range(0, len(value), rows):
            seen.update(np.ascontiguousarray(value[first:first + rows]).tobytes())
    return seen.hexdigest()[:16]


WEIGHTS_KEPT = 8 << 30  # bytes of weights the reference keeps in the form its sums take (eight bytes a weight)


def narrowed(x, run):
    """``x`` (whole numbers within 16 bits) as 8-bit values and what each stands for: per run of ``run`` columns of the
    last axis, the smallest whole number that brings the run's largest value within 127, and the values divided by
    it, rounded to the nearest, halves upward. The last run is shorter when the columns do not divide evenly."""
    cols = x.shape[-1]
    short = -cols % run
    runs = torch.nn.functional.pad(x, (0, short)).reshape(*x.shape[:-1], (cols + short) // run, run)
    step = torch.div(runs.abs().amax(-1, keepdim=True) + NARROW - 1, NARROW, rounding_mode="floor").clamp(min=1)
    narrow = torch.div(2 * runs + step, 2 * step, rounding_mode="floor")  # within 127 either way: the largest is at most 127 steps
    return narrow.reshape(*x.shape[:-1], -1)[..., :cols], step.expand_as(runs).reshape(*x.shape[:-1], -1)[..., :cols]


def signs_of(count):
    """A fixed sign for each column: -1 where a bit of the column's number times a constant is set."""
    return np.where((np.arange(count, dtype=np.uint64) * 0x9E3779B1 >> 15) & 1, -1, 1).astype(np.int8)


def mixing(block):
    """block x block of +1 and -1, every row at right angles to every other: times its own transpose it is block times nothing-changed."""
    h = torch.ones(1, 1, dtype=F)
    while h.shape[0] < block:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    if h.shape[0] != block:
        raise SystemExit("columns are mixed in blocks of a power of two")
    return h


def mixed(x, block, signs):
    """``x`` with a sign per column, then every block of columns times ``mixing``. Exact: whole numbers in, whole numbers out."""
    cols = x.shape[-1]
    if cols % block:
        raise SystemExit(f"{cols} columns do not divide into blocks of {block}")
    turned = (x.to(F) * signs[:cols].to(F)).reshape(*x.shape[:-1], cols // block, block) @ mixing(block)
    return turned.reshape(x.shape)


def mixed_whole(x, block):
    """``x`` (64-bit whole numbers) with every block of ``block`` columns times ``mixing``, taken by sums and
    differences of halves, a block's two halves, then each half's, down to pairs: the numbers the matrix gives,
    without it (a block of 1,024 columns is a million of its numbers to every block)."""
    cols = x.shape[-1]
    if block < 1 or block & (block - 1) or cols % block:
        raise ValueError(f"{cols} columns are not mixed in blocks of {block}: blocks of a power of two, a whole number of them")
    out, half = x.reshape(-1, block), 1
    while half < block:
        pairs = out.reshape(-1, block // (2 * half), 2, half)
        out = torch.stack([pairs[:, :, 0] + pairs[:, :, 1], pairs[:, :, 0] - pairs[:, :, 1]], 2).reshape(-1, block)
        half *= 2
    return out.reshape(x.shape)


def root_of(block):
    """How many bits the root of ``block`` is a shift by: a block is a power of four, so that its root is a power of two."""
    bits = block.bit_length() - 1
    if block < 4 or block != 1 << bits or bits % 2:
        raise ValueError(f"values turned in blocks of {block} columns: only blocks of a power of four, whose root is a shift, are computed")
    return bits // 2


def turned(x, block, signs):
    """What a matrix kept turned is summed against, of the values ``x`` (whole numbers within 16 bits): every
    column times its sign, every block of ``block`` columns mixed (``mixed_whole``), and that over the root of
    ``block``, rounded to the nearest, halves upward.

    Mixing over the root keeps a row's length, so what comes out is of the size of what went in and is taken as
    16-bit values again, on the grid the values were on: nothing after it is wider than it was. One number can
    still be past 16 bits, where a block's columns nearly all pull the way of one of the mixing's rows; whoever
    asks cuts it off at the limit, and counts it."""
    root = root_of(block)
    return shift(mixed_whole(x * signs, block), root)


def shift(n, by):
    """n / 2^by, rounded to the nearest whole number, halves upward. ``by`` may be negative (then nothing is lost) and may differ per element."""
    by = torch.as_tensor(by)
    down, up = by.clamp(min=0), (-by).clamp(min=0)
    half = torch.where(by > 0, torch.ones_like(by) << (down - 1).clamp(min=0), torch.zeros_like(by))
    return ((n + half) >> down) << up


def seen_within(window, count):
    """Which positions each of ``count`` looks at (positions x positions) in a layer that looks at itself and the
    ``window`` - 1 before it; None where it looks at every one up to itself (``window`` 0)."""
    if not window:
        return None
    back = torch.arange(count)[:, None] - torch.arange(count)[None, :]  # how far before the asking position the offering one is
    return (back >= 0) & (back < window)


def onto(n, by, most):
    """n / 2^by rounded to the nearest whole number (halves upward) and cut off at +-most, whatever ``by`` is
    (it may differ per element). Where a number's own scale is part of ``by`` (a gain's, a row's), ``by`` has
    no bound a model could not pass, and what happens past 64 bits is said here: more than 62 leaves nothing
    (of a number below 2^61); under 0 the number is doubled -by times, and one that would pass the limit is the
    limit."""
    by = torch.as_tensor(by)
    down, up = by.clamp(0, 62), (-by).clamp(0, 62)
    half = torch.where(by > 0, torch.ones_like(by) << (down - 1).clamp(min=0), torch.zeros_like(by))
    n = (n + half) >> down
    room = torch.full_like(up, most) >> up  # the largest number that is within the limit doubled so many times
    return torch.where(n > room, most, torch.where(n < -room, -most, n << up)).clamp(-most, most)


class Attention:
    """A layer's positions mixed by attention as the first models here have it: a head as wide as the model's
    width over its heads, all of it turned by the position."""

    kind, gated = KINDS[0], False
    grids = {"q": "q", "k": "k", "v": "v", "o_in": "o_in"}  # the grids its values are on (as the file names them): what each is chosen on, by the reading's name for it
    wide = {}  # the same for values kept to 24 bits

    def turning(self, model, mixer):
        """How many of a head's columns are turned by the position, and the base of the angles."""
        return model.head, model.config["rope_theta"]

    def written(self, out, model, layer, weights, back):
        """The step's weights as whole numbers, into ``out`` (``weights``: how a matrix becomes those, ``Written``)."""
        name = f"layers.{layer}."
        for short, where in ATTENTION.items():
            # Attention divides its scores by the root of a head's width (or multiplies them by a constant of the
            # model's). The reference divides by 8 (a shift), which is that root when a head has 64 columns; the
            # rest goes into q here.
            narrower = 8 * (1 / math.sqrt(model.head) if model.attend_by is None else model.attend_by) if short == "q" else 1.0
            f = put(out, f"{layer}.{short}", weights.named(name + where + ".weight", narrower * (back if short == "o" else 1.0)))["f"]
            if short in "qkv":  # the bias, on the grid of the sum it joins (nothing, in a model without one)
                bias = model.raw[name + where + ".bias"] * narrower if name + where + ".bias" in model.shapes else torch.zeros(len(f), dtype=F)
                out[f"{layer}.{short}.b"] = torch.floor(bias * 2.0 ** torch.from_numpy(f + int(out[INTO[short] + ".f"][layer])) + 0.5).to(torch.int64).numpy()

    def forward(self, ref, x, layer, f, count, f_out):
        """What the step adds to the stream, on the grid ``f_out``."""
        q = ref.note(f"{layer} q", ref.product(x, layer, "q", f["g_attn"], f["q"]))
        k = ref.product(x, layer, "k", f["g_attn"], f["k"])
        v = ref.product(x, layer, "v", f["g_attn"], f["v"])
        at = ref.at[layer]
        q = ref.note(f"{layer} q turned", ref.turn(q.reshape(count, at.heads, at.head).transpose(0, 1), count, by=at))
        k = ref.turn(k.reshape(count, at.kv_heads, at.head).transpose(0, 1), count, by=at)
        v = v.reshape(count, at.kv_heads, at.head).transpose(0, 1)
        share = at.heads // at.kv_heads
        mixed = ref.attend(q, k.repeat_interleave(share, 0), v.repeat_interleave(share, 0), layer, f["o_in"], seen_within(at.window, count))
        mixed = ref.note(f"{layer} mixed", mixed).transpose(0, 1).reshape(count, at.heads * at.head)
        return ref.product(mixed, layer, "o", f["o_in"], f_out, None)


class GatedAttention:
    """Attention as the models with layers of two kinds have it: a head of a width of its own; every head's query
    and key brought to length one and multiplied by a gain, column by column; only the first columns of a head
    turned by the position; and what attention gives multiplied, number by number, by the sigmoid of a gate the
    position's values are summed for beside the query ("let").

    - a query or a key is summed onto a grid of its own ("q_sum.f", "k_sum.f"), each head's row of it brought to
      length one as the stream's rows are (to 2^-UNIT), and multiplied by 12-bit gains with one power-of-two scale
      (``N.q.gain``, ``N.q.gain.f``). The root of a head's width that a mean takes and a length does not is in
      the gains, and so is what the scores are divided by beyond the 8 the reference divides by;
    - the small number the model adds under the root is left out: against the mean square of a query or a key it
      is nothing;
    - the gate is summed onto the grid the sigmoid's table is read by (2^-SHARE) and what attention gives, still on
      the values' grid, is multiplied by the table's 16 bits and put on the grid of what the last product takes."""

    kind, gated = KINDS[1], True
    grids = {"q": "q", "k": "k", "v": "v", "o_in": "o_in", "q_sum": "q_sum", "k_sum": "k_sum"}
    wide = {}
    choosing = {"choose_q_sum": ("choose_q_sum", 16), "choose_k_sum": ("choose_k_sum", 16), "choose_q": ("choose_q", 16), "choose_k": ("choose_k", 16), "choose": ("choose_each", 24)}  # where positions are chosen

    def turning(self, model, mixer):
        return int(model.head * mixer.turns), mixer.theta

    def written(self, out, model, layer, weights, back):
        name, heads, head = f"layers.{layer}.self_attn.", model.heads, model.head
        queries = (np.arange(heads)[:, None] * 2 * head + np.arange(head)).reshape(-1)  # the rows of one matrix: a head's query, then its gate
        for short, where, rows, by in (("q", "q_proj", queries, 1.0), ("let", "q_proj", queries + head, 1.0), ("k", "k_proj", None, 1.0), ("v", "v_proj", None, 1.0), ("o", "o_proj", None, back)):
            put(out, f"{layer}.{short}", weights.named(name + where + ".weight", by, rows=rows))
        narrower = 8 / math.sqrt(head)  # the scores are divided by the root of a head's width; the reference divides by 8
        out["q.f"][layer] -= max(0, math.ceil(math.log2(narrower)))  # a query is kept times that: room for it, where that is more than 1
        for short, by in (("q", narrower), ("k", 1.0)):
            gains = model.gain(name + f"{short}_norm.weight") * math.sqrt(head) * by
            f = math.floor(math.log2(2047 / float(gains.abs().max())))
            out[f"{layer}.{short}.gain"], out[f"{layer}.{short}.gain.f"] = torch.floor(gains * 2.0**f + 0.5).to(torch.int64).numpy(), np.array([f])
        chosen = model.mix[layer].chosen
        if chosen:  # the small queries and the key that positions are chosen by: one matrix in the original, the queries' rows first
            queries = chosen.heads * chosen.wide
            put(out, f"{layer}.choose.q", weights.named(name + "indexer.index_qk_proj.weight", 1.0, rows=np.arange(queries)))
            put(out, f"{layer}.choose.k", weights.named(name + "indexer.index_qk_proj.weight", 1.0, rows=np.arange(queries, queries + chosen.wide)))
            for short in "qk":
                gains = model.gain(name + f"indexer.{short}_layernorm.weight") * math.sqrt(chosen.wide)
                f = math.floor(math.log2(2047 / float(gains.abs().max())))
                out[f"{layer}.choose.{short}.gain"], out[f"{layer}.choose.{short}.gain.f"] = torch.floor(gains * 2.0**f + 0.5).to(torch.int64).numpy(), np.array([f])

    def forward(self, ref, x, layer, f, count, f_out):
        q, let, k, v = self.offered(ref, x, layer, f, count)
        return self.looked(ref, q, let, k, v, layer, f, f_out, CHOOSING.seen(ref, x, layer, f, count) if ref.chosen else None)

    def offered(self, ref, x, layer, f, count, at=None):
        """What the positions make of what they read: each its queries (turned), the gate of what attention will
        give it, and the key and the value it offers to those that look at it (heads of keys x positions x a
        head's width; the keys turned). ``at``: the positions they are turned as, where not the first in order."""
        a, own = ref.a, ref.at[layer]

        def of_length_one(y, short, heads):
            unit = ref.bare(y.reshape(count, heads, own.head), UNIT, lifted=True)
            return shift(unit * a[f"{layer}.{short}.gain"], UNIT + int(a[f"{layer}.{short}.gain.f"]) - f[short]).clamp(-TOP, TOP).transpose(0, 1)

        q = ref.note(f"{layer} q", of_length_one(ref.product(x, layer, "q", f["g_attn"], f["q_sum"]), "q", own.heads))
        k = of_length_one(ref.product(x, layer, "k", f["g_attn"], f["k_sum"]), "k", own.kv_heads)
        v = ref.product(x, layer, "v", f["g_attn"], f["v"]).reshape(count, own.kv_heads, own.head).transpose(0, 1)
        let = ref.note(f"{layer} let", ref.product(x, layer, "let", f["g_attn"], SHARE))
        return ref.note(f"{layer} q turned", ref.turn(q, count, at, own)), let, ref.turn(k, count, at, own), v

    def looked(self, ref, q, let, k, v, layer, f, f_out, seen):
        """What the queries' positions are given of the values, through their gates. ``seen``: queries' positions x
        the keys', which of them each looks at (nothing said: every one up to itself)."""
        own = ref.at[layer]
        share = own.heads // own.kv_heads
        mixed = ref.attend(q, k.repeat_interleave(share, 0), v.repeat_interleave(share, 0), layer, f["v"], seen)  # on the values' own grid: nothing lost before the gate
        mixed = mixed.transpose(0, 1).reshape(q.shape[1], own.heads * own.head)
        passed = shift(mixed * ref.a["sigmoid"][let + TOP], 16 + f["v"] - f["o_in"]).clamp(-TOP, TOP)
        return ref.product(ref.note(f"{layer} mixed", passed), layer, "o", f["o_in"], f_out, None)


def a_position_at_a_time(k, q, v, written, keeps, finer_read, counted=lambda kind, value, limit: None, began=None):
    """What the heads of a layer that keeps a matrix read, the matrices starting as nothing (or, with ``began``, as
    an earlier part of the text left them: every head's matrix, share and how coarse it stands).

    ``k``, ``q``: positions x heads x a key's width, of length one to 2^-UNIT. ``v``: positions x heads x a value's
    width, 24 bits. ``written``: positions x heads, of 2^16. ``keeps``: positions x heads, of 2^KEEPS.
    ``finer_read``: how many bits finer a value's grid is than the grid of what is read (fewer, if negative).
    Gives what is read at every position (32 bits: cut off there before the share multiplies), and for every head as the text leaves it:
    its matrix, its share and how many times coarser its matrix stands. ``counted`` is told of every number cut
    off at a limit.

    A head's matrix as it is meant is its whole numbers, times 2^coarser, times its share (of 2^KEEPS), on the
    grid MATRIX_FINER bits finer than a value's. At a position, in this order:

    1. a matrix with a number past ROOM (the last position wrote it) is halved, rounded, and stands one coarser;
    2. the share is multiplied by what is kept, rounded. While it is a half or less and the matrix stands
       coarser than it began, the share is doubled and the matrix stands one finer: nothing is rounded. If it is
       still a half or less, the matrix is multiplied by it, rounded, and the share is one again;
    3. what the matrix gives for the key: its columns summed against the key, put on the grid EDGE bits finer
       than a value's, times the share;
    4. what is written: the value less that, times how much is written, rounded; then divided by the share
       (times 2^62 over the share, a whole number, and 31 bits down). If the largest of it, times a key's
       largest, would pass ROOM on the matrix's grid, the matrix is halved first, as often as it takes;
    5. the matrix takes the key times what is written, rounded onto its grid;
    6. what is read: the matrix's columns summed against the query, times the share.

    Known and left: a number of the matrix that has come down to one unit never fades to nothing if it is positive
    (a half rounds upward); what is written is rounded on its own grid before the key multiplies it, so a
    difference under half a unit of that grid writes nothing; when room is made in step 4, what the matrix gave
    for the key was taken before the halving rounded it. Each is within a unit of the last bit kept.

    So no number of a matrix is cut off (short of a matrix halved COARSEST times): a matrix that fills stands
    coarser instead, and one that fades stands finer again. Nothing here passes 64 bits: a matrix's column
    against a key of length one is under 2^31 x 2^15 x 12 (the root of 128), what is written is cut off under
    2^31 before it is divided by a share above 2^30 (times less than 2^32), and the rest are products of two
    numbers of at most 2^31."""
    if finer_read < FINEST_READ:
        raise ValueError(f"what is read is {-finer_read} bits finer than a value; past {-FINEST_READ}, a matrix's column summed against a query and brought to that grid does not fit 64 bits")
    count, heads, wide = v.shape
    kept = torch.zeros(heads, k.shape[-1], wide, dtype=torch.int64)
    share = torch.full((heads,), ONE, dtype=torch.int64)
    coarser = torch.zeros(heads, dtype=torch.int64)
    if began is not None:
        kept, share, coarser = (value.clone() for value in began)
    read = torch.zeros(count, heads, wide, dtype=torch.int64)

    def halved(kept, coarser, which):
        which = which & (coarser < COARSEST)
        return torch.where(which[:, None, None], shift(kept, 1), kept), coarser + which.to(torch.int64)

    for at in range(count):
        kept, coarser = halved(kept, coarser, kept.abs().amax((1, 2)) > ROOM)
        counted("kept", kept, ROOM)  # only a matrix that can be halved no more
        kept = kept.clamp(-ROOM, ROOM)
        share = shift(share * keeps[at], KEEPS)
        for _ in range(COARSEST):
            finer = (share <= ONE // 2) & (coarser > 0)
            share, coarser = torch.where(finer, share * 2, share), coarser - finer.to(torch.int64)
        low = share <= ONE // 2
        kept = torch.where(low[:, None, None], shift(kept * share[:, None, None], KEEPS), kept)
        share = torch.where(low, torch.full_like(share, ONE), share)
        gives = shift((kept * k[at][:, :, None]).sum(1), UNIT + MATRIX_FINER - EDGE - coarser[:, None])
        counted("given for a key", gives, KEPT)
        there = shift(gives.clamp(-KEPT, KEPT) * share[:, None], KEEPS)
        change = shift((v[at] * 2**EDGE - there) * written[at][:, None], 16)
        counted("written", change, WRITTEN)
        stored = shift(change.clamp(-WRITTEN, WRITTEN) * torch.div(2**62, share, rounding_mode="floor")[:, None], KEEPS)
        largest = stored.abs().amax(1)
        for _ in range(MATRIX_FINER - EDGE + 3):  # what is written is under 2^32: so many halvings make room for any of it
            kept, coarser = halved(kept, coarser, largest >= (2 ** (ROOM.bit_length() - 1 - MATRIX_FINER + EDGE)) << coarser)
        kept = kept + shift(k[at][:, :, None] * stored[:, None, :], UNIT + EDGE - MATRIX_FINER + coarser[:, None, None])
        counted("kept", kept, KEPT)
        kept = kept.clamp(-KEPT, KEPT)
        # (summed one bit short of its grid: times a share above a half, nothing that fits the grid is cut off before the share multiplies)
        summed = shift((kept * q[at][:, :, None]).sum(1), UNIT + MATRIX_FINER + finer_read + 1 - coarser[:, None]).clamp(-KEPT, KEPT)
        read[at] = shift(summed * share[:, None], KEEPS - 1)
    counted("read", read, KEPT)
    return read.clamp(-KEPT, KEPT), kept, share, coarser


class Choosing:
    """Which positions a position of attention looks at, in a model where that is not all of them ("chosen": how
    many positions, in groups of how many, by how many small queries, how wide).

    - Beside its query and key a position has a few small queries and one small key: products of what the step
      reads ("N.choose.q", "N.choose.k"), each onto a grid of its own. A query is brought to length one, multiplied
      by 12-bit gains and turned as the position is, like attention's own.
    - The keys of every full group of positions in a row are added up (the original takes their mean and then
      divides by its length: the sum over its length is the same, and nothing is rounded for the mean), brought to
      length one, multiplied by gains, and turned as the group's first position is.
    - A position scores a group by its queries' sums with the group's key, each put on the layer's grid for them
      ("choose.f", 24-bit) and counted as nothing where it is below nothing, added up over the queries. (The
      original divides by a root of the width after that: it changes no order, and is left out.)
    - The groups full once the position is read are scored, its own among them where it fills it. While they hold
      no more positions than the budget, the position looks at every position so far. Past that it looks at the
      positions of the best-scoring groups, as many as hold the budget, and at those of the group not yet full; of
      equal scores the earlier group. That order is taken of one whole number a group, the score times 2^18 and
      the group's number counted down from there: no two are alike, so every device takes the same groups however
      it finds the largest. (A score is below 2^26: the number stays within 64 bits for a million positions.)

    A position that fills a group may not be among those it looks at: the original's own way, kept."""

    MOST = 2**18  # groups a text has at most: a score is told from the next by more than this

    @staticmethod
    def of_length_one(ref, y, layer, f, short, count, at=None):
        unit = ref.bare(y, UNIT, lifted=True, wide=True)
        gained = shift(unit * ref.a[f"{layer}.choose.{short}.gain"], UNIT + int(ref.a[f"{layer}.choose.{short}.gain.f"]) - f["choose_" + short])
        return ref.turn(gained.clamp(-TOP, TOP), count, at)

    def asked(self, ref, x, layer, f, count, at=None):
        """What each position makes for choosing of what the step reads: its small queries, of length one and turned
        as itself (positions x queries x their width), and its small key as it is summed (positions x its width).
        ``at``: the positions they stand at, where not the first in order."""
        _, _, heads, wide = ref.chosen
        q = ref.product(x, f"{layer}.choose", "q", f["g_attn"], f["choose_q_sum"]).reshape(count, heads, wide).transpose(0, 1)
        return self.of_length_one(ref, q, layer, f, "q", count, at).transpose(0, 1), ref.product(x, f"{layer}.choose", "k", f["g_attn"], f["choose_k_sum"])

    def keys_of(self, ref, layer, f, small, firsts):
        """The keys of groups of positions: ``small``, each group's positions' small keys (groups x a group's
        positions x their width); ``firsts``: the first position of each."""
        return self.of_length_one(ref, small.sum(1), layer, f, "k", len(firsts), firsts)

    @staticmethod
    def scores(ref, f, q, keys):
        """positions x groups: what each position's queries (``asked``) make of each group's key."""
        each = shift(q @ keys.T, f["choose_q"] + f["choose_k"] - f["choose"])  # positions x queries x groups
        ref.counted("a query's score of a group", each, STREAM)
        return each.clamp(-STREAM, STREAM).clamp(min=0).sum(1)

    def best(self, scores, budget, group):
        """Of the groups a position has scored (a score each, in the groups' order), the ones whose positions it looks at."""
        groups = torch.arange(len(scores))
        return torch.topk(scores * self.MOST + (self.MOST - 1 - groups), budget // group).indices

    def seen(self, ref, x, layer, f, count, kept=None):
        """positions x positions: whether the row's position looks at the column's. ``kept``: a dict that is given
        every position's small key as summed ("small"), where the model has grids to choose by, and the groups'
        keys ("groups"), where any were made."""
        budget, group, _, wide = ref.chosen
        seen = torch.tril(torch.ones(count, count, dtype=torch.bool))
        full = count // group
        if full * group <= budget and (kept is None or not ref.chooses):
            return seen
        q, k = self.asked(ref, x, layer, f, count)
        if kept is not None:
            kept["small"] = k
        if full * group <= budget:
            return seen
        keys = ref.note(f"{layer} keys chosen by", self.keys_of(ref, layer, f, k[:full * group].reshape(full, group, wide), torch.arange(0, full * group, group)))
        if kept is not None:
            kept["groups"] = keys
        scores = ref.note(f"{layer} scores of groups", self.scores(ref, f, q, keys))
        for at in range(count):
            filled = (at + 1) // group  # the groups full once this position is read
            if filled * group <= budget:
                continue
            best = self.best(scores[at, :filled], budget, group)
            seen[at] = False
            seen[at, (best[:, None] * group + torch.arange(group)).reshape(-1)] = True
            seen[at, filled * group:at + 1] = True
        return ref.note(f"{layer} seen", seen)


CHOOSING = Choosing()


class Matrix:
    """A layer's positions mixed without looking back: each head keeps a matrix (a key's width by a value's) that
    every position changes and then reads, in order. The matrix is whole numbers, and what a position does to
    it is defined a position at a time: that is the model, however an engine arranges the work.

    What a position's values are summed for (six products, each as any other):
    - a query, a key and a value ("q", "k", "v": the rows of one matrix of the original), onto 16-bit grids;
    - a gate ("z"), onto a 16-bit grid; how much is written ("write"), onto the grid the sigmoid's table is read
      by; what the fading is made of ("fade"), to 2^-FADE.

    Then, a position at a time:
    - every column of query, key and value is summed with the same column of the three positions before, by four
      8-bit weights of its own with one power-of-two scale ("N.taps.w", "N.taps.f"; nothing stands before the
      first position), and put through the curve x times its sigmoid, the sigmoid from the table (read by the
      sum brought to the table's grid, cut off at the table's ends). These sums are kept to 24 bits ("q_sum.f",
      "k_sum.f", "v_sum.f", and "value.f" for the value past the curve): none of them goes into a large sum, a
      head's query or key can be of small numbers that only their direction matters of, and the value meets
      nothing but the matrix, which is fine;
    - each head's query and key are brought to length one, to 2^-UNIT, as a row of the stream is but doubled first
      until its largest number has 14 bits: these rows are of small numbers. (The original
      adds a small number under that root, and divides the query by the root of its width: the first is nothing
      against a key's length, the second is in what follows.) A head of queries and keys serves several heads
      of values;
    - a head keeps ``keep[soft[fade] + N.fade.A]`` of its matrix, of 2^KEEPS (``fade`` with the head's own number
      joined to its sum, as a bias is: "N.fade.b"), and writes ``sigmoid[write]`` of what is missing, of 2^16;
    - the matrix is 32-bit whole numbers and is not multiplied by what is kept at every token: a small number
      times a factor just under one, rounded, is the same number, so a head that forgets slowly would not forget
      at all. Each head has a share instead (how much of its matrix as it stands counts), and a count of how
      many times its matrix has been halved to make room: ``a_position_at_a_time`` says what a position does to
      the three, and what it reads, onto a 32-bit grid ("read.f").

    What is read is divided by the root of the sum of its squares and of a number that does not depend on the
    position ("N.read.floor": that number and its root): the small number the original adds under the root of
    the mean square, which here is larger than most rows' own. Then it takes a 16-bit gain ("N.read.gain",
    "N.read.gain.f": the original's, with the root of a value's width that a mean takes and a length does not) and
    the gate through the curve, all in one rounding, onto the grid of what the last product takes ("o")."""

    kind, gated = KINDS[2], True
    grids = {"q": "delta_q_in", "k": "delta_k_in", "v": "delta_v_in", "z": "delta_gate", "o_in": "delta_out"}
    wide = {"q_sum": "delta_q_sum", "k_sum": "delta_k_sum", "v_sum": "delta_v_sum", "value": "delta_v", "read": "delta_read, with keys of length one"}

    def turning(self, model, mixer):
        return None

    def sizes(self, mixer):
        """Heads of keys, heads of values, a key's width and a value's."""
        return [mixer.key_heads, mixer.value_heads, mixer.key_wide, mixer.value_wide]

    def written(self, out, model, layer, weights, back):
        name, raw, mixer = f"layers.{layer}.linear_attn.", model.raw, model.mix[layer]
        keys = mixer.key_heads * mixer.key_wide
        for short, where, rows, by in (("q", "in_proj_qkv", slice(0, keys), 1.0), ("k", "in_proj_qkv", slice(keys, 2 * keys), 1.0), ("v", "in_proj_qkv", slice(2 * keys, None), 1.0),
                                       ("z", "in_proj_z", None, 1.0), ("write", "in_proj_b", None, 1.0), ("fade", "in_proj_a", None, 1.0), ("o", "out_proj", None, back)):
            put(out, f"{layer}.{short}", weights.named(name + where + ".weight", by, rows=rows))
        out[f"{layer}.taps.w"], out[f"{layer}.taps.f"] = rows_of(raw[name + "conv1d.weight"][:, 0, :])
        # a head's own number in its fading: a bias, on the grid of the sum it joins
        out[f"{layer}.fade.b"] = torch.floor(raw[name + "dt_bias"] * 2.0 ** torch.from_numpy(out[f"{layer}.fade.f"] + int(out["g_attn.f"][layer])) + 0.5).to(torch.int64).numpy()
        out[f"{layer}.fade.A"] = torch.floor(raw[name + "A_log"] * 2.0**RATE + 0.5).to(torch.int64).numpy()
        gains = raw[name + "norm.weight"] * math.sqrt(mixer.value_wide)
        f = math.floor(math.log2(TOP / float(gains.abs().max())))  # 16 bits: it multiplies in a step that is not within 2^24 anyway
        out[f"{layer}.read.gain"], out[f"{layer}.read.gain.f"] = torch.floor(gains * 2.0**f + 0.5).to(torch.int64).numpy(), np.array([f])
        # What stands under the root beside the squares of what is read: the original's small number, for queries
        # of length one (the original's are shorter by the root of a key's width) and a sum in place of a mean
        # (over a value's width). Its root has to stay within what a row is brought down from.
        small = model.config["rms_norm_eps"] * mixer.key_wide * mixer.value_wide
        # What is read has 32 bits: most of it is thousands of times smaller than the largest, and it is those small
        # rows the layer gives most of the time. (Its grid was chosen as a 24-bit one: 8 bits finer, then.)
        out["read.f"][layer] = min(int(out["read.f"][layer]) + 8, math.floor(math.log2(KEPT / math.sqrt(small))), int(out["value.f"][layer]) - FINEST_READ)
        floor = int(small * 4.0 ** int(out["read.f"][layer]) + 0.5)
        out[f"{layer}.read.floor"] = np.array([floor, math.isqrt(floor) + 1])

    def forward(self, ref, x, layer, f, count, f_out):
        a, g = ref.a, f["g_attn"]
        key_heads, heads, key_wide, wide = ref.kept
        keys, share = key_heads * key_wide, heads // key_heads
        taps, taps_f = ref.w[f"{layer}.taps.w"].to(torch.int64), a[f"{layer}.taps.f"]

        def over_positions(values, columns, f_in, f_sum, limit):
            """Each column summed with the same column of the positions before, by its own weights; then the curve."""
            mine = taps[columns]
            before = torch.cat([torch.zeros(mine.shape[1] - 1, values.shape[1], dtype=torch.int64), values])
            summed = shift(sum(before[j:j + count] * mine[:, j] for j in range(mine.shape[1])), taps_f[columns] + f_in - f_sum).clamp(-limit, limit)
            return summed, a["sigmoid"][shift(summed, f_sum - SHARE).clamp(-TOP, TOP) + TOP]

        def of_length_one(short, columns):
            summed, part = over_positions(ref.product(x, layer, short, g, f[short]), columns, f[short], f[short + "_sum"], STREAM)
            curved = shift(summed * part, 16)
            return ref.bare(curved.reshape(count, key_heads, key_wide), UNIT, lifted=True).repeat_interleave(share, 1)

        q = ref.note(f"{layer} q", of_length_one("q", slice(0, keys)))
        k = ref.note(f"{layer} k", of_length_one("k", slice(keys, 2 * keys)))
        summed, part = over_positions(ref.product(x, layer, "v", g, f["v"]), slice(2 * keys, None), f["v"], f["v_sum"], STREAM)
        v = shift(summed * part, 16 + f["v_sum"] - f["value"])
        ref.counted("value", v, STREAM)
        v = ref.note(f"{layer} value", v.clamp(-STREAM, STREAM).reshape(count, heads, wide))
        written = ref.note(f"{layer} written", a["sigmoid"][ref.product(x, layer, "write", g, SHARE) + TOP])
        toward = ref.product(x, layer, "fade", g, FADE)  # (the head's own number is the product's bias)
        keeps = ref.note(f"{layer} keeps", a["keep"][(a["soft"][toward + TOP] + a[f"{layer}.fade.A"]).clamp(SLOWEST, FASTEST) - SLOWEST])
        read, kept, share, coarser = a_position_at_a_time(k, q, v, written, keeps, f["value"] - f["read"], ref.counted)
        ref.note(f"{layer} kept", kept)
        ref.note(f"{layer} share", share)
        ref.note(f"{layer} coarser", coarser)
        ref.note(f"{layer} read", read)
        unit = ref.bare(read, UNIT, floor=[int(n) for n in a[f"{layer}.read.floor"]], lifted=True, wide=True)
        if ref.gate_is_a_sigmoid:  # the gate summed onto the table's own grid, and the table's 16 bits as they are
            let = a["sigmoid"][ref.note(f"{layer} z", ref.product(x, layer, "z", g, SHARE)) + TOP].reshape(count, heads, wide)
            out = shift(unit * a[f"{layer}.read.gain"] * let, UNIT + int(a[f"{layer}.read.gain.f"]) + 16 - f["o_in"])
        else:
            gate = ref.note(f"{layer} z", ref.product(x, layer, "z", g, f["z"]))
            curved = shift(gate * a["sigmoid"][shift(gate, f["z"] - SHARE).clamp(-TOP, TOP) + TOP], 16).reshape(count, heads, wide)
            out = shift(unit * a[f"{layer}.read.gain"] * curved, UNIT + int(a[f"{layer}.read.gain.f"]) + f["z"] - f["o_in"])
        ref.counted("given", out, TOP)
        out = out.clamp(-TOP, TOP)
        if ref.heads_out:  # the heads in the order the last product's columns lie in
            out = out[:, before.heads_at(ref.heads_out, key_heads, heads)]
        out = ref.note(f"{layer} mixed", out.reshape(count, heads * wide))
        return ref.product(out, layer, "o", f["o_in"], f_out, None)


class NormedAttention:
    """Attention as Gemma 4 has it, a layer by its own numbers ("layout": ``At``).

    - a query, a key and (where the layer has a matrix for it) a value are summed onto 16-bit grids of their own
      ("q_sum.f", "k_sum.f", "v_sum.f"); a value is the key's sum itself where the layer has no such matrix;
    - each head's row of each is divided by the root of its squares and the original's small number, where that
      comes to anything on the sums' grid ("N.q.floor" ...: ``small_or_nothing``); a query and a key are
      multiplied, as the division leaves them, by 12-bit gains with one power-of-two scale ("N.q.gain",
      "N.q.gain.f": the root of a head's width that a mean takes and a length does not is in them, and the 8
      the reference divides a score by is in the query's), a value by none; each is rounded once, onto its
      16-bit grid;
    - a query's and a key's first columns are turned by the position, by the layer's table of turnings (a layer
      that turns none has none turned);
    - a position looks at the positions of the layer's window (itself and so many before it, or all before it),
      and what attention gives goes to the last product as it is.

    Muse Glimmer's layers are these with two things the other way, and a number of their own in a file for it
    (a program that knows only the first reads no such file as the first):

    - ``values_normed`` not: a value is its matrix's sum, on its 16-bit grid ("v.f"), divided by nothing;
    - ``gate``: beside the query, the key and the value, the layer has a matrix whose sums of what the layer reads
      ("N.let") are on the grid the sigmoid's table is read by (2^-SHARE); what attention gives, still on the
      values' grid, is multiplied by the table's 16 bits and put on the grid of what the last product takes."""

    grids = {"q": "q", "k": "k", "v": "v", "o_in": "o_in", "q_sum": "q_sum", "k_sum": "k_sum"}
    wide = {}

    def __init__(self, kind, values_normed, gate):
        self.kind, self.values_normed, self.gated = kind, values_normed, gate

    def turning(self, model, mixer):
        return (2 * mixer.at.pairs, mixer.at.theta, mixer.at.head // 2) if mixer.at.pairs else None

    def written(self, out, model, layer, weights, back):
        at, name, small = model.mix[layer].at, f"layers.{layer}.self_attn.", model.config["rms_norm_eps"]
        if at.v_from_k and not self.values_normed:
            raise NotImplementedError("a value that is the key's sum as it is, not brought to length one, is not written as whole numbers")
        for short in ("q", "k", "o") + (() if at.v_from_k else ("v",)):
            put(out, f"{layer}.{short}", weights.named(name + f"{short}_proj.weight", back if short == "o" else 1.0))
        if self.gated:
            put(out, f"{layer}.let", weights.named(name + "gate_proj.weight", 1.0))
        out["q.f"][layer] -= 3  # a query is kept times 8: room for it
        if self.values_normed and not at.v_from_k:  # (a grid only the layers with a matrix for values have)
            out.setdefault("v_sum.f", np.zeros(model.layers, dtype=np.int64))[layer] = model.grid("v_sum", layer, 16)
        for short, by in (("q", 8.0), ("k", 1.0)):
            gains = model.gain(name + f"{short}_norm.weight") * math.sqrt(at.head) * by
            f = math.floor(math.log2(2047 / float(gains.abs().max())))
            out[f"{layer}.{short}.gain"], out[f"{layer}.{short}.gain.f"] = torch.floor(gains * 2.0**f + 0.5).to(torch.int64).numpy(), np.array([f])
        for short, sum_of in (("q", "q_sum"), ("k", "k_sum")) + ((("v", "k_sum" if at.v_from_k else "v_sum"),) if self.values_normed else ()):
            out[f"{layer}.{short}.floor"] = np.array(small_or_nothing(small, at.head, int(out[sum_of + ".f"][layer])))

    def forward(self, ref, x, layer, f, count, f_out):
        a, at = ref.a, ref.at[layer]

        def of_length_one(sums, short, heads, gained=True):
            z, after = ref.over_its_root(sums.reshape(count, heads, at.head), [int(n) for n in a[f"{layer}.{short}.floor"]], lifted=True)
            if gained:
                z, after = z * a[f"{layer}.{short}.gain"], after + int(a[f"{layer}.{short}.gain.f"])
            return onto(z, after - f[short], TOP).transpose(0, 1)

        k_sum = ref.product(x, layer, "k", f["g_attn"], f["k_sum"])
        if self.values_normed:
            v_sum = k_sum if at.v_from_k else ref.product(x, layer, "v", f["g_attn"], int(a["v_sum.f"][layer]))
            v = of_length_one(v_sum, "v", at.kv_heads, gained=False)
        else:
            v = ref.product(x, layer, "v", f["g_attn"], f["v"]).reshape(count, at.kv_heads, at.head).transpose(0, 1)
        q = ref.note(f"{layer} q", of_length_one(ref.product(x, layer, "q", f["g_attn"], f["q_sum"]), "q", at.heads))
        k = of_length_one(k_sum, "k", at.kv_heads)
        let = ref.note(f"{layer} let", ref.product(x, layer, "let", f["g_attn"], SHARE)) if self.gated else None
        q, k = ref.note(f"{layer} q turned", ref.turn(q, count, by=at)), ref.turn(k, count, by=at)
        share = at.heads // at.kv_heads
        # (through a gate: on the values' own grid until the gate, nothing lost before it)
        mixed = ref.attend(q, k.repeat_interleave(share, 0), v.repeat_interleave(share, 0), layer, f["v"] if self.gated else f["o_in"], seen_within(at.window, count))
        if self.gated:
            mixed = mixed.transpose(0, 1).reshape(count, at.heads * at.head)
            mixed = ref.note(f"{layer} mixed", shift(mixed * a["sigmoid"][let + TOP], 16 + f["v"] - f["o_in"]).clamp(-TOP, TOP))
        else:
            mixed = ref.note(f"{layer} mixed", mixed).transpose(0, 1).reshape(count, at.heads * at.head)
        return ref.product(mixed, layer, "o", f["o_in"], f_out, None)


# By a layer's number in the file. The last two are one step by two numbers: whether a head's value is brought to
# length one, and whether what attention gives goes through a gate of the layer's own.
STEPS = (Attention(), GatedAttention(), Matrix(), NormedAttention(KINDS[3], True, False), NormedAttention(KINDS[4], False, True))
OWN_NUMBERS = (STEPS[3], STEPS[4])  # the steps of layers that each say their own numbers of attention ("layout")


def step_of(mixer):
    """The step that computes a layer, by how the reading of the original mixes that layer's positions."""
    if isinstance(mixer, before.NormedAttention):
        for step in OWN_NUMBERS:
            if (step.values_normed, step.gated) == (mixer.at.values_normed, mixer.at.gate):
                return step
        raise NotImplementedError(f"attention with every head normalised, a value {'brought to length one' if mixer.at.values_normed else 'as it is'} and "
                                  f"{'a' if mixer.at.gate else 'no'} gate: no file has a number for such a layer")
    return {before.Attention: STEPS[0], before.GatedAttention: STEPS[1], before.GatedDelta: STEPS[2]}[type(mixer)]


# How many bits past the stream's limit an expert's sums may be before they are cut off. What an expert makes
# counts for a share (one of several chosen: a tenth to a half; and where streams are several, a share of that
# again), so its own sums are often past the limit of the stream they end up within. Cut off at that limit, the
# largest of them came back a part of themselves: on the real weights of two models, in the layers where a few
# numbers of the stream are far larger than the rest, and every later layer read the difference.
REACH = 8


def reads_written(out, model, grid, forms, before_feed, small_at):
    """The normalisations a single stream is read through, into ``out``: before each layer's two steps and before
    the scores. Their grids after the gain and (in the form that has them: ``ROWS``) before it, and their gains as
    12-bit whole numbers with power-of-two scales (``gains_as_whole``). ``before_feed``: what the model calls the one before a layer's feed-forward step.
    ``small_at``: the original's small number under the root at each place of the stream (two to a layer and one
    after the last), kept where ``forms`` says so ("floor_WHICH": ``under_the_root``, on the stream's grid there)."""
    width, layers = model.width, model.layers
    scale = math.sqrt(width)  # the normalisation here divides by the root of the sum, not of the mean: the rest goes into the gains
    ROWS[forms.rows].grids(out, grid, layers)
    out["g_attn.f"] = np.array([grid("norm_attn", layer) for layer in range(layers)])  # after the gain
    out["g_mlp.f"] = np.array([grid("norm_mlp", layer) for layer in range(layers)])
    out["g_last.f"] = np.array([grid("norm_last", 0)])
    for which, keys, places in (("attn", [f"layers.{layer}.input_layernorm.weight" for layer in range(layers)], range(0, 2 * layers, 2)),
                                ("mlp", [f"layers.{layer}.{before_feed}.weight" for layer in range(layers)], range(1, 2 * layers, 2)),
                                ("last", ["norm.weight"], [2 * layers])):
        out[f"G_{which}"], out[f"G_{which}.f"] = gains_as_whole(torch.stack([model.gain(key) for key in keys]) * scale, forms.a_scale_to_a_column)
        if forms.small:
            out[f"floor_{which}"] = np.array([under_the_root(small_at(place), width, int(out["resid.f"][place])) for place in places])


class OneStream:
    """A position's stream as one row of whole numbers. Before a step it is brought to length one and multiplied by
    12-bit gains (one power-of-two scale to a normalisation, or one to a column); what the step makes is added
    to it; and it is normalised once more before the scores."""

    finer = 0  # what a step makes is given on the stream's own grid
    reach = REACH  # ... and an expert's sums are cut off so many bits past the stream's limit (``REACH``)

    def written(self, out, model, grid, weights, forms):
        reads_written(out, model, grid, forms, "post_attention_layernorm", lambda place: model.config["rms_norm_eps"])

    def begun(self, ref, h):
        return h

    def before(self, ref, h, layer, step):
        """What the step reads, and what ``after`` needs."""
        return ref.norm(h, ("attn", "mlp")[step], layer), h

    def given_on(self, ref, layer, step, f_to):
        """The grid a step is to give what it makes on, where the stream after it is on ``f_to``: that grid itself
        here, and how many bits finer its sums are to be left."""
        return f_to, self.finer

    def after(self, ref, kept, added, f_from, f_to):
        return (shift(kept, f_from - f_to) + added).clamp(-ref.most, ref.most)

    def ended(self, ref, h):
        return ref.norm(h, "last", 0)


class SeveralStreams:
    """A position's stream as several rows beside one another, each 24-bit, all on the grid of the step they are at
    (the token's row copied, to begin with).

    Before a step ("hc.*": every number by the place of the step, two to a layer and one after the last):

    - each stream is brought to length one as a single stream is ("hc.x.f"), with the original's small number
      under the root beside its squares ("hc.floor": the number and its root, a place each), and multiplied by its
      own 12-bit gains ("hc.G", one power-of-two scale to a place), onto a 16-bit grid ("hc.g.f");
    - all of them together go through a narrow product ("hcN.down"; the division by their number is in its weights)
      onto a grid of its own ("hc.low.f"), then through the curve: the number times its sigmoid, the sigmoid from
      the table (read on the table's grid), as after the sums over positions of a layer that keeps a matrix;
    - a wide product ("hcN.up") onto the sigmoid table's grid gives, through the table, a weight of 2^16 for every
      number of every stream; each normalised number times its weight, the streams added up, is rounded once onto
      the grid of what the step reads (the division by their number is in that shift: they are a power of two);
    - a third product of the normalised streams ("hcN.back", a row a stream; the division by their number in its
      weights), onto the table's grid and through it, says how much of what the step makes goes back to each
      stream: of 2^15, so that twice the sigmoid is of 2^16.

    What the step makes comes ``FINER`` bits finer than the stream (a mixture's sums are there already: a number
    multiplied by what goes back before it is rounded would be rounded twice, and a mixture's sum of experts times
    it is past 64 bits). Times what goes back, it is rounded once onto the stream's grid and added to each stream,
    which is cut off at the stream's limit. After the last layer the streams are mixed once more, and that is what
    the scores are taken of."""

    finer = FINER
    # (within 64 bits still: 2^37 of sums, 2^17 of what the experts count for, 2^16 of what goes back)
    reach = REACH

    def __init__(self, count=0):
        self.count = count

    def written(self, out, model, grid, weights, forms):
        count, layers, width = model.streams.count, model.layers, model.width
        if count & (count - 1):
            raise ValueError(f"{count} streams to a position: the mean of them is taken by a shift here, and that is for a power of two")
        places = 2 * layers + 1
        names = [f"layers.{place // 2}.{('attn', 'mlp')[place % 2]}_hyper_connection." for place in range(2 * layers)] + ["hyper_connection_mixer."]
        out["streams"] = np.array([count])
        out["hc.x.f"] = np.array([grid("streams, before the gain, unit", place) for place in range(places)])
        out["hc.g.f"] = np.array([grid("streams", place) for place in range(places)])
        out["hc.low.f"] = np.array([grid("streams_low", place) for place in range(places)])
        gains = torch.stack([model.gain(name + "hc_norm.weight") for name in names]) * math.sqrt(width)
        f = torch.floor(torch.log2(2047 / gains.abs().amax(1)))
        out["hc.G"], out["hc.G.f"] = torch.floor(gains * 2.0 ** f[:, None] + 0.5).to(torch.int64).numpy(), f.to(torch.int64).numpy()
        for place, name in enumerate(names):
            put(out, f"hc{place}.down", weights.named(name + "input_mix_weight_down.weight", 1.0 / count))
            put(out, f"hc{place}.up", weights.named(name + "input_mix_weight_up.weight", 1.0))
            if place < 2 * layers:
                put(out, f"hc{place}.back", weights.named(name + "block_inject_weight.weight", 1.0 / count))
        out["g_attn.f"] = np.array([grid("streams_read", 2 * layer) for layer in range(layers)])
        out["g_mlp.f"] = np.array([grid("streams_read", 2 * layer + 1) for layer in range(layers)])
        out["g_last.f"] = np.array([grid("streams_read", 2 * layers)])
        # The original's small number under each normalisation's root, on the grid the streams have at that place.
        # Where the streams are small it is no small part of what stands there: a token's row has a mean square
        # of a hundred-thousandth, and without it the first place's streams came out three hundredths too long.
        out["hc.floor"] = np.array([under_the_root(model.config["rms_norm_eps"], width, int(out["resid.f"][place])) for place in range(places)])

    def begun(self, ref, h):
        return h.repeat(1, self.count)

    def read(self, ref, h, place, f_out):
        """The streams mixed into what a step reads (on the grid ``f_out``), and the streams normalised."""
        a, count, width = ref.a, self.count, ref.width
        x_f, g_f, low_f = (int(a[f"hc.{kind}.f"][place]) for kind in ("x", "g", "low"))
        floor = [int(n) for n in a["hc.floor"][place]] if "hc.floor" in a else None  # (a file written before the small number was kept has none)
        bare = ref.bare(h.reshape(-1, count, width), x_f, floor=floor).reshape(-1, count * width)
        normed = shift(bare * a["hc.G"][place], x_f + int(a["hc.G.f"][place]) - g_f)
        ref.counted("the streams normalised", normed, TOP)
        normed = ref.note(f"streams {place}", normed.clamp(-TOP, TOP))
        low = ref.product(normed, f"hc{place}", "down", g_f, low_f)
        low = shift(low * a["sigmoid"][shift(low, low_f - SHARE).clamp(-TOP, TOP) + TOP], 16)
        weights = a["sigmoid"][ref.product(low, f"hc{place}", "up", low_f, SHARE) + TOP]
        total = (weights * normed).reshape(-1, count, width).sum(1)
        read = shift(total, 16 + count.bit_length() - 1 + g_f - f_out)
        ref.counted("read of the streams", read, TOP)
        return read.clamp(-TOP, TOP), normed

    def before(self, ref, h, layer, step):
        place = 2 * layer + step
        read, normed = self.read(ref, h, place, int(ref.a[("g_attn.f", "g_mlp.f")[step]][layer]))
        back = ref.a["sigmoid"][ref.product(normed, f"hc{place}", "back", int(ref.a["hc.g.f"][place]), SHARE) + TOP]  # positions x streams: of 2^15
        return read, (h, ref.note(f"back {place}", back))

    def given_on(self, ref, layer, step, f_to):
        return f_to, self.finer

    def after(self, ref, kept, added, f_from, f_to):
        h, back = kept
        gone_back = shift(back[:, :, None] * added[:, None, :], 15 + FINER).reshape(len(h), -1)
        joined = shift(h, f_from - f_to) + gone_back
        ref.counted("a stream", joined, STREAM)
        return joined.clamp(-STREAM, STREAM)

    def ended(self, ref, h):
        return self.read(ref, h, 2 * ref.layers, int(ref.a["g_last.f"][0]))[0]


class OneStreamNormedBack:
    """A position's stream as one row of whole numbers, in the models that normalise what a step makes before it
    is added (Gemma 4). The stream is read as ``OneStream``'s is. What a step makes is given on a grid of its own
    ("made_attn.f", "made_mlp.f": to 24 bits on the calibration text, with ``SPARE`` bits of room, and cut off
    at 32), divided by the root of its squares and the original's small number ("floor_back_*", on that grid),
    and multiplied, as the division leaves it, by 12-bit gains with a power-of-two scale to each column
    ("G_back_*", "G_back_*.f"). That product is rounded once, onto the stream's grid, a column by its own shift,
    and added: no grid stands between the root and the gain that a small column with a large gain could be lost
    on, and none between the gain and the stream that a large one could be cut off at."""

    finer, reach = 0, REACH

    def written(self, out, model, grid, weights, forms):
        width, layers, streams = model.width, model.layers, model.streams
        reads_written(out, model, grid, forms, "pre_feedforward_layernorm", lambda place: streams.small[place // 2])
        out["back"] = np.array([BACKS.index(self)])
        for step, named, smalls in (("attn", "post_attention_layernorm", streams.small_back), ("mlp", "post_feedforward_layernorm", [streams.own] * layers)):
            out[f"made_{step}.f"] = np.array([grid(f"made_{step}", layer, 24) - SPARE for layer in range(layers)])
            gains = torch.stack([model.gain(f"layers.{layer}.{named}.weight") for layer in range(layers)]) * math.sqrt(width)
            out[f"G_back_{step}"], out[f"G_back_{step}.f"] = gains_as_whole(gains, True)
            out[f"floor_back_{step}"] = np.array([small_or_nothing(smalls[layer], width, int(out[f"made_{step}.f"][layer])) for layer in range(layers)])

    def begun(self, ref, h):
        return h

    def before(self, ref, h, layer, step):
        return ref.norm(h, ("attn", "mlp")[step], layer), (h, layer, ("attn", "mlp")[step])

    def given_on(self, ref, layer, step, f_to):
        return int(ref.a[("made_attn.f", "made_mlp.f")[step]][layer]), 0

    def after(self, ref, kept, added, f_from, f_to):
        (h, layer, step), a = kept, ref.a
        ref.counted("what a step makes", added, WRITTEN)
        z, f = ref.over_its_root(added.clamp(-WRITTEN, WRITTEN), [int(n) for n in a[f"floor_back_{step}"][layer]], lifted=True, wide=True)
        back = ref.note(f"{layer} {step} back", onto(z * a[f"G_back_{step}"][layer], f + a[f"G_back_{step}.f"][layer] - f_to, ref.most))
        return (shift(h, f_from - f_to) + back).clamp(-ref.most, ref.most)

    def ended(self, ref, h):
        return ref.norm(h, "last", 0)


# How what a step makes is added to a single stream, by the number a model's file says ("back"; a file that says
# nothing: the first): as it is; or brought to length one and multiplied by gains first.
BACKS = (OneStream(), OneStreamNormedBack())
STREAMS_OF = {before.OneStream: BACKS[0], before.OneStreamNormedBack: BACKS[1], before.SeveralStreams: SeveralStreams()}  # by how the reading of the original keeps a position's stream


def under_the_root(small, width, f):
    """What stands under the root beside a row's squares for the original's small number: the original adds it to
    the mean of the squares, so here it is so many times that (the row's numbers), on the row's grid squared;
    and its root rounded up, which counts as part of the row for how far the row is brought down (``Reference.bare``).
    A whole number of at least 1."""
    floor = max(1, int(small * width * 4.0**f + 0.5))
    return [floor, math.isqrt(floor - 1) + 1]


def small_or_nothing(small, width, f):
    """As ``under_the_root``, for a row that may be on a grid so coarse that the small number comes to less than
    half of one of its squares' units: then nothing stands under the root (0 and 0), which is as near as a whole
    number comes to it. (``under_the_root`` makes it 1 there, as the files written with it have it.)"""
    floor = int(small * width * 4.0**f + 0.5)
    return [floor, math.isqrt(floor - 1) + 1 if floor else 0]


def signed_root(n):
    """The root of a whole number, with its sign: of 2^-2k it gives the root to 2^-k. Of the top 22 bits of what is
    under the root (an even number of bits dropped, half as many put back), set right by comparing: a root is exact
    where the number has 22 bits or fewer, and to 11 bits of itself where it has more."""
    size = n.abs()
    dropped = sum((size >= 2 ** (22 + 2 * pair)).to(torch.int64) for pair in range(20))  # pairs of bits
    cut = size >> (2 * dropped)
    root = torch.floor(torch.sqrt(cut.to(F))).to(torch.int64)
    root = torch.where(root * root > cut, root - 1, root)
    root = torch.where((root + 1) * (root + 1) <= cut, root + 1, root)
    return (root << dropped) * torch.sign(n)


class Table:
    """What a model adds to its streams before one of its layers, read from a table by the token and the one or
    two before it ("table": the layer, how many tokens a row is found by at most, heads to each number of tokens,
    the end-of-text token, and how many positions back the last step sums over).

    - Which rows: whole numbers alone (``which``). Each token's number times the odd number of its place
      ("N.table.by"), the products combined bit by bit (exclusive or), the remainder over a head's rows
      ("N.table.sizes"), from where the head starts ("N.table.starts"). The tokens before a position are not
      taken from across the end-of-text token nor from before the text: there they count as that token.
    - The rows ("N.table.rows", 16-bit, the whole table on one grid, "table.f"), a position's end to end, go
      through two products: a key for every stream ("N.table.key") and a value for all ("N.table.value").
    - Each stream, and each stream's key, is brought to length one and multiplied by 12-bit gains, as a stream is
      before a step. A stream's sum of products with its key, times a fixed 15-bit number for the root of the
      width it is divided by ("N.table.root"), is kept to 2^-22; its root with the sign (``signed_root``) is on the
      grid the sigmoid's table is read by. (The original takes the root of no less than a millionth: here the root
      of nothing is nothing. They differ by less than two steps of the table.)
    - The value times the table's 16 bits is what is added to that stream, on a grid of its own; and so is, of the
      same brought to length one again (with gains), each number summed with the same number of positions before
      it, every so many positions back as there are tokens to a row at most, by 8-bit weights of its own
      ("N.table.taps"), times its sigmoid from the table.

    What a job remembers of it between passes is the tokens that the next rows are found by and the numbers that
    the next sums over positions take: whole numbers, so that a text read in pieces is the text read at once."""

    KINDS = ("key_sum", "key_x", "key", "value", "asked_x", "asked", "added", "again_x", "again", "summed")  # its grids ("table.KIND.f")
    SITES = {"key_sum": "table_keys_sum", "key_x": "table_keys, before the gain, unit", "key": "table_keys", "value": "table_value", "asked_x": "table_asked, before the gain, unit",
             "asked": "table_asked", "added": "table_added", "again_x": "table_again, before the gain, unit", "again": "table_again", "summed": "table_summed"}
    GAINS = {"key": "norm_key", "asked": "norm_query", "again": "norm_conv"}

    def written(self, out, model, layer, table, grid, weights):
        name, width, raw = table.name, model.width, model.raw
        out["table"] = np.array([layer, table.size, table.per, table.end, raw[name + "conv1d.weight"].shape[-1]])
        out[f"{layer}.table.by"], out[f"{layer}.table.sizes"], out[f"{layer}.table.starts"] = (np.array(numbers, dtype=np.int64) for numbers in (table.by, table.sizes, table.starts))
        f = grid("table_rows", layer)
        lying = model.source.steps(table.pieces[0]) if len(table.pieces) == 1 and hasattr(model.source, "steps") else None
        if lying is not None:
            # The table as its file keeps it: the small numbers as they lie there (not read here: a table can be
            # larger than the memory), and for every run's scale a 16-bit whole number on the table's grid.
            # What the bits name is said by the name the small numbers go under ("steps", "even", "five":
            # ``runs.TABLE_AS_IT_LIES``), with the power of two a product is taken over.
            steps, scales, way = lying
            over = runs.TABLE_AS_IT_LIES[way].over
            f = min(f, math.floor(math.log2(32767 / (float(np.abs(scales).max()) * 2**over))))  # (so that the largest scale's whole number has 16 bits)
            out[f"{layer}.table.{way}"], out[f"{layer}.table.m"] = steps, self.multipliers(scales, f, over)
        elif sum(table.rows) > 2**22:
            raise NotImplementedError(f"a table of {sum(table.rows)} rows that its source keeps in none of the ways a model's file can keep one as it lies ({', '.join(runs.TABLE_AS_IT_LIES)}: "
                                      "runs of 32 with a scale each, 4 or 5 bits a weight): one that large is not multiplied out")
        else:
            rows = torch.cat([model.source.rows(piece, range(count)).to(F) for piece, count in zip(table.pieces, table.rows)])
            out[f"{layer}.table.rows"] = torch.floor(rows * 2.0**f + 0.5).clamp(-TOP, TOP).to(torch.int16).numpy()
        out["table.f"] = np.array([f])
        for kind in self.KINDS:
            out[f"table.{kind}.f"] = np.array([grid(self.SITES[kind], layer)])
        put(out, f"{layer}.table.key", weights.named(name + "key_proj.weight", 1.0))
        put(out, f"{layer}.table.value", weights.named(name + "value_proj.weight", 1.0))
        for kind, theirs in self.GAINS.items():
            gains = model.gain(name + theirs + ".weight") * math.sqrt(width)
            f = math.floor(math.log2(2047 / float(gains.abs().max())))
            out[f"{layer}.table.{kind}.G"], out[f"{layer}.table.{kind}.G.f"] = torch.floor(gains * 2.0**f + 0.5).to(torch.int64).numpy(), np.array([f])
        # ... and under each of the three roots the original's small number, on the grid of what is normalised there:
        # the keys' sums, the streams before this layer, and what is added
        of = {"key": int(out["table.key_sum.f"][0]), "asked": int(out["resid.f"][2 * layer]), "again": int(out["table.added.f"][0])}
        out[f"{layer}.table.floor"] = np.array([under_the_root(model.config["rms_norm_eps"], width, of[kind]) for kind in self.GAINS])
        out[f"{layer}.table.taps.w"], out[f"{layer}.table.taps.f"] = rows_of(raw[name + "conv1d.weight"][:, 0, :])
        out[f"{layer}.table.root"] = np.array([math.floor(2.0**15 / math.sqrt(width) + 0.5)])

    @staticmethod
    def multipliers(scales, f, over=8, at_once=1 << 24):
        """For every run's scale (16-bit floating point, of either sign), the whole number a step is multiplied by
        so that the product over 2^``over`` is the weight on the grid ``f``: rows x runs, 16-bit."""
        out = np.empty(scales.shape, dtype=np.int16)
        for first in range(0, len(scales), at_once):
            made = np.floor(scales[first:first + at_once].astype(np.float64) * 2.0 ** (f + over) + 0.5)
            if np.abs(made).max(initial=0) > 32767:
                raise ValueError(f"a run's scale times 2^{f + over} is past 16 bits: the table's grid is too fine for its largest scale")
            out[first:first + at_once] = made
        return out

    def rows(self, ref, layer, which):
        """The rows numbered ``which`` (positions x heads), as whole numbers on the table's grid, a position's end
        to end. From a table kept as it lay in its file: a weight is the number its bits name (one of sixteen
        fixed steps, the 4 bits less 8, or the 5 bits less 16, as the table's name in the file says:
        ``runs.TABLE_AS_IT_LIES``) times the run's whole number, over 2^8 or 2^4, rounded as every shift here is."""
        kept, part = ref.of_table, f"{layer}.table"
        if part + ".rows" in kept:
            return torch.from_numpy(np.asarray(kept[part + ".rows"][which.numpy()]).astype(np.int64)).reshape(len(which), -1)
        way = next(way for way in runs.TABLE_AS_IT_LIES if f"{part}.{way}" in kept)
        lying = runs.TABLE_AS_IT_LIES[way]
        small = torch.from_numpy(lying.small(np.asarray(kept[f"{part}.{way}"][which.numpy()])))  # positions x heads x runs x 32
        by = torch.from_numpy(np.asarray(kept[part + ".m"][which.numpy()]).astype(np.int64))  # positions x heads x runs
        return shift(small * by[..., None], lying.over).reshape(len(which), -1)

    def which(self, ref, layer, tokens):
        """The rows of the table each position reads: positions x heads."""
        a, (_, size, per, end, _) = ref.a, ref.table
        by, sizes, starts, count = a[f"{layer}.table.by"], a[f"{layer}.table.sizes"], a[f"{layer}.table.starts"], len(tokens)
        before = [tokens]
        for back in range(1, size):  # the token ``back`` places before, or the end-of-text token where there is none to reach
            there = torch.cat([torch.full((back,), end, dtype=torch.int64), tokens[:count - back]])[:count]
            cut = torch.zeros(count, dtype=torch.bool)
            for step in range(1, back + 1):
                cut |= torch.cat([torch.ones(step, dtype=torch.bool), tokens[:count - step] == end])[:count]
            before.append(torch.where(cut, torch.full_like(there, end), there))
        rows, combined = [], before[0] * by[0]
        for many in range(2, size + 1):
            combined = combined ^ (before[many - 1] * by[many - 1])
            heads = slice((many - 2) * per, (many - 1) * per)
            rows.append(combined[:, None] % sizes[heads][None] + starts[heads][None])
        return torch.cat(rows, 1)

    def forward(self, ref, h, tokens, layer, f_stream):
        """What is added to the streams (positions x streams' numbers), on the stream's grid ``f_stream``."""
        a, count, streams, width, part = ref.a, len(tokens), ref.streams.count, ref.width, f"{layer}.table"
        f = {kind: int(a[f"table.{kind}.f"][0]) for kind in self.KINDS}

        floors = a[part + ".floor"] if part + ".floor" in a else None

        def of_length_one(y, kind):
            floor = None if floors is None else [int(n) for n in floors[list(self.GAINS).index(kind)]]
            bare = ref.bare(y.reshape(count, streams, width), f[kind + "_x"], floor=floor).reshape(count, -1)
            return shift(bare * a[f"{part}.{kind}.G"], f[kind + "_x"] + int(a[f"{part}.{kind}.G.f"][0]) - f[kind]).clamp(-TOP, TOP)

        read = ref.note(f"{layer} table rows", self.rows(ref, layer, self.which(ref, layer, tokens)))
        keys = of_length_one(ref.product(read, part, "key", int(a["table.f"][0]), f["key_sum"]), "key")
        value = ref.note(f"{layer} table value", ref.product(read, part, "value", int(a["table.f"][0]), f["value"]))
        asked = of_length_one(h, "asked")
        told = (keys * asked).reshape(count, streams, width).sum(-1)  # positions x streams: of 2^-(the keys' grid and the streams')
        told = shift(told * int(a[f"{part}.root"][0]), f["key"] + f["asked"] + 15 - 2 * SHARE)
        share = a["sigmoid"][ref.note(f"{layer} table told", signed_root(told).clamp(-TOP, TOP)) + TOP]
        added = shift(share[:, :, None] * value[:, None, :], 16 + f["value"] - f["added"]).reshape(count, -1)
        ref.counted("added from the table", added, TOP)
        added = ref.note(f"{layer} table added", added.clamp(-TOP, TOP))
        again = of_length_one(added, "again")
        taps, taps_f, apart = ref.w[f"{part}.taps.w"].to(torch.int64), a[f"{part}.taps.f"], ref.table[1]
        reach = (taps.shape[1] - 1) * apart
        before = torch.cat([torch.zeros(reach, again.shape[1], dtype=torch.int64), again])
        summed = shift(sum(before[j * apart:j * apart + count] * taps[:, j] for j in range(taps.shape[1])), taps_f + f["again"] - f["summed"])
        ref.counted("summed from the table", summed, TOP)
        summed = ref.note(f"{layer} table summed", summed.clamp(-TOP, TOP))
        curved = shift(summed * a["sigmoid"][shift(summed, f["summed"] - SHARE).clamp(-TOP, TOP) + TOP], 16)
        return shift(added, f["added"] - f_stream) + shift(curved, f["summed"] - f_stream)


TABLE = Table()


class ALayersGrid:
    """What a feed-forward step's last product takes (the gate through its curve, times the up), on a 16-bit grid
    the layer has for it ("down_in.f"): cut off at that grid's limit."""

    def of(self, ref, product, f):
        """``product``: the curve's whole number times the up's, on the grid of both (``f``: their grids, and the
        layer's for this). Gives the values and the grid they are on."""
        inner = shift(product, f["curve"] + f["up"] - f["down_in"])
        ref.counted("inner", inner, TOP)
        return inner.clamp(-TOP, TOP), f["down_in"]


class APositionsGrid:
    """... on a 16-bit grid of each position's own: the finest its largest number fits. A position's numbers are
    halved (rounded once, from the product as it is) as many times as brings the largest of them within 15 bits,
    and the grid they are on is that many bits coarser than the product's; the last product's sums are put on
    their grid from there, a position by its own shift. Nothing is cut off, whatever the text, and a position
    with one number far larger than a layer's usual ones no longer decides how finely every other position is
    kept. (Rounding can bring the largest to 2^15 itself: that one number is then 2^15 - 1.)"""

    def of(self, ref, product, f):
        largest = product.abs().amax(-1, keepdim=True)
        halved = sum((largest >= 2 ** (15 + bit)).to(torch.int64) for bit in range(17))  # (a product of two 16-bit numbers has at most 31)
        return shift(product, halved).clamp(-TOP, TOP), f["curve"] + f["up"] - halved


# How the last product of a feed-forward step is given its values, by the number a model's file says ("inner"; a
# file that says nothing: the first).
INNERS = (ALayersGrid(), APositionsGrid())


class RowsOnAGrid:
    """The stream over its root is put on a 16-bit grid the normalisation has for it ("x_WHICH.f"), and that is
    multiplied by the gains."""

    def grids(self, out, grid, layers):
        out["x_attn.f"] = np.array([grid("norm_attn, before the gain, unit", layer) for layer in range(layers)])
        out["x_mlp.f"] = np.array([grid("norm_mlp, before the gain, unit", layer) for layer in range(layers)])
        out["x_last.f"] = np.array([grid("norm_last, before the gain, unit", 0)])

    def gained(self, ref, h, which, layer, floor, gains, gains_f, f_out):
        on = int(ref.a[f"x_{which}.f"][layer])
        return shift(ref.bare(h, on, floor=floor, wide=ref.wide) * gains, on + gains_f - f_out)


class RowsAsTheyAre:
    """The stream over its root is multiplied by the gains as the division leaves it, and rounded once, onto the
    grid after the gains. A row on a grid of its own before its gains keeps a column's number to what the row's
    largest leaves of 16 bits; where the columns the model keeps small are the ones it gives large gains (Gemma
    4: a gain hundreds of times the middle one), those columns reach the gain with two or three bits."""

    def grids(self, out, grid, layers):
        pass

    def gained(self, ref, h, which, layer, floor, gains, gains_f, f_out):
        z, f = ref.over_its_root(h, floor, wide=ref.wide)
        return onto(z * gains, f + gains_f - f_out, TOP)


# How a stream over its root goes to its gains, by the number a model's file says ("rows"; a file that says
# nothing: the first).
ROWS = (RowsOnAGrid(), RowsAsTheyAre())


class Dense:
    """A layer's feed-forward step as one gate, one up and one down that every position goes through."""

    @staticmethod
    def told(out, model, grid, forms):
        """What a model's file says of its feed-forward steps once, before its layers (``export``): nothing."""

    @staticmethod
    def written(out, model, layer, weights, back):
        """A layer's matrices of the step, in a model's file (``back``: what the model multiplies a step by before it is added)."""
        for short, where in FEED.items():
            put(out, f"{layer}.{short}", weights.named(f"layers.{layer}.{where}.weight", back if short == "down" else 1.0))

    def forward(self, ref, x, layer, f, after_f, finer=0, stream=None):
        """What the step adds to the stream, on the stream's grid after it (or ``finer`` bits finer). ``x``: the
        stream as the step reads it; ``stream``: as it stands, for a step that reads it in other ways as well."""
        gate = ref.product(x, layer, "gate", f["g_mlp"], f["gate"])
        up = ref.product(x, layer, "up", f["g_mlp"], f["up"])
        inner, on = ref.curved(gate, up, f"{layer}.curve", f)
        return ref.product(ref.note(f"{layer} inner", inner), layer, "down", on, after_f + finer, None)


def softmax_of(ref, scores, fine):
    """Each score's part of the softmax over a row of them, to 16 bits (a row adds to 2^16, near enough). The scores
    are whole numbers of 2^-fine. As attention's weights are made: how far each is under the best, in 128ths, read
    from the table of exp; then each over their sum, by a 12-bit reciprocal."""
    index = shift(scores.amax(-1, keepdim=True) - scores, fine - 7).clamp(max=2560)
    e = ref.a["exp"][index]
    total = e.sum(-1, keepdim=True)
    k_ = sum((total >= 2 ** (12 + i)).to(torch.int64) for i in range(30))
    return (e * (2**23 // (total >> k_))) >> (k_ + 7)


def softmax_of_chosen(ref, scores, picked, fine):
    """The chosen experts' weights: the softmax of their own scores."""
    return softmax_of(ref, torch.gather(scores, 1, picked), fine)


def softmax_of_all(ref, scores, picked, fine):
    """The chosen experts' weights: what each has of the softmax over every expert, as it is."""
    return torch.gather(softmax_of(ref, scores, fine), 1, picked)


class Mixture:
    """A layer's feed-forward step as a mixture of experts.

    A router scores every expert for a position: a product like the others, an expert a row, its sums put on
    the layer's grid for them. The position goes through the best-scoring ``chosen`` (of equal scores, the
    lower-numbered). Each is a gate, an up and a down of its own, computed as a dense layer's
    are and on the layer's own grids; its sums stay ``FINER`` bits finer than the stream. They are weighted
    (``mixing``), added up, and rounded onto the stream's grid once. With ``shared``, an expert every position goes
    through is added up with them: on grids of its own, counted for the sigmoid of its own score.

    A position's result depends on that position alone, so an engine may take an expert over all the positions
    that chose it at once, or a position at a time: the whole numbers are the same."""

    def __init__(self, experts, chosen, mixing, shared=False):
        self.experts, self.chosen, self.mixing, self.shared = experts, chosen, mixing, shared
        self.picked = None  # with a list: every layer's choices (positions x chosen) are added to it, in the order computed

    @staticmethod
    def told(out, model, grid, forms):
        mixture, layers = model.feed, model.layers
        out["moe"] = np.array([mixture.experts, mixture.chosen, MIXINGS.index(mixture.mixing.name), int(mixture.where.shared)])
        out["route.f"] = np.array([grid("route", layer) for layer in range(layers)])
        if mixture.where.shared:
            for kind in SHARED:
                out[f"shared_{kind}.f"] = np.array([grid("shared_" + kind, layer) for layer in range(layers)])

    @staticmethod
    def written(out, model, layer, weights, back):
        mixture = model.feed

        def lying(what, expert=None, by=1.0):  # each matrix where the model's files have it (the tensor, and which part of it): kept in runs where the source keeps it so
            found, part = mixture.where.lies(layer, what, expert)
            return weights.named(found, by, rows=part)

        put(out, f"{layer}.route", lying("route"))
        for expert in range(mixture.experts):
            for short in FEED:
                put(out, f"{layer}.e{expert}.{short}", lying(short, expert, back if short == "down" else 1.0))
        if mixture.where.shared:
            for short in FEED:
                put(out, f"{layer}.shared.{short}", lying(short, "shared", back if short == "down" else 1.0))
            put(out, f"{layer}.share", lying("share"))
            gate = torch.arange(-TOP, TOP + 1, dtype=F) / 2.0 ** int(out["shared_gate.f"][layer])
            out[f"{layer}.shared.curve"] = torch.floor(gate * torch.sigmoid(gate) * 2.0 ** int(out["shared_curve.f"][layer]) + 0.5).clamp(-TOP, TOP).to(torch.int16).numpy()

    def route(self, ref, x, layer, f):
        """Every expert's score for each position, whole numbers of 2^-("route.f" of the layer), within 16 bits."""
        return ref.product(x, layer, "route", f["g_mlp"], int(ref.a["route.f"][layer]))

    def choose(self, scores):
        return torch.argsort(-scores, dim=-1, stable=True)[:, :self.chosen]

    def forward(self, ref, x, layer, f, after_f, finer=0, stream=None):
        scores = ref.note(f"{layer} routed", self.route(ref, x, layer, f))
        picked = self.choose(scores)
        if self.picked is not None:
            self.picked.append(picked)
        weights = self.mixing(ref, scores, picked, int(ref.a["route.f"][layer]))
        total = torch.zeros(x.shape[0], ref.width, dtype=torch.int64)
        # What an expert makes is cut off some bits past the stream's limit, as finely as its sums are kept (``REACH``)
        most = STREAM << (FINER + ref.streams.reach)
        if self.shared:
            part, mine = f"{layer}.shared", {kind: int(ref.a[f"shared_{kind}.f"][layer]) for kind in SHARED}
            gate = ref.product(x, part, "gate", f["g_mlp"], mine["gate"])
            up = ref.product(x, part, "up", f["g_mlp"], mine["up"])
            made = ref.product(*ref.curved(gate, up, part + ".curve", mine, part, "down"), after_f + FINER, None)
            ref.counted("an expert's sums", made, most)
            counts = ref.a["sigmoid"][ref.product(x, layer, "share", f["g_mlp"], SHARE) + TOP]  # positions x 1, of 2^16
            total += counts * made.clamp(-most, most)
        for expert in torch.unique(picked).tolist():
            rows, slots = torch.where(picked == expert)
            mine, part = x[rows], f"{layer}.e{expert}"
            gate = ref.product(mine, part, "gate", f["g_mlp"], f["gate"])
            up = ref.product(mine, part, "up", f["g_mlp"], f["up"])
            made = ref.product(*ref.curved(gate, up, f"{layer}.curve", f, part, "down"), after_f + FINER, None)
            ref.counted("an expert's sums", made, most)
            made = made.clamp(-most, most)
            total[rows] += weights[rows, slots, None] * made
        return ref.note(f"{layer} mixture", shift(total, 16 + FINER - finer))  # (``finer``: left that much finer than the stream, for a stream that rounds it itself)


class DenseBesideExperts:
    """A layer's feed-forward step as a dense step and, beside it, a mixture of experts, each normalised before
    the two are added (Gemma 4's models with experts).

    The dense step is ``Dense``'s, and reads what the stream's own normalisation gives it. The router and the
    experts read the stream itself, over the same root and its small number, each through gains of its own
    ("G_route" and "G_experts", "floor_route" and "floor_experts").

    The experts' reading is a 16-bit row as the dense step's is ("g_experts.f": ``Reference.norm``). The
    router's is not. Its gains are nearly one number, so they leave the stream's columns as unlike as the
    stream has them, where every other reading's gains even them out; and a model's stream has columns hundreds
    of times the rest. Summed as every other product's values are, 8 bits to a run of columns, the small
    columns would be gone, and those are the ones a router's rows weigh: with three columns 300 times the
    rest, a quarter of a small model's positions chose other experts than the original (at 3,000 times,
    nearly all; a 16-bit grid alone begins to lose them there). So the router's reading is kept
    to ``ASKED`` bits on a grid no row can pass ("g_route.f": the largest gain's, since a row over its root
    has no number above 1), and summed as it is against the router's rows (8-bit, or in runs: not mixed, not in
    runs of 8-bit values), exactly, in 64 bits.

    A position goes through the ``chosen`` best-scoring experts, of equal scores the
    lower-numbered, weighted by the softmax of their own scores (``softmax_of_chosen``). An expert is a gate,
    an up and a down on the experts' own grids and curve ("expert_gate.f" ..., "N.experts.curve"); the number
    the model multiplies an expert's weight by is in that expert's down, so nothing is done with it here. The
    experts' sums are kept ``FINER`` bits finer than their total's grid until they are added up.

    What the dense step makes and what the experts make are each on a grid of their own ("beside_dense.f",
    "beside_experts.f": to 24 bits on the calibration text with ``SPARE`` bits of room, cut off at 32), divided
    by the root of their squares and the model's small number ("floor_beside_*"), and multiplied as the division
    leaves them by gains with a scale to each column ("G_beside_*"): each rounded once, onto the grid the step
    gives what it makes on, and added there. (The stream then normalises that sum once more: its ``after``.)"""

    def __init__(self, experts, chosen):
        self.dense, self.experts, self.chosen = Dense(), experts, chosen
        self.picked = None  # with a list: every layer's choices (positions x chosen) are added to it, in the order computed

    @staticmethod
    def told(out, model, grid, forms):
        feed, layers, width = model.feed, model.layers, model.width
        if not (forms.small and ROWS[forms.rows] is ROWS[1]):  # (the three readings of the stream are written as that form of row has them)
            raise NotImplementedError("a dense step beside a mixture of experts is written for a stream whose rows go to their gains as the division leaves them, with the small number under the root")
        out["feed"] = np.array([FEEDS.index(DenseBesideExperts)])
        out["moe"] = np.array([feed.experts, feed.chosen, 0, 0])
        out["route.f"] = np.array([grid("route", layer) for layer in range(layers)])
        for which, gains in (("route", lambda name: model.raw[name + "router.scale"].to(F).expand(width)), ("experts", lambda name: model.gain(name + "pre_feedforward_layernorm_2.weight"))):
            out[f"G_{which}"], out[f"G_{which}.f"] = gains_as_whole(torch.stack([gains(f"layers.{layer}.") for layer in range(layers)]) * math.sqrt(width), forms.a_scale_to_a_column)
            out[f"floor_{which}"] = out["floor_mlp"].copy()  # (the root the dense step's reading has)
        out["g_experts.f"] = np.array([grid("norm_experts", layer) for layer in range(layers)])
        largest = (np.abs(out["G_route"]).astype(np.float64) * 2.0 ** -out["G_route.f"].astype(np.float64)).reshape(layers, -1).max(-1)  # (a layer's largest gain: no number of its reading is above it)
        out["g_route.f"] = np.floor(np.log2((2 ** (ASKED - 1) - 1) / largest)).astype(np.int64)
        for kind in ("gate", "up", "curve") + (("down_in",) if forms.inner == 0 else ()):
            out[f"expert_{kind}.f"] = np.array([grid("expert_" + kind, layer) for layer in range(layers)])
        for branch, named in (("dense", "post_feedforward_layernorm_1"), ("experts", "post_feedforward_layernorm_2")):
            out[f"beside_{branch}.f"] = np.array([grid(f"beside_{branch}_made", layer, 24) - SPARE for layer in range(layers)])
            gains = torch.stack([model.gain(f"layers.{layer}.{named}.weight") for layer in range(layers)]) * math.sqrt(width)
            out[f"G_beside_{branch}"], out[f"G_beside_{branch}.f"] = gains_as_whole(gains, True)
            out[f"floor_beside_{branch}"] = np.array([small_or_nothing(model.config["rms_norm_eps"], width, int(out[f"beside_{branch}.f"][layer])) for layer in range(layers)])

    @staticmethod
    def written(out, model, layer, weights, back):
        feed, name = model.feed, f"layers.{layer}."
        Dense.written(out, model, layer, weights, back)
        put(out, f"{layer}.route", weights.named(name + "router.proj.weight", against_mixed=False))  # (summed against the reading as it is)
        counted_by = model.raw[name + "router.per_expert_scale"].to(F)  # a number to each expert, which its weight is multiplied by: into its down
        for expert in range(feed.experts):
            put(out, f"{layer}.e{expert}.gate", weights.named(name + "experts.gate_up_proj", rows=(expert, slice(0, feed.inner))))
            put(out, f"{layer}.e{expert}.up", weights.named(name + "experts.gate_up_proj", rows=(expert, slice(feed.inner, None))))
            put(out, f"{layer}.e{expert}.down", weights.named(name + "experts.down_proj", back * float(counted_by[expert]), rows=expert))
        gate = torch.arange(-TOP, TOP + 1, dtype=F) / 2.0 ** int(out["expert_gate.f"][layer])
        out[f"{layer}.experts.curve"] = torch.floor(feed.curve(gate) * 2.0 ** int(out["expert_curve.f"][layer]) + 0.5).clamp(-TOP, TOP).to(torch.int16).numpy()

    def choose(self, scores):
        return torch.argsort(-scores, dim=-1, stable=True)[:, :self.chosen]

    def route(self, ref, stream, layer):
        """Every expert's score for each position, whole numbers of 2^-("route.f" of the layer), within 16 bits."""
        a, name = ref.a, f"{layer}.route"
        z, f = ref.over_its_root(stream, [int(n) for n in a["floor_route"][layer]], wide=ref.wide)
        asked = ref.note(f"{layer} asked", onto(z * a["G_route"][layer], f + a["G_route.f"][layer] - int(a["g_route.f"][layer]), 2 ** (ASKED - 1) - 1))
        rows = ref.w[name + ".w"].to(torch.int64)  # (whole numbers: 8-bit, or a matrix in runs multiplied out)
        if (int(rows.abs().sum(-1).max()) << (ASKED - 1)) >= 2**63:
            raise ValueError(f"{name}: its rows against a reading of {ASKED} bits pass 64 bits")
        scores = shift(asked @ rows.T, a[name + ".f"] + int(a["g_route.f"][layer]) - int(a["route.f"][layer]))
        ref.counted("route", scores, TOP)
        return scores.clamp(-TOP, TOP)

    def beside(self, ref, made, branch, layer, f_out):
        """What one of the two makes, normalised and multiplied by its gains, on the grid ``f_out``."""
        a = ref.a
        ref.counted("what a step makes", made, WRITTEN)
        z, f = ref.over_its_root(made.clamp(-WRITTEN, WRITTEN), [int(n) for n in a[f"floor_beside_{branch}"][layer]], lifted=True, wide=True)
        return ref.note(f"{layer} beside, {branch}", onto(z * a[f"G_beside_{branch}"][layer], f + a[f"G_beside_{branch}.f"][layer] - f_out, WRITTEN))

    def forward(self, ref, x, layer, f, after_f, finer=0, stream=None):
        a = ref.a
        dense = self.beside(ref, self.dense.forward(ref, x, layer, f, int(a["beside_dense.f"][layer])), "dense", layer, after_f + finer)
        route_f, on = int(a["route.f"][layer]), int(a["beside_experts.f"][layer])
        scores = ref.note(f"{layer} routed", self.route(ref, stream, layer))
        picked = self.choose(scores)
        if self.picked is not None:
            self.picked.append(picked)
        weights = softmax_of_chosen(ref, scores, picked, route_f)
        read, read_f = ref.note(f"{layer} x_experts", ref.norm(stream, "experts", layer)), int(a["g_experts.f"][layer])
        mine = {kind: int(a[f"expert_{kind}.f"][layer]) for kind in ("gate", "up", "curve", "down_in") if f"expert_{kind}.f" in a}
        total, most = torch.zeros(x.shape[0], ref.width, dtype=torch.int64), STREAM << (FINER + REACH)
        for expert in torch.unique(picked).tolist():
            rows, slots = torch.where(picked == expert)
            part = f"{layer}.e{expert}"
            gate = ref.product(read[rows], part, "gate", read_f, mine["gate"])
            up = ref.product(read[rows], part, "up", read_f, mine["up"])
            made = ref.product(*ref.curved(gate, up, f"{layer}.experts.curve", mine, part, "down"), on + FINER, None)
            ref.counted("an expert's sums", made, most)
            total[rows] += weights[rows, slots, None] * made.clamp(-most, most)
        experts = self.beside(ref, ref.note(f"{layer} mixture", shift(total, 16 + FINER)), "experts", layer, after_f + finer)
        return dense + experts


# The feed-forward step of a model's layers, by the number its file says ("feed"; a file that says nothing: the
# first): dense, or a mixture of experts where the file has one ("moe"); or a dense step beside a mixture.
FEEDS = ((Dense, Mixture), DenseBesideExperts)
FEED_OF = {before.Dense: Dense, before.Mixture: Mixture, before.DenseBesideMixture: DenseBesideExperts}  # by how the reading of the original has it


# -- choosing a token by chance ---------------------------------------------------------------------------
#
# With a temperature above 0 the token after a position is drawn, each with a chance that falls with how far its
# score is under the best. Every device has to draw the same token, and anyone who has the scores has to be able
# to say which token that was, for one position alone. So: the number drawn is a function of the seed and of the
# position and nothing else (not of what was drawn before, nor of the job's name); and the chances are whole
# numbers made by whole-number steps, added up in the order of the tokens' numbers.
#
#   1. u, 64 bits: Philox4x32 of ten rounds (Salmon and others, 2011: a counter and a key in, four 32-bit
#      words out, by 32-bit multiplications, additions and exclusive-ors). The key is the seed, the counter the
#      position. It is not a secret: whoever knows the seed knows every number.
#   2. For each token, how far its score is under the best, over the temperature, as a whole number of 2^-12
#      (halves upward): x. Its weight is exp(-x / 2^12) to 2^-40, from a table made by whole numbers alone.
#   3. The weights are added up token by token. The token drawn is the first whose running total is above
#      floor(u * total / 2^64).
#
# Nothing is divided by the total and nothing is a fraction, so there is no rounding to agree on but the two
# above. A token whose weight comes to nothing (some 28 under the best, over the temperature) is never drawn.
#
# A position may be chosen among allowed tokens only (what is being written has to keep to some form, and whoever
# knows the form says, step by step, which tokens keep to it). The tokens not allowed are then as if they were not
# in the vocabulary, and everything else is as above: "the best" is the best of the allowed ones (so a token far
# under a best that is not allowed still weighs what it would if that one did not exist), only the allowed tokens'
# weights are added up, in the order of their numbers, and u is the same number. With no temperature: the best of
# the allowed, the first of equals. It follows that allowing every token changes nothing, and that allowing one
# token gives that token whatever u is: a token that had to come can be read without being asked for.
#
# A request may ask for more than a temperature (the makers of a model say what it was tuned to be drawn with:
# only among its best few tokens, only among those that carry most of the chance, with what it has written already
# made less likely). All of it is in whole numbers too, and in this order, for the token after position p:
#
#   a. What was written. With a penalty, a job says from which position on its tokens count (``counted_from``:
#      where this answer begins, so neither the prompt nor an earlier answer that is part of it counts). c[t] is
#      how many of the positions counted_from .. p hold token t: every token read there, whoever chose it (what
#      the model thinks before it answers, a token a form left no choice about). Before counted_from, none.
#   b. The penalties: s'[t] = s[t] - presence * (1 if c[t] else 0) - frequency * c[t], both whole numbers of
#      2^-LOGIT, the scores' own unit, of either sign. Everything after goes by s', a temperature of 0 too.
#   c. The allowed, as above. (b and c may be done in either order: one changes scores, the other leaves tokens out.)
#   d. With no temperature: the best s' of what is left, the first of equals. The rest does not apply.
#   e. The standing of what is left: by s', the best first; of equals, the lower number first.
#   f. The best few (``top_k``, 1 or more): the first top_k by standing stay, or all where there are fewer.
#   g. The weights, as above: by how far s' is under the best s' (the first by standing, which always stays).
#   h. Those that carry the chance (``top_p``, a whole number of 2^-TOP_P from 1 to 2^TOP_P): the shortest run
#      from the first by standing whose weights come to ceil(top_p * total / 2^TOP_P) or more stays, total being
#      the weights of all that stayed after f. So a token stays when the weights before it come to less than
#      that; the one that reaches it stays, the next does not; at 2^TOP_P all that weigh anything stay.
#   i. The draw, as above, among those that stayed: their weights added up in the order of the tokens' numbers
#      (not by standing), and u the same number.
#
# So a temperature comes before the best few, and those before the share of the chance, which is a share of what
# the best few weigh at that temperature: the order of the servers these settings are published for (vLLM; the
# transformers library has the same order of the three, and no such penalties). Another widely used program
# (llama.cpp) leaves tokens out before the temperature by default, which keeps more tokens at a temperature
# under 1; it also counts a prompt's tokens and only the last 64. Where those differ from this, this is what is
# done here. Two things differ from those servers on purpose: exactly top_k tokens stay (they keep every token
# that scores as the last of them does, by floating point, in which equal scores are rare; here penalties make
# equal scores), and of equals the lower number stands first.
#
# What follows from it: with nothing asked for but a temperature, nothing changes (top_k of the whole vocabulary
# or more, top_p of 2^TOP_P, and penalties of 0 are the same as not asking). Something always stays (the first by
# standing weighs 2^WEIGHT, so the least the weights must come to is at least 1 and at most the total). With a
# penalty, saying again which token was chosen at one position takes the answer's tokens up to it, besides the
# seed and the position. And a penalty counts whatever was written: the quotation marks and commas of a form are
# made less likely after the first, as on those servers.
#
# The numbers: top_p * total can pass 64 bits (2^16 times some 2^58), so whoever has no wider numbers takes
# floor(total / 2^TOP_P) * top_p + ceil((total mod 2^TOP_P) * top_p / 2^TOP_P), which is the same and stays
# within them. frequency * c[t] can pass 32 bits: s' and what is taken from it are 64-bit.
#
# The allowed are said as one bit to a token, in bytes: token t is bit t % 8 (the lowest first) of byte t // 8;
# as many bytes as hold every token scored, the bits past the last token 0.
#
# A model that bends its scores towards a limit before it gives them out (a file's "cap": ``Reference.bent``) is
# drawn from by the bent scores: s[t] in all of the above is the bent score, so a penalty is taken from it and a
# weight is read by how far it is under the best bent score. Bending puts no score above one it was under, but it
# makes equals of scores that were not (at a limit of 30, two scores a step apart near 20 about one time in three,
# and every score past the table's end). For such a model the standing (d and e) is therefore: by s', the best
# first; of equals, the one whose score before bending was better; of those equal too, the lower number (``raw``
# below). It follows that with no temperature and no penalty the token chosen is the best-scoring before bending,
# the first of equals: what a core that never reads the table chooses. Tokens of equal s' weigh the same whichever
# stands first; the rule decides who stays (f, h) and who is first, not what anyone weighs. A model that does not
# bend its scores has no scores before bending, and nothing of the above changes for it.

_M, _W, _WORD = (0xD2511F53, 0xCD9E8D57), (0x9E3779B9, 0xBB67AE85), 0xFFFFFFFF


def philox(counter, key):
    """Philox4x32-10: four 32-bit words from a counter of four and a key of two."""
    c, k = list(counter), list(key)
    for round_ in range(10):
        if round_:
            k = [(k[0] + _W[0]) & _WORD, (k[1] + _W[1]) & _WORD]
        low, high = [(_M[i] * c[2 * i]) & _WORD for i in (0, 1)], [(_M[i] * c[2 * i]) >> 32 for i in (0, 1)]
        c = [high[1] ^ c[1] ^ k[0], low[1], high[0] ^ c[3] ^ k[1], low[0]]
    return c


def drawn(seed, position):
    """The 64-bit number drawn for a position under a seed. The position is the place in the text whose scores the
    token is drawn from, counted from 0: the token drawn is the one after it. Both are whole numbers from 0 to
    below 2^64 (a request's seed is under 2^53, so that it survives being written as a number in JSON)."""
    assert 0 <= seed < 1 << 64 and 0 <= position < 1 << 64, (seed, position)
    words = philox((position & _WORD, position >> 32, 0, 0), (seed & _WORD, seed >> 32))
    return words[0] << 32 | words[1]


@functools.cache
def weights():
    """exp(-x / 2^LOGIT) to 2^-WEIGHT, for x = 0, 1, ... as far as it is not nothing. Made by whole numbers alone,
    so that it is the same wherever it is made: exp(-2^-LOGIT) to 200 bits by its series in exact fractions, its
    powers by multiplying and dropping what is past 200 bits, each then rounded to 2^-WEIGHT (halves upward)."""
    wide = 200
    step, term = fractions.Fraction(0), fractions.Fraction(1)
    for n in range(1, 40):  # (the terms left out are under 2^-400)
        step += term
        term *= fractions.Fraction(-1, n * 2**LOGIT)
    step, power, table = int(step * 2**wide), 2**wide, []
    while True:
        weight = (power + 2 ** (wide - WEIGHT - 1)) >> (wide - WEIGHT)
        if not weight:
            return table
        table.append(weight)
        power = (power * step) >> wide


def temperature_of(given):
    """A temperature (a number above 0) as the whole number of 2^-TEMPERATURE it is taken to: halves upward, never
    under one of them, never over HOTTEST. Of a 64-bit floating-point number, which every reader of a request
    makes of the same text the same way: comparing it, multiplying it by a power of two, adding a half and
    dropping the fraction are all exact. (The bounds keep every sum of a draw well within 64 bits.)"""
    assert given > 0 and not math.isnan(given), given
    if given >= HOTTEST >> TEMPERATURE:  # (before multiplying: the largest numbers would not survive it)
        return HOTTEST
    return max(int(math.floor(given * 2**TEMPERATURE + 0.5)), 1)


def allowed_by(mask, tokens):
    """Which of ``tokens`` tokens a set of allowed ones allows: a list, a token's place in it its number.
    ``mask``: bytes, one bit to a token as said above."""
    assert len(mask) == -(-tokens // 8), (len(mask), tokens)
    allowed = [bool(mask[token // 8] >> (token % 8) & 1) for token in range(8 * len(mask))]
    assert any(allowed) and not any(allowed[tokens:]), "a set that allows nothing, or a token past the last"
    return allowed[:tokens]


def best_of(scores, allowed=None, raw=None):
    """The best-scoring token of a row, the first of equals; with ``allowed`` (``allowed_by``), of those. ``raw``:
    of a model that bends its scores, the row before bending, by which equals stand before their numbers do."""
    among = [token for token in range(len(scores)) if allowed is None or allowed[token]]
    return max(among, key=lambda token: (scores[token], 0 if raw is None else raw[token], -token))


def top_p_of(given):
    """A share of the chance (a number above 0, 1 at most) as the whole number of 2^-TOP_P it is taken to: halves
    upward, never under one of them; and only 1 itself is taken as all of it (a share just under 1 still leaves
    the least likely out). Exact of a 64-bit floating-point number, as a temperature is."""
    assert 0 < given <= 1, given
    return 2**TOP_P if given == 1 else min(max(int(math.floor(given * 2**TOP_P + 0.5)), 1), 2**TOP_P - 1)


def penalty_of(given):
    """A penalty (a number of either sign, PENALTY_MOST at most either way) as the whole number of 2^-LOGIT it is
    taken to: halves upward (so half a unit under 0 is taken as 0). Exact of a 64-bit floating-point number."""
    assert abs(given) <= PENALTY_MOST, given
    return int(math.floor(given * 2**LOGIT + 0.5))


def penalized(scores, written, presence=0, frequency=0):
    """A row of scores less what its tokens cost for having been written: ``written``, the tokens at the positions
    that count (from ``counted_from`` to the position these scores are of); the penalties as ``penalty_of`` gives
    them."""
    counts = collections.Counter(written)
    return [score - (presence + frequency * counts[token] if token in counts else 0) for token, score in enumerate(scores)]


def stays(scores, temperature, allowed=None, top_k=None, top_p=None, raw=None):
    """The tokens a draw is among and what each weighs, in the order of their numbers: of a row of scores (after
    any penalties) at a temperature; with ``allowed`` (``allowed_by``) among those only, with ``top_k`` the best
    few of them, with ``top_p`` (``top_p_of``) those of them that carry that share of the weights. ``raw``: of a
    model that bends its scores, the row before bending (``scores`` being the bent ones, after any penalties)."""
    standing = sorted((token for token in range(len(scores)) if allowed is None or allowed[token]),
                      key=lambda token: (-scores[token], 0 if raw is None else -raw[token], token))
    if top_k is not None:
        assert top_k >= 1, top_k
        standing = standing[:top_k]
    table, best = weights(), scores[standing[0]]
    weighs = []
    for token in standing:
        x = ((best - scores[token]) * 2 ** (TEMPERATURE + 1) + temperature) // (2 * temperature)
        weighs.append(table[x] if x < len(table) else 0)
    if top_p is not None:
        assert 1 <= top_p <= 2**TOP_P, top_p
        least, before, kept = -(-top_p * sum(weighs) // 2**TOP_P), 0, 0
        while before < least:  # (the first weighs 2^WEIGHT and the least is 1 or more: one stays at least; all of them reach it)
            before, kept = before + weighs[kept], kept + 1
        standing, weighs = standing[:kept], weighs[:kept]
    return sorted(zip(standing, weighs))


def sampled(scores, temperature, u, allowed=None, top_k=None, top_p=None, raw=None):
    """The token drawn from a row of scores (whole numbers of 2^-LOGIT; after any penalties: ``penalized``) at a
    temperature (a whole number of 2^-TEMPERATURE) by the number ``u`` (64 bits), among the tokens that stay
    (``stays``): all of them, or the allowed, the best few, those that carry a share of the chance. Of a model
    that bends its scores, ``scores`` are the bent ones and ``raw`` the row before bending."""
    among = stays(scores, temperature, allowed, top_k, top_p, raw)
    total, running = 0, []
    for _, weight in among:
        total += weight
        running.append(total)
    at = (u * total) >> 64
    return next(token for (token, _), so_far in zip(among, running) if so_far > at)


def one_of(forms, arrays, key, what):
    """The form a model's file names by its number under ``key`` (a file that says nothing: the first); a number
    past those known is refused."""
    number = int(arrays[key][0]) if key in arrays else 0
    if not 0 <= number < len(forms):
        raise ValueError(f"{what} numbered {number}, where {len(forms)} are known: the file was written by a later program")
    return forms[number]


# A layer's own numbers of attention: how many heads ask, a head's width, how many heads of keys and values answer,
# how many of a head's first columns are turned by the position, which table of turnings they are turned by (what
# follows "cos" and "sin" in its name), how many positions a position looks at with itself (0: every one up to
# itself), and whether a head's value is its key's sum.
At = collections.namedtuple("At", "heads head kv_heads turned table window v_from_k")


class AsTheyCome:
    """What a matrix's sum takes of the values given it: the values as they come. (And so for a token's row.)"""

    def of(self, ref, x, name):
        return x

    def of_rows(self, rows):
        return rows, 0


class MixedFirst(AsTheyCome):
    """Every sum takes the values mixed (``mixed``): the weights were mixed the same way when the model was written."""

    def __init__(self, block, signs):
        self.block, self.signs = block, signs

    def of(self, ref, x, name):
        return mixed(x, self.block, self.signs).to(torch.int64)


class TurnedWhereKeptSo(AsTheyCome):
    """A matrix whose file says it is kept turned ("NAME.turned") has its sum take the values turned (``turned``:
    signs, mixing, and 16 bits again, cut off there and counted); any other the values as they come. A table kept
    turned ("embed.turned") has a row read from it mixed and given the signs, on a grid finer by the root's bits.
    ``signs``: by how many columns a matrix has."""

    def __init__(self, block, signs):
        self.block, self.signs, self.finer = block, signs, root_of(block)

    def signs_of(self, cols):
        if cols not in self.signs:
            raise ValueError(f"values of {cols} columns are to be turned, and the file has signs for {sorted(self.signs)} columns only: it is not a model's")
        return self.signs[cols]

    def of(self, ref, x, name):
        if name + ".turned" not in ref.a:
            return x
        out = turned(x, self.block, self.signs_of(x.shape[-1]))
        ref.counted("turned", out, TOP)
        return out.clamp(-TOP, TOP)

    def of_rows(self, rows):
        return mixed_whole(rows, self.block) * self.signs_of(rows.shape[-1]), self.finer


def values_of(arrays, in_runs):
    """How a model's sums take their values, by what its file says: as they come, mixed ("values.mix") or turned
    where a matrix is kept so ("values.turned": the block; "turned.widths" and "turned.signs": a sign for every
    column of the matrices of each width, one width after another). A file that says what is not known is refused."""
    mix = int(arrays["values.mix"][0]) if "values.mix" in arrays else 0
    marked = sorted(key for key in arrays if key.endswith(".turned") and key != "values.turned")
    if "values.turned" not in arrays:
        if marked:
            raise ValueError(f"'{marked[0]}' says a matrix is kept turned, in a file that does not say how values are turned ('values.turned'): it is not a model's")
        return MixedFirst(mix, torch.from_numpy(np.asarray(arrays["mix.signs"])).to(torch.int64)) if mix else AsTheyCome()
    if mix:
        raise ValueError("a file that says its values are both mixed ('values.mix') and turned ('values.turned'): it is not a model's")
    block = int(arrays["values.turned"][0])
    widths, signs = [int(wide) for wide in arrays["turned.widths"]], torch.from_numpy(np.asarray(arrays["turned.signs"])).to(torch.int64)
    if len(signs) != sum(widths) or len(set(widths)) != len(widths) or any(wide % block for wide in widths) or not bool(((signs == 1) | (signs == -1)).all()):
        raise ValueError(f"values turned in blocks of {block} with {len(signs)} signs for matrices of {widths} columns: not +1 or -1 a column for each width, each whole blocks")
    for key in marked:
        if int(arrays[key][0]) != 1 or (key != "embed.turned" and key[:-len(".turned")] not in in_runs and key[:-len("turned")] + "w" not in arrays):
            raise ValueError(f"'{key}' is not a matrix of the file said to be kept turned the one way known: the file was written by a later program")
    return TurnedWhereKeptSo(block, {wide: signs[sum(widths[:at]):sum(widths[:at + 1])] for at, wide in enumerate(widths)})


class Reference:
    """The exported model computed plainly. Every value is a 64-bit integer."""

    def __init__(self, arrays):
        # The weights are kept once, in the form the sums are taken in; everything else as 64-bit integers.
        in_runs = [key[:-len(".runs")] for key in arrays if key.endswith(".runs")]  # the matrices kept in runs of small whole numbers (``runs``)
        apart = tuple("." + part for part in runs.PARTS)
        table = (".table.rows", *(f".table.{way}" for way in runs.TABLE_AS_IT_LIES), ".table.m")  # a table's rows are read a few at a time from where they are, and never all made 64-bit
        self.a = {key: torch.from_numpy(np.asarray(value)).to(torch.int64) for key, value in arrays.items() if not key.endswith((".w", *apart, *table))}
        self.of_table = {key: arrays[key] for key in arrays if key.endswith(table)}

        def weights(key):
            """A matrix as its sums take it: its 8-bit weights, or its runs multiplied out."""
            return torch.from_numpy(np.asarray(arrays[key]) if key in arrays else runs.weights_of(arrays, key[:-len(".w")])).to(F)

        # (made when a product asks for them, and not all kept at once where that would be too much)
        self.w = before.Kept([key for key in arrays if key.endswith(".w")] + [name + ".w" for name in in_runs], weights, WEIGHTS_KEPT)

        def of_tokens(tokens):
            """The tokens' rows of the table, as whole numbers: only those rows read (a table kept in runs is not multiplied out whole for a few of them)."""
            tokens = np.asarray(tokens)
            if "embed.w" in arrays:
                return torch.from_numpy(np.asarray(arrays["embed.w"])[tokens]).to(torch.int64)
            theirs = {key: arrays[key] if key == "embed.runs" else np.asarray(arrays[key])[tokens] for key in arrays if key.startswith("embed.") and key != "embed.turned"}
            return torch.from_numpy(runs.weights_of(theirs, "embed")).to(torch.int64)

        self.of_tokens = of_tokens
        self.layers, self.width, self.heads, self.kv_heads = (int(n) for n in arrays["shape"])
        # A head's width and how many of its columns are turned by the position: the width over the heads, all turned, unless the file says
        self.head, self.turned = (int(n) for n in arrays["head"]) if "head" in arrays else (self.width // self.heads,) * 2
        # ... or says them layer by layer ("layout": ``At``), for a model whose layers differ in them
        if "layout" in arrays:
            rows = np.asarray(arrays["layout"])
            if rows.shape != (self.layers, len(At._fields)):
                raise ValueError(f"a layer's numbers of attention are said in {rows.shape[-1]} numbers, where {len(At._fields)} are known: the file was written by a later program")
            self.at = [At(*(int(n) for n in row[:4]), f".{int(row[4])}" if row[4] else "", int(row[5]), bool(row[6])) for row in rows]
        else:
            self.at = [At(self.heads, self.head, self.kv_heads, self.turned, "", 0, False)] * self.layers
        # What mixes each layer's positions: attention, in a model whose file says nothing
        self.steps = [STEPS[int(n)] for n in arrays["kinds"]] if "kinds" in arrays else [STEPS[0]] * self.layers
        for layer, (step, at) in enumerate(zip(self.steps, self.at)):
            if step in OWN_NUMBERS and at.v_from_k and not step.values_normed:
                raise ValueError(f"layer {layer}'s value is said to be its key's sum, in a kind of layer that has a matrix for it: not a model's file")
        self.grids = sorted({kind for step in self.steps for kind in (*step.grids, *step.wide)} | {"g_attn", "g_mlp", "gate", "up", "curve"} | ({"down_in"} if "down_in.f" in arrays else set()))
        # where layers keep a matrix: heads of keys, heads of values, a key's width, a value's; and after them, in a
        # file that says it, the order the heads of values are given to the last product in (``before.ORDERS``)
        kept = [int(n) for n in arrays["kept"]] if "kept" in arrays else None
        if kept is not None and not 4 <= len(kept) <= 5:
            raise ValueError(f"a model whose layers keep a matrix says {len(kept)} numbers of them, where 4 or 5 are known: the file was written by a later program")
        self.kept, self.heads_out = (kept[:4], (kept + [0])[4]) if kept else (None, 0)
        if kept:
            before.heads_at(self.heads_out, kept[0], kept[1])  # (an order not known is refused here)
        self.checking, self.checked, self.seen = False, 0, None
        self.inner = one_of(INNERS, arrays, "inner", "what a feed-forward step's last product takes, kept in a way")
        self.to_gains = one_of(ROWS, arrays, "rows", "a row over its root brought to its gains in a way")
        # How many bits a position's stream is kept to: 24 unless the file says ("resid.bits").
        bits = int(arrays["resid.bits"][0]) if "resid.bits" in arrays else 24
        if bits not in (24, 32):
            raise ValueError(f"a stream kept to {bits} bits, where 24 and 32 are known: the file was written by a later program")
        feed = one_of(FEEDS, arrays, "feed", "a feed-forward step")
        if bits != 24 and ("streams" in arrays or ("moe" in arrays and feed is not DenseBesideExperts) or "table" in arrays):
            raise ValueError(f"a stream kept to {bits} bits in a model with several streams to a position, a mixture of experts or a table read by tokens: not computed here")
        self.most, self.wide = 2 ** (bits - 1) - 1, bits > 24  # the stream's limit, and whether its rows are past 24 bits where they are normalised
        # How a position's stream is kept: several beside one another where the file says how many ("streams"), else one.
        self.streams = SeveralStreams(int(arrays["streams"][0])) if "streams" in arrays else one_of(BACKS, arrays, "back", "a step added to the stream in a way")
        self.gate_is_a_sigmoid = "kept.gate" in arrays and int(arrays["kept.gate"][0]) == 1
        if "kept.gate" in arrays and int(arrays["kept.gate"][0]) not in (0, 1):
            raise ValueError(f"a gate put through what is numbered {int(arrays['kept.gate'][0])}: the file was written by a later program")
        # Attention that looks only at positions chosen for it ("chosen": how many positions, in groups of how many, by how many small queries, how wide).
        self.chosen = [int(n) for n in arrays["chosen"]] if "chosen" in arrays else None
        if self.chosen is not None and len(self.chosen) != 4:
            raise ValueError(f"how attention's positions are chosen is said in {len(self.chosen)} numbers, where 4 are known: the file was written by another program")
        self.chooses = bool(self.chosen) and "choose.f" in arrays  # (grids for choosing: a model written from texts too short for anything to be chosen has none)
        if self.chooses:
            self.grids = sorted({*self.grids, *GatedAttention.choosing})
        # What is read from a table by the tokens before one of the layers: the layer, and what the rows are found by (``Table``).
        self.table = [int(n) for n in arrays["table"]] if "table" in arrays else None
        if self.table is not None and len(self.table) != 5:
            raise ValueError(f"a table read by tokens is said in {len(self.table)} numbers, where 5 are known: the file was written by a later program")
        # How finely each layer keeps its attention scores. A model whose every layer keeps them to 2^-SCORE says nothing.
        self.score_f = [int(n) for n in arrays["score.f"]] if "score.f" in arrays else [SCORE] * self.layers
        self.reach = None  # with a list: the largest attention score seen in each layer, before it is put on its grid
        self.cut = None  # with a dict: by kind of value, how many were cut off at their limit and how many there were
        # The values going into the weights' sums are 8-bit, scaled per run of this many columns.
        if "values.run" not in arrays:
            raise ValueError("its sums take 16-bit values (it has no 'values.run'): that format is no longer the model. Write it again with --run N")
        self.run = int(arrays["values.run"][0])
        # With a block size, the values are mixed a block of columns at a time before that; the scores have weights of their own then.
        self.mix = int(arrays["values.mix"][0]) if "values.mix" in arrays else 0
        self.values = values_of(arrays, in_runs)  # what a sum takes of the values given it: as they come, mixed, or turned where a matrix is kept so
        if in_runs and (self.mix or self.run != runs.VALUES_RUN):
            raise ValueError(f"{in_runs[0]} is kept in runs of small whole numbers: such weights are summed against values in runs of {runs.VALUES_RUN} columns, not mixed. "
                             f"This file says runs of {self.run}" + (f", mixed in blocks of {self.mix}" if self.mix else ""))
        for name in in_runs:  # (each matrix's arrays are those of its kind, or it is refused here)
            if runs.columns_of(arrays, name) > runs.EXACT_COLUMNS:
                raise ValueError(f"{name} has rows of {runs.columns_of(arrays, name)} weights of 24 bits: past {runs.EXACT_COLUMNS} a row's sum is not exact as it is taken here")
        self.head_key = "head" if "head.w" in self.w else "embed"  # the scores have weights of their own where the values are mixed, or the model has a table for them
        self.rows_turned = "embed.turned" in arrays  # a row read from the table is turned back as it is read (``TurnedWhereKeptSo``)
        if self.rows_turned and self.head_key == "embed":
            raise ValueError("the table of tokens is kept turned, and the scores have no weights of their own: sums are not taken against a table kept so")
        self.cap = torch.from_numpy(np.asarray(arrays["cap"]).astype(np.int64)) if "cap" in arrays else None  # what scores are bent to, where the model bends them (``bent``)
        # The feed-forward step of every layer: a mixture of experts where the file says so ("moe"), else dense.
        if "moe" in arrays:
            experts, chosen, mixing, shared = ([int(n) for n in arrays["moe"]] + [0])[:4]  # three numbers: written before a model could have a shared expert
            self.feed = DenseBesideExperts(experts, chosen) if feed is DenseBesideExperts else Mixture(experts, chosen, (softmax_of_chosen, softmax_of_all)[mixing], bool(shared))
        elif feed is DenseBesideExperts:
            raise ValueError("a dense step beside a mixture of experts, in a file that does not say how many experts ('moe'): not a model's file")
        else:
            self.feed = Dense()

    def note(self, what, value):
        """With ``seen`` a list, every step's whole numbers are kept, for setting an engine against."""
        if self.seen is not None:
            self.seen.append((what, value.clone()))
        return value

    def sum_of(self, x, key):
        # A value that enters a product is a 16-bit number: every step that makes one cuts it off there, and what a
        # run's step can be (259), and with it what a sum has room for, is reckoned from that. A table that is not
        # a model's can make one that is not; nothing is summed of it.
        if x.numel() and (int(x.max()) > TOP or int(x.min()) < -TOP - 1):
            raise ValueError("a value that enters a product is not a 16-bit number, which every step of a model's leaves it: the file is not a model's")
        x = self.values.of(self, x, key[:-len(".w")])
        narrow, step = narrowed(x, self.run)
        x = narrow * step
        out = (x.to(F) @ self.w[key].T).to(torch.int64)
        if self.checking:
            assert torch.equal(out, x @ self.w[key].to(torch.int64).T), "a sum was not exact"
            self.checked += 1
        return out

    def product(self, x, layer, short, f_in, f_out, limit=TOP):
        key = f"{layer}.{short}"
        total = self.sum_of(x, key + ".w")
        if key + ".b" in self.a:
            total = total + self.a[key + ".b"]
        out = shift(total, self.a[key + ".f"] + f_in - f_out)
        if limit is not None:
            self.counted(short, out, limit)
        return out if limit is None else out.clamp(-limit, limit)

    def counted(self, kind, value, limit):
        if self.cut is not None:
            seen = self.cut.setdefault(kind, [0, 0])
            seen[0], seen[1] = seen[0] + int((value.abs() >= limit).sum()), seen[1] + value.numel()

    def curved(self, gate, up, table, f, *then):
        """What goes into a down, and the grid it is on: the gate through a curve (``table``: read by the gate's
        whole number), times the up, as the file has such values kept (``INNERS``). ``f``: the grids of the curve,
        the up and, where a layer has one, of what goes into the down. ``then``: given between the two, for a
        caller that hands them on to ``product`` (the layer, the matrix's name)."""
        inner, on = self.inner.of(self, self.a[table][gate + TOP] * up, f)
        return (inner, *then, on)

    def norm(self, h, which, layer):
        """Each row divided by the root of the sum of its squares, then every column by its gain: 12 bits and a
        power-of-two scale, one to the normalisation or (where the file has a row of them) one to each column.
        Between the two the row is on a grid of its own, or is not (``ROWS``, as the file says).
        Where the file has the original's small number for this normalisation ("floor_WHICH": the number and its
        root, ``under_the_root``), it stands under the root beside the squares."""
        a = self.a
        floor = [int(n) for n in a[f"floor_{which}"][layer]] if f"floor_{which}" in a else None
        read = self.to_gains.gained(self, h, which, layer, floor, a[f"G_{which}"][layer], a[f"G_{which}.f"][layer], int(a[f"g_{which}.f"][layer]))
        self.counted("a reading of the stream", read, TOP)  # (its grid is the calibration text's: a row with its usual large columns small has the others past it)
        return read.clamp(-TOP, TOP)

    def bare(self, h, f_out, floor=None, lifted=False, wide=False):
        """Each row over the root of the sum of its squares (``over_its_root``), on a 16-bit grid: to 2^-f_out,
        cut off at 16 bits."""
        z, f = self.over_its_root(h, floor, lifted, wide)
        return shift(z >> 12, f - 12 - f_out).clamp(-TOP, TOP)

    def bent(self, scores):
        """The scores as the model gives them out: bent towards its limit by the file's table ("cap":
        ``bent_towards``), where it has one. ``forward`` gives the scores before this, and which token is
        best is said of those; whatever turns scores into chances, or takes something off a score, reads these.
        Bent, two tokens' scores can be one number where they were two: tokens are then ranked by these, of
        equal ones by the scores before, and of equal ones again the lower-numbered first."""
        if self.cap is None:
            return scores
        return torch.sign(scores) * self.cap[scores.abs().clamp(max=len(self.cap) - 1)]

    def over_its_root(self, h, floor=None, lifted=False, wide=False):
        """Each row over the root of the sum of its squares, as the division leaves it: the row's numbers times
        12 bits of the root's reciprocal (so 12 bits more than the row's own), and how many bits of them are
        after the point (a row its own count). A row's numbers have at most 24 bits, or with ``wide`` 32.

        ``lifted``: a row of small numbers is doubled first until its largest has 14 bits. (Without it the root of
        a row whose squares add up to less than 2^20 has a reciprocal past the 12 bits it is kept to, and the row
        comes out short. A row of the stream never is that small; a head's query or key can be.)

        With ``floor`` (a number and its root, rounded up), over the root of that sum and the number: a row far
        smaller than the root is divided by it alone. The number counts as part of the row for how far the row is
        brought down or doubled."""
        largest = h.abs().amax(-1, keepdim=True)
        under = torch.zeros_like(largest) if floor is None else torch.full_like(largest, floor[0])
        if floor is not None:
            largest = largest.clamp(min=floor[1])
        if lifted:
            up = sum((largest < 2 ** (13 - i)).to(torch.int64) for i in range(14))
            h, largest, under = h << up, largest << up, under << (2 * up)
        a = 2 * sum((largest >= 2 ** (14 + 2 * i)).to(torch.int64) for i in range(9 if wide else 5))  # so that the row fits 14 bits
        m = h >> a
        t = (m * m).sum(-1, keepdim=True) + (under >> (2 * a))
        top, low = t >> 14, t & (2**14 - 1)
        j = sum((top * 4**i < 2**20).to(torch.int64) for i in range(7))  # so that 22 bits of the sum are used
        u = top * 4**j + (low >> (2 * (7 - j)))
        root = torch.floor(torch.sqrt(u.to(F))).to(torch.int64)
        root = torch.where(root * root > u, root - 1, root)
        root = torch.where((root + 1) * (root + 1) <= u, root + 1, root).clamp(min=1)
        q = (2**22 // root).clamp(max=4096)  # 2^22 over the root: 12 bits
        return h * q, 29 - j + a  # the row over its root is the first / 2^(the second)

    def turn(self, x, count, at=None, by=None):
        """A head's first columns turned by the position (all of them, unless the file says how many); the rest pass
        as they are. ``at``: the positions the rows are turned as, where they are not the first ``count`` in order.
        ``by``: the layer's own numbers (``At``), in a model whose layers differ in them."""
        by = self.at[0] if by is None else by
        part, half = by.turned, by.turned // 2
        if not part:  # (a layer that turns nothing: Muse Glimmer's that look at everything)
            return x
        cos, sin = self.a["cos" + by.table], self.a["sin" + by.table]
        cos, sin = (cos[:count], sin[:count]) if at is None else (cos[at], sin[at])
        cos, sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
        front = x[..., :part]
        front = shift(front * cos + torch.cat([-front[..., half:], front[..., :half]], -1) * sin, 14).clamp(-TOP, TOP)
        return front if part == x.shape[-1] else torch.cat([front, x[..., part:]], -1)

    def attend(self, q, k, v, layer, f_out, seen=None):
        """What each query's keys give of their values, on the grid ``f_out``. ``seen``: positions x positions, which
        a position looks at, where that is not every one up to itself."""
        a, count, fine = self.a, q.shape[1], self.score_f[layer]
        hidden = torch.triu(torch.ones(count, count, dtype=torch.bool), 1) if seen is None else ~seen
        sums = q @ k.transpose(1, 2)
        if self.reach is not None:
            self.reach[layer] = max(self.reach[layer], int(sums.masked_fill(hidden, 0).abs().max()))
        scores = shift(sums, int(a["q.f"][layer] + a["k.f"][layer]) + 3 - fine).clamp(-STREAM, STREAM)
        scores = scores.masked_fill(hidden, -(2**40))
        index = shift(scores.amax(-1, keepdim=True) - scores, fine - 7).clamp(max=2560)  # how far under the best, in 128ths
        e = a["exp"][index].masked_fill(hidden, 0)
        total = e.sum(-1, keepdim=True)
        k_ = sum((total >= 2 ** (12 + i)).to(torch.int64) for i in range(30))
        weights = (e * (2**23 // (total >> k_))) >> (k_ + 7)  # e / total to 16 bits, by a 12-bit reciprocal
        return shift(weights @ v, 16 + int(a["v.f"][layer]) - f_out).clamp(-TOP, TOP)

    def forward(self, tokens, at=None):
        """The scores at the positions ``at`` (the last, if not said) after reading ``tokens``."""
        return before.ended(self.a_layer_at_a_time(tokens, at))

    def forward_each(self, texts, at=None):
        """The scores after each of several texts, the model gone through once: every text through a layer before
        any goes on to the next, so that a layer's weights are made ready once for all of them. Each text's whole
        numbers are those ``forward`` gives it: a position's result does not depend on what is read beside it."""
        running = [self.a_layer_at_a_time(tokens, at) for tokens in texts]
        for _ in range(self.layers + 1):  # where each begins, then a layer at a time
            for each in running:
                next(each)
        return [before.ended(each) for each in running]

    def a_layer_at_a_time(self, tokens, at=None):
        """``forward`` in steps: it stops once the tokens' rows are read and after every layer, and ends with the scores."""
        a, count, streams = self.a, len(tokens), self.streams
        self.refuse_longer_than_it_chooses_for(count)
        tokens = torch.as_tensor(tokens)
        h = streams.begun(self, self.rows(tokens, int(a["resid.f"][0])))
        yield
        for layer in range(self.layers):
            if self.table and self.table[0] == layer:
                h = self.note(f"{layer} stream with the table's", (h + TABLE.forward(self, h, tokens, layer, int(a["resid.f"][2 * layer]))).clamp(-STREAM, STREAM))
            h = self.a_layer(h, layer, lambda x, f, f_out, layer=layer: self.steps[layer].forward(self, x, layer, f, count, f_out))
            yield
        return self.scores(h[[count - 1] if at is None else at])

    def refuse_longer_than_it_chooses_for(self, count):
        """A text of ``count`` positions, where the model has no grids to choose by the positions such a text's attention looks at."""
        if self.chosen and not self.chooses and count > self.chosen[0] + self.chosen[1] - 1:
            raise ValueError(f"a text of {count} positions: this model's attention looks at {self.chosen[0]} chosen positions and the last few, and the model was written "
                             "from texts too short for any to be chosen, so it has no grids for choosing by")

    def rows(self, tokens, f):
        """The tokens' rows of the table, on the grid ``f``."""
        read, finer = self.values.of_rows(self.of_tokens(tokens)) if self.rows_turned else (self.of_tokens(tokens), 0)
        return shift(read, (self.a["embed.f"][tokens] + finer - f)[:, None]).clamp(-self.most, self.most)

    def a_layer(self, h, layer, mixing):
        """A layer's two steps on the streams as they come to it: the streams after it. ``mixing`` gives what the
        first step makes of what it reads of them (the grids of the layer's values, and the grid to give it on)."""
        a, streams = self.a, self.streams
        f = {kind: int(a[kind + ".f"][layer]) for kind in self.grids}
        before_f, middle_f, after_f = (int(a["resid.f"][2 * layer + n]) for n in range(3))
        x, kept = streams.before(self, h, layer, 0)
        self.note(f"{layer} x_attn", x)
        on, finer = streams.given_on(self, layer, 0, middle_f)
        h = streams.after(self, kept, mixing(x, f, on + finer), before_f, middle_f)
        self.note(f"{layer} stream after attention", h)
        x, kept = streams.before(self, h, layer, 1)
        self.note(f"{layer} x_mlp", x)
        on, finer = streams.given_on(self, layer, 1, after_f)
        h = streams.after(self, kept, self.feed.forward(self, x, layer, f, on, finer, stream=h), middle_f, after_f)
        return self.note(f"{layer} stream", h)

    def scores(self, h):
        """The scores of positions whose streams the last layer left as ``h``."""
        x = self.streams.ended(self, h)
        scores = shift(self.sum_of(x, self.head_key + ".w"), self.a[self.head_key + ".f"] + int(self.a["g_last.f"][0]) - LOGIT).clamp(-STREAM, STREAM)
        return self.note("scores", scores)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="where the whole-number model is written")
    parser.add_argument("--data", type=pathlib.Path)
    parser.add_argument("--questions", type=int, default=600)
    parser.add_argument("--mix", type=int, default=0, help="the values are mixed in blocks of this many columns (a power of two) before they are narrowed")
    parser.add_argument("--run", type=int, required=True, help="the sums take 8-bit values, scaled per run of this many columns")
    parser.add_argument("--room", type=float, help="GiB of the original's weights held at once, for a model too large to hold whole: they are read as they are asked for "
                                                    "(a text then goes through the files once a pass, which is slow)")
    parser.add_argument("--prompts", type=int, help="how many of the prompts the two models are set against each other on (all, if not said; 0: none, only write the model)")
    parser.add_argument("--positions", type=int, default=POSITIONS, help="how long a text the model's table of turnings is for")
    args = parser.parse_args()
    if not 1 <= args.run <= 1024:
        raise SystemExit("a run is 1 to 1024 columns: past that, a run's sum of 8-bit values against 8-bit weights no longer stays below 2^24")
    if args.mix * TOP >= 2**24:
        raise SystemExit("a block is at most 256 columns: past that, a block's 16-bit values can add up past 2^24")
    torch.manual_seed(0)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.weights, local_files_only=True)

    def encode(text):
        worded = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
        return list(tokenizer.encode(worded, add_special_tokens=False))

    model, plain = before.Model(args.weights, room=None if args.room is None else int(args.room * 2**30)), before.How("as the library computes it")
    arrays, reach, fine = whole_numbers(model, [encode(text) for text in before.CALIBRATION], run=args.run, mix=args.mix, positions=args.positions)
    print("attention scores reach, by layer: " + " ".join(f"{far:.0f}" for far in reach))
    print("so they are kept to this many bits after the point: " + " ".join(str(f) for f in fine))
    np.savez(args.out, **arrays)
    size = sum(value.nbytes for value in arrays.values())
    print(f"the whole-number model: {size / 2**20:.0f} MiB, digest {digest_of(arrays)}")
    reference = Reference(arrays)

    short = encode("What is a mutex?")
    reference.checking = True
    whole = reference.forward(short, at=list(range(len(short))))
    reference.checking = False
    prefixes = all(torch.equal(reference.forward(short[:n])[0], whole[n - 1]) for n in range(len(short) - 4, len(short)))
    print(f"{reference.checked} sums replayed in 64-bit integers: all equal. Read as prefixes instead of at once: {'the same whole numbers' if prefixes else 'DIFFERENT'}")

    gaps, aparts, differ, widest, texts = [], [], 0, 0.0, []
    prompts = before.QUESTIONS if args.prompts is None else before.QUESTIONS[:args.prompts]
    if not prompts:
        return
    for question in prompts:
        tokens = encode(question)
        for _ in range(before.STEPS - 1):
            tokens.append(int(model.forward(tokens, plain).argmax()))
        at = list(range(len(tokens) - before.STEPS, len(tokens)))
        gap, apart, d, margin = before.distance(reference.forward(tokens, at).to(F) / 2.0**LOGIT, model.forward(tokens, plain, at=at))
        gaps.append(gap)
        aparts.append(apart)
        differ, widest = differ + d, max(widest, margin)
        texts.append(tokens)
    gaps, aparts = torch.cat(gaps), torch.cat(aparts)
    print(f"against the unchanged model: score gap {float(gaps.median()):.3f} / {float(gaps.max()):.3f}; distributions apart {float(aparts.median()):.4f} / {float(aparts.max()):.4f}; "
          f"best token differs at {differ} of {len(gaps)} (widest lead given up {widest:.2f})")
    if isinstance(reference.feed, Mixture):
        # Does the whole-number model send a position through the experts the unchanged one does? Layer by layer,
        # over the same texts (each model reading its own stream, so a difference early on is carried along).
        same, shared, positions = [0] * reference.layers, [0] * reference.layers, 0
        for tokens in texts:
            reference.feed.picked, model.feed.picked = [], []
            reference.forward(tokens)
            model.forward(tokens, plain)
            for layer, (mine, theirs) in enumerate(zip(reference.feed.picked, model.feed.picked)):
                both = (mine[:, :, None] == theirs[:, None, :]).any(-1).sum(-1)
                same[layer] += int((both == mine.shape[1]).sum())
                shared[layer] += int(both.sum())
            positions += len(tokens)
        reference.feed.picked = model.feed.picked = None
        chosen = reference.feed.chosen
        print(f"the experts chosen, against the unchanged model, over {positions} positions: the same {chosen} at {sum(same) / (positions * reference.layers):.1%} of positions and layers "
              f"(by layer, from {min(same) / positions:.1%} to {max(same) / positions:.1%}); of the {chosen}, {sum(shared) / (positions * reference.layers):.2f} are the same on average")
        print("  by layer, the same experts at: " + " ".join(f"{count / positions:.0%}" for count in same))
    if args.data:
        rows = before.questions_from(args.data, args.questions)
        began = time.perf_counter()
        given = {"the unchanged model": [], "whole numbers": []}
        for row in rows:
            tokens = encode(before.worded(row))
            given["the unchanged model"].append(tokenizer.decode([int(model.forward(tokens, plain).argmax())]).strip()[:1].upper())
            given["whole numbers"].append(tokenizer.decode([int(reference.forward(tokens).argmax())]).strip()[:1].upper())
        for name, letters in given.items():
            right = sum(g == row[6] for g, row in zip(letters, rows))
            print(f"  {name}: {right}/{len(rows)} right ({right / len(rows):.1%})")
        same = sum(x == y for x, y in zip(*given.values()))
        print(f"  the same letter on {same}/{len(rows)}; longest question {max(len(encode(before.worded(row))) for row in rows)} tokens; {time.perf_counter() - began:.0f} s")


if __name__ == "__main__":
    with torch.no_grad():
        main()
