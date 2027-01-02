"""The card's sums against weights kept in runs for several positions of a pass, the weights read once.

``card_own``'s kernel for such weights gives the 32 threads that work together one row against one position: a
pass of many positions then reads every row once for each, and reading its weights is nearly all a product costs a
card, so a pass costs by its positions as if each were a pass of its own. Here the 32 threads take one row against
a few positions at once: a super-block's small numbers are read and unpacked once, and summed against each
position's values while they are in the threads' registers. The sums are the same whole numbers, taken in the
same order within a position.

A kernel is made for each count of positions taken at once (``SIZES``): the count is in its text, so that the
positions' sums stay in registers. A pass whose positions are not a whole number of that count has the last few
summed again with the last position's values, and not written.

What it gained on a card is in ``docs/cores.md`` (2026-12-16): passes of 16 positions and more about 1.8 times as
fast where nearly all of a pass was these sums. The sums themselves are now what a pass takes, not reading the
weights.

The text is not part of ``card_own.SOURCE``: every kernel there is compiled from the whole of it, so a line a
card's compiler turns away would take all of them with it. This one is compiled by itself, and where it cannot be
made the sums go as they went (``SeveralAtOnce.here``).

Where a card has an instruction for a product of two small matrices of bytes, and its maker a kernel written for
it for a kind of run (``makers.Maker.by_matrices``: whole bytes, six-bit weights), that kind's sums over many rows
and many positions can go by that: a group of 32 threads takes a few rows against a few positions, a run of
columns at a time. What such a kernel takes and gives is said at ``BY_MATRICES``.

``SeveralAtOnce`` stands before what gives the card's own kernels (``card_own.OwnKernels``, or anything with its
``runs_ended``) and takes the calls this is for: every position against every row, from ``from_`` positions. Any
other call, and anything else asked of it, goes to what it stands before.
"""

from __future__ import annotations

import collections
import functools
import warnings

from . import card_own

SIZES = (2, 4, 8, 16)  # positions the 32 threads take at once: a kernel each
# How many at once, by the kind of run, where it is not the most there is a kernel for. Timed on one card (an RTX
# 4070 Ti, the first 20 layers of a 27B model, 2026-12-16): weights of four bits with scales went faster with each
# doubling up to 16; whole bytes (kind 3), whose every thread sums eight words a row for each position, were fastest
# at 8 and no faster at 16 than a position at a time.
# Another maker's cards may differ: a maker says its own (``positions_at_once``), which goes before these.
AT_ONCE = {3: 8}
BLOCK = card_own.BLOCK

# ``small``, ``scale``, ``less``, ``block_scale``, ``block_less``, ``kind``, ``blocks``: as ``card_own``'s
# ``runs_ended`` takes them, and the small numbers are unpacked as there. ``values``, ``steps``, ``offs``: a position
# after another, as there. ``out``: positions x rows.
ONE = r'''
extern "C" __global__ void runs_of_SEVERAL(const int* small, const signed char* scale, const short* less, const int* block_scale, const int* block_less,
                                           const int* values, const whole* steps, const whole* offs, const whole* bias, const whole* by,
                                           const whole* top, whole* out, int kind, int positions, int rows, int blocks, int biased) {
    const long long unit = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (unit >= (((long long)positions + SEVERAL - 1) / SEVERAL) * rows) return;
    const long long row = unit % rows, from = unit / rows * SEVERAL;
    const long long words = (long long)blocks * (kind == 3 ? 8 : 64), each = (long long)blocks * (kind == 3 ? 1 : 8);  /* of a position: words of values, runs of them */
    long long at_of[SEVERAL];  /* the position each of the few is (past the pass's last: the last again, not written) */
    whole total[SEVERAL];
    for (int p = 0; p < SEVERAL; p++) { at_of[p] = from + p < positions ? from + p : positions - 1; total[p] = 0; }
    if (kind == 3) {
        const int* mine = small + row * blocks * 8;
        const int* by_run = block_scale + row * blocks;
        for (int q = lane; q < blocks * 8; q += 32) {
            const int word = mine[q], times = by_run[q / 8];
            for (int p = 0; p < SEVERAL; p++)
                total[p] += (whole)(__dp4a(word, values[at_of[p] * words + q], 0) * (int)steps[at_of[p] * each + q / 8]) * times;
        }
    } else {
        const int wide = kind == 0 ? 32 : kind == 1 ? 40 : kind == 2 ? 48 : 24, runs = kind == 2 || kind == 4 ? 16 : 8;
        for (int b = 0; b < blocks; b++) {
            const long long at = row * blocks + b;
            const int* mine = small + at * wide;
            const signed char* sc = scale + at * runs;
            int first, second, one, other, quad, least, sc0, sc1;  /* two stretches of small numbers, the runs of values they lie in, the word of those, what a number is less, their scales */
            if (kind == 2) {
                const int half = lane / 16, later = (lane % 16) / 8;
                quad = lane % 8;
                const unsigned word = (unsigned)mine[16 * half + lane % 16], pairs = (unsigned)mine[32 + 8 * half + quad];
                first = (int)((word & 0x0f0f0f0fu) | (later ? (pairs & 0x0c0c0c0cu) << 2 : (pairs & 0x03030303u) << 4));
                second = (int)(((word >> 4) & 0x0f0f0f0fu) | (later ? (pairs & 0xc0c0c0c0u) >> 2 : pairs & 0x30303030u));
                one = 4 * half + later; other = one + 2; least = 32;
                sc0 = sc[2 * one + quad / 4]; sc1 = sc[2 * other + quad / 4];
            } else if (kind == 4) {
                const int half = lane / 16, later = lane % 2, p0 = 2 * later, p1 = p0 + 1;
                quad = (lane % 16) / 2;
                const unsigned word = (unsigned)mine[8 + 8 * half + quad], tops = (unsigned)mine[quad];
                first = (int)(((word >> (2 * p0)) & 0x03030303u) | (((tops >> (4 * half + p0)) & 0x01010101u) << 2));
                second = (int)(((word >> (2 * p1)) & 0x03030303u) | (((tops >> (4 * half + p1)) & 0x01010101u) << 2));
                one = 4 * half + p0; other = one + 1; least = 4;
                sc0 = sc[2 * one + quad / 4]; sc1 = sc[2 * other + quad / 4];
            } else {
                const int pair = lane / 8;
                quad = lane % 8;
                const unsigned word = (unsigned)mine[(kind == 1 ? 8 : 0) + 8 * pair + quad];
                unsigned low = word & 0x0f0f0f0fu, high = (word >> 4) & 0x0f0f0f0fu;
                if (kind == 1) {
                    const unsigned fifth = (unsigned)mine[quad];
                    low |= ((fifth >> (2 * pair)) & 0x01010101u) << 4;
                    high |= ((fifth >> (2 * pair + 1)) & 0x01010101u) << 4;
                }
                first = (int)low; second = (int)high;
                one = 2 * pair; other = one + 1; least = 0;
                sc0 = sc[one]; sc1 = sc[other];
            }
            const whole times = block_scale[at];
            const whole taken = kind < 2 && lane < 8 ? (whole)block_less[at] * less[at * 8 + lane] : 0;  /* eight of the threads take a run's offset each */
            for (int p = 0; p < SEVERAL; p++) {
                const int* x = values + at_of[p] * words + b * 64;
                const whole* st = steps + at_of[p] * each + b * 8;
                const int x0 = x[one * 8 + quad], x1 = x[other * 8 + quad];
                const int v0 = __dp4a(first, x0, 0) - least * __dp4a(0x01010101, x0, 0), v1 = __dp4a(second, x1, 0) - least * __dp4a(0x01010101, x1, 0);
                total[p] += (whole)(v0 * sc0 * (int)st[one] + v1 * sc1 * (int)st[other]) * times;
                if (kind < 2 && lane < 8) total[p] -= taken * offs[at_of[p] * each + b * 8 + lane];
            }
        }
    }
    for (int p = 0; p < SEVERAL; p++) {
        whole sum = total[p];
        for (int far = 16; far > 0; far /= 2) sum += __shfl_down_sync(TOGETHER, sum, far);
        if (lane == 0 && from + p < positions) out[(from + p) * rows + row] = rounds::summed(sum, biased ? bias[row] : 0, by[row], top[0]);
    }
}
'''
# Whole bytes with a scale for each run of 32 columns (kind 3) by themselves: such a run has no small numbers to
# unpack and one scale, so a thread takes a whole run, its eight words against a position's eight one after another
# into one 32-bit sum (32 x 128 x 128 = 2^19 at most), and only then multiplies by the position's step for those
# columns and the run's scale: twice for a run of 32 weights, where the kernel above does it for every word of four.
# The sums are the same whole numbers added up in another order. The run's sum times the step is still 32-bit, so a
# step is to be under 2^12 here (``STEP_UNDER[3]``; the kernel above, a word at a time, held one under 2^15): values
# narrowed from 16 bits have steps of 259 at most (``card_own.OwnKernels.narrowed``), which the kernel does not look at. ``lanes``: the threads that work on a row together
# (a power of two, 32 at most: no more than the row has runs; given as its count of bits), a group of 32 taking 32 / ``lanes`` rows; threads
# past the last row sum nothing and stay to the end, since those beside them add up with them.
# ``small``, ``block_scale``, ``values``, ``steps``, ``out``: as above (``blocks``: the runs of a row).
BYTES = r"""
extern "C" __global__ void bytes_of_SEVERAL(const int* small, const int* block_scale, const int* values, const whole* steps, const whole* bias, const whole* by,
                                            const whole* top, whole* out, int positions, int rows, int blocks, int biased, int lane_bits) {
    const int lanes = 1 << lane_bits;
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x, unit = thread >> lane_bits;
    const int lane = (int)(thread & (lanes - 1));
    const bool there = unit < (((long long)positions + SEVERAL - 1) / SEVERAL) * rows;
    const long long row = there ? unit % rows : 0, from = there ? unit / rows * SEVERAL : 0;
    const long long words = (long long)blocks * 8;  /* of a position's values */
    const int* mine = small + row * words;
    const int* by_run = block_scale + row * blocks;
    whole total[SEVERAL];
    for (int p = 0; p < SEVERAL; p++) total[p] = 0;
    for (int run = lane; run < (there ? blocks : 0); run += lanes) {
        const int* w = mine + (long long)run * 8;
        const int w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4], w5 = w[5], w6 = w[6], w7 = w[7], times = by_run[run];
        const int* x = values + from * words + (long long)run * 8;  /* the first of the few positions; past the pass's last: the last again, not written */
        const whole* st = steps + from * blocks + run;
        for (int p = 0; p < SEVERAL; p++) {
            const int dot = __dp4a(w7, x[7], __dp4a(w6, x[6], __dp4a(w5, x[5], __dp4a(w4, x[4], __dp4a(w3, x[3], __dp4a(w2, x[2], __dp4a(w1, x[1], __dp4a(w0, x[0], 0))))))));
            total[p] += (whole)(dot * (int)st[0]) * times;
            if (from + p + 1 < positions) { x += words; st += blocks; }
        }
    }
    for (int p = 0; p < SEVERAL; p++) {
        whole sum = total[p];
        for (int far = 1; far < lanes; far *= 2) sum += __shfl_xor_sync(TOGETHER, sum, far);
        if (there && lane == 0 && from + p < positions) out[(from + p) * rows + row] = rounds::summed(sum, biased ? bias[row] : 0, by[row], top[0]);
    }
}
"""
# Runs of six-bit weights (kind 2) by themselves: the threads take the same words as in the kernel for every kind
# (32 to a row, a super-block after another, each thread two stretches of four weights), and what does not change
# from position to position is done once before the positions: the kind is not a number looked at, a position's
# values and steps are reached by going on from the last position's, and the weights are made signed bytes (a
# weight is its six bits less 32) so that a product of four pairs of bytes is the sum itself, where the kernel
# above takes a second such product for every stretch and position to take 32 times the values' sum away.
# Signed: with its top bit set a byte of 0..63 is 128..191, less 32 it is 96..159 (nothing is borrowed from the
# byte above), and with the top bit turned over that is -32..31 as a signed byte.
SIXES = r"""
extern "C" __global__ void sixes_of_SEVERAL(const int* small, const signed char* scale, const int* block_scale, const int* values, const whole* steps, const whole* bias,
                                            const whole* by, const whole* top, whole* out, int positions, int rows, int blocks, int biased) {
    const long long unit = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (unit >= (((long long)positions + SEVERAL - 1) / SEVERAL) * rows) return;
    const long long row = unit % rows, from = unit / rows * SEVERAL;
    const long long words = (long long)blocks * 64, each = (long long)blocks * 8;  /* of a position: words of values, runs of them */
    const int half = lane / 16, later = (lane % 16) / 8, quad = lane % 8, one = 4 * half + later, other = one + 2;  /* the runs of values its two stretches lie in, the word of those */
    whole total[SEVERAL];
    for (int p = 0; p < SEVERAL; p++) total[p] = 0;
    for (int b = 0; b < blocks; b++) {
        const long long at = row * blocks + b;
        const int* mine = small + at * 48;
        const signed char* sc = scale + at * 16;
        const unsigned word = (unsigned)mine[16 * half + lane % 16], pairs = (unsigned)mine[32 + 8 * half + quad];
        const unsigned low = (word & 0x0f0f0f0fu) | (later ? (pairs & 0x0c0c0c0cu) << 2 : (pairs & 0x03030303u) << 4);
        const unsigned high = ((word >> 4) & 0x0f0f0f0fu) | (later ? (pairs & 0xc0c0c0c0u) >> 2 : pairs & 0x30303030u);
        const int first = (int)(((low | 0x80808080u) - 0x20202020u) ^ 0x80808080u), second = (int)(((high | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        const int sc0 = sc[2 * one + quad / 4], sc1 = sc[2 * other + quad / 4], times = block_scale[at];
        const int* x = values + from * words + (long long)b * 64;  /* the first of the few positions; past the pass's last: the last again, not written */
        const whole* st = steps + from * each + (long long)b * 8;
        for (int p = 0; p < SEVERAL; p++) {
            total[p] += (whole)(__dp4a(first, x[one * 8 + quad], 0) * sc0 * (int)st[one] + __dp4a(second, x[other * 8 + quad], 0) * sc1 * (int)st[other]) * times;
            if (from + p + 1 < positions) { x += words; st += each; }
        }
    }
    for (int p = 0; p < SEVERAL; p++) {
        whole sum = total[p];
        for (int far = 16; far > 0; far /= 2) sum += __shfl_down_sync(TOGETHER, sum, far);
        if (lane == 0 && from + p < positions) out[(from + p) * rows + row] = rounds::summed(sum, biased ? bias[row] : 0, by[row], top[0]);
    }
}
"""
# What a run's step is to be under, by the kind of run, for the 32-bit products of every kernel the kind goes by
# to hold: whole bytes, a run's sum of 2^19 at most times the step (2^19 x 2^12 is one more than 32 bits hold); six
# bits, two stretches' sums of 4 x 32 x 127 each times a scale of 128 at most and the step (517 is the first step
# that is too much; the kernel for every kind has the same product); three bits, what ``card_own``'s kernel for a
# position at a time holds, which is the least: two runs' sums of 16 x 4 x 127 each times a scale of 128 at most
# and the step (1,033 is the first that is too much). The kernel for every kind here has a fourth of that sum
# against three bits (a word of each of two stretches), and holds a step under ``THREES_HERE_STEP_UNDER``.
# The 127 is what a value is at most, either way, and not what 8 bits hold (128 the one way): a run is narrowed by
# the smallest step that brings its largest value within 127 (``rounds::step_of``, which every kernel that narrows
# takes its step from, the fused ones too; the library's steps divide by the same rule, ``OnCard._narrowed``), and
# a rounded quotient is no further from nothing than that. With 128 there the six-bit and three-bit bounds would
# be 512 and 1,024: a kernel given values it did not have narrowed so is not held by these.
STEP_UNDER = {3: 1 << 12, 2: 517, 4: 1033}
THREES_HERE_STEP_UNDER = 4129


def lanes_for(runs: int) -> int:
    """The threads that take a row of so many runs of whole bytes together, a run each at a time: the largest power
    of two that is no more than the runs, 32 at most."""
    return min(32, 1 << (max(runs, 1).bit_length() - 1))


def _bytes_given(packed, held, values, steps, nothing, top, out, positions: int, rows: int):
    runs = packed["block.scale"].shape[1]
    return ([packed["small"], packed["block.scale"], values, steps, held.get("b", nothing), held["by"], top, out],
            [positions, rows, runs, int("b" in held), lanes_for(runs).bit_length() - 1], lanes_for(runs))


def _sixes_given(packed, held, values, steps, nothing, top, out, positions: int, rows: int):
    return ([packed["small"], packed["run.scale"], packed["block.scale"], values, steps, held.get("b", nothing), held["by"], top, out],
            [positions, rows, packed["block.scale"].shape[1], int("b" in held)], 32)


# The kinds of run that have a kernel of their own for several positions: its name before ``_of_<count>``, its text,
# and what gives the tensors and numbers it takes and the threads it has to a row. A card uses one only where its
# maker says so (``kinds_of_their_own``); the other kinds, and these elsewhere, go by ``ONE``.
OF_THEIR_OWN = {3: ("bytes", BYTES, _bytes_given), 2: ("sixes", SIXES, _sixes_given)}


# A maker's kernel for sums against a kind of run by its cards' matrix instruction for bytes (``makers.ByMatrices``)
# takes what that kind's kernel for several positions takes, less the threads to a row. For whole bytes it is named
# ``bytes_by_matrices``: ``small``, ``block_scale``, ``values``, ``steps``, ``bias``, ``by``, ``top``, ``out``;
# ``positions``, ``rows``, ``blocks`` (runs of 32 columns), ``biased``. For six-bit weights, ``sixes_by_matrices``:
# the same with ``scale`` (a stretch's, a byte each) after ``small``, and ``blocks`` the super-blocks of 256 columns.
# It gives the same numbers in the same places of ``out``. Its threads go in groups of 32, each group a few rows
# against a few positions (how many of each, the maker says): group g of a pass takes the rows from
# (g % across) * rows-to-a-group and the positions from (g / across) * positions-to-a-group, where across is the
# groups a stretch of positions takes for all the rows. What a group has past the last row or the last position it
# reads as the last and does not write; a group past the last does nothing. Each is compiled by itself.
def _bytes_for_matrices(packed, held, values, steps, nothing, top, out, positions: int, rows: int):
    return ([packed["small"], packed["block.scale"], values, steps, held.get("b", nothing), held["by"], top, out],
            [positions, rows, packed["block.scale"].shape[1], int("b" in held)])


def _sixes_for_matrices(packed, held, values, steps, nothing, top, out, positions: int, rows: int):
    return _sixes_given(packed, held, values, steps, nothing, top, out, positions, rows)[:2]


def _any_bytes(t, made, rows: int, runs: int, positions: int):
    """A product of whole bytes of any numbers: what is kept of the rows, the values, the steps and offsets. (A
    run's scale past 16 bits: a file's may be, and a kernel that took it for 16 would be right for any below.)"""
    return ({"kind": 3, "small": t.randint(-128, 128, (rows, runs * 32), generator=made, dtype=t.int8),
             "block.scale": t.randint(-(1 << 16), 1 << 16, (rows, runs), generator=made, dtype=t.int32)},
            t.randint(-127, 128, (positions, runs * 32), generator=made, dtype=t.int8), t.randint(1, 260, (positions, runs), generator=made, dtype=t.int64),
            t.zeros((positions, runs), dtype=t.int64))


def _any_sixes(t, made, rows: int, blocks: int, positions: int):
    """The same of six-bit weights: super-blocks as they are packed (any bytes are six-bit weights of some kind),
    a scale to each stretch of 16 columns and each super-block (a super-block's past 16 bits, as a file's may
    be), a step to each run of 32 columns."""
    return ({"kind": 2, "small": t.randint(0, 256, (rows, blocks * 192), generator=made, dtype=t.uint8),
             "run.scale": t.randint(-128, 128, (rows, blocks * 16), generator=made, dtype=t.int8),
             "block.scale": t.randint(-(1 << 18), 1 << 18, (rows, blocks), generator=made, dtype=t.int32)},
            t.randint(-127, 128, (positions, blocks * 256), generator=made, dtype=t.int8), t.randint(1, 260, (positions, blocks * 8), generator=made, dtype=t.int64),
            t.zeros((positions, blocks * 8), dtype=t.int64))


# The kinds of run a maker may have such a kernel for: the kernel's name, what gives the tensors and numbers it
# takes, and what makes a product of that kind of any numbers (which a kernel just made is held to).
BY_MATRICES = {3: ("bytes_by_matrices", _bytes_for_matrices, _any_bytes), 2: ("sixes_by_matrices", _sixes_for_matrices, _any_sixes)}
# Rows, runs (of six-bit weights: super-blocks) and positions of the products a kernel just made is held to. In neither is the rows or the positions a
# whole number of any maker's groups (16 rows; 8, 16 or 32 positions): the first ends with five rows of a group's first
# eight, the second with thirteen (five of its last eight), and with one position past a group of eight. The
# sums of the first are compared as they are (shifted by nothing), those of the second as they are rounded. The
# first is of nine runs or super-blocks: a model's matrices are of eight and more, and a kernel right for two or
# three only is to be told. The third is for the blocks of threads: of the first two, a kernel whose group of
# threads takes 32 positions has 6 groups and 3, which one block of 256 threads holds, and one that took every
# block for the first would be right for both. With 53 rows against 103 positions it has 16 groups, two blocks
# full, and the others more. The fourth is of whole groups either way and of whole blocks of them, for every
# kernel (a model's matrices are mostly so, and the other three have none): a kernel that counted one group too
# many across where no row is left over would be right for those, and for a product whose last block has threads
# to spare, which do the groups it put last.
CHECKED_WITH = ((37, 9, 39), (45, 2, 9), (53, 2, 103), (64, 8, 64))
# The limits a kernel just made is held to with each: none, and one the sums of the first product pass either way
# (they are compared unshifted), so that a kernel that cut nothing off is told.
CHECKED_LIMITS = (2**62, 2**30)
if BLOCK % 32:  # (not an assertion: it is to hold however the program is run)
    raise ValueError(f"a block of {BLOCK} threads: a group of 32 threads is to be the 32 a card runs together, so a block is whole groups")

# Where each position is summed against the rows of one matrix among several of a shape (``which``: a layer's
# experts, a position's turn with one of them a "pair"), a maker's kernel for the matrix instruction
# (``makers.Maker.each_by_matrices``) takes the pairs laid in chunks by matrix: ``table``, chunks x places (the
# maker's ``positions``), a chunk's first ``count`` places the numbers of pairs that are all of the matrix ``of``
# says, in their order, the rest -1; a chunk with no pair has a count of 0. A matrix's pairs fill chunks of their
# own from the first place, so only the last chunk of a matrix has empty places. There are
# ``chunks_for(pairs, matrices, places)`` chunks whatever the pairs chose, so that nothing of a pass's shape hangs
# on its numbers (a pass that is recorded is played back with other choices).
# For three-bit weights the kernel is named ``threes_each_by_matrices``: ``small``, ``scale``, ``block_scale`` (every
# matrix's rows, one matrix under another), ``values``, ``steps`` (a pair's), ``table``, ``of``, ``count``, ``bias``,
# ``by`` (every matrix's rows), ``top``, ``out`` (pairs x rows); ``chunks``, ``rows`` (of one matrix), ``blocks``
# (super-blocks of 256 columns), ``biased``. Group g of its threads takes the chunk g / across and the rows from
# (g % across) * rows-to-a-group, where across is the groups a chunk takes for a matrix's rows.
# For four-bit and five-bit weights (``fours_each_by_matrices``, ``fives_each_by_matrices``) the same, with what
# those kinds have besides, in ``card_own``'s order: ``less`` after ``scale``, ``block_less`` after ``block_scale``,
# ``offs`` after ``steps`` (``_of_fews``).
#
# ``LAID`` lays the pairs, as one kernel of one block of threads (a pass has a few thousand pairs).
# ``STRETCHES`` of its threads take a stretch of the pairs each, so the order within a matrix needs no sort: a
# thread counts its stretch by matrix; a matrix's counts are added up over the stretches one after another, which
# says where each stretch's pairs of that matrix begin; and each thread then lays its stretch in its order. A
# stretch's count of one matrix is kept in 16 bits, so there are fewer than ``PAIRS_UNDER`` pairs; the counts lie
# in the memory a block's threads share, which holds them for ``MATRICES_MOST`` matrices: 32 x 512 x 2 bytes,
# 2 x 512 x 4 and the count of chunks used, 36,868 bytes. A block has 48 KB without asking for more on NVIDIA's
# cards (CUDA Programming Guide, 5.1 Compute Capabilities: "Kernels relying on shared memory allocations over 48 KB
# per block must use dynamic shared memory and require an explicit opt-in"). AMD's compiler turns a kernel away
# that needs more than the card has (HIP's guide, Device memory: "the compilation fails"). How much one block may
# have on an AMD card no page read for this says: the 128 KiB in ROCm's table of cards (AMD GPU specifications) for
# RDNA4 is what the architecture has, not what one block is promised. What is known is one card: an RX 9060 XT made
# this text and laid the tables the library's steps lay; on another the kernel is made and held to those tables
# when a model is opened, and the old way is kept where it is not. ``which``: for each pair its matrix, 64 bits,
# 0..matrices-1 (what chose them gives no other; a number outside would be written past the tables).
STRETCHES = 32
PAIRS_UNDER = 1 << 16
MATRICES_MOST = 512
LAID = r"""
extern "C" __global__ void pairs_laid(const long long* which, int* table, int* of, int* count, int pairs, int chunks, int matrices) {
    __shared__ unsigned short before[STRETCHES * MATRICES_MOST];  /* a stretch's pairs of a matrix; then that matrix's pairs in the stretches before it, and on from there as they are laid */
    __shared__ int counts[MATRICES_MOST], starts[MATRICES_MOST];  /* a matrix's pairs, and the chunks of the matrices before it */
    __shared__ int used;                                          /* the chunks that hold a pair */
    const int me = threadIdx.x, threads = blockDim.x;
    const int each = (pairs + STRETCHES - 1) / STRETCHES, mine = me < STRETCHES ? me * each : pairs, end = mine + each < pairs ? mine + each : pairs;
    for (int at = me; at < STRETCHES * matrices; at += threads) before[at] = 0;
    for (long long at = me; at < (long long)chunks * PLACES; at += threads) table[at] = -1;
    __syncthreads();
    for (int p = mine; p < end; p++) before[me * matrices + (int)which[p]]++;
    __syncthreads();
    for (int m = me; m < matrices; m += threads) {
        int sum = 0;
        for (int stretch = 0; stretch < STRETCHES; stretch++) { const int had = before[stretch * matrices + m]; before[stretch * matrices + m] = (unsigned short)sum; sum += had; }
        counts[m] = sum;
    }
    __syncthreads();
    if (me == 0) {
        int sum = 0;
        for (int m = 0; m < matrices; m++) { starts[m] = sum; sum += (counts[m] + PLACES - 1) / PLACES; }
        used = sum;
    }
    __syncthreads();
    for (int m = me; m < matrices; m += threads)
        for (int c = 0; c * PLACES < counts[m]; c++) { of[starts[m] + c] = m; count[starts[m] + c] = counts[m] - c * PLACES < PLACES ? counts[m] - c * PLACES : PLACES; }
    for (int c = used + me; c < chunks; c += threads) { of[c] = -1; count[c] = 0; }
    for (int p = mine; p < end; p++) { const int m = (int)which[p]; table[(long long)starts[m] * PLACES + before[me * matrices + m]++] = p; }
}
"""
if BLOCK < STRETCHES:  # (a stretch no thread takes would leave its pairs out of the tables)
    raise ValueError(f"a block of {BLOCK} threads: the laying's one block is to have a thread to each of its {STRETCHES} stretches of the pairs")


def laid_text(places: int) -> str:
    """``LAID`` for chunks of so many places."""
    return f"#define STRETCHES {STRETCHES}\n#define MATRICES_MOST {MATRICES_MOST}\n#define PLACES {places}\n" + LAID + "#undef STRETCHES\n#undef MATRICES_MOST\n#undef PLACES\n"


def chunks_for(pairs: int, matrices: int, places: int) -> int:
    """The chunks the pairs are laid in, whatever they chose: those the pairs fill, and one more to each matrix
    for its last, which may not be full."""
    return -(-pairs // places) + matrices


def laid_by_steps(t, which, matrices: int, places: int):
    """What ``LAID`` gives (``table``, ``of``, ``count``, 32 bits each), by the library's steps: what a laying
    kernel just made is held to. (Not what a pass goes by: it is eleven steps of the library, and was 0.37 to 1.0
    ms on an RTX 4070 Ti, as long as the products it serves.)"""
    pairs = which.shape[0]
    chunks = chunks_for(pairs, matrices, places)
    order = t.argsort(which, stable=True)
    in_order = which[order]
    counts = t.zeros(matrices, dtype=t.int64, device=which.device).scatter_add_(0, which, t.ones_like(which))
    before = t.cumsum(counts, 0) - counts  # pairs of the matrices before each
    room = (counts + places - 1) // places * places
    starts = t.cumsum(room, 0) - room  # places of the matrices before each
    place = starts[in_order] + (t.arange(pairs, device=which.device) - before[in_order])
    table = t.full((chunks * places,), -1, dtype=t.int64, device=which.device)
    table[place] = order
    table = table.reshape(chunks, places)
    first = table[:, 0]
    of = t.where(first >= 0, which[first.clamp(min=0)], t.full_like(first, -1))
    return table.to(t.int32), of.to(t.int32), (table >= 0).sum(dim=1).to(t.int32)


def _any_threes(t, made, matrices: int, rows: int, blocks: int, pairs: int):
    """Matrices of three-bit weights of any numbers, one under another, and pairs against them: what is kept of
    the rows (super-blocks as they are packed: any bytes are three-bit weights; a scale to each stretch of 16
    columns and each super-block, a super-block's past 16 bits), the values, the steps and offsets, and each pair's
    matrix. The first matrix has no pair, the second one; the others share the rest.

    Numbers drawn come nowhere near what a kernel's types are to hold (a super-block's runs add up to a
    hundredth of 2^31), so the second matrix's one pair is of the largest such a kernel holds, 127 everywhere with
    the largest step under ``STEP_UNDER[4]`` (a file's own steps end at 259: a run's sum times that step is a
    quarter of what 32 bits hold, times the largest it is 131,071 short of it), and that matrix's first two rows
    are weights of -4 everywhere under the largest scales: the first's all -128, which gives the largest sum
    there is, the second's 127, the largest below nothing. A kernel for the matrix instruction gives a thread the
    sums of some of a group's rows and of one of a chunk's pairs, and may keep each in a number of its own: so
    the last matrix, which has many pairs, has every fifth of its pairs so too (they fall in every 16 of a
    chunk), every other of them of -127; and both matrices have such rows again where other threads of a group
    of 16 rows are handed them (the first and the last two of its second eight) and as their last two, in a
    group that is not full, every other couple under a super-block's scale below nothing."""
    which = t.randint(min(2, matrices - 1), matrices, (pairs,), generator=made, dtype=t.int64)
    if matrices > 1:
        which[pairs // 2] = 1
    small = t.randint(0, 256, (matrices * rows, blocks * 96), generator=made, dtype=t.uint8)
    scale = t.randint(-128, 128, (matrices * rows, blocks * 16), generator=made, dtype=t.int8)
    block_scale = t.randint(-(1 << 18), 1 << 18, (matrices * rows, blocks), generator=made, dtype=t.int32)
    values = t.randint(-127, 128, (pairs, blocks * 256), generator=made, dtype=t.int8)
    steps = t.randint(1, 260, (pairs, blocks * 8), generator=made, dtype=t.int64)
    if matrices > 1 and rows > 1:
        values[pairs // 2], steps[pairs // 2] = 127, STEP_UNDER[4] - 1
        fifth = (which == matrices - 1).nonzero().flatten()[::5]
        values[fifth], steps[fifth] = 127, STEP_UNDER[4] - 1
        values[fifth[1::2]] = -127
        for first in {rows, (matrices - 1) * rows}:
            for nth, down in enumerate(sorted({down for down in (0, 8, 14, rows - 2) if 0 <= down < rows - 1})):
                row = first + down
                small[row:row + 2], block_scale[row:row + 2] = 0, -(1 << 18) if nth % 2 else (1 << 18) - 1
                scale[row], scale[row + 1] = -128, 127
    return {"kind": 4, "small": small, "run.scale": scale, "block.scale": block_scale}, values, steps, t.zeros((pairs, blocks * 8), dtype=t.int64), which


def _any_fews(t, made, matrices: int, rows: int, blocks: int, pairs: int, fifth: bool):
    """The same of matrices of four-bit weights, or five-bit (``fifth``): what is kept of the rows (super-blocks as
    they are packed: any bytes are such weights; a scale and an offset to each run of 32 columns, a scale and an
    offset to each super-block), the values, the steps, each run's step times the sum of its values, and each
    pair's matrix. One matrix has no pair (the third of more than three, where the first then has pairs as any
    other; else the first), the second one; the others share the rest.

    A run's sum times its scale is under 2^24 and goes on in 64 bits; but a kernel
    that multiplied by the step in 32 bits would be right for numbers drawn, and with four-bit weights for
    every step values narrowed from 16 bits have (259 at most: 32 * 15 * 127 * 128 * 259 is under 2^31). So the
    second matrix's one pair and every fifth pair of the last matrix are of the largest values there are (127,
    every other of them -127) with a step of 1,023, and rows of both matrices (where each thread of a group is
    handed them, and the last two) are the largest weights everywhere under the largest scales and offsets either
    way: such a run is past what 32 bits hold with four-bit weights too (32 * 15 * 127 * 128 * 1,023), and a row of
    nine such super-blocks, shifted up three bits as it is ended, is within 64."""
    which = t.randint(0, matrices, (pairs,), generator=made, dtype=t.int64)
    if matrices > 1:
        without = 2 if matrices > 3 else 0
        which[(which == without) | (which == 1)] = matrices - 1
        which[pairs // 2] = 1
    small = t.randint(0, 256, (matrices * rows, blocks * (160 if fifth else 128)), generator=made, dtype=t.uint8)
    scale = t.randint(-128, 128, (matrices * rows, blocks * 8), generator=made, dtype=t.int8)
    less = t.randint(0, 256, (matrices * rows, blocks * 8), generator=made, dtype=t.int16)
    block_scale = t.randint(-(1 << 18), 1 << 18, (matrices * rows, blocks), generator=made, dtype=t.int32)
    block_less = t.randint(-(1 << 18), 1 << 18, (matrices * rows, blocks), generator=made, dtype=t.int32)
    values = t.randint(-127, 128, (pairs, blocks * 256), generator=made, dtype=t.int8)
    steps = t.randint(1, 260, (pairs, blocks * 8), generator=made, dtype=t.int64)
    if matrices > 1 and rows > 1:
        values[pairs // 2], steps[pairs // 2] = 127, 1023
        fifth_pairs = (which == matrices - 1).nonzero().flatten()[::5]
        values[fifth_pairs], steps[fifth_pairs] = 127, 1023
        values[fifth_pairs[1::2]] = -127
        for first in {rows, (matrices - 1) * rows}:
            for nth, down in enumerate(sorted({down for down in (0, 8, 14, rows - 2) if 0 <= down < rows - 1})):
                row = first + down
                small[row:row + 2], less[row:row + 2] = 255, 255
                block_scale[row:row + 2], block_less[row:row + 2] = (-(1 << 18), (1 << 18) - 1) if nth % 2 else ((1 << 18) - 1, -(1 << 18))
                scale[row], scale[row + 1] = -128, 127
    offs = steps * values.reshape(pairs, blocks * 8, 32).to(t.int64).sum(dim=-1)
    return {"kind": int(fifth), "small": small, "run.scale": scale, "run.less": less, "block.scale": block_scale, "block.less": block_less}, values, steps, offs, which


# What such a kernel reads of a product and of the pairs before the pairs' tables, by kind of run, in its order.
def _of_threes(packed, values, steps, offs) -> list:
    return [packed["small"], packed["run.scale"], packed["block.scale"], values, steps]


def _of_fews(packed, values, steps, offs) -> list:
    return [packed["small"], packed["run.scale"], packed["run.less"], packed["block.scale"], packed["block.less"], values, steps, offs]


# The kinds of run a maker may have such a kernel for: the kernel's name, what makes matrices of that kind of any
# numbers with pairs against them (which a kernel just made is held to), and what the kernel reads of them.
EACH_BY_MATRICES = {4: ("threes_each_by_matrices", _any_threes, _of_threes),
                    0: ("fours_each_by_matrices", functools.partial(_any_fews, fifth=False), _of_fews),
                    1: ("fives_each_by_matrices", functools.partial(_any_fews, fifth=True), _of_fews)}
# Matrices, rows of each, super-blocks and pairs of the products such a kernel is held to as it is made. In neither
# is a matrix's rows a whole number of groups, and a matrix's pairs fill no whole number of chunks: in the first
# three matrices share 70 pairs (a last chunk of a few pairs, an 8 of it not full), in the second one matrix has
# all but one of 41 (two chunks of 16 and one whose first 8 only are filled). The sums of the first are compared
# as they are (shifted by nothing), those of the second as they are rounded, some of its rows shifted the other way
# (a shift below nothing multiplies). Each is asked without a limit, and with one that some of the sums are past.
EACH_CHECKED_WITH = ((5, 37, 9, 71), (3, 45, 2, 41))
EACH_CHECKED_LIMITS = (2**62, 2**30)  # (2**62: none)
# Matrices and pairs of the choices a laying kernel is held to as it is made: one matrix and one pair; a few;
# as many matrices as it has room for, with fewer pairs than matrices and with more than a stretch to each thread.
LAID_CHECKED_WITH = ((1, 1), (1, 40), (7, 61), (256, 2048), (MATRICES_MOST, 100), (MATRICES_MOST, 4099))


def matrix_blocks(positions: int, rows: int, group_rows: int, group_positions: int) -> int:
    """The blocks of threads a pass is given for the matrix instruction: 32 threads to each group."""
    return (-(-rows // group_rows) * -(-positions // group_positions) * 32 + BLOCK - 1) // BLOCK


def for_sizes(text: str) -> str:
    """A kernel's text once for each count of positions at once."""
    return "".join(text.replace("SEVERAL", str(size)) for size in SIZES)


# Each compiled from a text of its own, so that a compiler which turns one away has not been handed it with the others.
SOURCE = card_own.BEGINNING + for_sizes(ONE)
SOURCES = {kind: card_own.BEGINNING + for_sizes(text) for kind, (_, text, _) in OF_THEIR_OWN.items()}


def size_for(positions: int, most: int) -> int:
    """How many positions at once a pass of so many is summed by: the largest of ``SIZES`` that is no more than
    the pass's positions or ``most``."""
    return max(size for size in SIZES if size <= max(SIZES[0], min(positions, most)))


def blocks_for(positions: int, rows: int, size: int, lanes: int = 32) -> int:
    """The blocks of threads such a pass is given: ``lanes`` threads to a row of each few positions."""
    return (-(-positions // size) * rows * lanes + BLOCK - 1) // BLOCK


class SeveralAtOnce:
    """Stands before the card's own kernels (``own``) and gives a product's sums against weights kept in runs for
    every position against every row, from ``from_`` positions, by the kernels above, at most ``most`` positions
    at once (if not said: as many as were found fastest for the product's kind of run, ``AT_ONCE``, or on this maker's cards,
    ``at_once``). ``started``:
    what starts the kernel for a count of positions: called with the count, the tensors and numbers the kernel
    takes, and its blocks of threads. ``of_their_own``: by kind of run, the same for the kernel that kind has of
    its own (``OF_THEIR_OWN``); a kind not there goes by the one for every kind. ``by_matrices``: by kind of run
    (``BY_MATRICES``), what starts the maker's kernel for the card's matrix instruction, given the tensors, the
    numbers and the blocks, with what the maker says of it (``makers.ByMatrices``); a kind not there has no sums go
    that way. A kind that is there goes by it from the rows and positions the maker says. ``went``: how many
    products went each way. ``each_by_matrices``: by kind of run (``EACH_BY_MATRICES``), the same for the maker's
    kernel that sums each position against the rows of one matrix among several (``which``), and after what the
    maker says of it, what starts the kernel that lays the pairs in chunks of the maker's places (``LAID``), given
    its tensors and numbers. Anything else goes to ``own``."""

    def __init__(self, own, started, t, device, from_: int = 2, most: int | None = None, at_once: dict | None = None, of_their_own: dict | None = None,
                 by_matrices: dict | None = None, each_by_matrices: dict | None = None) -> None:
        if from_ < 2 or (most is not None and most not in SIZES):
            raise ValueError(f"several positions are two or more, taken {', '.join(map(str, SIZES))} at once; not from {from_}, {most} at once")
        self.own, self.started, self.t, self.device, self.from_, self.most = own, started, t, device, from_, most
        self.of_their_own = dict(of_their_own or {})
        if not set(self.of_their_own) <= set(OF_THEIR_OWN):
            raise ValueError(f"kinds of run with a kernel of their own are {sorted(OF_THEIR_OWN)}; not {sorted(self.of_their_own)}")
        self.at_once = {**AT_ONCE, **(at_once or {})}
        if not set(self.at_once.values()) <= set(SIZES):
            raise ValueError(f"several positions are taken {', '.join(map(str, SIZES))} at once; not {self.at_once}")
        self._tops: dict = {}
        self.by_matrices = dict(by_matrices or {})
        if not set(self.by_matrices) <= set(BY_MATRICES):
            raise ValueError(f"kinds of run a kernel for a matrix instruction can be for are {sorted(BY_MATRICES)}; not {sorted(self.by_matrices)}")
        self.each_by_matrices = dict(each_by_matrices or {})
        if not set(self.each_by_matrices) <= set(EACH_BY_MATRICES):
            raise ValueError(f"kinds of run a kernel for a matrix instruction can sum each position against a matrix of its own for are {sorted(EACH_BY_MATRICES)}; "
                             f"not {sorted(self.each_by_matrices)}")
        self.went: collections.Counter = collections.Counter()

    def __getattr__(self, name):
        return getattr(self.own, name)

    @classmethod
    def here(cls, own, t, device, maker, from_: int = 2, most: int | None = None, of_their_own=None, by_matrices=None, each_by_matrices=None):
        """``own`` with these kernels before it, compiled for the card that is there by ``maker``'s runtime; or
        ``own`` as it is (with a word) where they cannot be made, or where there is no ``own`` to stand before.
        ``of_their_own``: the kinds of run that go by the kernel of their own (``OF_THEIR_OWN``); None: those the
        maker says of its cards (``kinds_of_their_own``). ``by_matrices``: the kinds of run whose sums over many
        positions go by the card's matrix instruction, where the maker has a kernel for the kind (True: every kind
        it has one for; False: none); None: those the maker says of its cards (``kinds_by_matrices``). Each such
        kernel is held to ``own``'s sums for products of its kind as it is made: where it cannot be made, or gives
        other numbers, that kind's sums go as they went (with a word). ``each_by_matrices``: the same for the sums
        of each position against the rows of one matrix among several (``kinds_each_by_matrices`` where it is
        None); the kernel that lays the pairs is made with it, and held to the laying by the library's steps."""
        if own is None:
            return None
        try:
            compiled = {size: maker.compile_kernel(SOURCE, f"runs_of_{size}") for size in SIZES}
        except Exception as error:  # noqa: BLE001  (whatever the compiler or the driver says: the sums go as they went)
            warnings.warn(f"the card's kernel for several positions' sums against weights kept in runs could not be made here ({type(error).__name__}: "
                          f"{str(error)[:200]}): those sums go a position at a time (the same sums, more slowly)", stacklevel=2)
            return own
        theirs = {}
        for kind in sorted(maker.kinds_of_their_own if of_their_own is None else of_their_own):
            name = OF_THEIR_OWN[kind][0]
            try:  # (each by itself: turned away, that kind goes by the kernel for every kind, which is there)
                made = {size: maker.compile_kernel(SOURCES[kind], f"{name}_of_{size}") for size in SIZES}
            except Exception as error:  # noqa: BLE001
                warnings.warn(f"the card's kernel for several positions' sums against runs of kind {kind} ({name}) could not be made here ({type(error).__name__}: "
                              f"{str(error)[:200]}): those sums go by the kernel for every kind of run (the same sums)", stacklevel=2)
                continue
            theirs[kind] = lambda size, tensors, numbers, blocks, made=made: made[size](grid=(blocks, 1, 1), block=(BLOCK, 1, 1), args=[*tensors, *numbers])

        def started(size, tensors, numbers, blocks):
            compiled[size](grid=(blocks, 1, 1), block=(BLOCK, 1, 1), args=[*tensors, *numbers])

        several = cls(own, started, t, device, from_, most, maker.positions_at_once, theirs)
        asked = maker.kinds_by_matrices if by_matrices is None else maker.by_matrices if by_matrices is True else () if by_matrices is False else by_matrices
        for kind in sorted(set(asked) & set(maker.by_matrices)):
            of, name = maker.by_matrices[kind], BY_MATRICES[kind][0]
            try:
                kernel = maker.compile_kernel(card_own.BEGINNING + of.text, name)
                several.by_matrices[kind] = (lambda tensors, numbers, blocks, kernel=kernel: kernel(grid=(blocks, 1, 1), block=(BLOCK, 1, 1), args=[*tensors, *numbers]), of)
                differing = several.differing_by_matrices(kind)
                if differing:
                    raise ValueError(f"of {differing[1]} sums of the products it is held to, {differing[0]} are not those of the kernel a position at a time")
            except Exception as error:  # noqa: BLE001  (the compiler's word, the driver's, or other sums: they go as they went)
                several.by_matrices.pop(kind, None)
                warnings.warn(f"the card's kernel for sums against runs of kind {kind} ({name}) by its matrix instruction is not used here ({type(error).__name__}: "
                              f"{str(error)[:200]}): those sums go by the other kernels, whose numbers they are", stacklevel=2)
        asked = (maker.kinds_each_by_matrices if each_by_matrices is None else maker.each_by_matrices if each_by_matrices is True else () if each_by_matrices is False
                 else each_by_matrices)
        for kind in sorted(set(asked) & set(maker.each_by_matrices)):
            of, name = maker.each_by_matrices[kind], EACH_BY_MATRICES[kind][0]
            try:
                kernel, laying = maker.compile_kernel(card_own.BEGINNING + of.text, name), maker.compile_kernel(laid_text(of.positions), "pairs_laid")
                several.each_by_matrices[kind] = (lambda tensors, numbers, blocks, kernel=kernel: kernel(grid=(blocks, 1, 1), block=(BLOCK, 1, 1), args=[*tensors, *numbers]), of,
                                                  lambda tensors, numbers, laying=laying: laying(grid=(1, 1, 1), block=(BLOCK, 1, 1), args=[*tensors, *numbers]))
                differing = several.differing_layings(kind)
                if differing:
                    raise ValueError(f"of {differing[1]} numbers of the layings it is held to, {differing[0]} are not those of the laying by the library's steps")
                differing = several.differing_each_by_matrices(kind)
                if differing:
                    raise ValueError(f"of {differing[1]} sums of the products it is held to, {differing[0]} are not those of the kernel a position at a time")
            except Exception as error:  # noqa: BLE001  (the compiler's word, the driver's, or other numbers: they go as they went)
                several.each_by_matrices.pop(kind, None)
                warnings.warn(f"the card's kernel for sums of each position against a matrix of its own in runs of kind {kind} ({name}) by its matrix instruction is not used "
                              f"here ({type(error).__name__}: {str(error)[:200]}): those sums go a position at a time, whose numbers they are", stacklevel=2)
        return several

    def _by_matrices(self, held, values, steps, limit: int, filled: int | None = None):
        """A product's sums by the maker's kernel for the matrix instruction and the product's kind of run, whatever its size.
        ``filled``: what the place for the sums holds before the kernel writes them, where a sum left unwritten is to show."""
        t, packed = self.t, held["runs"]
        started, of = self.by_matrices[int(packed["kind"])]
        positions, rows = values.shape[0], packed["small"].shape[0]
        if limit not in self._tops:
            self._tops[limit] = t.tensor([limit], dtype=t.int64, device=self.device)
        out = t.empty((positions, rows), dtype=t.int64, device=self.device) if filled is None else t.full((positions, rows), filled, dtype=t.int64, device=self.device)
        tensors, numbers = BY_MATRICES[int(packed["kind"])][1](packed, held, values, steps, self._tops[limit], self._tops[limit], out, positions, rows)
        started(tensors, numbers, matrix_blocks(positions, rows, of.rows, of.positions))
        return out

    def differing_by_matrices(self, kind: int | None = None, seed: int = 1224):
        """None where the matrix kernel for ``kind`` (None: each there is) gives ``own``'s sums for products of any
        numbers whose rows and positions are not whole groups (``CHECKED_WITH``), with and without a bias, with and
        without a limit (``CHECKED_LIMITS``); or how many of its sums differ, and of how many. A card whose
        instruction takes its bytes in another order than the kernel was written for is told so here. A sum the
        kernel does not write counts as differing: the place it writes to holds, before, one more than the limit,
        which no sum is (a place that is only taken may hold the right sums of the product before)."""
        t, made = self.t, self.t.Generator().manual_seed(seed)
        there = lambda tensor: tensor.to(self.device)  # noqa: E731
        differing = sums = 0
        for of_kind in sorted(self.by_matrices) if kind is None else (kind,):
            for rows, runs, positions in CHECKED_WITH:
                packed, *given = BY_MATRICES[of_kind][2](t, made, rows, runs, positions)
                # (the sums of the first product are compared as they are, shifted by nothing, so that no difference is rounded away)
                held = {"runs": {name: there(what) if t.is_tensor(what) else what for name, what in packed.items()},
                        "by": there(t.randint(8, 24, (rows,), generator=made, dtype=t.int64) * int((rows, runs, positions) != CHECKED_WITH[0]))}
                given = [there(each) for each in given]
                for biased in (False, True):
                    if biased:  # (of more than 32 bits, as a file's may be: one a kernel had cut to 32 is told)
                        held["b"] = there(t.randint(-(1 << 40), 1 << 40, (rows,), generator=made, dtype=t.int64))
                    for limit in CHECKED_LIMITS:
                        differing += int((self._by_matrices(held, given[0], given[1], limit, filled=limit + 1) != self.own.runs_ended(held, *given, limit)).sum())
                sums += 2 * len(CHECKED_LIMITS) * rows * positions
        return (differing, sums) if differing else None

    def _laid(self, kind: int, which, matrices: int):
        """The pairs laid in chunks by matrix for the kernel of ``kind`` (``table``, ``of``, ``count``), by the
        laying kernel made with it; None where there are more pairs or matrices than that kernel is for."""
        t, pairs = self.t, which.shape[0]
        _, of, lays = self.each_by_matrices[kind]
        if not 0 < pairs < PAIRS_UNDER or not 0 < matrices <= MATRICES_MOST:
            return None
        chunks = chunks_for(pairs, matrices, of.positions)
        table = t.empty((chunks, of.positions), dtype=t.int32, device=self.device)
        their, count = (t.empty((chunks,), dtype=t.int32, device=self.device) for _ in range(2))
        lays([which.contiguous(), table, their, count], [pairs, chunks, matrices])
        return table, their, count

    def _each_by_matrices(self, held, values, steps, offs, limit: int, laid):
        """A product's sums of each pair against the rows of its matrix, by the maker's kernel for the matrix
        instruction and the product's kind of run, whatever its size. ``laid``: the pairs as ``_laid`` gives them."""
        t, packed = self.t, held["runs"]
        started, of, _ = self.each_by_matrices[int(packed["kind"])]
        read = EACH_BY_MATRICES[int(packed["kind"])][2](packed, values, steps, offs)
        pairs, rows = values.shape[0], held["rows"]
        table, their, count = laid
        if limit not in self._tops:
            self._tops[limit] = t.tensor([limit], dtype=t.int64, device=self.device)
        top = self._tops[limit]
        out = t.empty((pairs, rows), dtype=t.int64, device=self.device)
        started([*read, table, their, count, held.get("b", top), held["by"], top, out],
                [table.shape[0], rows, packed["block.scale"].shape[1], int("b" in held)], matrix_blocks(table.shape[0] * of.positions, rows, of.rows, of.positions))
        return out

    def differing_layings(self, kind: int | None = None, seed: int = 1225):
        """None where the laying kernel made with the kernel for ``kind`` (None: each there is) lays pairs of any
        choices (``LAID_CHECKED_WITH``) as the library's steps lay them, place for place; or how many numbers of
        its tables differ, and of how many."""
        t, made = self.t, self.t.Generator().manual_seed(seed)
        differing = numbers = 0
        for of_kind in sorted(self.each_by_matrices) if kind is None else (kind,):
            places = self.each_by_matrices[of_kind][1].positions
            for matrices, pairs in LAID_CHECKED_WITH:
                which = t.randint(0, matrices, (pairs,), generator=made, dtype=t.int64)
                which[t.randperm(pairs, generator=made)[:pairs // 3]] = matrices // 2  # (one matrix with a third of the pairs: chunks that are full)
                which = which.to(self.device)
                for mine, theirs in zip(self._laid(of_kind, which, matrices), laid_by_steps(t, which, matrices, places)):
                    differing += int((mine != theirs).sum()) if mine.shape == theirs.shape else theirs.numel()
                    numbers += theirs.numel()
        return (differing, numbers) if differing else None

    def differing_each_by_matrices(self, kind: int | None = None, seed: int = 1225):
        """None where the kernel for ``kind`` (None: each there is) that sums each position against a matrix of
        its own gives ``own``'s sums for matrices and pairs of any numbers (``EACH_CHECKED_WITH``), with and
        without a bias, with and without a limit (``EACH_CHECKED_LIMITS``); or how many of its sums differ, and of
        how many."""
        t, made = self.t, self.t.Generator().manual_seed(seed)
        there = lambda tensor: tensor.to(self.device)  # noqa: E731
        differing = sums = 0
        for of_kind in sorted(self.each_by_matrices) if kind is None else (kind,):
            for matrices, rows, blocks, pairs in EACH_CHECKED_WITH:
                packed, *given, which = EACH_BY_MATRICES[of_kind][1](t, made, matrices, rows, blocks, pairs)
                held = {"runs": {name: there(what) if t.is_tensor(what) else what for name, what in packed.items()}, "rows": rows,
                        "by": there(t.randint(-3, 24, (matrices * rows,), generator=made, dtype=t.int64) * int((matrices, rows, blocks, pairs) != EACH_CHECKED_WITH[0]))}
                given, which = [there(each) for each in given], there(which)
                for biased in (False, True):
                    if biased:
                        held["b"] = there(t.randint(-(1 << 30), 1 << 30, (matrices * rows,), generator=made, dtype=t.int64))
                    for limit in EACH_CHECKED_LIMITS:
                        mine = self._each_by_matrices(held, *given, limit, self._laid(of_kind, which, matrices))
                        differing += int((mine != self.own.runs_ended(held, *given, limit, which)).sum())
                sums += 2 * len(EACH_CHECKED_LIMITS) * rows * pairs
        return (differing, sums) if differing else None

    def runs_ended(self, held, values, steps, offs, limit: int, which=None):
        """As ``card_own.OwnKernels.runs_ended``."""
        positions = values.shape[0]
        if which is not None:
            # (the kernels read ``which`` as so many numbers of 64 bits, and one too short or narrower is read past its end)
            if which.dim() != 1 or which.shape[0] != positions or which.dtype != self.t.int64:
                raise ValueError(f"each position's matrix is to be one number of 64 bits for each of the {positions}: given {tuple(which.shape)} of {which.dtype}")
            packed = held["runs"]
            kind, of = int(packed["kind"]), self.each_by_matrices.get(int(packed["kind"]))
            if of is not None and held["rows"] >= of[1].from_rows and positions >= of[1].from_positions:
                laid = self._laid(kind, which, packed["small"].shape[0] // held["rows"])
                if laid is not None:
                    self.went["each by matrices"] += 1
                    return self._each_by_matrices(held, values, steps, offs, limit, laid)
        if which is not None or positions < self.from_:
            return self.own.runs_ended(held, values, steps, offs, limit, which)
        t, packed = self.t, held["runs"]
        rows = packed["small"].shape[0]
        of = self.by_matrices.get(int(packed["kind"]))
        if of is not None and rows >= of[1].from_rows and positions >= of[1].from_positions:
            self.went["by matrices"] += 1
            return self._by_matrices(held, values, steps, limit)
        self.went["several at once"] += 1
        if limit not in self._tops:
            self._tops[limit] = t.tensor([limit], dtype=t.int64, device=self.device)
        out = t.empty((positions, rows), dtype=t.int64, device=self.device)
        nothing = self._tops[limit]  # (what a kind has not is not read)
        size = size_for(positions, self.at_once.get(int(packed["kind"]), SIZES[-1]) if self.most is None else self.most)
        if int(packed["kind"]) in self.of_their_own:
            tensors, numbers, lanes = OF_THEIR_OWN[int(packed["kind"])][2](packed, held, values, steps, nothing, self._tops[limit], out, positions, rows)
            self.of_their_own[int(packed["kind"])](size, tensors, numbers, blocks_for(positions, rows, size, lanes))
            return out
        self.started(size, [packed["small"], packed.get("run.scale", nothing), packed.get("run.less", nothing), packed["block.scale"], packed.get("block.less", nothing),
                            values, steps, offs, held.get("b", nothing), held["by"], self._tops[limit], out],
                     [packed["kind"], positions, rows, packed["block.scale"].shape[1], int("b" in held)], blocks_for(positions, rows, size))
        return out
