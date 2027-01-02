"""AMD's cards: the kernels written for their matrix instruction, and their runtime as a PyTorch built for ROCm gives it."""

from __future__ import annotations

import os
import time

from .base import ByMatrices
from .texts import SIX_BITS_AS_BYTES, THREE_BITS_AS_BYTES
from .through_cuda import ThroughCuda

# Sums of whole bytes by the matrix instruction of AMD's cards that have it for bytes (an RX 9060 XT's kind): what
# ``card_several`` asks of ``bytes_by_matrices``. A group of 32 threads takes 16 rows against 16 positions, a run of
# 32 columns in two halves of 16, each half one instruction. With m = thread % 16 and h = thread / 16 of the group,
# a thread hands the instruction row m's weights of the half's columns 8h..8h+7 and position m's values of the same
# columns (two words each, a byte a column, the lowest first), and is handed back position m's sums against rows
# 8h..8h+7. No page of AMD's or LLVM's says so: an RX 9060 XT was asked (one byte of each matrix at 1 and the rest
# nothing, for every pair, 2026-12-23), and what it said was held to NumPy's products of any bytes. A card that
# lays them out otherwise gives other sums than the kernel a position at a time: ``card_several`` asks both for one
# product when the kernel is made, and where they differ the sums do not go this way.
# The sums are those of ``card_several.BYTES``: a run's sum of 32 bits times the position's step in 32 bits, times
# the row's scale of the run in 64, a row's runs added in 64 in any order.
AMD_BYTES_BY_MATRICES = r"""
#ifndef MATRICES_OF_BYTES
#error "this card's kind has no instruction for a product of matrices of bytes that this kernel is written for"
#endif
extern "C" __global__ void bytes_by_matrices(const int* small, const int* block_scale, const int* values, const whole* steps, const whole* bias, const whole* by,
                                             const whole* top, whole* out, int positions, int rows, int blocks, int biased) {
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x, group = thread >> 5;
    const int m = (int)(thread & 15), h = (int)(thread >> 4 & 1);
    const long long across = ((long long)rows + 15) / 16;  /* groups to a stretch of 16 positions */
    const bool there = group < across * (((long long)positions + 15) / 16);
    const long long row0 = there ? group % across * 16 : 0, from = there ? group / across * 16 : 0, words = (long long)blocks * 8;
    /* past the last row or position: the last again, and not written */
    const long long mine = row0 + m < rows ? row0 + m : rows - 1, at = from + m < positions ? from + m : positions - 1;
    const int* w = small + mine * words + 2 * h;
    const int* x = values + at * words + 2 * h;
    const whole* step = steps + at * blocks;
    const int* scale[8];
    whole total[8];
    for (int i = 0; i < 8; i++) {
        const long long row = row0 + 8 * h + i;
        scale[i] = block_scale + (row < rows ? row : rows - 1) * blocks;
        total[i] = 0;
    }
    for (int run = 0; run < (there ? blocks : 0); run++) {
        words_8 sums = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int half = 0; half < 2; half++) {
            const long long at_half = (long long)run * 8 + half * 4;  /* (a half run's first word: not reckoned in 32 bits) */
            const words_2 a = {w[at_half], w[at_half + 1]}, b = {x[at_half], x[at_half + 1]};
            sums = MATRICES_OF_BYTES(a, b, sums);
        }
        const int by_step = (int)step[run];
        for (int i = 0; i < 8; i++) total[i] += (whole)(sums[i] * by_step) * scale[i][run];
    }
    for (int i = 0; i < 8; i++) {
        const long long row = row0 + 8 * h + i;
        if (there && row < rows && from + m < positions) out[(from + m) * rows + row] = rounds::summed(total[i], biased ? bias[row] : 0, by[row], top[0]);
    }
}
"""

# Sums against six-bit weights by the same instruction, which takes 16 columns as it is: what ``card_several`` asks
# of ``sixes_by_matrices``. A thread hands in row m's weights of a stretch's columns 8h..8h+7 (made bytes in the
# kernel, ``SIX_BITS_AS_BYTES``) and position m's values of the same, and is handed position m's sums against rows
# 8h..8h+7, as above. The sums are those of ``card_several.SIXES``, as NVIDIA's kernel for them says of its own.
AMD_SIXES_BY_MATRICES = SIX_BITS_AS_BYTES + r"""
#ifndef MATRICES_OF_BYTES
#error "this card's kind has no instruction for a product of matrices of bytes that this kernel is written for"
#endif
extern "C" __global__ void sixes_by_matrices(const int* small, const signed char* scale, const int* block_scale, const int* values, const whole* steps, const whole* bias,
                                             const whole* by, const whole* top, whole* out, int positions, int rows, int blocks, int biased) {
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x, group = thread >> 5;
    const int m = (int)(thread & 15), h = (int)(thread >> 4 & 1);
    const long long across = ((long long)rows + 15) / 16;  /* groups to a stretch of 16 positions */
    const bool there = group < across * (((long long)positions + 15) / 16);
    const long long row0 = there ? group % across * 16 : 0, from = there ? group / across * 16 : 0;
    /* past the last row or position: the last again, and not written */
    const long long mine = row0 + m < rows ? row0 + m : rows - 1, at = from + m < positions ? from + m : positions - 1;
    const int* x = values + at * blocks * 64;
    const whole* step = steps + at * blocks * 8;
    long long theirs[8];  /* the rows whose sums it is handed */
    whole total[8];
    for (int i = 0; i < 8; i++) {
        const long long row = row0 + 8 * h + i;
        theirs[i] = (row < rows ? row : rows - 1) * blocks;
        total[i] = 0;
    }
    for (int b = 0; b < (there ? blocks : 0); b++) {
        const int* w = small + (mine * blocks + b) * 48;
        whole inner[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int r = 0; r < 8; r++) {  /* a run of 32 columns: two stretches, one step */
            int sums[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int u = 0; u < 2; u++) {
                const int q = 4 * u + 2 * h;
                const long long word = (long long)b * 64 + r * 8 + q;
                const words_2 a = {SIX_BITS_AS_BYTES(w, r, q), SIX_BITS_AS_BYTES(w, r, q + 1)}, v = {x[word], x[word + 1]};
                words_8 d = {0, 0, 0, 0, 0, 0, 0, 0};
                d = MATRICES_OF_BYTES(a, v, d);
                for (int i = 0; i < 8; i++) sums[i] += d[i] * (int)scale[(theirs[i] + b) * 16 + 2 * r + u];
            }
            const whole by_step = step[(long long)b * 8 + r];
            for (int i = 0; i < 8; i++) inner[i] += sums[i] * by_step;
        }
        for (int i = 0; i < 8; i++) total[i] += inner[i] * block_scale[theirs[i] + b];
    }
    for (int i = 0; i < 8; i++) {
        const long long row = row0 + 8 * h + i;
        if (there && row < rows && from + m < positions) out[(from + m) * rows + row] = rounds::summed(total[i], biased ? bias[row] : 0, by[row], top[0]);
    }
}
"""

# Each position's sums against the rows of one matrix among several of three-bit weights (a layer's experts) by the
# same instruction: what ``card_several`` asks of ``threes_each_by_matrices``, the pairs laid in chunks by matrix as
# ``NVIDIA_THREES_EACH_BY_MATRICES`` says. A group of 32 threads takes 16 of the matrix's rows against a chunk of
# ``16 * AMD_THREES_EACH_GROUPS`` places: thread (m, h) hands in row m's weights of a stretch's columns 8h..8h+7,
# made bytes once for all the chunk's pairs, and with each 16 of the chunk's pairs in turn pair m's values of the
# same, and is handed pair m's sums against rows 8h..8h+7 (as ``AMD_SIXES_BY_MATRICES`` says of the instruction). A
# chunk's count of pairs is one number for the 32, so all of them give the instruction together or not at all; a
# place with no pair among 16 that hold one takes the 16's first pair again and is not written.
# The loops over a chunk's 16s are of the chunk's whole length and pass over what is not there, as NVIDIA's are:
# loops as long as the 16s that hold a pair were not timed on these cards.
# The sums are those of ``card_own``'s kernel for three bits, as NVIDIA's kernel says of its own: a stretch's sum
# times its scale and a run's two times the pair's step in 32 bits, a super-block's runs and the super-blocks in 64.
AMD_THREES_EACH_GROUPS = 2
AMD_THREES_EACH_BY_MATRICES = THREE_BITS_AS_BYTES + f"#define GROUPS {AMD_THREES_EACH_GROUPS}\n" + r"""
#ifndef MATRICES_OF_BYTES
#error "this card's kind has no instruction for a product of matrices of bytes that this kernel is written for"
#endif
extern "C" __global__ void threes_each_by_matrices(const int* small, const signed char* scale, const int* block_scale, const int* values, const whole* steps, const int* table,
                                                   const int* of, const int* count, const whole* bias, const whole* by, const whole* top, whole* out,
                                                   int chunks, int rows, int blocks, int biased) {
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x, group = thread >> 5;
    const int m = (int)(thread & 15), h = (int)(thread >> 4 & 1);
    const long long across = ((long long)rows + 15) / 16;  /* groups of threads to a chunk */
    const bool there = group < across * chunks;
    const long long chunk = there ? group / across : 0, row0 = there ? group % across * 16 : 0;
    const int pairs = there ? count[chunk] : 0, used = (pairs + 15) / 16;  /* the same numbers for all 32: the chunk's 16s that hold a pair */
    const long long first_row = (pairs ? (long long)of[chunk] : 0) * rows;  /* the matrix's first row among all */
    const long long words = (long long)blocks * 64, each = (long long)blocks * 8;  /* of a pair: words of values, runs of them */
    /* past the matrix's last row: the last again, and not written */
    const long long mine = first_row + (row0 + m < rows ? row0 + m : rows - 1);  /* the row whose weights it hands in */
    long long theirs[8];  /* the rows whose sums it is handed, among all */
    for (int i = 0; i < 8; i++) {
        const long long row = row0 + 8 * h + i;
        theirs[i] = first_row + (row < rows ? row : rows - 1);
    }
    const int* places = table + chunk * (16 * GROUPS);
    const int* x[GROUPS];
    const whole* step[GROUPS];
    int pair_of[GROUPS];
    for (int n = 0; n < GROUPS; n++) if (n < used) {  /* a place with no pair: the 16's first pair again (there is one), and not written */
        const int first = places[16 * n];
        pair_of[n] = places[16 * n + m];
        const long long at = pair_of[n] < 0 ? first : pair_of[n];
        x[n] = values + at * words;
        step[n] = steps + at * each;
    }
    whole total[8 * GROUPS];
    for (int i = 0; i < 8 * GROUPS; i++) total[i] = 0;
    for (int b = 0; b < (used ? blocks : 0); b++) {
        const int* w = small + (mine * blocks + b) * 24;
        whole inner[8 * GROUPS];
        for (int i = 0; i < 8 * GROUPS; i++) inner[i] = 0;
        for (int r = 0; r < 8; r++) {  /* a run of 32 columns: two stretches, one step */
            int sums[8 * GROUPS];
            for (int i = 0; i < 8 * GROUPS; i++) sums[i] = 0;
            for (int u = 0; u < 2; u++) {
                const int q = 4 * u + 2 * h;
                const long long word = (long long)b * 64 + r * 8 + q;
                const words_2 a = {THREE_BITS_AS_BYTES(w, r, q), THREE_BITS_AS_BYTES(w, r, q + 1)};  /* once for all the chunk's pairs */
                int of_rows[8];
                for (int i = 0; i < 8; i++) of_rows[i] = scale[(theirs[i] * blocks + b) * 16 + 2 * r + u];
                for (int n = 0; n < GROUPS; n++) if (n < used) {
                    const words_2 v = {x[n][word], x[n][word + 1]};
                    words_8 d = {0, 0, 0, 0, 0, 0, 0, 0};
                    d = MATRICES_OF_BYTES(a, v, d);
                    for (int i = 0; i < 8; i++) sums[8 * n + i] += d[i] * of_rows[i];
                }
            }
            for (int n = 0; n < GROUPS; n++) if (n < used) {
                const int by_step = (int)step[n][(long long)b * 8 + r];
                for (int i = 0; i < 8; i++) inner[8 * n + i] += sums[8 * n + i] * by_step;
            }
        }
        for (int i = 0; i < 8; i++) {
            const whole of_block = block_scale[theirs[i] * blocks + b];
            for (int n = 0; n < GROUPS; n++) if (n < used) total[8 * n + i] += inner[8 * n + i] * of_block;
        }
    }
    for (int n = 0; n < GROUPS; n++) if (n < used)
        for (int i = 0; i < 8; i++) {
            const long long row = row0 + 8 * h + i, pair = pair_of[n];
            if (row < rows && pair >= 0) out[pair * rows + row] = rounds::summed(total[8 * n + i], biased ? bias[first_row + row] : 0, by[first_row + row], top[0]);
        }
}
#undef GROUPS
"""

# The same of a layer's experts whose weights are four bits or five (``card_own``'s kinds 0 and 1), which went a
# pair at a time: what ``card_several`` asks of ``fours_each_by_matrices`` and ``fives_each_by_matrices``, the pairs
# laid in chunks by matrix as for three bits, a group of 32 threads and what each hands in and is handed the same.
# The weights are whole numbers from nothing up (to 15, or 31 with the fifth bit), which the instruction takes as
# bytes as they are; a run of 32 columns has one scale, so its two 16s of columns are summed by the instruction
# one after the other into the same eight numbers: the instruction is handed its own sums back, as it is in
# ``AMD_BYTES_BY_MATRICES`` (here one such eight to each 16 of the chunk's pairs). A run's sum is 32 * 31 * 127 at
# most, times its scale (128 at most) under 2^24, which 32 bits hold; the product with the pair's step is made in
# 64 bits, as the kernel for a pair at a time makes it (32 would hold four-bit weights with a step of 259, not
# five-bit ones). What the weights are less by (a run's offset times the super-block's) is the same whatever the
# weights: for each of its eight rows and each of the chunk's pairs a thread adds up the row's eight offsets
# against the pair's eight (each run's step times the sum of its values) in 64 bits, as that kernel does.
# A thread here adds up a super-block's eight runs before it multiplies by the super-block's scale, where a thread
# of that kernel adds up two: the same terms in other partial sums. Each of those is within 64 bits for a matrix
# the engine holds: one is refused as it is opened where a row's terms, every one taken by its size with values
# of 127 times 259, do not come to less than 2^63 together (``runs.refuse_past_limits``, ``refuse_without_room``).
# So the sums are that kernel's for the steps values narrowed from 16 bits have, and for larger ones as far as a
# row's terms taken so still fit: not for any step whatever.
AMD_FEWS_EACH_GROUPS = 2
_AMD_FEWS_EACH_BY_MATRICES = f"#define GROUPS {AMD_FEWS_EACH_GROUPS}\n" + r"""
#ifndef MATRICES_OF_BYTES
#error "this card's kind has no instruction for a product of matrices of bytes that this kernel is written for"
#endif
extern "C" __global__ void NAMED(const int* small, const signed char* scale, const short* less, const int* block_scale, const int* block_less, const int* values,
                                 const whole* steps, const whole* offs, const int* table, const int* of, const int* count, const whole* bias, const whole* by,
                                 const whole* top, whole* out, int chunks, int rows, int blocks, int biased) {
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x, group = thread >> 5;
    const int m = (int)(thread & 15), h = (int)(thread >> 4 & 1);
    const long long across = ((long long)rows + 15) / 16;  /* groups of threads to a chunk */
    const bool there = group < across * chunks;
    const long long chunk = there ? group / across : 0, row0 = there ? group % across * 16 : 0;
    const int pairs = there ? count[chunk] : 0, used = (pairs + 15) / 16;  /* the same numbers for all 32: the chunk's 16s that hold a pair */
    const long long first_row = (pairs ? (long long)of[chunk] : 0) * rows;  /* the matrix's first row among all */
    const long long words = (long long)blocks * 64, each = (long long)blocks * 8;  /* of a pair: words of values, runs of them */
    /* past the matrix's last row: the last again, and not written */
    const long long mine = first_row + (row0 + m < rows ? row0 + m : rows - 1);  /* the row whose weights it hands in */
    long long theirs[8];  /* the rows whose sums it is handed, among all */
    for (int i = 0; i < 8; i++) {
        const long long row = row0 + 8 * h + i;
        theirs[i] = first_row + (row < rows ? row : rows - 1);
    }
    const int* places = table + chunk * (16 * GROUPS);
    const int* x[GROUPS];
    const whole* step[GROUPS];
    const whole* off[GROUPS];
    int pair_of[GROUPS];
    for (int n = 0; n < GROUPS; n++) if (n < used) {  /* a place with no pair: the 16's first pair again (there is one), and not written */
        const int first = places[16 * n];
        pair_of[n] = places[16 * n + m];
        const long long at = pair_of[n] < 0 ? first : pair_of[n];
        x[n] = values + at * words;
        step[n] = steps + at * each;
        off[n] = offs + at * each;
    }
    whole total[8 * GROUPS];
    for (int i = 0; i < 8 * GROUPS; i++) total[i] = 0;
    for (int b = 0; b < (used ? blocks : 0); b++) {
        /* a row's super-block: where there is a fifth bit, 32 bytes of them first (bit j of byte i: number i of run j);
           then the p-th 32 bytes hold runs 2p (low halves) and 2p + 1 (high halves) */
        const int* w = small + (mine * blocks + b) * (32 + 8 * FIFTH) + 8 * FIFTH;
        whole inner[8 * GROUPS];
        for (int i = 0; i < 8 * GROUPS; i++) inner[i] = 0;
        for (int j = 0; j < 8; j++) {  /* a run of 32 columns: one scale, one step */
            const words_8 none = {0, 0, 0, 0, 0, 0, 0, 0};
            words_8 d[GROUPS];
            for (int n = 0; n < GROUPS; n++) d[n] = none;
            for (int u = 0; u < 2; u++) {  /* its two 16s of columns, into the same sums */
                const int q = 4 * u + 2 * h;
                const long long word = (long long)b * 64 + j * 8 + q;
                unsigned first = ((unsigned)w[8 * (j / 2) + q] >> (4 * (j & 1))) & 0x0f0f0f0fu, second = ((unsigned)w[8 * (j / 2) + q + 1] >> (4 * (j & 1))) & 0x0f0f0f0fu;
                if (FIFTH) {
                    first |= (((unsigned)w[q - 8] >> j) & 0x01010101u) << 4;
                    second |= (((unsigned)w[q - 7] >> j) & 0x01010101u) << 4;
                }
                const words_2 a = {(int)first, (int)second};  /* once for all the chunk's pairs */
                for (int n = 0; n < GROUPS; n++) if (n < used) {
                    const words_2 v = {x[n][word], x[n][word + 1]};
                    d[n] = MATRICES_OF_BYTES(a, v, d[n]);
                }
            }
            int of_rows[8];
            for (int i = 0; i < 8; i++) of_rows[i] = scale[(theirs[i] * blocks + b) * 8 + j];
            for (int n = 0; n < GROUPS; n++) if (n < used) {
                const whole by_step = step[n][(long long)b * 8 + j];
                for (int i = 0; i < 8; i++) inner[8 * n + i] += (whole)(d[n][i] * of_rows[i]) * by_step;
            }
        }
        for (int i = 0; i < 8; i++) {
            const long long at = theirs[i] * blocks + b;
            const whole of_block = block_scale[at], less_block = block_less[at];
            for (int n = 0; n < GROUPS; n++) if (n < used) {
                whole taken = 0;
                for (int j = 0; j < 8; j++) taken += (whole)less[at * 8 + j] * off[n][(long long)b * 8 + j];
                total[8 * n + i] += inner[8 * n + i] * of_block - less_block * taken;
            }
        }
    }
    for (int n = 0; n < GROUPS; n++) if (n < used)
        for (int i = 0; i < 8; i++) {
            const long long row = row0 + 8 * h + i, pair = pair_of[n];
            if (row < rows && pair >= 0) out[pair * rows + row] = rounds::summed(total[8 * n + i], biased ? bias[first_row + row] : 0, by[first_row + row], top[0]);
        }
}
#undef GROUPS
"""
AMD_FOURS_EACH_BY_MATRICES = "#define FIFTH 0\n" + _AMD_FEWS_EACH_BY_MATRICES.replace("NAMED", "fours_each_by_matrices") + "#undef FIFTH\n"
AMD_FIVES_EACH_BY_MATRICES = "#define FIFTH 1\n" + _AMD_FEWS_EACH_BY_MATRICES.replace("NAMED", "fives_each_by_matrices") + "#undef FIFTH\n"


class Amd(ThroughCuda):
    """AMD's cards, by ``torch.cuda`` of a PyTorch built for ROCm: recorded as HIP graphs, kernels made by the
    jiterator and compiled by hiprtc (as that PyTorch does it), and hipBLASLt's product of bytes on the kinds of
    card it was checked on (on the others the sums over several positions go by floating point: the same sums)."""

    name = "amd"
    room_by_length = False  # (a card filled so had 3 GiB less than was reckoned, 2026-12-23: why is not known)
    ROUNDED_BY = "HIPBLASLT_ALLOW_TF32"  # (on the cards that have it)
    positions_at_once = {3: 4}  # whole bytes: an RX 9060 XT, 30 layers of a 35B mixture, 2026-12-22 (a text of 242 tokens read in 2.22 s; at 2 in 2.26, at 8 in 2.49)
    # Whole bytes by the kernel of their own: the same card, 26 layers of that mixture on it and 14 on the processor,
    # 2026-12-24, three rounds in turn with the same scores and the same tokens written: 4,096 tokens read at 180 to
    # 184 a second where the kernel for every kind gave 159 to 162, and 242 at 197 to 201 where it gave 170 to 172
    # (the card's part of the longer reading 11.0 to 11.4 s where it was 14.1 to 14.6); a token written in 54 ms
    # either way. 4 positions at once stay the fastest (8, three rounds on 2026-12-23: 172 to 173 where 4 gave 175).
    # Six-bit runs by theirs as well, three rounds beside this: 242 tokens read in 1.195 to 1.206 s where it was 1.207
    # to 1.221 (faster in every reading, by under one part in a hundred), and 4,096 in 22.1 to 22.6 s either way.
    # A gain that small is left: they stay with the kernel for every kind here.
    kinds_of_their_own = frozenset({3})
    # Whole bytes over many positions by the matrix instruction. One product by itself, on the same card (2026-12-23,
    # three times, against the kernel above at 4, 8 and 16 positions at once): 2,048 rows of 2,048 columns against 512
    # positions 2.4 to 2.9 times as fast, 256 such rows 1.4 to 1.6 times, 2,048 rows against 16 positions no faster
    # (0.94 to 1.05), 48 rows of 96 columns slower. A pass hands a product 256 positions at the most, so that was
    # timed too (2026-12-24, three rounds of 20, 2,048 columns, while other programs had the machine's processor, so
    # these say which way it goes and no more): against 256 positions 4,096 and 2,048 rows 2.1 to 2.4 times as fast,
    # 512 rows 1.6 to 2.2, 8,192 rows 1.3 to 1.4, 256 rows 1.35 to 1.5, 32 rows and 4 the same (0.93 to 1.02);
    # against 64 positions 8,192 rows were slower (0.82 to 0.88). The two numbers it goes from are the least seen to
    # gain. Reading 4,096 tokens with a model of experts, 20 of its layers on the card, those layers took a tenth
    # less with it (three reads against three, the same day and machine): no more than that is known of a whole
    # pass, so the sums do not go this way unless that is asked (``kinds_by_matrices``).
    # Six-bit weights, one product by itself on the same card (2026-12-24, one round of 10 while other programs had
    # the machine, against the kernel six bits have of their own; the same numbers in every shape): 2,048 and 4,096
    # rows of 2,048 columns against 256 to 2,048 positions 3.1 to 4.3 times as fast, against 64 positions 2.3 to
    # 3.6, against 16 positions 1.4 to 2. Fewer rows than 2,048 were not timed, and no pass of a model with it.
    by_matrices = {3: ByMatrices(AMD_BYTES_BY_MATRICES, rows=16, positions=16, from_rows=256, from_positions=256),
                   2: ByMatrices(AMD_SIXES_BY_MATRICES, rows=16, positions=16, from_rows=2048, from_positions=64)}
    # A layer's experts of three-bit weights, each position against the experts it chose (NVIDIA's kernel for them
    # is of an instruction these cards do not have: this is theirs). Its text, but for its name and with the pairs
    # laid by a kernel of the same table, went beside the engine on an RX 9060 XT (2026-12-25, 30 layers of a 35B
    # mixture on the card, 4,096 tokens read, three starts): the scores were those of the kernel for a position at
    # a time, and the card's part of a read took 7.57 s where that took 8.69; but wider kernels for the other
    # kinds, also tried, ran with it, and what this one gains by itself was not separated. It goes from the rows
    # and pairs it went with there (512 rows; a pass of 256 positions is 2,048 pairs); fewer were not timed. By
    # the engine this text has not been made on a card: the sums do not go this way unless asked.
    # The same for experts of four-bit and five-bit weights (kinds 0 and 1), which went a pair at a time: in a traced
    # read of that mixture (2026-12-26, 20 layers on the card) those were 83 of 963 launches of the experts' sums and
    # 0.289 s of the card's 5.33. These two texts have been set against the kernel for a pair at a time on a
    # processor only (what stands in for the instruction there): on no card yet, and how long they take is not known.
    # A layer's kept matrices held by their threads through a pass, on an RX 9060 XT (2026-12-26, 30 layers of a 35B
    # mixture on the card, 4,096 tokens read, three starts of three reads each): the scores were those of the
    # kernel that reads a matrix where it lies, and the card's part of a read took 7.527 s where that took 7.673
    # (each start within 0.005 s of the others). Only that model's shape was timed; NVIDIA's cards were not.
    kept_held = frozenset({(32, 128, 128)})
    each_by_matrices = {4: ByMatrices(AMD_THREES_EACH_BY_MATRICES, rows=16, positions=16 * AMD_THREES_EACH_GROUPS, from_rows=512, from_positions=2048),
                        0: ByMatrices(AMD_FOURS_EACH_BY_MATRICES, rows=16, positions=16 * AMD_FEWS_EACH_GROUPS, from_rows=512, from_positions=2048),
                        1: ByMatrices(AMD_FIVES_EACH_BY_MATRICES, rows=16, positions=16 * AMD_FEWS_EACH_GROUPS, from_rows=512, from_positions=2048)}

    LATE, WITHIN = 0.05, 64 << 20  # seconds between readings of a count that may be late, and bytes two counts may differ by for no reason

    def __init__(self, t, counted=None, pause=time.sleep, kept_back: bool = False) -> None:
        super().__init__(t)
        self.counted, self.pause = memory_the_kernel_counts if counted is None else counted, pause
        self.kept_back = kept_back  # whether HIP was told to keep some of the free memory out of what it says
        self.over: dict = {}  # device -> bytes HIP counted as used, when last asked, that the kernel does not

    def memory(self, device):
        """HIP's figures, with what it only says is used counted as free. For each pass recorded and each kernel
        compiled HIP counts 2 MiB more as used and was not seen to take them off again, though the card has them to give
        (ROCm 10.2, an RX 9060 XT: each made many times over by itself, and the memory then taken): by its word alone a
        card that goes on recording comes to turn every job away. The driver's source says why
        (``amdgpu_amdkfd_gpuvm.c``): the free memory it reports to HIP has every piece taken rounded up to 2 MiB, while
        whether a piece is given turns on what they really take. So what is given is what the Linux kernel's count
        leaves, where that is more.

        Only what the two say now is used, never what they said before: a difference that was once greater, kept,
        would be memory promised that is not there. The kernel's count follows what is taken at once but what is given
        back some 75 ms late: where the difference has become less it is read again, a few times, before that is
        believed; read too early it leaves too little, not too much. Where the kernel says nothing, or the count
        does not stand still meanwhile, HIP's figures are given as they are (the lesser of the last two); and so they
        are where HIP was told to keep some memory out of them (``kept_back``)."""
        if self.kept_back:
            return super().memory(device)
        for left in (3, 2, 1, 0):
            free, total = super().memory(device)
            counted = self.counted(self.t.cuda.get_device_properties(device))
            if counted is None:
                return free, total
            after = super().memory(device)[0]
            still = after == free  # (nothing came or went between the two)
            over = max(0, total - free - counted) if still else 0
            if not left or (still and over >= self.over.get(device, 0) - self.WITHIN):
                break
            self.pause(self.LATE)
        self.over[device] = over
        return min(min(free, after) + over, total), total

    def new_recording(self):
        # A model keeps several recorded passes on one stream, and PyTorch's notes for ROCm say a workspace kept
        # between products must not be used then: each pass would write over the scratch of the others.
        if os.environ.get("TORCH_CUBLAS_WORKSPACE_CACHE", "0") not in ("", "0"):
            raise ValueError("passes are not recorded on this card while its products keep one workspace between them "
                             "(TORCH_CUBLAS_WORKSPACE_CACHE): the passes recorded on one stream would share it")
        return super().new_recording()

    def recording_into(self, recording):
        # PyTorch's notes for ROCm: the library of products is to be asked for on a thread before that thread
        # records, since making it takes memory of the card's, which a stream that is recording refuses.
        self.t.cuda.current_blas_handle()
        return super().recording_into(recording)

    def byte_products(self, device, checked: bool = True):
        from ..whole.card_bytes import ByteProducts, HipblasLt

        return ByteProducts.tried(self.t, HipblasLt, device, checked)

    def kernel_prelude(self) -> str:
        # HIP's headers (ROCm 10.2) have no word for the product of four pairs of bytes, so the four are written out (the
        # bytes signed, as the kernels mean them; what is handed to it is read four times, and the kernels hand it
        # nothing that changes by being read). Of that the compiler makes the card's one instruction only in places (in
        # ``runs_ended`` 1 of 11), so where the kernels were compared with it the compiler's own word for the
        # instruction stands instead (LLVM's guide to AMD's cards: ``llvm.amdgcn.sudot4``, both signed, not cut off). And where threads of a group hand each other numbers it takes the mask that says "every thread" in
        # 64 bits only, and does not compile with one of 32.
        return ("#define TOGETHER 0xffffffffull\n"
                "#define BYTE_OF(word, at) ((int)(signed char)((int)(word) >> (at)))\n"
                "#define __dp4a(a, b, sum) ((int)(sum) + BYTE_OF(a, 0) * BYTE_OF(b, 0) + BYTE_OF(a, 8) * BYTE_OF(b, 8)"
                " + BYTE_OF(a, 16) * BYTE_OF(b, 16) + BYTE_OF(a, 24) * BYTE_OF(b, 24))\n"
                "#ifdef __gfx1200__\n"
                "#undef __dp4a\n"
                "#define __dp4a(a, b, sum) __builtin_amdgcn_sudot4(true, (int)(a), true, (int)(b), (int)(sum), false)\n"
                # The product of two 16 x 16 matrices of signed bytes added to sums of 32 bits that are not cut off, by a
                # group of 32 threads (the compiler's own word for the card's instruction, as rocWMMA and LLVM's own
                # test call it on these cards). Which bytes a thread holds no page of AMD's says: ``AMD_BYTES_BY_MATRICES``.
                "typedef int words_2 __attribute__((ext_vector_type(2)));\n"
                "typedef int words_8 __attribute__((ext_vector_type(8)));\n"
                "#define MATRICES_OF_BYTES(a, b, sums) __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, sums, false)\n"
                "#endif\n")

    def built_for(self):
        return getattr(self.t.version, "hip", None)


def memory_the_kernel_counts(card, devices: str = "/sys/bus/pci/devices") -> int | None:
    """Bytes of a card's own memory in use by everyone, as Linux's driver for AMD's cards counts them, or None where it
    does not say. ``card``: what PyTorch knows of it, its place on the PCI bus among it."""
    try:
        with open(f"{devices}/{card.pci_domain_id:04x}:{card.pci_bus_id:02x}:{card.pci_device_id:02x}.0/mem_info_vram_used", encoding="ascii") as told:
            return int(told.read())
    except (OSError, ValueError, AttributeError):
        return None
