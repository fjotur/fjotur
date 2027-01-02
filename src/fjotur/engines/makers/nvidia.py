"""NVIDIA's cards: the kernels written for their matrix instruction, and their runtime as ``torch.cuda`` gives it."""

from __future__ import annotations

from .base import ByMatrices
from .texts import SIX_BITS_AS_BYTES, THREE_BITS_AS_BYTES
from .through_cuda import ThroughCuda

# Sums of whole bytes by NVIDIA's matrix instruction for bytes: what ``card_several`` asks of ``bytes_by_matrices``.
# A group of 32 threads takes 16 rows against 8 positions, a run of 32 columns in one instruction (PTX ISA,
# "Multiply-and-Accumulate Instruction: mma": ``mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32``, on cards of
# capability 8.0 and later, sums of 32 bits that wrap). Which elements a thread holds is that manual's "Matrix
# Fragments for mma.m16n8k32": with g = thread / 4 and t = thread % 4 of the group, of the first matrix rows g and
# g + 8, columns 4t..4t+3 and 16+4t..16+4t+3 (a word each, the lowest byte first); of the second, position g, the
# same columns; and the sums of rows g and g + 8 against positions 2t and 2t + 1.
# The sums are those of ``card_several.BYTES``, as AMD's kernel below says of its own.
NVIDIA_BYTES_BY_MATRICES = r"""
#ifndef MATRICES_OF_BYTES_16_BY_8
#define MATRICES_OF_BYTES_16_BY_8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, none) \
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};" \
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(none))
#endif
extern "C" __global__ void bytes_by_matrices(const int* small, const int* block_scale, const int* values, const whole* steps, const whole* bias, const whole* by,
                                             const whole* top, whole* out, int positions, int rows, int blocks, int biased) {
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x, group = thread >> 5;
    const int g = (int)(thread >> 2 & 7), t = (int)(thread & 3);
    const long long across = ((long long)rows + 15) / 16;  /* groups to a stretch of 8 positions */
    const bool there = group < across * (((long long)positions + 7) / 8);
    const long long row0 = there ? group % across * 16 : 0, from = there ? group / across * 8 : 0, words = (long long)blocks * 8;
    /* past the last row or position: the last again, and not written */
    const long long upper = row0 + g < rows ? row0 + g : rows - 1, lower = row0 + g + 8 < rows ? row0 + g + 8 : rows - 1;
    const long long at = from + g < positions ? from + g : positions - 1;
    const long long even = from + 2 * t < positions ? from + 2 * t : positions - 1, odd = from + 2 * t + 1 < positions ? from + 2 * t + 1 : positions - 1;
    const int* w0 = small + upper * words + t;
    const int* w1 = small + lower * words + t;
    const int* x = values + at * words + t;
    const int* scale0 = block_scale + upper * blocks;
    const int* scale1 = block_scale + lower * blocks;
    const whole* step0 = steps + even * blocks;
    const whole* step1 = steps + odd * blocks;
    whole total[4] = {0, 0, 0, 0};
    for (int run = 0; run < (there ? blocks : 0); run++) {
        const long long at_run = (long long)run * 8;  /* (a run's first word: not reckoned in 32 bits) */
        const int a0 = w0[at_run], a1 = w1[at_run], a2 = w0[at_run + 4], a3 = w1[at_run + 4], b0 = x[at_run], b1 = x[at_run + 4], none = 0;
        int d0, d1, d2, d3;
        MATRICES_OF_BYTES_16_BY_8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, none);
        const int by0 = (int)step0[run], by1 = (int)step1[run], s0 = scale0[run], s1 = scale1[run];
        total[0] += (whole)(d0 * by0) * s0; total[1] += (whole)(d1 * by1) * s0;
        total[2] += (whole)(d2 * by0) * s1; total[3] += (whole)(d3 * by1) * s1;
    }
    for (int i = 0; i < 4; i++) {
        const long long row = row0 + g + (i / 2) * 8, position = from + 2 * t + (i & 1);
        if (there && row < rows && position < positions) out[position * rows + row] = rounds::summed(total[i], biased ? bias[row] : 0, by[row], top[0]);
    }
}
"""

# Sums against six-bit weights by NVIDIA's matrix instruction for bytes: what ``card_several`` asks of
# ``sixes_by_matrices``. A scale of such weights is for a stretch of 16 columns, so an instruction takes 16 columns
# and not 32 (PTX ISA, "Multiply-and-Accumulate Instruction: mma": ``mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32``,
# and "Matrix Fragments for mma.m16n8k16 with integer type": with g = thread / 4 and t = thread % 4 of the group, of
# the first matrix rows g and g + 8, columns 4t..4t+3 (a word each, the lowest byte first); of the second, position
# g, the same columns; and the sums of rows g and g + 8 against positions 2t and 2t + 1). The weights are made bytes
# in the kernel: unpacked beforehand they were no faster on an RTX 4070 Ti, and take a third more of the card.
# A group of 32 threads takes its 16 rows against ``NVIDIA_SIXES_GROUPS`` groups of 8 positions: a stretch's weights
# are unpacked and its rows' scales read once, and the instruction is given for each group of positions. One product
# by itself on an RTX 4070 Ti (2026-12-25, three starts, 20 products one behind another, against the kernel as it
# was: one group of positions, the step multiplied in 64 bits; the same numbers in every shape): 4,096 rows of 2,048
# columns against 256 positions, two groups 1.95 to 1.96 times as fast and four 2.49 to 2.50; 2,048 rows, 1.85 to
# 1.86 and 2.20 to 2.22; four groups against 1,024 positions 2.7 to 2.8, against 2,048 positions 2.7, against 64
# positions 2.1. More than four were not tried. Why it gains is not measured: that unpacking is most of the time
# with one group is what the numbers suggest, no more.
# The loops over the groups are of a length the compiler knows.
# The sums are those of ``card_several.SIXES``: a stretch's sum (16 x 32 x 127 at most) times its scale, the two
# stretches of a run of 32 columns added (32 bits hold that: 2 x 16 x 32 x 127 x 128), made 64 bits and then
# multiplied by the position's step, which is read as 32 bits (a step is 259 at most; the product is right for any
# step 32 bits hold; with the step multiplied as 64 bits four groups were 2.31 to 2.32 times as fast in the first
# shape above, not 2.49 to 2.50), then by the row's scale of the super-block in 64 bits, added in 64 in any order.
NVIDIA_SIXES_GROUPS = 4
NVIDIA_SIXES_BY_MATRICES = SIX_BITS_AS_BYTES + f"#define GROUPS {NVIDIA_SIXES_GROUPS}\n" + r"""
#ifndef MATRICES_OF_BYTES_16_BY_8_OF_16
#define MATRICES_OF_BYTES_16_BY_8_OF_16(d0, d1, d2, d3, a0, a1, b0, none) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};" \
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a0), "r"(a1), "r"(b0), "r"(none))
#endif
extern "C" __global__ void sixes_by_matrices(const int* small, const signed char* scale, const int* block_scale, const int* values, const whole* steps, const whole* bias,
                                             const whole* by, const whole* top, whole* out, int positions, int rows, int blocks, int biased) {
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x, group = thread >> 5;
    const int g = (int)(thread >> 2 & 7), t = (int)(thread & 3);
    const long long across = ((long long)rows + 15) / 16, wide = 8 * GROUPS;  /* groups of threads to a stretch of positions; positions to a group of threads */
    const bool there = group < across * (((long long)positions + wide - 1) / wide);
    const long long row0 = there ? group % across * 16 : 0, from = there ? group / across * wide : 0;
    const long long words = (long long)blocks * 64, each = (long long)blocks * 8;  /* of a position: words of values, runs of them */
    /* past the last row or position: the last again, and not written */
    const long long upper = row0 + g < rows ? row0 + g : rows - 1, lower = row0 + g + 8 < rows ? row0 + g + 8 : rows - 1;
    const int* x[GROUPS];
    const whole* step0[GROUPS];
    const whole* step1[GROUPS];
    for (int n = 0; n < GROUPS; n++) {
        const long long first = from + 8 * n;
        const long long at = first + g < positions ? first + g : positions - 1;
        const long long even = first + 2 * t < positions ? first + 2 * t : positions - 1, odd = first + 2 * t + 1 < positions ? first + 2 * t + 1 : positions - 1;
        x[n] = values + at * words; step0[n] = steps + even * each; step1[n] = steps + odd * each;
    }
    whole total[4 * GROUPS];
    for (int i = 0; i < 4 * GROUPS; i++) total[i] = 0;
    for (int b = 0; b < (there ? blocks : 0); b++) {
        const int* m0 = small + (upper * blocks + b) * 48;
        const int* m1 = small + (lower * blocks + b) * 48;
        const signed char* sc0 = scale + (upper * blocks + b) * 16;
        const signed char* sc1 = scale + (lower * blocks + b) * 16;
        whole inner[4 * GROUPS];
        for (int i = 0; i < 4 * GROUPS; i++) inner[i] = 0;
        for (int r = 0; r < 8; r++) {  /* a run of 32 columns: two stretches, one step */
            int sums[4 * GROUPS];
            for (int i = 0; i < 4 * GROUPS; i++) sums[i] = 0;
            for (int u = 0; u < 2; u++) {
                const int q = 4 * u + t, a0 = SIX_BITS_AS_BYTES(m0, r, q), a1 = SIX_BITS_AS_BYTES(m1, r, q), none = 0;  /* once for all the groups of positions */
                const int s0 = sc0[2 * r + u], s1 = sc1[2 * r + u];
                for (int n = 0; n < GROUPS; n++) {
                    const int b0 = x[n][(long long)b * 64 + r * 8 + q];
                    int d0, d1, d2, d3;
                    MATRICES_OF_BYTES_16_BY_8_OF_16(d0, d1, d2, d3, a0, a1, b0, none);
                    sums[4 * n] += d0 * s0; sums[4 * n + 1] += d1 * s0; sums[4 * n + 2] += d2 * s1; sums[4 * n + 3] += d3 * s1;
                }
            }
            for (int n = 0; n < GROUPS; n++) {
                const int by0 = (int)step0[n][(long long)b * 8 + r], by1 = (int)step1[n][(long long)b * 8 + r];
                inner[4 * n] += (whole)sums[4 * n] * by0; inner[4 * n + 1] += (whole)sums[4 * n + 1] * by1;
                inner[4 * n + 2] += (whole)sums[4 * n + 2] * by0; inner[4 * n + 3] += (whole)sums[4 * n + 3] * by1;
            }
        }
        const whole t0 = block_scale[upper * blocks + b], t1 = block_scale[lower * blocks + b];
        for (int n = 0; n < GROUPS; n++) {
            total[4 * n] += inner[4 * n] * t0; total[4 * n + 1] += inner[4 * n + 1] * t0; total[4 * n + 2] += inner[4 * n + 2] * t1; total[4 * n + 3] += inner[4 * n + 3] * t1;
        }
    }
    for (int n = 0; n < GROUPS; n++)
        for (int i = 0; i < 4; i++) {
            const long long row = row0 + g + (i / 2) * 8, position = from + 8 * n + 2 * t + (i & 1);
            if (there && row < rows && position < positions) out[position * rows + row] = rounds::summed(total[4 * n + i], biased ? bias[row] : 0, by[row], top[0]);
        }
}
#undef GROUPS
"""

# Each position's sums against the rows of one matrix among several of three-bit weights (a layer's experts: a
# position's turn with one of its experts is a "pair") by NVIDIA's matrix instruction for bytes: what
# ``card_several`` asks of ``threes_each_by_matrices``. The kernel for a position at a time gives four threads a pair
# and a row, and reads and unpacks the row's weights again for every pair. Here the pairs come laid in chunks by
# matrix (``card_several.LAID``: a chunk's pairs are all of one matrix, the first places filled), and a group of 32
# threads takes 16 of that matrix's rows against a chunk of ``8 * NVIDIA_THREES_EACH_GROUPS`` places: a stretch's
# weights are read and unpacked once, and the instruction is given with each 8 of the chunk's pairs in turn (its
# form of 16 columns, for a scale is for a stretch of 16: as ``NVIDIA_SIXES_BY_MATRICES`` says it over). A chunk's
# count of pairs is one number for the 32, so all of them give the instruction together or not at all; a place
# with no pair among 8 that hold one takes the 8's first pair again and is not written.
# The loops over a chunk's 8s are of the chunk's whole length and pass over what is not there. With loops as long
# as the 8s that hold a pair, the same kernel was 3.7 to 5.2 times slower by itself on an RTX 4070 Ti (2026-12-25,
# two starts, the five shapes said at ``Nvidia.each_by_matrices``); why is not known (what the compiler made of
# each was not looked at).
# The sums are those of ``card_own``'s kernel for three bits: a stretch of 16 columns' sum times its scale, the two
# of a run of 32 added and multiplied by the pair's step in 32 bits (2 x 16 x 4 x 127 x 128 times the step: a step
# under ``card_several.STEP_UNDER[4]``), the runs of a super-block added in 64 bits and multiplied by the row's scale
# of it, added in 64 in any order.
NVIDIA_THREES_EACH_GROUPS = 2
NVIDIA_THREES_EACH_BY_MATRICES = THREE_BITS_AS_BYTES + f"#define GROUPS {NVIDIA_THREES_EACH_GROUPS}\n" + r"""
#ifndef MATRICES_OF_BYTES_16_BY_8_OF_16
#define MATRICES_OF_BYTES_16_BY_8_OF_16(d0, d1, d2, d3, a0, a1, b0, none) \
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};" \
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(a0), "r"(a1), "r"(b0), "r"(none))
#endif
extern "C" __global__ void threes_each_by_matrices(const int* small, const signed char* scale, const int* block_scale, const int* values, const whole* steps, const int* table,
                                                   const int* of, const int* count, const whole* bias, const whole* by, const whole* top, whole* out,
                                                   int chunks, int rows, int blocks, int biased) {
    const long long thread = (long long)blockIdx.x * blockDim.x + threadIdx.x, group = thread >> 5;
    const int g = (int)(thread >> 2 & 7), t = (int)(thread & 3);
    const long long across = ((long long)rows + 15) / 16;  /* groups of threads to a chunk */
    const bool there = group < across * chunks;
    const long long chunk = there ? group / across : 0, row0 = there ? group % across * 16 : 0;
    const int pairs = there ? count[chunk] : 0, used = (pairs + 7) / 8;  /* the same numbers for all 32: the chunk's 8s that hold a pair */
    const long long first_row = (pairs ? (long long)of[chunk] : 0) * rows;  /* the matrix's first row among all */
    const long long words = (long long)blocks * 64, each = (long long)blocks * 8;  /* of a pair: words of values, runs of them */
    /* past the matrix's last row: the last again, and not written */
    const long long upper = first_row + (row0 + g < rows ? row0 + g : rows - 1), lower = first_row + (row0 + g + 8 < rows ? row0 + g + 8 : rows - 1);
    const int* places = table + chunk * (8 * GROUPS);
    const int* x[GROUPS];
    const whole* step0[GROUPS];
    const whole* step1[GROUPS];
    int even[GROUPS], odd[GROUPS];
    for (int n = 0; n < GROUPS; n++) if (n < used) {  /* a place with no pair: the 8's first pair again (there is one), and not written */
        const int first = places[8 * n], mine = places[8 * n + g];
        even[n] = places[8 * n + 2 * t]; odd[n] = places[8 * n + 2 * t + 1];
        x[n] = values + (long long)(mine < 0 ? first : mine) * words;
        step0[n] = steps + (long long)(even[n] < 0 ? first : even[n]) * each;
        step1[n] = steps + (long long)(odd[n] < 0 ? first : odd[n]) * each;
    }
    whole total[4 * GROUPS];
    for (int i = 0; i < 4 * GROUPS; i++) total[i] = 0;
    for (int b = 0; b < (used ? blocks : 0); b++) {
        const int* m0 = small + (upper * blocks + b) * 24;
        const int* m1 = small + (lower * blocks + b) * 24;
        const signed char* sc0 = scale + (upper * blocks + b) * 16;
        const signed char* sc1 = scale + (lower * blocks + b) * 16;
        whole inner[4 * GROUPS];
        for (int i = 0; i < 4 * GROUPS; i++) inner[i] = 0;
        for (int r = 0; r < 8; r++) {  /* a run of 32 columns: two stretches, one step */
            int sums[4 * GROUPS];
            for (int i = 0; i < 4 * GROUPS; i++) sums[i] = 0;
            for (int u = 0; u < 2; u++) {
                const int q = 4 * u + t, a0 = THREE_BITS_AS_BYTES(m0, r, q), a1 = THREE_BITS_AS_BYTES(m1, r, q), none = 0;  /* once for all the chunk's pairs */
                const int s0 = sc0[2 * r + u], s1 = sc1[2 * r + u];
                for (int n = 0; n < GROUPS; n++) if (n < used) {
                    const int b0 = x[n][(long long)b * 64 + r * 8 + q];
                    int d0, d1, d2, d3;
                    MATRICES_OF_BYTES_16_BY_8_OF_16(d0, d1, d2, d3, a0, a1, b0, none);
                    sums[4 * n] += d0 * s0; sums[4 * n + 1] += d1 * s0; sums[4 * n + 2] += d2 * s1; sums[4 * n + 3] += d3 * s1;
                }
            }
            for (int n = 0; n < GROUPS; n++) if (n < used) {
                const int by0 = (int)step0[n][(long long)b * 8 + r], by1 = (int)step1[n][(long long)b * 8 + r];
                inner[4 * n] += sums[4 * n] * by0; inner[4 * n + 1] += sums[4 * n + 1] * by1; inner[4 * n + 2] += sums[4 * n + 2] * by0; inner[4 * n + 3] += sums[4 * n + 3] * by1;
            }
        }
        const whole t0 = block_scale[upper * blocks + b], t1 = block_scale[lower * blocks + b];
        for (int n = 0; n < GROUPS; n++) if (n < used) {
            total[4 * n] += inner[4 * n] * t0; total[4 * n + 1] += inner[4 * n + 1] * t0; total[4 * n + 2] += inner[4 * n + 2] * t1; total[4 * n + 3] += inner[4 * n + 3] * t1;
        }
    }
    for (int n = 0; n < GROUPS; n++) if (n < used)
        for (int i = 0; i < 4; i++) {
            const long long row = row0 + g + (i / 2) * 8, pair = i & 1 ? odd[n] : even[n];
            if (row < rows && pair >= 0) out[pair * rows + row] = rounds::summed(total[4 * n + i], biased ? bias[first_row + row] : 0, by[first_row + row], top[0]);
        }
}
#undef GROUPS
"""


class Nvidia(ThroughCuda):
    """NVIDIA's cards, by ``torch.cuda``: recorded as CUDA graphs, kernels made by the jiterator and NVRTC,
    products of bytes by cublasLt."""

    name = "nvidia"
    room_by_length = True
    # Whole bytes over many positions by the matrix instruction for bytes. One product by itself on an RTX 4070 Ti
    # (2026-12-24, once, with other programs on the machine: its numbers were the same as the other kernels' in nine
    # shapes, and its times say only which way it goes): against 512 positions it was faster from 512 rows of 2,048
    # columns and no faster with 256; against 16 positions slower. The numbers it goes from are the least seen to
    # gain in that one trial. No pass of a model has been timed with it: the sums do not go this way unless asked.
    # Six-bit weights by the instruction's form of 16 columns, one product by itself on the same card (2026-12-24,
    # three rounds of 10, against the kernel six bits have of their own, the same numbers in every shape): 2,048 rows
    # of 2,048 columns against 256 positions 1.96 to 2.01 times as fast, 4,096 rows 2.4 to 2.7; against 512 positions
    # 2.4 to 2.7, against 2,048 positions 2.6 to 3.1; against 64 positions between the same and 1.6, against 16
    # between 0.85 and 1.15. Fewer rows than 2,048 were not timed. (Those were of the kernel with one group of 8
    # positions to a group of threads; it now takes four, and what that gained is said at the kernel.) No pass of a
    # model has been timed with this text by the engine's own path, and it has not been made on a card by the engine
    # (where it is held to the kernel for a position at a time as it is made): the sums do not go this way unless
    # asked.
    by_matrices = {3: ByMatrices(NVIDIA_BYTES_BY_MATRICES, rows=16, positions=8, from_rows=512, from_positions=512),
                   2: ByMatrices(NVIDIA_SIXES_BY_MATRICES, rows=16, positions=8 * NVIDIA_SIXES_GROUPS, from_rows=2048, from_positions=256)}
    # A layer's experts of three-bit weights, each position against the experts it chose. One product by itself
    # on an RTX 4070 Ti (2026-12-25, two starts, 20 products one behind another, 256 experts, against the kernel for
    # a position at a time, the same numbers in every shape, the laying of the pairs not counted): 512 rows of 2,048
    # columns against 2,048 pairs 4.57 times as fast, against 8,192 pairs 8.53; 2,048 rows of 512 columns, 3.06
    # and 5.60; 512 rows against 512 pairs, 1.47. With the pairs laid by the library's steps (0.37 to 1.0 ms a
    # laying) counted in: 2.06 to 2.65, 5.99 to 6.01, 1.14 to 1.78, 3.94 to 3.96, and 0.71 to 0.74, a loss. It goes
    # from the least rows and pairs timed to gain so; between 512 pairs and 2,048 nothing was timed, nor has the
    # laying by ``card_several.LAID`` been timed on these cards. In those products every expert was as likely as
    # another; a read's own passes choose fewer (on that card a pass of 2,048 pairs gave pairs to some 150 of the
    # 256, and as many as 256 of them to one), and with such choices nothing has been timed: what a whole read
    # gains is to be taken from whole reads. This text has not been made on a card by the engine: the sums do not
    # go this way unless asked.
    each_by_matrices = {4: ByMatrices(NVIDIA_THREES_EACH_BY_MATRICES, rows=16, positions=8 * NVIDIA_THREES_EACH_GROUPS, from_rows=512, from_positions=2048)}

    ROUNDED_BY = "CUBLAS_EMULATE_SINGLE_PRECISION"  # the library's own switch, in the environment: 32-bit products put together of 16-bit ones

    def byte_products(self, device, checked: bool = True):
        from ..whole.card_bytes import ByteProducts, CublasLt

        return ByteProducts.tried(self.t, CublasLt, device, checked)

    def built_for(self):
        return getattr(self.t.version, "cuda", None)
