"""The card's sums for one position, and its looking back, by kernels written by hand.

One position against a model's weights is the weights read once: nothing else in a token takes as long. A card
reads its memory fastest when the 32 threads that work together read what lies together, and slowly when each
goes off through a row of its own. So here those 32 threads take one row between them, 128 bytes of it at every
step, add their sums up among themselves, and one of them does what is done to a row's sum (the bias, the shift,
the limit: the steps that round, in the text every core carries). On the card this was written on, the weights
are read at 466 GB a second this way, which is what the card reads its memory at; a row to a thread reads 140.

It is one step where there were four (the sums of each sixteen bytes, their adding up, the runs' steps, the
ending), and it reads the weights as the kernels before it did: kept as bytes, a row after another.

Looking back (attention) is the other step that reads a great deal: for every position of a pass, what its job
remembers of every position before it, in every layer. Made of the library's steps it costs by how far a pass is
kept to look (not by what was read), moves what is remembered into wider numbers on the way, and takes the sums
as a great many small products of matrices: on the card this was written on, a job looking over 512 places took
a millisecond of a pass, and passes of many jobs took that for each. ``looked_back`` reads what is remembered
where it lies and as it is (16-bit), as far as each position has read and no further: a block of threads to a
head of a position, which takes the scores of all it looks at, what each counts for, and the values' sum, by
the steps that round in the text every core carries.

PyTorch compiles such a kernel as it stands (a function it keeps private, ``torch.cuda._compile_kernel``), and a
pass that is kept plays it back like any other step. Where that cannot be done (another PyTorch, no compiler
for the card), there is none here, and the sums go the way they went.
"""

from __future__ import annotations

import pathlib
import warnings

from .forward import ROUNDING

# What every kernel's text begins with: the whole number, and the steps that round as every core carries them.
# Two things NVIDIA's compiler has in a form another maker's does not, said here once for every kernel. AMD's compiles the
# same text for its cards (it says so by ``__HIPCC_RTC__`` or ``__HIP__``): it has no word for the product of four pairs
# of bytes, so that is written out; and it takes the mask of the threads that hand each other a number only as a
# whole number of 64 bits. (The threads that work together are 32 on its cards of this kind too; where a card has 64,
# a row's 32 still only use what was handed on among themselves.)
ANOTHER_MAKERS = r"""
#if defined(__HIPCC_RTC__) || defined(__HIP__)
static __device__ int __dp4a(int a, int b, int sum) {
    for (int i = 0; i < 4; i++) sum += (int)(signed char)(a >> (8 * i)) * (int)(signed char)(b >> (8 * i));
    return sum;
}
#define TOGETHER 0xffffffffull
#else
#define TOGETHER 0xffffffff
#endif
"""
BEGINNING = "typedef long long whole;\n" + ANOTHER_MAKERS + "struct rounds {\n" + ROUNDING.read_text().replace("ROUNDS", "static __device__") + "};\n"
SOURCE = BEGINNING + r'''
/* ``weights``: runs x rows x quads of four bytes. ``values``: the position's, runs x quads of four bytes.
   ``steps``: what each run's values were divided by. ``out``: rows. Numbers that are not addresses come as 32-bit
   ones (that is how they are handed over), so a limit, which may be past 32 bits, comes by its address. */
extern "C" __global__ void product_of_one(const int* weights, const int* values, const whole* steps, const whole* bias, const whole* by,
                                          const whole* top, whole* out, int runs, int rows, int quads, int biased) {
    const int row = (int)(((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32), lane = threadIdx.x % 32;
    if (row >= rows) return;
    whole total = 0;
    for (int r = 0; r < runs; r++) {
        const int* mine = weights + ((long long)r * rows + row) * quads;
        const int* x = values + (long long)r * quads;
        int sum = 0;  /* a run's products in this thread's columns: far below what 32 bits hold */
        for (int q = lane; q < quads; q += 32) sum = __dp4a(mine[q], x[q], sum);
        total += (whole)sum * steps[r];
    }
    for (int far = 16; far > 0; far /= 2) total += __shfl_down_sync(TOGETHER, total, far);
    if (lane == 0) out[row] = rounds::summed(total, biased ? bias[row] : 0, by[row], top[0]);
}

/* Each position's sums against rows of its own of a product whose weights are kept as bytes, ended: positions x
   ``rows``. ``weights``: runs x all the product's rows x quads of four bytes: several matrices of ``rows`` rows one
   under another (a layer's experts). ``which``: for each position, the matrix it is summed against. ``values``:
   runs x positions x quads; ``steps``: runs x positions. The 32 threads that work together take one row against
   one position between them, as for one position against every row. */
extern "C" __global__ void product_of_each(const int* weights, const int* values, const whole* steps, const whole* which, const whole* bias, const whole* by,
                                           const whole* top, whole* out, int runs, int positions, int rows, int all_rows, int quads, int biased) {
    const long long unit = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (unit >= (long long)positions * rows) return;
    const long long p = unit / rows, row = which[p] * rows + unit % rows;
    whole total = 0;
    for (int r = 0; r < runs; r++) {
        const int* mine = weights + ((long long)r * all_rows + row) * quads;
        const int* x = values + ((long long)r * positions + p) * quads;
        int sum = 0;
        for (int q = lane; q < quads; q += 32) sum = __dp4a(mine[q], x[q], sum);
        total += (whole)sum * steps[(long long)r * positions + p];
    }
    for (int far = 16; far > 0; far /= 2) total += __shfl_down_sync(TOGETHER, total, far);
    if (lane == 0) out[unit] = rounds::summed(total, biased ? bias[row] : 0, by[row], top[0]);
}

/* Positions' sums against the rows of a product whose weights are kept in runs of small whole numbers, ended:
   positions x rows.

   ``small``: rows x the bytes of a row, the small numbers packed as their kind packs them (``kind``: 0 four bits,
   1 five, 2 six, 3 a byte each, 4 three), read four bytes at a time. ``scale``: rows x runs, a run's scale (not read in
   kind 3). ``less``: rows x runs, a run's offset (kinds 0 and 1). ``block_scale``, ``block_less``: rows x
   super-blocks (in kind 3 a run of 32 is a super-block). ``values``: each position's 8-bit values, four to a word,
   a position after another. ``steps``: for each position, what each run of 32 values was divided by. ``offs``:
   each such run's step times the sum of its values (kinds 0 and 1). ``blocks``: super-blocks to a row.
   ``which`` (read where ``apart`` is set): for each position, the one of several matrices of ``rows`` rows, kept
   one under another, that it is summed against (a layer's experts: a position against its own); else every
   position takes the product's ``rows`` rows.

   The 32 threads that work together take one row against one position between them (a row's weights are read
   once for every position: a card reads them faster than it does anything else with them), and of every super-block each takes four bytes of
   the small numbers: eight weights of two runs (four of each), or in kind 3 four weights. What a thread adds up
   for a super-block is those weights against their values, times each run's scale and step: at most
   2 * 4 * 32 * 127 * 128 * 259, which 32 bits hold; times the super-block's scale it is 64. The offsets (a run's
   offset times the step times the sum of the run's values, times the super-block's scale for them) are the same
   whatever the weights: eight of the threads take a run's each. */
extern "C" __global__ void runs_ended(const int* small, const signed char* scale, const short* less, const int* block_scale, const int* block_less,
                                       const int* values, const whole* steps, const whole* offs, const whole* which, const whole* bias, const whole* by,
                                       const whole* top, whole* out, int kind, int positions, int rows, int blocks, int biased, int apart) {
    const long long unit = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (unit >= (long long)positions * rows) return;
    const long long row = (apart ? which[unit / rows] * rows : 0) + unit % rows;  /* among all the rows kept there */
    values += unit / rows * blocks * (kind == 3 ? 8 : 64);
    steps += unit / rows * blocks * (kind == 3 ? 1 : 8);
    offs += unit / rows * blocks * (kind == 3 ? 1 : 8);
    whole total = 0;
    if (kind == 3) {
        const int* mine = small + row * blocks * 8;
        const int* by_run = block_scale + row * blocks;
        for (int q = lane; q < blocks * 8; q += 32) total += (whole)(__dp4a(mine[q], values[q], 0) * (int)steps[q / 8]) * by_run[q / 8];
    } else {
        const int words = kind == 0 ? 32 : kind == 1 ? 40 : kind == 2 ? 48 : 24, runs = kind == 2 || kind == 4 ? 16 : 8;
        for (int b = 0; b < blocks; b++) {
            const long long at = row * blocks + b;
            const int* mine = small + at * words;
            const signed char* sc = scale + at * runs;
            const int* x = values + b * 64;
            const whole* st = steps + b * 8;
            int sum;
            if (kind == 2) {
                /* A half of the super-block is four stretches of 32 numbers. Its first 32 bytes hold the low four bits
                   of stretches 0 (low halves) and 2 (high halves), the next 32 those of 1 and 3; 32 bytes more hold
                   the four stretches' top pairs of bits. A stretch is two runs of 16 and one run of the values. */
                const int half = lane / 16, quad = lane % 8, later = (lane % 16) / 8, upper = quad / 4;
                const unsigned word = (unsigned)mine[16 * half + lane % 16], pairs = (unsigned)mine[32 + 8 * half + quad];
                const int first = (int)((word & 0x0f0f0f0fu) | (later ? (pairs & 0x0c0c0c0cu) << 2 : (pairs & 0x03030303u) << 4));
                const int second = (int)(((word >> 4) & 0x0f0f0f0fu) | (later ? (pairs & 0xc0c0c0c0u) >> 2 : pairs & 0x30303030u));
                const int one = 4 * half + later, other = one + 2;  /* the runs of values the two stretches lie in */
                const int x0 = x[one * 8 + quad], x1 = x[other * 8 + quad];
                const int v0 = __dp4a(first, x0, 0) - 32 * __dp4a(0x01010101, x0, 0), v1 = __dp4a(second, x1, 0) - 32 * __dp4a(0x01010101, x1, 0);
                sum = v0 * sc[2 * one + upper] * (int)st[one] + v1 * sc[2 * other + upper] * (int)st[other];
            } else if (kind == 4) {
                /* 32 bytes of top bits, then each half's 32 bytes of low pairs of bits. A word of low pairs holds
                   four numbers of each of the half's four stretches of 32 (a pair of bits a stretch); their top
                   bits are in the same word of the top bytes, a bit a stretch of the whole super-block. Two threads
                   take a word of low pairs between them, two stretches each; a stretch is two runs of 16 and one
                   run of the values. A number is its three bits less 4. */
                const int half = lane / 16, quad = (lane % 16) / 2, later = lane % 2, upper = quad / 4;
                const unsigned word = (unsigned)mine[8 + 8 * half + quad], tops = (unsigned)mine[quad];
                const int p0 = 2 * later, p1 = p0 + 1;
                const int first = (int)(((word >> (2 * p0)) & 0x03030303u) | (((tops >> (4 * half + p0)) & 0x01010101u) << 2));
                const int second = (int)(((word >> (2 * p1)) & 0x03030303u) | (((tops >> (4 * half + p1)) & 0x01010101u) << 2));
                const int one = 4 * half + p0, other = one + 1;  /* the runs of values the two stretches lie in */
                const int x0 = x[one * 8 + quad], x1 = x[other * 8 + quad];
                const int v0 = __dp4a(first, x0, 0) - 4 * __dp4a(0x01010101, x0, 0), v1 = __dp4a(second, x1, 0) - 4 * __dp4a(0x01010101, x1, 0);
                sum = v0 * sc[2 * one + upper] * (int)st[one] + v1 * sc[2 * other + upper] * (int)st[other];
            } else {
                /* The p-th 32 bytes hold runs 2p (low halves) and 2p + 1 (high halves); in kind 1, 32 bytes before
                   them hold every number's fifth bit, bit j of byte i that of number i of run j. */
                const int pair = lane / 8, quad = lane % 8;
                const unsigned word = (unsigned)mine[(kind == 1 ? 8 : 0) + 8 * pair + quad];
                unsigned low = word & 0x0f0f0f0fu, high = (word >> 4) & 0x0f0f0f0fu;
                if (kind == 1) {
                    const unsigned fifth = (unsigned)mine[quad];
                    low |= ((fifth >> (2 * pair)) & 0x01010101u) << 4;
                    high |= ((fifth >> (2 * pair + 1)) & 0x01010101u) << 4;
                }
                sum = __dp4a((int)low, x[2 * pair * 8 + quad], 0) * sc[2 * pair] * (int)st[2 * pair]
                    + __dp4a((int)high, x[(2 * pair + 1) * 8 + quad], 0) * sc[2 * pair + 1] * (int)st[2 * pair + 1];
                if (lane < 8) total -= (whole)block_less[at] * ((whole)less[at * 8 + lane] * offs[b * 8 + lane]);
            }
            total += (whole)sum * block_scale[at];
        }
    }
    for (int far = 16; far > 0; far /= 2) total += __shfl_down_sync(TOGETHER, total, far);
    if (lane == 0) out[unit] = rounds::summed(total, biased ? bias[row] : 0, by[row], top[0]);
}

/* Several positions' sums against a product's rows, ended. ``sums``: runs x positions x rows, each run's sums as
   the product of bytes gives them (32-bit). ``steps``: runs x positions, what each run's values were divided
   by. ``out``: positions x rows. One step for what was four (the sums made 64-bit, each run's times its step,
   the runs added, the end), over a quarter of the memory. */
extern "C" __global__ void ended(const int* sums, const whole* steps, const whole* bias, const whole* by, const whole* top, whole* out,
                                 int runs, int positions, int rows, int biased) {
    const whole at = (whole)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (whole)positions * rows) return;
    const int p = (int)(at / rows), row = (int)(at % rows);
    whole total = 0;
    for (int r = 0; r < runs; r++) total += (whole)sums[((whole)r * positions + p) * rows + row] * steps[(whole)r * positions + p];
    out[at] = rounds::summed(total, biased ? bias[row] : 0, by[row], top[0]);
}

/* What one head of one position gets from looking back: ``mixed`` (a head's numbers).

   ``q``: what asks, units x head, a unit being (remembered head, head sharing it, position) in that order.
   ``key_at``, ``value_at``: for each remembered head, where what it remembers lies in the card's memory: the
   address of its first place's keys and of its values (16-bit, places x head, as they are kept). They are
   numbers handed over like any others, so one pass reads the memory of whichever jobs it is told, wherever
   each lies. ``last``: for each (remembered head, position), the last place it looks at (it looks at
   0 .. last). ``kept``: units x ``row`` whole 32-bit numbers to work in (no position looks at more places).
   With ``listed``: it looks at the places ``looks`` names instead, for each (remembered head, position) ``row``
   numbers of which the first ``last`` + 1 count (a model whose attention looks only at positions chosen for it;
   in which order they are named changes nothing: sums of whole numbers).
   The steps are the reference's: each place's score (the sum of products, shifted, cut off at the stream's
   limit); how far each is under the best, in 128ths, read from the table of exp; each over their sum by a
   12-bit reciprocal; the values added up by that and shifted onto the grid of what the next product takes.

   A block of threads to a unit. (Taking the heads that share what one remembers in one block, so that it is
   read once for all of them, was tried: on the card this was written on it took twice as long, a block then
   having several heads' work and there being fewer blocks at it. Reading is not what this costs.) */
extern "C" __global__ void looked_back(const whole* q, const whole* key_at, const whole* value_at, const whole* last, const int* exps,
                                       int* kept, whole* mixed, int share, int positions, int head, int row, int by_scores, int fine, int by_mixed,
                                       int stream, int top, const int* looks, int listed) {
    __shared__ whole among[1024];
    const int unit = blockIdx.x, lane = threadIdx.x, lanes = blockDim.x;
    const int r = unit / (positions * share), p = unit % positions;
    const whole* asks = q + (whole)unit * head;
    const short* k = (const short*)key_at[r];
    const short* v = (const short*)value_at[r];
    const int count = (int)last[(whole)r * positions + p] + 1;
    const int* places = looks + ((whole)r * positions + p) * (listed ? row : 0);
    int* mine = kept + (whole)unit * row;
    whole most = -((whole)1 << 62);
    for (int t = lane; t < count; t += lanes) {
        const whole at = listed ? places[t] : t;
        whole sum = 0;
        for (int d = 0; d < head; d++) sum += (whole)((int)asks[d] * (int)k[at * head + d]);  /* two 16-bit numbers: their product fits 32 bits */
        const whole score = rounds::clamp(rounds::shift(sum, by_scores), stream);
        mine[t] = (int)score;
        if (score > most) most = score;
    }
    among[lane] = most;
    __syncthreads();
    if (lane == 0) { for (int i = 1; i < lanes; i++) if (among[i] > among[0]) among[0] = among[i]; }
    __syncthreads();
    most = among[0];
    __syncthreads();
    whole all = 0;
    for (int t = lane; t < count; t += lanes) {
        const whole index = rounds::shift(most - mine[t], fine - 7);  /* how far under the best, in 128ths */
        mine[t] = exps[index > 2560 ? 2560 : index];
        all += mine[t];
    }
    among[lane] = all;
    __syncthreads();
    if (lane == 0) { for (int i = 1; i < lanes; i++) among[0] += among[i]; }
    __syncthreads();
    all = among[0];
    const whole past = rounds::bits_past_12(all), over = rounds::over_total(all, past);
    for (int t = lane; t < count; t += lanes) mine[t] = (int)rounds::share_of(mine[t], over, past);  /* under 2^18 */
    __syncthreads();
    for (int d = lane; d < head; d += lanes) {
        whole total = 0;
        for (int t = 0; t < count; t++) total += (whole)mine[t] * v[(whole)(listed ? places[t] : t) * head + d];
        mixed[(whole)unit * head + d] = rounds::clamp(rounds::shift(total, by_mixed), top);
    }
}

/* What positions have to remember, written where it is remembered. ``k``, ``v``: units x head, the keys and the
   values of each (remembered head, position). ``key_to``, ``value_to``: for each unit, the address of the place
   they go to (16-bit numbers, head of them). A thread to a number. Units that are not real are given a place
   nobody reads; two of them may be given the same one. */
extern "C" __global__ void remembered(const whole* k, const whole* v, const whole* key_to, const whole* value_to, int units, int head) {
    const whole at = (whole)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (whole)units * head) return;
    const whole unit = at / head, d = at % head;
    ((short*)key_to[unit])[d] = (short)k[at];
    ((short*)value_to[unit])[d] = (short)v[at];
}

/* -- attention that looks only at positions chosen for it -----------------------------------------------------
   A job of such a model remembers, for each layer that looks back, the key of every group of positions read
   whole (16-bit, groups x a small key's width) and the small keys of the group not yet whole, added up (64-bit,
   a small key's width). The steps are the reference's (``integer_spec.Choosing``), as the processor's core has
   them (``small_keys`` and ``small_looks`` in forward.c).

   ``group_keys``: the positions' small keys join their groups, in each job's own order, and a position that
   makes a group whole makes the group's key: the sum brought to length one (as a row of up to 32 bits), times
   its gains, turned as the group's first position is. ``small``: positions x wide, each position's small key as
   it was summed (within a value's limit). For each job: where its sum and its groups' keys lie, where its
   positions of the pass begin, how many they are (none: nothing is touched) and how many tokens it had read.
   ``gain``: wide; ``cos``, ``sin``: places x half of what is turned. A block of threads to a job, a thread to a
   column; they go through the job's positions together. */
extern "C" __global__ void group_keys(const whole* small, const whole* sum_at, const whole* keys_at, const whole* begins, const whole* more, const whole* start,
                                      const whole* gain, const whole* cos, const whole* sin, int wide, int group, int turned, int by, int unit, int top) {
    __shared__ whole among[1024];
    __shared__ whole made[1024];
    const int job = blockIdx.x, lane = threadIdx.x, lanes = blockDim.x;
    whole* sum = (whole*)sum_at[job];
    short* keys = (short*)keys_at[job];
    const whole first = begins[job], count = more[job], read = start[job];
    const int half = turned / 2;
    for (whole j = 0; j < count; j++) {
        const whole at = read + j;
        if (lane < wide) sum[lane] = (at % group ? sum[lane] : 0) + small[(first + j) * wide + lane];  /* (a group begins with nothing) */
        if ((at + 1) % group) continue;
        among[lane] = lane < wide ? (sum[lane] < 0 ? -sum[lane] : sum[lane]) : 0;
        __syncthreads();
        if (lane == 0) { for (int i = 1; i < lanes; i++) if (among[i] > among[0]) among[0] = among[i]; }
        __syncthreads();
        const whole largest = among[0];
        __syncthreads();
        const whole up = (whole)1 << rounds::doubled_to_14_bits(largest), down = rounds::down_to_14_bits_of_32(largest * up);
        const whole less = lane < wide ? (sum[lane] * up) >> down : 0;
        among[lane] = less * less;
        __syncthreads();
        if (lane == 0) { for (int i = 1; i < lanes; i++) among[0] += among[i]; }
        __syncthreads();
        const whole squares = among[0];
        __syncthreads();
        const whole fine = rounds::up_to_22_bits(squares), over = up * rounds::over_root(squares, fine);
        if (lane < wide) {
            const whole one = rounds::clamp(rounds::shift((sum[lane] * over) >> 12, 17 - fine + down - unit), top);
            made[lane] = rounds::clamp(rounds::shift(one * gain[lane], by), top);
        }
        __syncthreads();
        if (lane < wide) {
            const whole* c = cos + (at + 1 - group) * half;
            const whole* s = sin + (at + 1 - group) * half;
            whole out = made[lane];
            if (lane < half) out = rounds::clamp(rounds::shift(made[lane] * c[lane] - made[lane + half] * s[lane], 14), top);
            else if (lane < 2 * half) out = rounds::clamp(rounds::shift(made[lane] * c[lane - half] + made[lane - half] * s[lane - half], 14), top);
            keys[(at / group) * wide + lane] = (short)out;
        }
        __syncthreads();
    }
}

/* ``groups_scored``: what each position scores the groups its job has read whole by. ``q``: positions x small
   queries x wide (of length one, with gains, turned). For each position: where its job's groups' keys lie, and
   how many groups are whole once it is read (none, for a position that only fills the pass out). ``order``:
   positions x ``groups``, one whole number a group: its score (each query's sum with the group's key, shifted,
   cut off at the stream's limit, nothing where it is below nothing; added up over the queries) times 2^``bits``,
   and under that the group's number counted down, so that no two are alike and the largest are the same groups
   however they are found, the earlier of equal scores first; -1 for a group not whole. A block of threads to a
   position, each taking every so-manyth group. */
extern "C" __global__ void groups_scored(const whole* q, const whole* keys_at, const whole* whole_groups, whole* order, int queries, int wide, int groups,
                                         int by, int stream, int bits) {
    const int p = blockIdx.x, lane = threadIdx.x, lanes = blockDim.x;
    const short* keys = (const short*)keys_at[p];
    const whole* asks = q + (whole)p * queries * wide;
    const whole full = whole_groups[p];
    for (int g = lane; g < groups; g += lanes) {
        if (g >= full) { order[(whole)p * groups + g] = -1; continue; }
        whole score = 0;
        for (int h = 0; h < queries; h++) {
            whole sum = 0;
            for (int d = 0; d < wide; d++) sum += (whole)((int)asks[h * wide + d] * (int)keys[(whole)g * wide + d]);
            const whole each = rounds::clamp(rounds::shift(sum, by), stream);
            if (each > 0) score += each;
        }
        order[(whole)p * groups + g] = score * ((whole)1 << bits) + (((whole)1 << bits) - 1 - g);
    }
}

/* -- a layer that keeps a matrix ------------------------------------------------------------------------------
   Nothing is looked back over: each head of values has a matrix that a position changes and then reads, and a
   job remembers that (32-bit: a head's matrix a value's column after another, a key's width of numbers each),
   how much of each head's matrix counts and how coarse it stands (64-bit, a head after another), and what its
   last positions' queries, keys and values were summed to (16-bit: taps - 1 positions, the earliest first). All
   of it is read and written where it lies, by address, as what attention remembers is. */

/* Every column of the positions' queries, keys and values summed with the same column of the positions before it.
   ``entering``: positions x columns, what each position's were summed to (within a value's limit). A position's
   earlier ones are its job's: those of this pass from ``first`` on (for each position, the first of the pass
   that is its job's), before those what the job remembers of its last ones (``tail_at``: for each position,
   where that lies), and before the text's first position nothing (``place``: each position's place in its
   text). ``weights``: columns x taps bytes, the earliest position's first, the position's own last; ``by``: the
   shift after each column's sum. A thread to a number. */
extern "C" __global__ void summed_back(const whole* entering, const whole* tail_at, const whole* first, const whole* place, const signed char* weights,
                                       const whole* by, whole* out, int positions, int columns, int taps, int stream) {
    const whole at = (whole)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (whole)positions * columns) return;
    const whole p = at / columns, c = at % columns;
    const short* tail = (const short*)tail_at[p];
    whole total = 0;
    for (int back = 0; back < taps; back++) {
        whole value = 0;
        if (p - back >= first[p]) value = entering[(p - back) * columns + c];
        else if (place[p] - back >= 0) value = tail[(taps - 1 - back + (p - first[p])) * columns + c];
        total += value * weights[c * taps + (taps - 1 - back)];
    }
    out[at] = rounds::clamp(rounds::shift(total, by[c]), stream);
}

/* What each job's last positions were summed to, for the positions that come after them: written once every
   position of the pass has read what stood there. A job's ``more`` positions of this pass begin at ``from``,
   after the ``start`` it had read: its taps - 1 last are the end of those and of what it remembered, and where
   that reaches back past the text's first position, nothing. A row takes what lay further on in what was
   remembered, so the rows are written from the first on. A thread to a (job, column). */
extern "C" __global__ void tail_kept(const whole* entering, const whole* tail_at, const whole* from, const whole* more, const whole* start,
                                     int jobs, int columns, int taps) {
    const whole at = (whole)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (whole)jobs * columns) return;
    const whole job = at / columns, c = at % columns, count = more[job];
    if (count < 1) return;
    short* tail = (short*)tail_at[job];
    for (int row = 0; row < taps - 1; row++) {
        const whole back = taps - 1 - row;  /* this row: the position so many before the next one to come */
        if (back <= count) tail[row * columns + c] = (short)entering[(from[job] + count - back) * columns + c];
        else if (start[job] + count - back >= 0) tail[row * columns + c] = tail[(row + count) * columns + c];
        else tail[row * columns + c] = 0;
    }
}

/* One head of one job through its positions of the pass, in order: its matrix, its share and how coarse it
   stands changed, and what each position reads of it. The steps and their order are the reference's
   (``a_position_at_a_time``), each rounding by the text every core carries.

   ``k``, ``q``: positions x heads of keys x a key's width, of length one; ``v``: positions x heads x a value's
   width; ``written``, ``keeps``: positions x heads. For each job: where its matrices, its shares and its
   coarseness lie (of this layer: every head's), where its positions of this pass begin (``from``), how many
   they are (``more``: none for a job that only fills the pass out) and how many it had read (``start``: a job
   that had read nothing begins with matrices of nothing, each counting whole). ``read``: positions x heads x a
   value's width. A block of threads to a (job, head), a thread to a value's column: what one column takes of a
   position touches no other, but for the largest number among them, which they find together twice. */
extern "C" __global__ void matrix_kept(const whole* k, const whole* q, const whole* v, const whole* written, const whole* keeps,
                                       const whole* matrix_at, const whole* share_at, const whole* coarser_at, const whole* from, const whole* more,
                                       const whole* start, whole* read, int heads, int to_a_key, int key_wide, int wide, int finer_read) {
    __shared__ whole among[1024];
    const int unit = blockIdx.x, lane = threadIdx.x, lanes = blockDim.x;  /* as many threads as a value is wide */
    const whole job = unit / heads, hd = unit % heads, count = more[job];
    if (count < 1) return;
    int* column = (int*)matrix_at[job] + (hd * wide + lane) * key_wide;
    whole share = ((const whole*)share_at[job])[hd], coarser = ((const whole*)coarser_at[job])[hd];
    if (start[job] == 0) {
        for (int i = 0; i < key_wide; i++) column[i] = 0;
        share = rounds::all_of_it();
        coarser = 0;
    }
    for (whole n = 0; n < count; n++) {
        const whole p = from[job] + n, mine = p * heads + hd;
        const whole* key = k + (p * (heads / to_a_key) + hd / to_a_key) * key_wide;
        const whole* query = q + (p * (heads / to_a_key) + hd / to_a_key) * key_wide;
        /* 1 */
        whole most = 0;
        for (int i = 0; i < key_wide; i++) { const whole size = column[i] < 0 ? -(whole)column[i] : column[i]; if (size > most) most = size; }
        among[lane] = most;
        __syncthreads();
        if (lane == 0) { for (int i = 1; i < lanes; i++) if (among[i] > among[0]) among[0] = among[i]; }
        __syncthreads();
        most = among[0];
        __syncthreads();
        const whole once = rounds::halved_before(most, coarser);
        if (once || most > rounds::matrix_room())
            for (int i = 0; i < key_wide; i++) column[i] = (int)rounds::clamp(rounds::halved(column[i], once), rounds::matrix_room());
        coarser += once;
        /* 2 */
        share = rounds::share_after(share, keeps[mine]);
        const whole finer = rounds::made_finer(share, coarser);
        share *= (whole)1 << finer;
        coarser -= finer;
        if (share <= rounds::all_of_it() / 2) {
            for (int i = 0; i < key_wide; i++) column[i] = (int)rounds::faded(column[i], share);
            share = rounds::all_of_it();
        }
        /* 3 and 4 */
        whole sum = 0;
        for (int i = 0; i < key_wide; i++) sum += (whole)column[i] * key[i];
        const whole stored = rounds::written_for(v[mine * wide + lane], rounds::given_for_key(sum, coarser, share), written[mine], share);
        among[lane] = stored < 0 ? -stored : stored;
        __syncthreads();
        if (lane == 0) { for (int i = 1; i < lanes; i++) if (among[i] > among[0]) among[0] = among[i]; }
        __syncthreads();
        const whole room = rounds::halved_for(among[0], coarser);
        __syncthreads();
        if (room) for (int i = 0; i < key_wide; i++) column[i] = (int)rounds::halved(column[i], room);
        coarser += room;
        /* 5 and 6 */
        sum = 0;
        for (int i = 0; i < key_wide; i++) {
            column[i] = (int)rounds::taken(column[i], key[i], stored, coarser);
            sum += (whole)column[i] * query[i];
        }
        read[mine * wide + lane] = rounds::read_of(sum, coarser, finer_read, share);
    }
    if (lane == 0) { ((whole*)share_at[job])[hd] = share; ((whole*)coarser_at[job])[hd] = coarser; }
}
/* Positions' values narrowed for the products: each run of columns as 8-bit numbers, what they were divided by,
   and that times their sum (what a product kept in runs of small whole numbers takes beside the values).
   ``v``: positions x ``cols``. ``values``: positions x runs x ``run`` (the runs one after another; the last
   filled out with nothing). ``steps``, ``offs``: positions x runs. A run is of 32 columns at most: the 32 threads
   that work together take a run of a position between them, a column each; they find the run's largest number
   among themselves, each narrows its own, and they add the narrowed numbers up among themselves. */
extern "C" __global__ void narrowed(const whole* v, signed char* values, whole* steps, whole* offs, int positions, int cols, int runs, int run) {
    const long long warp = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (warp >= (long long)positions * runs) return;
    const int position = (int)(warp / runs), c = (int)(warp % runs) * run + lane;
    const whole x = lane < run && c < cols ? v[(long long)position * cols + c] : 0;  /* (a thread past the run's columns, or the model's, has nothing) */
    whole largest = x < 0 ? -x : x;
    for (int far = 16; far > 0; far /= 2) {
        const whole other = __shfl_xor_sync(TOGETHER, largest, far);
        largest = other > largest ? other : largest;
    }
    const whole step = rounds::step_of(largest), top = 2 * x + step;
    whole n = top / (2 * step);
    if (top - n * 2 * step < 0) n -= 1;
    if (lane < run) values[((long long)position * runs) * run + c] = (signed char)n;
    whole sum = n;
    for (int far = 16; far > 0; far /= 2) sum += __shfl_down_sync(TOGETHER, sum, far);
    if (lane == 0) { steps[warp] = step; offs[warp] = step * sum; }
}

'''
BLOCK = 256  # threads a block: eight rows
STREAM, TOP = 2**23 - 1, 2**15 - 1  # the limits of the stream and of a value, as the spec has them
UNIT = 15  # a row brought to length one is kept to 2^-15 (``shifts.UNIT``)


class OwnKernels:
    """The kernels above, compiled for the card that is there."""

    def __init__(self, t, device, maker) -> None:
        self.t, self.device, self.maker = t, device, maker
        self._product = self._compiled("product_of_one")
        self._runs = self._compiled("runs_ended")
        self._each = self._compiled("product_of_each")
        self._look = self._compiled("looked_back")
        self._ended = self._compiled("ended")
        self._remembered = self._compiled("remembered")
        self._summed_back, self._tail_kept, self._matrix_kept = (self._compiled(name) for name in ("summed_back", "tail_kept", "matrix_kept"))
        self._group_keys, self._groups_scored = (self._compiled(name) for name in ("group_keys", "groups_scored"))
        self._narrowed = self._compiled("narrowed")
        self._tops: dict = {}

    def _compiled(self, name: str):
        try:
            return self.maker.compile_kernel(SOURCE, name)
        except OSError:  # it asks where the card maker's headers are, which this text does not use: anywhere will do
            import torch.utils.cpp_extension as extension

            extension.CUDA_HOME = str(pathlib.Path(__file__).parent)
            return self.maker.compile_kernel(SOURCE, name)

    @classmethod
    def here(cls, t, device, maker):
        """The kernels, or None (with a word) where this PyTorch and card cannot make them. ``maker``: whose
        runtime compiles them (``makers``)."""
        if not hasattr(t.cuda, "_compile_kernel"):  # a function PyTorch keeps private: another version may not have it
            warnings.warn("this PyTorch does not compile a kernel written by hand (torch.cuda._compile_kernel is not there): one position's sums "
                          "go by the kernels of single steps (the same sums, more slowly)", stacklevel=2)
            return None
        try:
            return cls(t, device, maker)
        except Exception as error:  # noqa: BLE001  (whatever the compiler or the driver says: the sums go the other way)
            warnings.warn(f"the card's own kernel for one position's sums could not be made here ({type(error).__name__}: {str(error)[:200]}): "
                          "those sums go by the kernels of single steps (the same sums, more slowly)", stacklevel=2)
            return None

    def product_of_one(self, held, values, steps, limit: int):
        """One position's sums against a product's rows, ended: the rows' numbers, as ``Fused._product_of`` gives
        them for one position. ``held``: the product (its weights as bytes). ``values``: the position's 8-bit
        values, runs x 1 x as wide as a row of the bytes. ``steps``: runs."""
        t = self.t
        runs, rows, wide = held["bytes"].shape
        if limit not in self._tops:
            self._tops[limit] = t.tensor([limit], dtype=t.int64, device=self.device)
        out = t.empty((1, rows), dtype=t.int64, device=self.device)
        bias = held.get("b", self._tops[limit])  # not read where there is none
        self._product(grid=((rows * 32 + BLOCK - 1) // BLOCK, 1, 1), block=(BLOCK, 1, 1),
                      args=[held["bytes"], values, steps, bias, held["by"], self._tops[limit], out, runs, rows, wide // 4, int("b" in held)])
        return out

    def product_of_each(self, held, values, steps, which, limit: int):
        """Each position's sums against rows of its own of a product whose weights are bytes, ended: positions x
        the rows of one of the matrices the product is of (``held["rows"]``). ``values``: the positions' 8-bit
        values, runs x positions x as wide as a row of the bytes. ``steps``: runs x positions. ``which``: for each
        position, the matrix it is summed against."""
        t = self.t
        runs, all_rows, wide = held["bytes"].shape
        rows, positions = held["rows"], values.shape[1]
        if limit not in self._tops:
            self._tops[limit] = t.tensor([limit], dtype=t.int64, device=self.device)
        out = t.empty((positions, rows), dtype=t.int64, device=self.device)
        bias = held.get("b", self._tops[limit])  # not read where there is none
        self._each(grid=((positions * rows * 32 + BLOCK - 1) // BLOCK, 1, 1), block=(BLOCK, 1, 1),
                   args=[held["bytes"], values, steps, which.contiguous(), bias, held["by"], self._tops[limit], out, runs, positions, rows, all_rows, wide // 4, int("b" in held)])
        return out

    def runs_ended(self, held, values, steps, offs, limit: int, which=None):
        """Positions' sums against the rows of a product kept in runs of small whole numbers, ended: positions x
        rows. ``held``: the product (``held["runs"]``: its parts as they are packed). ``values``: positions x
        columns, 8-bit. ``steps``: positions x runs of 32 columns, what each was divided by; ``offs``: as many,
        each run's step times the sum of its values. ``which``: for each position, the one of the matrices the
        product is of whose rows (``held["rows"]`` of them) it is summed against; None: every position takes
        every row."""
        t, packed = self.t, held["runs"]
        kind, rows, positions = packed["kind"], packed["small"].shape[0] if which is None else held["rows"], values.shape[0]
        if limit not in self._tops:
            self._tops[limit] = t.tensor([limit], dtype=t.int64, device=self.device)
        out = t.empty((positions, rows), dtype=t.int64, device=self.device)
        nothing = self._tops[limit]  # (what a kind has not is not read)
        self._runs(grid=((positions * rows * 32 + BLOCK - 1) // BLOCK, 1, 1), block=(BLOCK, 1, 1),
                   args=[packed["small"], packed.get("run.scale", nothing), packed.get("run.less", nothing), packed["block.scale"], packed.get("block.less", nothing),
                         values, steps, offs, nothing if which is None else which.contiguous(), held.get("b", nothing), held["by"], self._tops[limit], out,
                         kind, positions, rows, packed["block.scale"].shape[1], int("b" in held), int(which is not None)])
        return out

    def narrowed(self, v, runs: int, run: int):
        """``v`` (positions x columns, whole numbers) narrowed in ``runs`` runs of ``run`` columns (32 at most): the
        values as 8-bit numbers (positions x runs x run, as they lie), each run's step (positions x runs), and each
        run's step times the sum of its values (as many)."""
        t = self.t
        positions, cols = v.shape
        values = t.empty((positions, runs * run), dtype=t.int8, device=self.device)
        steps, offs = (t.empty((positions, runs), dtype=t.int64, device=self.device) for _ in range(2))
        self._narrowed(grid=((positions * runs * 32 + BLOCK - 1) // BLOCK, 1, 1), block=(BLOCK, 1, 1),
                       args=[v.contiguous(), values, steps, offs, positions, cols, runs, run])
        return values, steps, offs

    def ended(self, held, sums, steps, limit: int):
        """Several positions' sums against a product's rows, ended: positions x rows, as ``Fused._product_of`` gives
        them. ``held``: the product (for its bias and its shifts). ``sums``: each run's, runs x positions x rows,
        32-bit as the product of bytes gives them. ``steps``: runs x positions."""
        t = self.t
        runs, positions, rows = sums.shape
        if limit not in self._tops:
            self._tops[limit] = t.tensor([limit], dtype=t.int64, device=self.device)
        out = t.empty((positions, rows), dtype=t.int64, device=self.device)
        bias = held.get("b", self._tops[limit])  # not read where there is none
        self._ended(grid=((positions * rows + BLOCK - 1) // BLOCK, 1, 1), block=(BLOCK, 1, 1),
                    args=[sums, steps, bias, held["by"], self._tops[limit], out, runs, positions, rows, int("b" in held)])
        return out

    @staticmethod
    def at(kept, rows, row: int):
        """Where rows of what is remembered lie: for each of ``rows``, the address of the first place of that row
        of ``kept`` (16-bit; rows of ``row`` places x head, however many there are)."""
        return rows * (row * kept.shape[-1] * 2) + kept.data_ptr()

    def looked_back(self, q, key_at, value_at, last, exps, row: int, by_scores: int, fine: int, by_mixed: int, looks=None):
        """What every head of every position gets from looking back. ``q``: remembered heads x heads sharing one x
        positions x head, whole numbers within a value's limit. ``key_at``, ``value_at``: for each remembered
        head, the address of what it remembers (its keys, its values: 16-bit, places x head; ``at`` gives it for
        rows of a tensor). ``last``: remembered heads x positions, the last place each looks at, below ``row``.
        ``exps``: the table of exp, 32-bit. ``looks``: if given, (remembered heads x positions) x ``row``, 32-bit:
        the places each looks at, of which the first ``last`` + 1 count. Gives what ``Fused._attend`` gives: as
        ``q`` is laid out."""
        t = self.t
        heads, share, positions, head = q.shape
        units = heads * share * positions
        kept = t.empty((units, row), dtype=t.int32, device=self.device)
        mixed = t.empty((heads, share, positions, head), dtype=t.int64, device=self.device)
        lanes = min(1024, -(-head // 32) * 32)
        self._look(grid=(units, 1, 1), block=(lanes, 1, 1),
                   args=[q.contiguous(), key_at.contiguous(), value_at.contiguous(), last.contiguous(), exps, kept, mixed, share, positions, head, row, by_scores, fine,
                         by_mixed, STREAM, TOP, exps if looks is None else looks.contiguous(), int(looks is not None)])
        return mixed

    def group_keys(self, small, sum_at, keys_at, begins, more, start, gain, cos, sin, group: int, turned: int, by: int) -> None:
        """The positions' small keys joined to their groups, and the key of every group made whole, where each job
        remembers them (``group_keys`` above). ``small``: positions x wide; for each job: where its sum and its
        groups' keys lie, where its positions of the pass begin, how many they are, how many tokens it had read."""
        wide = small.shape[1]
        if wide > 1024:
            raise ValueError(f"small keys {wide} wide: a block has 1024 threads, one to a column")
        self._group_keys(grid=(sum_at.shape[0], 1, 1), block=(-(-wide // 32) * 32, 1, 1),
                         args=[small.contiguous(), sum_at.contiguous(), keys_at.contiguous(), begins.contiguous(), more.contiguous(), start.contiguous(),
                               gain.contiguous(), cos.contiguous(), sin.contiguous(), wide, group, turned, by, UNIT, TOP])

    def groups_scored(self, q, keys_at, whole_groups, groups: int, by: int, bits: int):
        """Positions x ``groups``: the whole number each position orders its job's groups by (``groups_scored``
        above). ``q``: positions x small queries x wide; for each position: where its job's groups' keys lie, and
        how many of them are whole once it is read."""
        t = self.t
        positions, queries, wide = q.shape
        order = t.empty((positions, groups), dtype=t.int64, device=self.device)
        self._groups_scored(grid=(positions, 1, 1), block=(min(1024, -(-groups // 32) * 32), 1, 1),
                            args=[q.contiguous(), keys_at.contiguous(), whole_groups.contiguous(), order, queries, wide, groups, by, STREAM, bits])
        return order

    def remembered(self, k, v, key_to, value_to) -> None:
        """Write keys and values where they are remembered. ``k``, ``v``: units x head, whole numbers within a
        value's limit; ``key_to``, ``value_to``: for each unit, the address of the place its keys and its values
        go to."""
        units, head = k.shape
        self._remembered(grid=((units * head + BLOCK - 1) // BLOCK, 1, 1), block=(BLOCK, 1, 1),
                         args=[k.contiguous(), v.contiguous(), key_to.contiguous(), value_to.contiguous(), units, head])

    def summed_back(self, entering, tail_at, first, place, weights, by):
        """Each column of the positions' queries, keys and values summed with the same column of the positions
        before it. ``entering``: positions x columns, whole numbers within a value's limit. For each position:
        ``tail_at``, where what its job remembers of its last positions lies; ``first``, the first position of the
        pass that is its job's; ``place``, its place in its text. ``weights``: columns x taps bytes; ``by``: each
        column's shift. Gives positions x columns, within the stream's limit."""
        t = self.t
        positions, columns = entering.shape
        out = t.empty((positions, columns), dtype=t.int64, device=self.device)
        self._summed_back(grid=((positions * columns + BLOCK - 1) // BLOCK, 1, 1), block=(BLOCK, 1, 1),
                          args=[entering.contiguous(), tail_at.contiguous(), first.contiguous(), place.contiguous(), weights, by, out, positions, columns,
                                weights.shape[1], STREAM])
        return out

    def tail_kept(self, entering, tail_at, begins, more, start, taps: int) -> None:
        """Write what each job's last positions were summed to where the job remembers it. For each job: where
        that lies, where its positions of the pass begin, how many they are (none: nothing is written) and how
        many tokens it had read before."""
        jobs, columns = tail_at.shape[0], entering.shape[1]
        self._tail_kept(grid=((jobs * columns + BLOCK - 1) // BLOCK, 1, 1), block=(BLOCK, 1, 1),
                        args=[entering.contiguous(), tail_at.contiguous(), begins.contiguous(), more.contiguous(), start.contiguous(), jobs, columns, taps])

    def matrix_kept(self, k, q, v, written, keeps, matrix_at, share_at, coarser_at, begins, more, start, finer_read: int):
        """Every head's matrix through the positions of the pass, changed where it lies; gives what each position
        reads, positions x heads x a value's width. ``k``, ``q``: positions x heads of keys x a key's width, of
        length one; ``v``: positions x heads x a value's width (24 bits); ``written``, ``keeps``: positions x
        heads. For each job: where its matrices, shares and coarseness lie, where its positions of the pass
        begin, how many they are and how many tokens it had read before."""
        t = self.t
        positions, heads, wide = v.shape
        key_heads, key_wide = k.shape[1:]
        read = t.zeros((positions, heads, wide), dtype=t.int64, device=self.device)  # (nothing, for a position that only fills the pass out)
        self._matrix_kept(grid=(matrix_at.shape[0] * heads, 1, 1), block=(wide, 1, 1),
                          args=[k.contiguous(), q.contiguous(), v.contiguous(), written.contiguous(), keeps.contiguous(), matrix_at.contiguous(),
                                share_at.contiguous(), coarser_at.contiguous(), begins.contiguous(), more.contiguous(), start.contiguous(), read,
                                heads, heads // key_heads, key_wide, wide, finer_read])
        return read
