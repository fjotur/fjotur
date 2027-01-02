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

import collections
import pathlib
import warnings

from .forward import ROUNDING

# What every kernel's text begins with: the whole number, and the steps that round as every core carries them.
# The kernels are written in the words of NVIDIA's compiler. A maker whose compiler has other words for two of them (the
# product of four pairs of bytes, ``__dp4a``, and the mask that says every thread of a group takes part, ``TOGETHER``)
# says its own before this text (``makers``: ``kernel_prelude``), and this text does not ask whose compiler reads it.
TOGETHER = "#ifndef TOGETHER\n#define TOGETHER 0xffffffff\n#endif\n"
BEGINNING = "typedef long long whole;\n" + TOGETHER + "struct rounds {\n" + ROUNDING.read_text().replace("ROUNDS", "static __device__") + "};\n"
FEW_KINDS = (0, 1, 4)  # the kinds of runs whose rows ``runs_ended`` gives few threads each: three bits, and four and five
FEW_A_ROW = 4  # threads to such a row: of three-bit weights 4, 8 and 1 took 223, 248 and 336 ms where 32 took 607 (30 layers of a 35B mixture on an RX 9060 XT, 2026-12-22)
BESIDE = 8  # threads to a column of a head's matrix at most (``matrix_kept``; fewer where a block has not so many): 1, 2, 4 and 8 took 313, 276, 96 and 77 ms (a 4B model's 24 such layers on the same card)
SOURCE = BEGINNING + f"#define FEW_A_ROW {FEW_A_ROW}\n" + r'''
/* The sum, or the largest, of what threads side by side have: of so many (a power of two, 32 at most), and of 32. Every one of them has it then. */
static __device__ whole added_up(whole mine, int many) {
    for (int far = 1; far < many; far *= 2) mine += __shfl_xor_sync(TOGETHER, mine, far);
    return mine;
}
static __device__ whole largest_of_32(whole mine) {
    for (int far = 16; far > 0; far /= 2) { const whole other = __shfl_xor_sync(TOGETHER, mine, far); if (other > mine) mine = other; }
    return mine;
}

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

   In kinds 2 and 3 the 32 threads that work together take one row against one position between them (a row's
   weights are read once for every position: a card reads them faster than it does anything else with them), and
   of every super-block each takes four bytes of the small numbers: in kind 2 eight weights of two runs (four of
   each), in kind 3 four weights. What a thread adds up for a super-block is those weights against their values,
   times each run's scale and step: at most 2 * 4 * 32 * 127 * 128 * 259, which 32 bits hold; times the
   super-block's scale it is 64. In the other kinds a row has a few threads, each taking whole runs (below). */
extern "C" __global__ void runs_ended(const int* small, const signed char* scale, const short* less, const int* block_scale, const int* block_less,
                                       const int* values, const whole* steps, const whole* offs, const whole* which, const whole* bias, const whole* by,
                                       const whole* top, whole* out, int kind, int positions, int rows, int blocks, int biased, int apart) {
    if (kind == 4 || kind < 2) {
        /* Four threads to a row here, not 32: where each position has a matrix of its own (an expert's), few rows are read
           by many positions, reading them is not what takes the time, and 32 threads that make one number between
           them and then add it up among themselves are mostly idle.

           Kind 4: 32 bytes of top bits, then each half's 32 bytes of
           low pairs of bits: a word of low pairs holds four numbers of each of the half's four stretches of 32 (a pair
           of bits a stretch), their top bits the same word of the top bytes, a bit a stretch of the whole super-block.
           A thread takes two whole stretches. A stretch is two runs of 16, each with a scale, and one run of the
           values, with one step: the scale is multiplied once for its 16 numbers, the step once for its 32. A number
           is its three bits less 4, made a byte with its sign before it is multiplied. A stretch comes to
           2 * 16 * 4 * 127 * 128 * 259 at most, which 32 bits hold; stretches are added up in 64.

           Kinds 0 and 1: the p-th 32 bytes hold runs 2p (low halves) and 2p + 1 (high halves); in kind 1, 32 bytes
           before them hold every number's fifth bit, bit j of byte i that of number i of run j. A thread takes
           such a pair of runs whole: each run's 32 numbers against its values come to 32 * 31 * 127 at most, times
           the run's scale (128 at most) under 2^24, which 32 bits hold; times the step it is 64 bits, whatever the
           step. The offsets
           (a run's offset times the step times the sum of the run's values, times the super-block's scale for
           them) are the same whatever the weights: a thread takes those of its two runs. */
        const unsigned at = (blockIdx.x * blockDim.x + threadIdx.x) / FEW_A_ROW, part = threadIdx.x % FEW_A_ROW;  /* (the threads fit 32 bits: ``blocks_for_rows``) */
        /* Past the last row a thread has nothing to add up, and stays: the 32 that work together have several rows between
           them, and are all to be there when numbers are handed on (a card may stop where one is not). */
        const int there = at < (unsigned)positions * (unsigned)rows;
        const unsigned p = there ? at / (unsigned)rows : 0;
        const long long row = there ? (apart ? which[p] * rows : 0) + (at - p * (unsigned)rows) : 0;  /* (a thread past the last row reads nothing, not the first position's matrix either) */
        const int* xs = values + (long long)p * blocks * 64;
        const whole* sts = steps + (long long)p * blocks * 8;
        whole total = 0;
        for (int b = 0; b < (there && kind != 4 ? blocks : 0); b++) {
            const long long at_block = row * blocks + b;
            const int* mine = small + at_block * (kind == 1 ? 40 : 32) + (kind == 1 ? 8 : 0);
            const signed char* sc = scale + at_block * 8;
            const int* x = xs + b * 64;
            const whole* st = sts + b * 8;
            const whole* off = offs + ((long long)p * blocks + b) * 8;
            whole of_block = 0;
            for (int pair = part; pair < 4; pair += FEW_A_ROW) {
                int low_sum = 0, high_sum = 0;
                for (int quad = 0; quad < 8; quad++) {
                    const unsigned word = (unsigned)mine[8 * pair + quad];
                    unsigned low = word & 0x0f0f0f0fu, high = (word >> 4) & 0x0f0f0f0fu;
                    if (kind == 1) {
                        const unsigned fifth = (unsigned)mine[quad - 8];
                        low |= ((fifth >> (2 * pair)) & 0x01010101u) << 4;
                        high |= ((fifth >> (2 * pair + 1)) & 0x01010101u) << 4;
                    }
                    low_sum = __dp4a((int)low, x[2 * pair * 8 + quad], low_sum);
                    high_sum = __dp4a((int)high, x[(2 * pair + 1) * 8 + quad], high_sum);
                }
                of_block += (whole)(low_sum * sc[2 * pair]) * st[2 * pair] + (whole)(high_sum * sc[2 * pair + 1]) * st[2 * pair + 1];
                total -= (whole)block_less[at_block] * ((whole)less[at_block * 8 + 2 * pair] * off[2 * pair] + (whole)less[at_block * 8 + 2 * pair + 1] * off[2 * pair + 1]);
            }
            total += of_block * block_scale[at_block];
        }
        for (int b = 0; b < (there && kind == 4 ? blocks : 0); b++) {
            const int* mine = small + (row * blocks + b) * 24;
            const signed char* sc = scale + (row * blocks + b) * 16;
            whole of_block = 0;
            for (int one = part; one < 8; one += FEW_A_ROW) {
                const int half = one / 4, pair = 2 * (one % 4);
                const int* x = xs + b * 64 + one * 8;
                int sums[2];
                for (int run = 0; run < 2; run++) {
                    sums[run] = 0;
                    for (int quad = 4 * run; quad < 4 * run + 4; quad++) {
                        const unsigned bits = (((unsigned)mine[8 + 8 * half + quad] >> pair) & 0x03030303u) | ((((unsigned)mine[quad] >> one) & 0x01010101u) << 2);
                        sums[run] = __dp4a((int)(((bits | 0x80808080u) - 0x04040404u) ^ 0x80808080u), x[quad], sums[run]);
                    }
                }
                of_block += (sums[0] * sc[2 * one] + sums[1] * sc[2 * one + 1]) * (int)sts[b * 8 + one];
            }
            total += of_block * block_scale[row * blocks + b];
        }
        total = added_up(total, FEW_A_ROW);
        if (there && part == 0) out[at] = rounds::summed(total, biased ? bias[row] : 0, by[row], top[0]);
        return;
    }
    const long long unit = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (unit >= (long long)positions * rows) return;
    const long long row = (apart ? which[unit / rows] * rows : 0) + unit % rows;  /* among all the rows kept there */
    values += unit / rows * blocks * (kind == 3 ? 8 : 64);
    steps += unit / rows * blocks * (kind == 3 ? 1 : 8);
    whole total = 0;
    if (kind == 3) {
        const int* mine = small + row * blocks * 8;
        const int* by_run = block_scale + row * blocks;
        for (int q = lane; q < blocks * 8; q += 32) total += (whole)(__dp4a(mine[q], values[q], 0) * (int)steps[q / 8]) * by_run[q / 8];
    } else {  /* (kind 2) */
        for (int b = 0; b < blocks; b++) {
            const long long at = row * blocks + b;
            const int* mine = small + at * 48;
            const signed char* sc = scale + at * 16;
            const int* x = values + b * 64;
            const whole* st = steps + b * 8;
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
            const int sum = v0 * sc[2 * one + upper] * (int)st[one] + v1 * sc[2 * other + upper] * (int)st[other];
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
static __device__ int both(whole one, whole other) { return (int)((unsigned)one & 0xffffu) | (int)((unsigned)other << 16); }
/* Two products of 16-bit numbers and their sum: under 2^31 while none of the four is -2^15 (none is: a value's limit is 2^15 - 1). */
static __device__ int of_two(int a, int b) { return (int)(short)a * (int)(short)b + (a >> 16) * (b >> 16); }

extern "C" __global__ void looked_back(const whole* q, const whole* key_at, const whole* value_at, const whole* last, const int* exps,
                                       int* kept, whole* mixed, int share, int positions, int head, int row, int by_scores, int fine, int by_mixed,
                                       int stream, int top, const int* looks, int listed, int whole_eights) {
    __shared__ whole among[1024];
    __shared__ int4 asked[128];  /* the query as 16-bit numbers, eight together */
    const int unit = blockIdx.x, lane = threadIdx.x, lanes = blockDim.x;
    const int r = unit / (positions * share), p = unit % positions;
    const whole* asks = q + (whole)unit * head;
    const short* k = (const short*)key_at[r];
    const short* v = (const short*)value_at[r];
    const int count = (int)last[(whole)r * positions + p] + 1;
    const int* places = looks + ((whole)r * positions + p) * (listed ? row : 0);
    int* mine = kept + (whole)unit * row;
    /* (a card reads sixteen bytes at once only from where a sixteen begins: what lies elsewhere is read a number at a time) */
    const int by_eights = whole_eights && ((key_at[r] | value_at[r]) & 15) == 0;
    if (by_eights) {
        for (int d = lane; d < head / 8; d += lanes) {
            const whole* a = asks + d * 8;
            int4 eight;
            eight.x = both(a[0], a[1]); eight.y = both(a[2], a[3]); eight.z = both(a[4], a[5]); eight.w = both(a[6], a[7]);
            asked[d] = eight;
        }
        __syncthreads();
    }
    whole most = -((whole)1 << 62);
    for (int t = lane; t < count; t += lanes) {
        const whole at = listed ? places[t] : t;
        whole sum = 0;
        if (by_eights) {
            const int4* eights = (const int4*)(k + at * head);
            for (int d = 0; d < head / 8; d++) {
                const int4 a = asked[d], b = eights[d];
                sum += (whole)of_two(a.x, b.x) + of_two(a.y, b.y);
                sum += (whole)of_two(a.z, b.z) + of_two(a.w, b.w);
            }
        } else for (int d = 0; d < head; d++) sum += (whole)((int)asks[d] * (int)k[at * head + d]);  /* two 16-bit numbers: their product fits 32 bits */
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
    if (!by_eights) {
        for (int d = lane; d < head; d += lanes) {
            whole total = 0;
            for (int t = 0; t < count; t++) total += (whole)mine[t] * v[(whole)(listed ? places[t] : t) * head + d];
            mixed[(whole)unit * head + d] = rounds::clamp(rounds::shift(total, by_mixed), top);
        }
        return;
    }
    /* So many threads (``across``) take one place's values between them, eight each, and the places are dealt out
       among as many such parties as the block has threads for. What a place counts for is under 2^18: taken as its
       upper 9 bits and its lower 9, whose products with 16-bit numbers are under 2^24, 64 of them under 2^30. */
    const int across = head / 8, parties = lanes / across, party = lane / across;
    whole totals[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (party < parties) for (int t = party; t < count;) {
        int low[8] = {0, 0, 0, 0, 0, 0, 0, 0}, high[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int n = 0; n < 64 && t < count; n++, t += parties) {
            const int4 x = ((const int4*)(v + (whole)(listed ? places[t] : t) * head))[lane % across];
            const int l = mine[t] & 511, h = mine[t] >> 9;
            low[0] += l * (short)x.x; low[1] += l * (x.x >> 16); low[2] += l * (short)x.y; low[3] += l * (x.y >> 16);
            low[4] += l * (short)x.z; low[5] += l * (x.z >> 16); low[6] += l * (short)x.w; low[7] += l * (x.w >> 16);
            high[0] += h * (short)x.x; high[1] += h * (x.x >> 16); high[2] += h * (short)x.y; high[3] += h * (x.y >> 16);
            high[4] += h * (short)x.z; high[5] += h * (x.z >> 16); high[6] += h * (short)x.w; high[7] += h * (x.w >> 16);
        }
        for (int i = 0; i < 8; i++) totals[i] += (whole)high[i] * 512 + low[i];
    }
    for (int d = lane; d < head; d += lanes) among[d] = 0;
    __syncthreads();
    if (party < parties && party < count) for (int i = 0; i < 8; i++) atomicAdd((unsigned long long*)&among[(lane % across) * 8 + i], (unsigned long long)totals[i]);
    __syncthreads();
    for (int d = lane; d < head; d += lanes) mixed[(whole)unit * head + d] = rounds::clamp(rounds::shift(among[d], by_mixed), top);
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
   value's width. A block of threads to a (job, head), ``beside`` threads to a value's column, each taking every
   ``beside``-th of its numbers (so those that work together read what lies together): a head is then more threads than
   it has columns, and a card has some to run while others wait. What one column takes of a position touches no
   other, but for the largest number among them, which they find together: before a position, and of what it writes.
   The first is found while the position before it is taken in, and so is read over only for the first position. */
extern "C" __global__ void matrix_kept(const whole* k, const whole* q, const whole* v, const whole* written, const whole* keeps,
                                       const whole* matrix_at, const whole* share_at, const whole* coarser_at, const whole* from, const whole* more,
                                       const whole* start, whole* read, int heads, int to_a_key, int key_wide, int wide, int finer_read, int beside) {
    __shared__ whole before[32], written_most[32];  /* each 32 threads' largest */
    const int unit = blockIdx.x, lane = threadIdx.x, warps = blockDim.x / 32;
    const int col = lane / beside, part = lane % beside;
    const int upto = col < wide ? key_wide : 0;  /* (a block is whole warps: a thread past the last column has nothing to take) */
    const whole job = unit / heads, hd = unit % heads, count = more[job];
    if (count < 1) return;
    int* column = (int*)matrix_at[job] + (hd * wide + (col < wide ? col : 0)) * key_wide;  /* (never used where there is no such column) */
    whole share = ((const whole*)share_at[job])[hd], coarser = ((const whole*)coarser_at[job])[hd];
    if (start[job] == 0) {
        for (int i = part; i < upto; i += beside) column[i] = 0;
        share = rounds::all_of_it();
        coarser = 0;
    }
    whole largest = 0;  /* of this thread's numbers of the matrix, either way */
    for (int i = part; i < upto; i += beside) { const whole size = column[i] < 0 ? -(whole)column[i] : column[i]; if (size > largest) largest = size; }
    for (whole n = 0; n < count; n++) {
        const whole p = from[job] + n, mine = p * heads + hd;
        const whole* key = k + (p * (heads / to_a_key) + hd / to_a_key) * key_wide;
        const whole* query = q + (p * (heads / to_a_key) + hd / to_a_key) * key_wide;
        /* 1 */
        whole most = largest_of_32(largest);
        if (lane % 32 == 0) before[lane / 32] = most;
        __syncthreads();
        for (int i = 0; i < warps; i++) if (before[i] > most) most = before[i];
        const whole once = rounds::halved_before(most, coarser);
        if (once || most > rounds::matrix_room())
            for (int i = part; i < upto; i += beside) column[i] = (int)rounds::clamp(rounds::halved(column[i], once), rounds::matrix_room());
        coarser += once;
        /* 2 */
        share = rounds::share_after(share, keeps[mine]);
        const whole finer = rounds::made_finer(share, coarser);
        share *= (whole)1 << finer;
        coarser -= finer;
        if (share <= rounds::all_of_it() / 2) {
            for (int i = part; i < upto; i += beside) column[i] = (int)rounds::faded(column[i], share);
            share = rounds::all_of_it();
        }
        /* 3 and 4 */
        whole sum = 0;
        for (int i = part; i < upto; i += beside) sum += (whole)column[i] * (int)key[i];
        sum = added_up(sum, beside);  /* (128 products of 31 bits by 15 are under 2^53: nothing is cut off on the way) */
        const whole stored = col < wide ? rounds::written_for(v[mine * wide + col], rounds::given_for_key(sum, coarser, share), written[mine], share) : 0;
        whole greatest = largest_of_32(stored < 0 ? -stored : stored);
        if (lane % 32 == 0) written_most[lane / 32] = greatest;
        __syncthreads();
        for (int i = 0; i < warps; i++) if (written_most[i] > greatest) greatest = written_most[i];
        const whole room = rounds::halved_for(greatest, coarser);
        if (room) for (int i = part; i < upto; i += beside) column[i] = (int)rounds::halved(column[i], room);
        coarser += room;
        /* 5 and 6 */
        sum = 0;
        largest = 0;
        const int by = 13 + (int)coarser, high = (int)(stored >> by), low = (int)(stored - (whole)high * ((whole)1 << by));
        if (rounds::takes_narrow(greatest, coarser)) {  /* nearly always: the same to the bit, with nothing wider than 32 bits but the sum */
            int most_here = 0;
            for (int i = part; i < upto; i += beside) {
                const int now = rounds::taken_narrow(column[i], (int)key[i], high, low, by), size = now < 0 ? -now : now;
                column[i] = now;
                if (size > most_here) most_here = size;
                sum += (whole)now * (int)query[i];
            }
            largest = most_here;
        } else for (int i = part; i < upto; i += beside) {
            const int now = (int)rounds::taken(column[i], key[i], stored, coarser);
            const whole size = now < 0 ? -(whole)now : now;
            column[i] = now;
            if (size > largest) largest = size;
            sum += (whole)now * query[i];
        }
        sum = added_up(sum, beside);
        if (part == 0 && col < wide) read[mine * wide + col] = rounds::read_of(sum, coarser, finer_read, share);
    }
    if (lane == 0) { ((whole*)share_at[job])[hd] = share; ((whole*)coarser_at[job])[hd] = coarser; }
}
/* Positions' values narrowed for the products: each run of columns as 8-bit numbers, what they were divided by,
   and that times their sum (what a product kept in runs of small whole numbers takes beside the values).
   ``v``: positions x ``cols``. ``values``: positions x runs x ``run`` (the runs one after another; the last
   filled out with nothing). ``steps``, ``offs``: positions x runs. A run is of 32 columns at most: the 32 threads
   that work together take a run of a position between them, a column each; they find the run's largest number
   among themselves, each narrows its own, and they add the narrowed numbers up among themselves. ``said``: one
   number, to which the values that are not 16-bit numbers are counted (``rounds::entering``). */
extern "C" __global__ void narrowed(const whole* v, signed char* values, whole* steps, whole* offs, whole* said, int positions, int cols, int runs, int run) {
    const long long warp = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (warp >= (long long)positions * runs) return;
    const int position = (int)(warp / runs), c = (int)(warp % runs) * run + lane;
    int past = 0;
    const whole x = lane < run && c < cols ? rounds::entering(v[(long long)position * cols + c], &past) : 0;  /* (a thread past the run's columns, or the model's, has nothing) */
    if (past) atomicAdd((unsigned long long*)said, 1ULL);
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
/* The largest, or the sum, of what a whole block's threads have (whole 32s of them): each has it then. ``each``: a place a 32, used by nothing else meanwhile. */
static __device__ whole largest_of_all(whole mine, whole* each) {
    mine = largest_of_32(mine);
    if (threadIdx.x % 32 == 0) each[threadIdx.x / 32] = mine;
    __syncthreads();
    for (int i = 0; i < (int)blockDim.x / 32; i++) if (each[i] > mine) mine = each[i];
    return mine;
}
static __device__ whole sum_of_all(whole mine, whole* each) {
    mine = added_up(mine, 32);
    if (threadIdx.x % 32 == 0) each[threadIdx.x / 32] = mine;
    __syncthreads();
    mine = 0;
    for (int i = 0; i < (int)blockDim.x / 32; i++) mine += each[i];
    return mine;
}
/* Rows brought to length one: every number over the root of the sum of its row's squares, as ``squares`` and
   ``rooted`` among the kernels of ``card_fused`` have it, the row's largest number and the sum found here too. A block to
   a row. ``v``, ``out``: rows x ``cols``. ``gain``: ``gains`` numbers, one for all, or a number a column for so many
   rows, taken by turns; not read where ``gained`` is 0. ``under``, ``at_least``: a number that stands under the root
   and the least a row's largest counts as (where they lie: a number told by itself comes with 32 bits, and these have more). */
extern "C" __global__ void over_root(const whole* v, const whole* gain, whole* out, const whole* under, const whole* at_least, int cols, int gains, int bare, int after,
                                     int wide, int doubled, int gained) {
    __shared__ whole largest_each[32], total_each[32];
    const int lane = threadIdx.x, lanes = blockDim.x;
    const whole* row = v + (whole)blockIdx.x * cols;
    whole largest = at_least[0];
    for (int d = lane; d < cols; d += lanes) { const whole size = row[d] < 0 ? -row[d] : row[d]; if (size > largest) largest = size; }
    largest = largest_of_all(largest, largest_each);
    const whole up = doubled ? rounds::doubled_to_14_bits(largest) : 0;
    const whole lift = wide ? rounds::down_to_14_bits_of_32(largest << up) : rounds::down_to_14_bits(largest << up);
    whole total = 0;
    for (int d = lane; d < cols; d += lanes) { const whole m = (row[d] * ((whole)1 << up)) >> lift; total += m * m; }
    total = sum_of_all(total, total_each) + ((under[0] << (2 * up)) >> (2 * lift));
    const whole j = rounds::up_to_22_bits(total), q = rounds::over_root(total, j);
    const whole* mine = gain + (gains > cols ? (whole)(blockIdx.x % (gains / cols)) * cols : 0);
    for (int d = lane; d < cols; d += lanes) {
        const whole z = (row[d] * ((whole)1 << up) * q) >> 12;
        const whole unit = rounds::clamp(rounds::shift(z, 17 - j + lift - bare), 32767);
        out[(whole)blockIdx.x * cols + d] = gained ? rounds::clamp(rounds::shift(unit * mine[gains == 1 ? 0 : d], after), 32767) : unit;
    }
}
/* Numbers times what ``table`` (65,535 numbers, the first for -32767) has for each brought to its grid, rounded once
   and cut off at ``limit``. ``v``: ``rows`` rows of ``cols``, a row every ``apart``. */
extern "C" __global__ void times_looked_up(const whole* v, const whole* table, const whole* limit, whole* out, int rows, int cols, int apart, int to_table, int by) {
    const whole at = (whole)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (whole)rows * cols) return;
    const whole n = v[at / cols * apart + at % cols];
    out[at] = rounds::clamp(rounds::shift(n * table[rounds::clamp(rounds::shift(n, to_table), 32767) + 32767], by), limit[0]);
}
/* Two rows of numbers multiplied, the first read in ``table`` before (``looked_up``), and by a gain (``gains`` of
   them, taken by turns; 0: none), rounded once and cut off at 16 bits. */
extern "C" __global__ void multiplied(const whole* one, const whole* other, const whole* table, const whole* gain, whole* out, const whole* many, int looked_up, int gains, int by) {
    const whole at = (whole)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= many[0]) return;
    whole n = (looked_up ? table[one[at] + 32767] : one[at]) * other[at];
    if (gains) n *= gain[at % gains];
    out[at] = rounds::clamp(rounds::shift(n, by), 32767);
}
/* What a position's experts made, added up, one thread to a number of the position's row: each expert's number
   cut off at ``most`` either way, times what that expert counts for. ``made``: ``positions`` x ``chosen`` rows of
   ``width`` numbers, a position's experts one after another; ``counts``: positions x chosen; ``out``: positions x
   width. (Cut off under 2^37 and counted for little more than 2^16 together, a model's sum is far within 64
   bits. The sum is made without a sign, so that nothing here is left to the compiler should numbers ever be
   given that go past them.) */
extern "C" __global__ void experts_added(const whole* made, const whole* counts, whole* out, const whole* most, int positions, int chosen, int width) {
    const whole at = (whole)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (whole)positions * width) return;
    const whole position = at / width;
    const whole* count = counts + position * chosen;
    const whole* row = made + position * chosen * width + at % width;
    unsigned long long total = 0;
    for (int e = 0; e < chosen; e++) total += (unsigned long long)rounds::clamp(row[(whole)e * width], most[0]) * (unsigned long long)count[e];
    out[at] = (whole)total;
}
/* What a step reads of a position's several streams, one thread to a number of it: each stream's number
   (``normed``) times the weight ``table`` (65,535 numbers, the first for -32767) has for what the wide product
   made of it (``weighed``), the streams added up, rounded once and cut off at 16 bits. ``weighed``, ``normed``:
   ``rows`` positions x (``streams`` x ``width``); ``out``: positions x width. */
extern "C" __global__ void streams_read(const whole* weighed, const whole* normed, const whole* table, whole* out, int rows, int streams, int width, int by) {
    const whole at = (whole)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= (whole)rows * width) return;
    const whole first = at / width * streams * width + at % width;
    whole sum = 0;
    for (int s = 0; s < streams; s++) sum += table[weighed[first + (whole)s * width] + 32767] * normed[first + (whole)s * width];
    out[at] = rounds::clamp(rounds::shift(sum, by), 32767);
}
/* A position's several streams after a step, one thread to a number of them: the stream's number brought to the
   grid after the step (``by``), and what the step made in that column (``made``: positions x width) times what
   goes back to that stream (``back``: positions x streams), rounded once onto the stream's grid (``back_by``),
   added; cut off at ``most``. */
extern "C" __global__ void joined_back(const whole* h, const whole* made, const whole* back, const whole* most, whole* out, int rows, int streams, int width, int by, int back_by) {
    const whole at = (whole)blockIdx.x * blockDim.x + threadIdx.x, across = (whole)streams * width;
    if (at >= rows * across) return;
    const whole row = at / across, within = at % across;
    out[at] = rounds::clamp(rounds::shift(h[at], by) + rounds::shift(back[row * streams + within / width] * made[row * width + within % width], back_by), most[0]);
}
/* As ``narrowed``, of runs of any length, for the products of bytes: a block to a run of a position. ``values``:
   runs x positions x ``run``; ``steps``: runs x positions. */
extern "C" __global__ void narrowed_long(const whole* v, signed char* values, whole* steps, whole* said, int positions, int cols, int run) {
    __shared__ whole largest_each[32];
    const int lane = threadIdx.x, lanes = blockDim.x, position = blockIdx.x % positions, first = blockIdx.x / positions * run;
    const whole* row = v + (whole)position * cols + first;
    const int there = cols - first < run ? cols - first : run;  /* (the last run is filled out with nothing) */
    signed char* to = values + (whole)blockIdx.x * run;
    int largest = 0, past = 0;
    for (int d = lane; d < there; d += lanes) { const int x = (int)rounds::entering(row[d], &past), size = x < 0 ? -x : x; if (size > largest) largest = size; }
    if (past) atomicAdd((unsigned long long*)said, (unsigned long long)past);
    const int step = (int)rounds::step_of(largest_of_all(largest, largest_each)), by = 2 * step;  /* (16-bit numbers: all of it fits 32 bits, and a card divides those far faster) */
    for (int d = lane; d < run; d += lanes) {
        const int top = 2 * (d < there ? (int)rounds::entering(row[d], &past) : 0) + step;
        int n = top / by;
        if (top - n * by < 0) n -= 1;
        to[d] = (signed char)n;
    }
    if (lane == 0) steps[blockIdx.x] = step;
}
/* The same of values that are mixed first: each block of ``mix`` columns (32, 64, 128 or 256) becomes the sums and
   differences of its values, each value with its column's sign. The 32 threads that work together take a block
   between them, every 32nd column each, and add and take away among themselves, doubling how far apart, five
   times; what lies further apart in a block a thread has itself. A run is 1024 columns at most, whole blocks. */
extern "C" __global__ void mixed_and_narrowed(const whole* v, const signed char* signs, signed char* values, whole* steps, whole* said, int positions, int cols, int run, int mix) {
    __shared__ int laid[1024];
    __shared__ whole largest_each[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32, each = mix / 32;
    const int position = blockIdx.x % positions, first = blockIdx.x / positions * run, there = cols - first < run ? cols - first : run;
    const whole* row = v + (whole)position * cols + first;
    const signed char* sign = signs + first;
    signed char* to = values + (whole)blockIdx.x * run;
    int largest = 0, past = 0;
    for (int turn = 0; turn < run; turn += warps * mix) {  /* (as often for all: where there is no block left for some, they take one of nothing) */
        const int block = turn + warp * mix;
        int mine[8];
        for (int i = 0; i < each; i++) { const int d = block + i * 32 + lane; mine[i] = d < there ? (int)rounds::entering(row[d], &past) * sign[d] : 0; }
        for (int far = 1; far < each; far *= 2)
            for (int i = 0; i < each; i++) if (!(i & far)) { const int one = mine[i], other = mine[i + far]; mine[i] = one + other; mine[i + far] = one - other; }
        for (int i = 0; i < each; i++) {
            int x = mine[i];
            for (int far = 1; far < 32; far *= 2) { const int other = (int)__shfl_xor_sync(TOGETHER, (whole)x, far); x = lane & far ? other - x : x + other; }
            if (block < run) laid[block + i * 32 + lane] = x;
            if ((x < 0 ? -x : x) > largest) largest = x < 0 ? -x : x;
        }
    }
    if (past) atomicAdd((unsigned long long*)said, (unsigned long long)past);
    const int step = (int)rounds::step_of(largest_of_all(largest, largest_each)), by = 2 * step;  /* (that waits for all: the sums are laid by then. 256 values of 16 bits come to 2^23 at most) */
    for (int d = threadIdx.x; d < run; d += blockDim.x) {
        const int top = 2 * laid[d] + step;
        int n = top / by;
        if (top - n * by < 0) n -= 1;
        to[d] = (signed char)n;
    }
    if (threadIdx.x == 0) steps[blockIdx.x] = step;
}

'''
# ``matrix_kept`` with each thread's numbers of the matrix held by the thread for the whole pass: read once as it
# begins and written back once as it ends, where that kernel reads them from where the matrix lies and writes them
# back at every position. The steps, their order and every rounding are that kernel's, line for line: only where
# a number is between two steps differs. A thread holds ``KEPT_HELD_MOST`` numbers at most (a key's width over the
# threads to a column, rounded up), and a matrix that asks more of a thread does not go by this text
# (``held_for``). It is compiled by itself, after ``SOURCE``, for a maker that says which matrices its cards were
# timed with (``makers.Maker.kept_held``): a compiler that turns it away leaves the other kernels as they are.
KEPT_HELD_MOST = 16
KEPT_HELD = f"#define HELD {KEPT_HELD_MOST}\n" + r'''
#define EACH_HELD(j) _Pragma("unroll") for (int j = 0; j < HELD; j++) if (j < many)
extern "C" __global__ void matrix_kept_held(const whole* k, const whole* q, const whole* v, const whole* written, const whole* keeps,
                                            const whole* matrix_at, const whole* share_at, const whole* coarser_at, const whole* from, const whole* more,
                                            const whole* start, whole* read, int heads, int to_a_key, int key_wide, int wide, int finer_read, int beside) {
    __shared__ whole before[32], written_most[32];  /* each 32 threads' largest */
    const int unit = blockIdx.x, lane = threadIdx.x, warps = blockDim.x / 32;
    const int col = lane / beside, part = lane % beside;
    const int upto = col < wide ? key_wide : 0;  /* (a block is whole warps: a thread past the last column has nothing to take) */
    const whole job = unit / heads, hd = unit % heads, count = more[job];
    if (count < 1) return;
    int* column = (int*)matrix_at[job] + (hd * wide + (col < wide ? col : 0)) * key_wide;  /* (never used where there is no such column) */
    const int many = upto > part ? (upto - part + beside - 1) / beside : 0;  /* this thread's numbers of the column: every ``beside``-th from ``part`` */
    int held[HELD];  /* they, from here to the end of the pass */
    whole share = ((const whole*)share_at[job])[hd], coarser = ((const whole*)coarser_at[job])[hd];
    const bool anew = start[job] == 0;
    EACH_HELD(j) held[j] = anew ? 0 : column[part + j * beside];
    if (anew) {
        share = rounds::all_of_it();
        coarser = 0;
    }
    whole largest = 0;  /* of this thread's numbers of the matrix, either way */
    EACH_HELD(j) { const whole size = held[j] < 0 ? -(whole)held[j] : held[j]; if (size > largest) largest = size; }
    for (whole n = 0; n < count; n++) {
        const whole p = from[job] + n, mine = p * heads + hd;
        const whole* key = k + (p * (heads / to_a_key) + hd / to_a_key) * key_wide + part;
        const whole* query = q + (p * (heads / to_a_key) + hd / to_a_key) * key_wide + part;
        /* 1 */
        whole most = largest_of_32(largest);
        if (lane % 32 == 0) before[lane / 32] = most;
        __syncthreads();
        for (int i = 0; i < warps; i++) if (before[i] > most) most = before[i];
        const whole once = rounds::halved_before(most, coarser);
        if (once || most > rounds::matrix_room())
            EACH_HELD(j) held[j] = (int)rounds::clamp(rounds::halved(held[j], once), rounds::matrix_room());
        coarser += once;
        /* 2 */
        share = rounds::share_after(share, keeps[mine]);
        const whole finer = rounds::made_finer(share, coarser);
        share *= (whole)1 << finer;
        coarser -= finer;
        if (share <= rounds::all_of_it() / 2) {
            EACH_HELD(j) held[j] = (int)rounds::faded(held[j], share);
            share = rounds::all_of_it();
        }
        /* 3 and 4 */
        whole sum = 0;
        EACH_HELD(j) sum += (whole)held[j] * (int)key[j * beside];
        sum = added_up(sum, beside);  /* (128 products of 31 bits by 15 are under 2^53: nothing is cut off on the way) */
        const whole stored = col < wide ? rounds::written_for(v[mine * wide + col], rounds::given_for_key(sum, coarser, share), written[mine], share) : 0;
        whole greatest = largest_of_32(stored < 0 ? -stored : stored);
        if (lane % 32 == 0) written_most[lane / 32] = greatest;
        __syncthreads();
        for (int i = 0; i < warps; i++) if (written_most[i] > greatest) greatest = written_most[i];
        const whole room = rounds::halved_for(greatest, coarser);
        if (room) EACH_HELD(j) held[j] = (int)rounds::halved(held[j], room);
        coarser += room;
        /* 5 and 6 */
        sum = 0;
        largest = 0;
        const int by = 13 + (int)coarser, high = (int)(stored >> by), low = (int)(stored - (whole)high * ((whole)1 << by));
        if (rounds::takes_narrow(greatest, coarser)) {  /* nearly always: the same to the bit, with nothing wider than 32 bits but the sum */
            int most_here = 0;
            EACH_HELD(j) {
                const int now = rounds::taken_narrow(held[j], (int)key[j * beside], high, low, by), size = now < 0 ? -now : now;
                held[j] = now;
                if (size > most_here) most_here = size;
                sum += (whole)now * (int)query[j * beside];
            }
            largest = most_here;
        } else EACH_HELD(j) {
            const int now = (int)rounds::taken(held[j], key[j * beside], stored, coarser);
            const whole size = now < 0 ? -(whole)now : now;
            held[j] = now;
            if (size > largest) largest = size;
            sum += (whole)now * query[j * beside];
        }
        sum = added_up(sum, beside);
        if (part == 0 && col < wide) read[mine * wide + col] = rounds::read_of(sum, coarser, finer_read, share);
    }
    EACH_HELD(j) column[part + j * beside] = held[j];
    if (lane == 0) { ((whole*)share_at[job])[hd] = share; ((whole*)coarser_at[job])[hd] = coarser; }
}
#undef EACH_HELD
#undef HELD
'''
BLOCK = 256  # threads a block: eight rows
STREAM, TOP = 2**23 - 1, 2**15 - 1  # the limits of the stream and of a value, as the spec has them
UNIT = 15  # a row brought to length one is kept to 2^-15 (``shifts.UNIT``)


def blocks_for_rows(kind: int, positions: int, rows: int) -> int:
    """How many blocks of BLOCK threads ``runs_ended`` takes, for weights of that kind."""
    threads = positions * rows * (FEW_A_ROW if kind in FEW_KINDS else 32)
    if threads + BLOCK > 1 << 32:  # (the kernel counts them in 32 bits)
        raise ValueError(f"{positions} positions against {rows} rows are more numbers than one call makes ({threads} threads, 2^32 at most)")
    return -(-threads // BLOCK)


def threads_to_a_row(cols: int) -> int:
    """Threads to a row in ``over_root`` and to a run in ``narrowed_long``: one to a column up to 256, in whole 32s."""
    return min(256, -(-cols // 32) * 32)


def takes_mixing(cols: int, run: int, mix: int) -> bool:
    """Whether ``mixed_and_narrowed`` takes values of so many columns, in runs of ``run``, mixed in blocks of ``mix``."""
    return mix in (32, 64, 128, 256) and run <= 1024 and run % mix == 0 and cols % mix == 0


def threads_to_mix(run: int, mix: int) -> int:
    """Threads to a run there: 32 to a block of columns, 256 at most."""
    return min(256, run // mix * 32)


def by_eights(head: int) -> bool:
    """Whether ``looked_back`` reads what is remembered eight numbers at a time, or one: rows of what is remembered lie
    one after another from where a tensor begins, so rows of eights begin at whole sixteens of bytes."""
    return head % 8 == 0 and head <= 1024


def threads_to_look(head: int) -> int:
    """Threads to a head of a position in ``looked_back``: by eights 256 (512 and 1024 were no faster at 256 positions
    of 256 columns looking over 8192 places, and slower over 256), else one to a column."""
    lanes = min(1024, -(-head // 32) * 32)
    return max(256, lanes) if by_eights(head) else lanes


def beside(wide: int) -> int:
    """Threads to a column of a head's matrix in ``matrix_kept``, whose values are ``wide``: BESIDE, or half as many, and
    again, until a block's 1024 threads are enough."""
    many = BESIDE
    while many > 1 and wide * many > 1024:
        many //= 2
    if wide * many > 1024:
        raise ValueError(f"values {wide} wide: a block has 1024 threads, one to a column")
    return many


def threads_to_keep(wide: int) -> int:
    """Threads to a head's matrix there: so many to each column, in whole 32s."""
    return -(-wide * beside(wide) // 32) * 32


def key_groupings_held(heads: int) -> tuple:
    """How many heads of values go to one head of keys in what ``matrix_kept_held`` is held to as it is made, for
    matrices of ``heads`` heads: every number that divides them, which is every grouping a model's layer can have
    (a file whose heads of keys do not divide its heads of values is refused where it is opened). A kernel that
    took the wrong key for a grouping it was not held to would not have been told."""
    return tuple(each for each in range(1, heads + 1) if heads % each == 0)


def held_for(tried, heads: int, wide: int, key_wide: int) -> bool:
    """Whether a layer's matrices of ``heads`` heads, values ``wide`` and keys ``key_wide`` go by
    ``matrix_kept_held``: a shape among those a maker's cards were timed with (``tried``), and no thread asked to
    hold more numbers than that text has room for. Any other goes by ``matrix_kept``."""
    return (heads, wide, key_wide) in tried and -(-key_wide // beside(wide)) <= KEPT_HELD_MOST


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
        self._narrowed, self._narrowed_long, self._over_root = (self._compiled(name) for name in ("narrowed", "narrowed_long", "over_root"))
        self._mixed_and_narrowed, self._times_looked_up, self._multiplied = (self._compiled(name) for name in ("mixed_and_narrowed", "times_looked_up", "multiplied"))
        self._streams_read, self._joined_back = self._compiled("streams_read"), self._compiled("joined_back")
        self._experts_added = self._compiled("experts_added")
        self._tops: dict = {}
        self._matrix_kept_held, self.kept_went = None, collections.Counter()  # (how many passes of a layer's matrices went each way)
        self._make_kept_held()

    def _compiled(self, name: str):
        try:
            return self.maker.compile_kernel(SOURCE, name)
        except OSError:  # it asks where the card maker's headers are, which this text does not use: anywhere will do
            import torch.utils.cpp_extension as extension

            extension.CUDA_HOME = str(pathlib.Path(__file__).parent)
            return self.maker.compile_kernel(SOURCE, name)

    def _make_kept_held(self) -> None:
        """The kernel that holds a thread's numbers of a kept matrix for a pass, where the maker says which
        matrices its cards were timed with: made, and held to ``matrix_kept`` for matrices of those shapes. Turned
        away by the compiler or giving other numbers, it is not used (with a word): every matrix then goes as it
        went."""
        if not getattr(self.maker, "kept_held", None):
            return
        try:
            self._matrix_kept_held = self.maker.compile_kernel(SOURCE + KEPT_HELD, "matrix_kept_held")
            differing = self.differing_kept_held()
            if differing:
                raise ValueError(f"of {differing[1]} numbers it is held to, {differing[0]} are not those of the kernel that reads the matrix where it lies")
        except Exception as error:  # noqa: BLE001  (the compiler's word, the driver's, or other numbers: the matrices go as they went)
            self._matrix_kept_held = None
            warnings.warn(f"the card's kernel that holds a kept matrix's numbers through a pass (matrix_kept_held) is not used here ({type(error).__name__}: "
                          f"{str(error)[:200]}): a layer's matrices go by the kernel that reads them where they lie, whose numbers they are", stacklevel=2)

    def differing_kept_held(self, seed: int = 1226):
        """None where ``matrix_kept_held`` gives what ``matrix_kept`` gives for matrices of each shape it is for:
        what every position reads, and every matrix, share and coarseness as the pass leaves them, for three jobs
        of any numbers in one pass (one that had read nothing, one whose matrices are as large as they stand, one
        that only fills the pass out), with a head of keys to each head of values and to every number of them
        that divides the heads (``key_groupings_held``); or how many of the numbers differ, and of how many."""
        t, made = self.t, self.t.Generator().manual_seed(seed)
        there = lambda tensor: tensor.to(self.device)  # noqa: E731
        lying = lambda tensors: t.tensor([tensor.data_ptr() for tensor in tensors], dtype=t.int64, device=self.device)  # noqa: E731
        differing = numbers = 0
        some, value_most = 5, (1 << 23) - 1  # (a value is 24 bits)
        for heads, wide, key_wide, to_a_key in sorted((*shape, each) for shape in self.maker.kept_held if held_for(self.maker.kept_held, *shape) for each in key_groupings_held(shape[0])):
            k, q = (there(t.randint(-32767, 32768, (2 * some, heads // to_a_key, key_wide), generator=made, dtype=t.int64)) for _ in range(2))
            v = there(t.randint(-value_most, value_most + 1, (2 * some, heads, wide), generator=made, dtype=t.int64))
            written = there(t.randint(0, (1 << 16) + 1, (2 * some, heads), generator=made, dtype=t.int64))
            keeps = there(t.randint(0, 1 << 31, (2 * some, heads), generator=made, dtype=t.int64))
            began = [t.randint(-(1 << 30), 1 << 30, (heads, wide, key_wide), generator=made, dtype=t.int32) for _ in range(3)]
            begins, more, start = (there(t.tensor(each, dtype=t.int64)) for each in ((0, some, 0), (some, some, 0), (0, 3, 3)))
            left = []
            for kernel in (self._matrix_kept, self._matrix_kept_held):
                kept = [there(each.clone()) for each in began]
                share = [there(t.full((heads,), int(0.8 * 2**31), dtype=t.int64)) for _ in range(3)]
                coarser = [there(t.full((heads,), 2, dtype=t.int64)) for _ in range(3)]
                read = self._kept(kernel, k, q, v, written, keeps, lying(kept), lying(share), lying(coarser), begins, more, start, -4)
                left.append([read, *kept, *share, *coarser])
            differing += sum(int((mine != theirs).sum()) for mine, theirs in zip(*left))
            numbers += sum(each.numel() for each in left[0])
        return (differing, numbers) if differing else None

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
        self._runs(grid=(blocks_for_rows(kind, positions, rows), 1, 1), block=(BLOCK, 1, 1),
                   args=[packed["small"], packed.get("run.scale", nothing), packed.get("run.less", nothing), packed["block.scale"], packed.get("block.less", nothing),
                         values, steps, offs, nothing if which is None else which.contiguous(), held.get("b", nothing), held["by"], self._tops[limit], out,
                         kind, positions, rows, packed["block.scale"].shape[1], int("b" in held), int(which is not None)])
        return out

    def narrowed(self, v, runs: int, run: int, said):
        """``v`` (positions x columns, whole numbers) narrowed in ``runs`` runs of ``run`` columns (32 at most): the
        values as 8-bit numbers (positions x runs x run, as they lie), each run's step (positions x runs), and each
        run's step times the sum of its values (as many). ``said``: a tensor of one whole number on the card, to
        which the values that are not 16-bit numbers are counted; those are narrowed as nothing."""
        t = self.t
        positions, cols = v.shape
        values = t.empty((positions, runs * run), dtype=t.int8, device=self.device)
        steps, offs = (t.empty((positions, runs), dtype=t.int64, device=self.device) for _ in range(2))
        self._narrowed(grid=((positions * runs * 32 + BLOCK - 1) // BLOCK, 1, 1), block=(BLOCK, 1, 1),
                       args=[v.contiguous(), values, steps, offs, said, positions, cols, runs, run])
        return values, steps, offs

    def narrowed_long(self, v, runs: int, run: int, said):
        """``v`` (positions x columns, whole numbers) narrowed in ``runs`` runs of ``run`` columns, however long: the
        values as 8-bit numbers (runs x positions x run, as they lie) and each run's step (runs x positions).
        ``said``: as ``narrowed`` takes it."""
        t = self.t
        positions, cols = v.shape
        values = t.empty((runs, positions, run), dtype=t.int8, device=self.device)
        steps = t.empty((runs, positions), dtype=t.int64, device=self.device)
        self._narrowed_long(grid=(runs * positions, 1, 1), block=(threads_to_a_row(run), 1, 1), args=[v.contiguous(), values, steps, said, positions, cols, run])
        return values, steps

    def mixed_and_narrowed(self, v, signs, mix: int, runs: int, run: int, said):
        """As ``narrowed_long``, of 16-bit values mixed first in blocks of ``mix`` columns (``takes_mixing``).
        ``signs``: a column's, as bytes."""
        t = self.t
        positions, cols = v.shape
        values = t.empty((runs, positions, run), dtype=t.int8, device=self.device)
        steps = t.empty((runs, positions), dtype=t.int64, device=self.device)
        self._mixed_and_narrowed(grid=(runs * positions, 1, 1), block=(threads_to_mix(run, mix), 1, 1),
                                 args=[v.contiguous(), signs, values, steps, said, positions, cols, run, mix])
        return values, steps

    def times_looked_up(self, v, table, limit, to_table: int, by: int):
        """``v`` (rows x columns, as a part of wider rows may lie) times what ``table`` has for it, as
        ``OnCard._times_sigmoid`` gives it. ``limit``: a whole number, as a tensor of one."""
        rows, cols = v.shape
        out = self.t.empty((rows, cols), dtype=self.t.int64, device=self.device)
        self._times_looked_up(grid=(-(-rows * cols // BLOCK), 1, 1), block=(BLOCK, 1, 1), args=[v, table, limit, out, rows, cols, v.stride(0), to_table, by])
        return out

    def experts_added(self, made, counts, most):
        """As ``OnCard._experts_added`` gives it. ``made``: positions x chosen rows of whole numbers of 64 bits,
        ``counts``: positions x chosen of the same; ``most``: the limit, as a tensor of one."""
        positions, chosen = counts.shape
        width = made.shape[1]
        out = self.t.empty((positions, width), dtype=self.t.int64, device=self.device)
        self._experts_added(grid=(-(-positions * width // BLOCK), 1, 1), block=(BLOCK, 1, 1),
                            args=[made.contiguous(), counts.contiguous(), out, most, positions, chosen, width])
        return out

    def multiplied(self, one, other, table, gain, many, by: int):
        """As ``OnCard._multiplied`` gives it. ``many``: how many numbers there are, as a tensor of one."""
        out = self.t.empty(one.shape, dtype=self.t.int64, device=self.device)
        self._multiplied(grid=(-(-one.numel() // BLOCK), 1, 1), block=(BLOCK, 1, 1),
                         args=[one.contiguous(), other.contiguous(), many if table is None else table, many if gain is None else gain.contiguous(), out, many,
                               int(table is not None), 0 if gain is None else gain.numel(), by])
        return out

    def streams_read(self, weighed, normed, table, streams: int, by: int):
        """What a step reads of several streams, positions x a stream's width, as ``OnCard._read`` gives it before it
        is narrowed. ``weighed``, ``normed``: positions x (streams x width), as they lie in one piece."""
        rows, width = normed.shape[0], normed.shape[1] // streams
        out = self.t.empty((rows, width), dtype=self.t.int64, device=self.device)
        self._streams_read(grid=(-(-rows * width // BLOCK), 1, 1), block=(BLOCK, 1, 1), args=[weighed.contiguous(), normed.contiguous(), table, out, rows, streams, width, by])
        return out

    def joined_back(self, h, made, back, most, by: int, back_by: int):
        """Several streams after a step, as ``OnCard._joined`` gives them where what the step made is not normalised
        first. ``h``: positions x (streams x width); ``made``: positions x width; ``back``: positions x streams;
        ``most``: a whole number, as a tensor of one."""
        rows, streams = back.shape
        out = self.t.empty(h.shape, dtype=self.t.int64, device=self.device)
        self._joined_back(grid=(-(-h.numel() // BLOCK), 1, 1), block=(BLOCK, 1, 1),
                          args=[h.contiguous(), made.contiguous(), back.contiguous(), most, out, rows, streams, h.shape[1] // streams, by, back_by])
        return out

    def over_root(self, v, gain, floor, least, bare: int, after: int, wide: bool, doubled: bool):
        """Rows (the last dimension) brought to length one, as ``Fused._rooted`` gives them. ``gain``: None, or whole
        numbers as the last dimensions of ``v``, or one. ``floor``, ``least``: a whole number each, as a tensor of one."""
        t, cols = self.t, v.shape[-1]
        out = t.empty(v.shape, dtype=t.int64, device=self.device)
        told = floor if gain is None else gain.contiguous()  # (not read where there is none)
        self._over_root(grid=(v.numel() // cols, 1, 1), block=(threads_to_a_row(cols), 1, 1),
                        args=[v.contiguous(), told, out, floor, least, cols, told.numel(), bare, after, int(wide), int(doubled), int(gain is not None)])
        return out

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
        self._look(grid=(units, 1, 1), block=(threads_to_look(head), 1, 1),
                   args=[q.contiguous(), key_at.contiguous(), value_at.contiguous(), last.contiguous(), exps, kept, mixed, share, positions, head, row, by_scores, fine,
                         by_mixed, STREAM, TOP, exps if looks is None else looks.contiguous(), int(looks is not None), int(by_eights(head))])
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
        heads, wide, key_wide = v.shape[1], v.shape[2], k.shape[-1]
        held = self._matrix_kept_held is not None and held_for(self.maker.kept_held, heads, wide, key_wide)
        self.kept_went["held by its threads" if held else "where it lies"] += 1
        return self._kept(self._matrix_kept_held if held else self._matrix_kept, k, q, v, written, keeps, matrix_at, share_at, coarser_at, begins, more, start, finer_read)

    def _kept(self, kernel, k, q, v, written, keeps, matrix_at, share_at, coarser_at, begins, more, start, finer_read: int):
        """``matrix_kept`` by one of the kernels for it, which are started alike."""
        t = self.t
        positions, heads, wide = v.shape
        key_heads, key_wide = k.shape[1:]
        read = t.zeros((positions, heads, wide), dtype=t.int64, device=self.device)  # (nothing, for a position that only fills the pass out)
        kernel(grid=(matrix_at.shape[0] * heads, 1, 1), block=(threads_to_keep(wide), 1, 1),
               args=[k.contiguous(), q.contiguous(), v.contiguous(), written.contiguous(), keeps.contiguous(), matrix_at.contiguous(),
                     share_at.contiguous(), coarser_at.contiguous(), begins.contiguous(), more.contiguous(), start.contiguous(), read,
                     heads, heads // key_heads, key_wide, wide, finer_read, beside(wide)])
        return read
