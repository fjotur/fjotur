"""The card's own kernels, their text as it is (``card_own.SOURCE``), compiled for a processor and run there.

A kernel is a function every thread of a block runs, knowing which block and which thread it is; some wait for
each other in the middle (``__syncthreads``) or hand each other a number (``__shfl_down_sync``, ``__shfl_xor_sync``). Here a block's
threads take turns, one block after another: each runs until it waits or ends, and goes on only when every other
that is still running has come to wait too. So what a kernel reads where, how its threads share the work and the
steps it takes can be tried on a machine without a card. What this does not show is the card's own compiler and
how fast anything is.

There are two ways the threads take turns (``TURNS``). ``in one thread``: all of a block on one thread of the
system, each handing over to the next where it waits; in which order they start is turned round from one block to
the next, so that a thread that reads what another has yet to write is not always the later of the two. A kernel
that waits a few times in each of thousands of threads costs a fraction of a microsecond a wait, however busy the
machine is. ``real threads``: a thread of the system each, waiting on each other through it; much slower, and the
only way where the system has no contexts to switch between (Windows). Either gives what the other gives.

``OnAProcessor`` gives what ``card_own.OwnKernels`` gives, for tensors that lie in the processor's memory.
"""

from __future__ import annotations

import ctypes
import functools
import pathlib
import subprocess
import tempfile

from fjotur.engines import makers
from fjotur.engines.whole import card_own, card_several, forward

BEFORE = r"""
#undef _FORTIFY_SOURCE  /* its check of jumps refuses one to a stack of its own */
#if !defined(REAL_THREADS) && !defined(_WIN32)
#if defined(__APPLE__)
#define _XOPEN_SOURCE 700  /* without it this system's header refuses to say what a context is */
#define _DARWIN_C_SOURCE
#endif
#include <setjmp.h>
#include <ucontext.h>
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
struct in_three { unsigned x, y, z; };
static thread_local in_three blockIdx, blockDim, threadIdx;
#define __global__
#define __device__ inline
#define __shared__ static

#if defined(REAL_THREADS) || defined(_WIN32)
/* The threads of the block that is running, a thread of the system each: each waits here until all that are still
   running have come. */
struct block_of_threads {
    std::mutex one;
    std::condition_variable all_here;
    int running = 0, waiting = 0;
    long times = 0;
    void wait() {
        std::unique_lock<std::mutex> held(one);
        const long mine = times;
        if (++waiting >= running) { waiting = 0; times++; all_here.notify_all(); }
        else all_here.wait(held, [&] { return times != mine; });
    }
    void leave() {
        std::unique_lock<std::mutex> held(one);
        running--;
        if (running > 0 && waiting >= running) { waiting = 0; times++; all_here.notify_all(); }
    }
};
static block_of_threads the_block;

template <typename Kernel> static void in_blocks(int blocks, int threads, Kernel kernel) {
    for (int b = 0; b < blocks; b++) {
        the_block.running = threads;
        the_block.waiting = 0;
        std::vector<std::thread> running;
        for (int i = 0; i < threads; i++)
            running.emplace_back([=] { blockIdx.x = b; blockDim.x = threads; threadIdx.x = i; kernel(); the_block.leave(); });
        for (auto& each : running) each.join();
    }
}
#else
/* The threads of the block that is running, all on this one thread of the system: each runs until it waits, and
   hands over to the next still running in the block's order; so one goes on from where it waited only after every
   other has run up to where it waits (or to its end). A thread that ends goes back to ``back``, which starts the
   next; it stays there, and is that thread of the next block too. Which thread is running is said again each time one is handed to: they share the system's thread, and
   with it the place where a kernel reads its numbers. A context is only how a thread begins, on a stack of its
   own; from then on it is left and gone back to by a jump, which asks nothing of the system (a change of contexts
   does, and a pass of a small model changes some millions of times). */
struct block_of_threads {
    static const size_t STACK = 128 * 1024;
    struct place { jmp_buf at; };
    ucontext_t beginning;
    place back;
    std::vector<place> each;
    std::vector<char> begun, ended;
    std::unique_ptr<char[]> stacks;
    size_t stacks_for = 0;
    std::function<void()> kernel;
    int threads = 0, block = 0, current = 0, turn = 1;

    /* The next still running after thread ``i`` in this block's order: ``i`` itself if it is the only one, -1 if none is. */
    int after(int i) const {
        for (int n = 1; n <= threads; n++) {
            const int j = ((i + turn * n) % threads + threads) % threads;
            if (!ended[j]) return j;
        }
        return -1;
    }
    void now(int i) { current = i; blockIdx.x = block; blockDim.x = threads; threadIdx.x = i; }
    void wait() {
        const int me = current, next = after(me);
        if (next == me) return;
        now(next);
        leave(each[me], next);
    }
    /* Leave from here, to come back here, for thread ``next``. */
    __attribute__((noinline)) void leave(place& here, int next) {
        if (_setjmp(here.at)) return;
        if (begun[next]) _longjmp(each[next].at, 1);
        begun[next] = 1;
        getcontext(&beginning);
        beginning.uc_stack.ss_sp = stacks.get() + (size_t)next * STACK;
        beginning.uc_stack.ss_size = STACK;
        beginning.uc_link = nullptr;
        makecontext(&beginning, a_thread, 0);
        setcontext(&beginning);
    }
    static void a_thread();
    void run(int b, int so_many) {
        block = b; threads = so_many; turn = b % 2 ? -1 : 1;
        ended.assign(threads, 0);
        if (stacks_for < (size_t)threads) {
            stacks.reset(new char[(size_t)threads * STACK]);
            stacks_for = threads;
            each.resize(threads);
            begun.assign(threads, 0);
        }
        for (int next = turn > 0 ? 0 : threads - 1; next >= 0; next = after(current)) {
            now(next);
            leave(back, next);  /* comes back when a thread has ended: ``current`` is that one */
        }
    }
};
static block_of_threads the_block;
void block_of_threads::a_thread() {
    for (;;) {
        the_block.kernel();
        the_block.ended[the_block.current] = 1;
        if (!_setjmp(the_block.each[the_block.current].at)) _longjmp(the_block.back.at, 1);
    }
}

template <typename Kernel> static void in_blocks(int blocks, int threads, Kernel kernel) {
    the_block.kernel = kernel;
    for (int b = 0; b < blocks; b++) the_block.run(b, threads);
}
#endif
static inline void __syncthreads() { the_block.wait(); }
struct int4 { int x, y, z, w; };
/* (a block's threads that are the system's own may come here together) */
static inline unsigned long long atomicAdd(unsigned long long* to, unsigned long long more) {
    static std::mutex one;
    std::lock_guard<std::mutex> held(one);
    const unsigned long long was = *to;
    *to += more;
    return was;
}

/* Four pairs of bytes multiplied and added to a sum: one instruction on the card. (AMD's compiler has no such
   word: there the kernels' own text has to say it, and here nothing does it for them.) */
#ifndef AS_AMDS_COMPILER
static inline int __dp4a(int a, int b, int sum) {
    for (int i = 0; i < 4; i++) sum += (int)(signed char)(a >> (8 * i)) * (int)(signed char)(b >> (8 * i));
    return sum;
}
#endif

/* A thread takes the number of the thread ``far`` after it among those it works with (its own, past the last).
   LANES: how many work together. 32 on the cards the kernels were written on; another maker's may be 64, and then a
   thread can be handed the number of one in the next 32. The kernels go by 32s whichever it is: a row's 32 threads
   only ever use what was handed on among themselves. */
#ifndef LANES
#define LANES 32
#endif
static long long handed[1024];
/* The mask says that all 32 take part: one that has ended does not, and a card may stop at that (an RX 9060 XT does). */
static inline void all_there(unsigned first) {
#if !defined(REAL_THREADS) && !defined(_WIN32)
    for (unsigned i = first; i < first + 32; i++)
        if ((int)i >= the_block.threads || the_block.ended[i]) { fprintf(stderr, "a number is handed on among 32 threads of which one has ended, or never was\n"); abort(); }
#endif
}
/* (AMD's compiler takes the mask of the threads meant only as a whole number of 64 bits, and stops at any other.) */
#ifdef AS_AMDS_COMPILER
#define MASKED template <typename Mask, typename T> static inline T
#define MASK Mask
#define MASK_CHECKED static_assert(sizeof(Mask) == 8, "The mask must be a 64-bit integer.")
#else
#define MASKED template <typename T> static inline T
#define MASK unsigned
#define MASK_CHECKED
#endif
MASKED __shfl_down_sync(MASK, T value, int far) {
    MASK_CHECKED;
    const unsigned lane = threadIdx.x;
    all_there(lane - lane % 32);
    handed[lane] = (long long)value;
    the_block.wait();
    const T got = (T)handed[lane % LANES + far < LANES ? lane + far : lane];
    the_block.wait();
    return got;
}

/* A thread takes the number of the thread whose place among those it works with differs from its own in the bits of ``far``. */
MASKED __shfl_xor_sync(MASK, T value, int far) {
    MASK_CHECKED;
    const unsigned lane = threadIdx.x;
    all_there(lane - lane % 32);
    handed[lane] = (long long)value;
    the_block.wait();
    const T got = (T)handed[lane - lane % LANES + ((lane % LANES) ^ (unsigned)far)];
    the_block.wait();
    return got;
}

/* AMD's instruction for the product of two 16 x 16 matrices of signed bytes, added to sums of 32 bits, as an RX 9060
   XT lays the matrices out among a group's 32 threads (``makers.AMD_BYTES_BY_MATRICES`` says how it was found): with
   m = thread % 16 and h = thread / 16, a thread hands in row m of the first matrix and column m of the second, of
   each the 8 bytes 8h..8h+7 (two words, the lowest byte first), and is handed back column m's sums against rows
   8h..8h+7. Every thread of the group has to be there, as on the card. */
#ifdef AS_AMDS_COMPILER
struct words_2 { int v[2]; };
struct words_8 { int v[8]; int& operator[](int i) { return v[i]; } };
static int handed_rows[1024][2], handed_columns[1024][2];
static inline words_8 MATRICES_OF_BYTES(words_2 a, words_2 b, words_8 sums) {
    const unsigned lane = threadIdx.x, first = lane - lane % 32, m = lane % 16, h = lane % 32 / 16;
    all_there(first);
    for (int word = 0; word < 2; word++) { handed_rows[lane][word] = a.v[word]; handed_columns[lane][word] = b.v[word]; }
    the_block.wait();
    for (int i = 0; i < 8; i++)
        for (int half = 0; half < 2; half++)
            for (int k = 0; k < 8; k++)
                sums.v[i] += (int)(signed char)(handed_rows[first + 16 * half + 8 * h + i][k / 4] >> (8 * (k % 4)))
                             * (int)(signed char)(handed_columns[first + 16 * half + m][k / 4] >> (8 * (k % 4)));
    the_block.wait();
    return sums;
}
#define MATRICES_OF_BYTES MATRICES_OF_BYTES  /* (a kernel asks whether there is such a word) */
#endif

/* NVIDIA's instruction for the product of a 16 x 32 matrix of signed bytes and a 32 x 8 one, added to sums of 32 bits
   (here always to nothing), as its manual lays them out among a group's 32 threads (PTX ISA, "Matrix Fragments for
   mma.m16n8k32"; ``makers.NVIDIA_BYTES_BY_MATRICES`` says it over): with g = thread / 4 and t = thread % 4, a thread
   hands in of the first matrix rows g and g + 8, columns 4t..4t+3 (a0, a1) and 16+4t..16+4t+3 (a2, a3), and of the
   second column g, rows 4t..4t+3 (b0) and 16+4t..16+4t+3 (b1); and is handed back rows g and g + 8 against columns
   2t and 2t + 1. Every thread of the group has to be there. */
#ifndef AS_AMDS_COMPILER
static int handed_16[1024][4], handed_8[1024][2];
static inline int bytes_of(int a, int b) {
    int sum = 0;
    for (int j = 0; j < 4; j++) sum += (int)(signed char)(a >> (8 * j)) * (int)(signed char)(b >> (8 * j));
    return sum;
}
static inline void matrices_16_by_8(int& d0, int& d1, int& d2, int& d3, int a0, int a1, int a2, int a3, int b0, int b1, int added) {
    const unsigned lane = threadIdx.x, first = lane - lane % 32, g = lane % 32 / 4, t = lane % 4;
    all_there(first);
    handed_16[lane][0] = a0; handed_16[lane][1] = a1; handed_16[lane][2] = a2; handed_16[lane][3] = a3;
    handed_8[lane][0] = b0; handed_8[lane][1] = b1;
    the_block.wait();
    int sums[4];
    for (int i = 0; i < 4; i++) {
        const unsigned lower = i / 2, column = 2 * t + (i & 1);  /* (row g or g + 8; which of the 8 columns) */
        sums[i] = added;
        for (unsigned tt = 0; tt < 4; tt++)
            sums[i] += bytes_of(handed_16[first + 4 * g + tt][lower], handed_8[first + 4 * column + tt][0])
                       + bytes_of(handed_16[first + 4 * g + tt][2 + lower], handed_8[first + 4 * column + tt][1]);
    }
    the_block.wait();
    d0 = sums[0]; d1 = sums[1]; d2 = sums[2]; d3 = sums[3];
}
#define MATRICES_OF_BYTES_16_BY_8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, none) matrices_16_by_8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, none)
/* The same instruction's form for 16 columns, a 16 x 16 matrix against a 16 x 8 one (PTX ISA, "Matrix Fragments for
   mma.m16n8k16 with integer type"; ``makers.NVIDIA_SIXES_BY_MATRICES`` says it over): a thread hands in of the first
   matrix rows g and g + 8, columns 4t..4t+3 (a0, a1), and of the second column g, rows 4t..4t+3 (b0); and is handed
   back rows g and g + 8 against columns 2t and 2t + 1. */
static int handed_16_of_16[1024][2], handed_8_of_16[1024];
static inline void matrices_16_by_8_of_16(int& d0, int& d1, int& d2, int& d3, int a0, int a1, int b0, int added) {
    const unsigned lane = threadIdx.x, first = lane - lane % 32, g = lane % 32 / 4, t = lane % 4;
    all_there(first);
    handed_16_of_16[lane][0] = a0; handed_16_of_16[lane][1] = a1;
    handed_8_of_16[lane] = b0;
    the_block.wait();
    int sums[4];
    for (int i = 0; i < 4; i++) {
        const unsigned lower = i / 2, column = 2 * t + (i & 1);
        sums[i] = added;
        for (unsigned tt = 0; tt < 4; tt++) sums[i] += bytes_of(handed_16_of_16[first + 4 * g + tt][lower], handed_8_of_16[first + 4 * column + tt]);
    }
    the_block.wait();
    d0 = sums[0]; d1 = sums[1]; d2 = sums[2]; d3 = sums[3];
}
#define MATRICES_OF_BYTES_16_BY_8_OF_16(d0, d1, d2, d3, a0, a1, b0, none) matrices_16_by_8_of_16(d0, d1, d2, d3, a0, a1, b0, none)
#endif
"""
AFTER = r"""
extern "C" void product_of_one_here(const int* weights, const int* values, const whole* steps, const whole* bias, const whole* by, const whole* top,
                                    whole* out, int runs, int rows, int quads, int biased, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { product_of_one(weights, values, steps, bias, by, top, out, runs, rows, quads, biased); });
}
extern "C" void product_of_each_here(const int* weights, const int* values, const whole* steps, const whole* which, const whole* bias, const whole* by,
                                     const whole* top, whole* out, int runs, int positions, int rows, int all_rows, int quads, int biased, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { product_of_each(weights, values, steps, which, bias, by, top, out, runs, positions, rows, all_rows, quads, biased); });
}
extern "C" void runs_ended_here(const int* small, const signed char* scale, const short* less, const int* block_scale, const int* block_less, const int* values,
                                const whole* steps, const whole* offs, const whole* which, const whole* bias, const whole* by, const whole* top, whole* out,
                                int kind, int positions, int rows, int super_blocks, int biased, int apart, int blocks, int threads) {
    in_blocks(blocks, threads, [=] {
        runs_ended(small, scale, less, block_scale, block_less, values, steps, offs, which, bias, by, top, out, kind, positions, rows, super_blocks, biased, apart);
    });
}
extern "C" void ended_here(const int* sums, const whole* steps, const whole* bias, const whole* by, const whole* top, whole* out,
                           int runs, int positions, int rows, int biased, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { ended(sums, steps, bias, by, top, out, runs, positions, rows, biased); });
}
extern "C" void looked_back_here(const whole* q, const whole* key_at, const whole* value_at, const whole* last, const int* exps,
                                 int* kept, whole* mixed, const int* looks, int share, int positions, int head, int row, int by_scores, int fine, int by_mixed,
                                 int stream, int top, int listed, int by_eights, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { looked_back(q, key_at, value_at, last, exps, kept, mixed, share, positions, head, row, by_scores, fine, by_mixed, stream, top, looks, listed, by_eights); });
}
extern "C" void group_keys_here(const whole* small, const whole* sum_at, const whole* keys_at, const whole* begins, const whole* more, const whole* start,
                                const whole* gain, const whole* cos, const whole* sin, int wide, int group, int turned, int by, int unit, int top, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { group_keys(small, sum_at, keys_at, begins, more, start, gain, cos, sin, wide, group, turned, by, unit, top); });
}
extern "C" void groups_scored_here(const whole* q, const whole* keys_at, const whole* whole_groups, whole* order, int queries, int wide, int groups,
                                   int by, int stream, int bits, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { groups_scored(q, keys_at, whole_groups, order, queries, wide, groups, by, stream, bits); });
}
extern "C" void remembered_here(const whole* k, const whole* v, const whole* key_to, const whole* value_to, int units, int head, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { remembered(k, v, key_to, value_to, units, head); });
}
extern "C" void summed_back_here(const whole* entering, const whole* tail_at, const whole* first, const whole* place, const signed char* weights, const whole* by,
                                 whole* out, int positions, int columns, int taps, int stream, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { summed_back(entering, tail_at, first, place, weights, by, out, positions, columns, taps, stream); });
}
extern "C" void tail_kept_here(const whole* entering, const whole* tail_at, const whole* from, const whole* more, const whole* start, int jobs, int columns,
                               int taps, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { tail_kept(entering, tail_at, from, more, start, jobs, columns, taps); });
}
extern "C" void narrowed_here(const whole* v, signed char* values, whole* steps, whole* offs, whole* said, int positions, int cols, int runs, int run, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { narrowed(v, values, steps, offs, said, positions, cols, runs, run); });
}
extern "C" void narrowed_long_here(const whole* v, signed char* values, whole* steps, whole* said, int positions, int cols, int run, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { narrowed_long(v, values, steps, said, positions, cols, run); });
}
extern "C" void mixed_and_narrowed_here(const whole* v, const signed char* signs, signed char* values, whole* steps, whole* said, int positions, int cols, int run, int mix, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { mixed_and_narrowed(v, signs, values, steps, said, positions, cols, run, mix); });
}
extern "C" void times_looked_up_here(const whole* v, const whole* table, const whole* limit, whole* out, int rows, int cols, int apart, int to_table, int by, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { times_looked_up(v, table, limit, out, rows, cols, apart, to_table, by); });
}
extern "C" void multiplied_here(const whole* one, const whole* other, const whole* table, const whole* gain, whole* out, const whole* many, int looked_up, int gains, int by, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { multiplied(one, other, table, gain, out, many, looked_up, gains, by); });
}
extern "C" void experts_added_here(const whole* made, const whole* counts, whole* out, const whole* most, int positions, int chosen, int width, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { experts_added(made, counts, out, most, positions, chosen, width); });
}
extern "C" void streams_read_here(const whole* weighed, const whole* normed, const whole* table, whole* out, int rows, int streams, int width, int by, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { streams_read(weighed, normed, table, out, rows, streams, width, by); });
}
extern "C" void joined_back_here(const whole* h, const whole* made, const whole* back, const whole* most, whole* out, int rows, int streams, int width, int by, int back_by, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { joined_back(h, made, back, most, out, rows, streams, width, by, back_by); });
}
extern "C" void over_root_here(const whole* v, const whole* gain, whole* out, const whole* under, const whole* at_least, int cols, int gains, int bare, int after,
                               int wide, int doubled, int gained, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { over_root(v, gain, out, under, at_least, cols, gains, bare, after, wide, doubled, gained); });
}
extern "C" void matrix_kept_here(const whole* k, const whole* q, const whole* v, const whole* written, const whole* keeps, const whole* matrix_at,
                                 const whole* share_at, const whole* coarser_at, const whole* from, const whole* more, const whole* start, whole* read,
                                 int heads, int to_a_key, int key_wide, int wide, int finer_read, int beside, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { matrix_kept(k, q, v, written, keeps, matrix_at, share_at, coarser_at, from, more, start, read, heads, to_a_key, key_wide, wide, finer_read, beside); });
}
"""


def _several_after() -> str:
    """What calls each of ``card_several``'s kernels a block of threads at a time."""
    one = r"""
extern "C" void runs_of_SEVERAL_here(const int* small, const signed char* scale, const short* less, const int* block_scale, const int* block_less, const int* values,
                                     const whole* steps, const whole* offs, const whole* bias, const whole* by, const whole* top, whole* out,
                                     int kind, int positions, int rows, int super_blocks, int biased, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { runs_of_SEVERAL(small, scale, less, block_scale, block_less, values, steps, offs, bias, by, top, out, kind, positions, rows, super_blocks, biased); });
}
"""
    of_bytes = r"""
extern "C" void bytes_of_SEVERAL_here(const int* small, const int* block_scale, const int* values, const whole* steps, const whole* bias, const whole* by, const whole* top,
                                      whole* out, int positions, int rows, int runs, int biased, int lane_bits, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { bytes_of_SEVERAL(small, block_scale, values, steps, bias, by, top, out, positions, rows, runs, biased, lane_bits); });
}
"""
    of_sixes = r"""
extern "C" void sixes_of_SEVERAL_here(const int* small, const signed char* scale, const int* block_scale, const int* values, const whole* steps, const whole* bias, const whole* by,
                                      const whole* top, whole* out, int positions, int rows, int super_blocks, int biased, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { sixes_of_SEVERAL(small, scale, block_scale, values, steps, bias, by, top, out, positions, rows, super_blocks, biased); });
}
"""
    return "".join((one + of_bytes + of_sixes).replace("SEVERAL", str(size)) for size in card_several.SIZES)


MATRICES_AFTER = {3: r"""
extern "C" void bytes_by_matrices_here(const int* small, const int* block_scale, const int* values, const whole* steps, const whole* bias, const whole* by, const whole* top,
                                       whole* out, int positions, int rows, int runs, int biased, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { bytes_by_matrices(small, block_scale, values, steps, bias, by, top, out, positions, rows, runs, biased); });
}
""", 2: r"""
extern "C" void sixes_by_matrices_here(const int* small, const signed char* scale, const int* block_scale, const int* values, const whole* steps, const whole* bias, const whole* by,
                                       const whole* top, whole* out, int positions, int rows, int super_blocks, int biased, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { sixes_by_matrices(small, scale, block_scale, values, steps, bias, by, top, out, positions, rows, super_blocks, biased); });
}
"""}

# The kernels that sum each position against the rows of one matrix among several, by kind of run
# (``card_several.EACH_BY_MATRICES``), and the kernel that lays the pairs for them: a block of threads at a time.
EACH_AFTER = {4: r"""
extern "C" void threes_each_by_matrices_here(const int* small, const signed char* scale, const int* block_scale, const int* values, const whole* steps, const int* table,
                                             const int* of, const int* count, const whole* bias, const whole* by, const whole* top, whole* out,
                                             int chunks, int rows, int super_blocks, int biased, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { threes_each_by_matrices(small, scale, block_scale, values, steps, table, of, count, bias, by, top, out, chunks, rows, super_blocks, biased); });
}
""""", 0: r"""
extern "C" void fours_each_by_matrices_here(const int* small, const signed char* scale, const short* less, const int* block_scale, const int* block_less, const int* values, const whole* steps,
                           const whole* offs, const int* table, const int* of, const int* count, const whole* bias, const whole* by, const whole* top, whole* out,
                           int chunks, int rows, int super_blocks, int biased, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { fours_each_by_matrices(small, scale, less, block_scale, block_less, values, steps, offs, table, of, count, bias, by, top, out, chunks, rows, super_blocks, biased); });
}
""", 1: r"""
extern "C" void fives_each_by_matrices_here(const int* small, const signed char* scale, const short* less, const int* block_scale, const int* block_less, const int* values, const whole* steps,
                           const whole* offs, const int* table, const int* of, const int* count, const whole* bias, const whole* by, const whole* top, whole* out,
                           int chunks, int rows, int super_blocks, int biased, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { fives_each_by_matrices(small, scale, less, block_scale, block_less, values, steps, offs, table, of, count, bias, by, top, out, chunks, rows, super_blocks, biased); });
}
"""}
LAID_AFTER = r"""
extern "C" void pairs_laid_here(const long long* which, int* table, int* of, int* count, int pairs, int chunks, int matrices, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { pairs_laid(which, table, of, count, pairs, chunks, matrices); });
}
"""


TURNS = ("in one thread", "real threads")  # how a block's threads take turns; the first only where the system has contexts


LANES = 32  # threads that work together on the card stood in for (``BEFORE``)


def built(folder: pathlib.Path, turns: str = TURNS[0], text: str | None = None, lanes: int | None = None, checked: bool = False, as_amd: bool = False) -> ctypes.CDLL:
    """The kernels' text (``card_own``'s, if no other is given) with what stands in for the card around it, compiled into ``folder``.
    ``lanes``: threads that work together (``LANES`` if not said). ``checked``: what the language leaves undefined (a sum past
    what its type holds, a shift it does not define) is written to the error stream when it happens: two compilers may
    make two things of it. Without ``checked``, a sum or product past what its type holds wraps, as it does on a card:
    left to itself a compiler for a processor may keep it in a wider register, and a kernel whose 32-bit product is too
    small on a card would give the right number here. ``as_amd``: the text is taken as AMD's compiler takes it, as far as that is known from its headers:
    it has no product of four pairs of bytes and takes a mask of 64 bits only, and reads first what AMD's maker says before a kernel's text (``makers.Amd.kernel_prelude``)."""
    compiler, _, system, suffix = forward.compiling()
    told_first = makers.Amd(None).kernel_prelude() if as_amd else ""
    (folder / "kernels.cpp").write_text(BEFORE + told_first + (card_own.SOURCE + AFTER if text is None else text))
    plus = [*compiler[:-1], "c++"]  # the same compiler, taking C++
    out = folder / f"kernels{suffix}"
    how = {"in one thread": ["-Wno-deprecated-declarations"], "real threads": ["-DREAL_THREADS"]}[turns]
    more = [f"-DLANES={LANES if lanes is None else lanes}", *(["-fsanitize=undefined", "-fno-omit-frame-pointer"] if checked else ["-fwrapv"]), *(["-DAS_AMDS_COMPILER"] if as_amd else [])]
    subprocess.run([*plus, "-std=c++17", "-O1", "-shared", "-pthread", *how, *more, "-o", str(out), str(folder / "kernels.cpp"), *system], check=True)
    return ctypes.CDLL(str(out))


@functools.cache
def here(t, turns: str = TURNS[0], lanes: int | None = None, checked: bool = False, as_amd: bool = False) -> OnAProcessor:
    """The kernels built once for this run of the tests, for tensors of ``t`` (PyTorch)."""
    return OnAProcessor(built(pathlib.Path(tempfile.mkdtemp(prefix="kernels_")), turns, lanes=lanes, checked=checked, as_amd=as_amd), t)


# The kernel that holds a thread's numbers of a kept matrix through a pass (``card_own.KEPT_HELD``): a block of
# threads at a time, as ``matrix_kept_here``.
KEPT_HELD_AFTER = r"""
extern "C" void matrix_kept_held_here(const whole* k, const whole* q, const whole* v, const whole* written, const whole* keeps, const whole* matrix_at,
                                      const whole* share_at, const whole* coarser_at, const whole* from, const whole* more, const whole* start, whole* read,
                                      int heads, int to_a_key, int key_wide, int wide, int finer_read, int beside, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { matrix_kept_held(k, q, v, written, keeps, matrix_at, share_at, coarser_at, from, more, start, read, heads, to_a_key, key_wide, wide, finer_read, beside); });
}
"""
KEPT = ("matrix_kept", "matrix_kept_held")


@functools.cache
def _kept_built(text: str) -> ctypes.CDLL:
    """A text of ``card_own``'s kernels, with or without the kernel that holds a kept matrix's numbers after it, built for this processor."""
    return built(pathlib.Path(tempfile.mkdtemp(prefix="kernels_")), text=text + AFTER + (KEPT_HELD_AFTER if "void matrix_kept_held(" in text else ""))


class KeptAsAMaker:
    """What ``card_own.OwnKernels`` is made with here to see which kernel it takes a layer's kept matrices by: a
    maker whose kernels for them (``KEPT``) are the text it is handed, built for this processor and started as a
    card's are. ``kept_held``: the shapes it says its cards were timed with (``makers.Maker.kept_held``). No
    other kernel is made: one that is started says so."""

    def __init__(self, kept_held=frozenset()) -> None:
        self.kept_held = kept_held

    def compile_kernel(self, text: str, name: str):
        if name not in KEPT:
            def not_made(*given, **named):
                raise AssertionError(f"the kernel {name} is not made by what stands in for a maker here")
            return not_made
        kernel = getattr(_kept_built(text), f"{name}_here")

        def started(grid, block, args):
            tensors, numbers = args[:12], args[12:]
            assert all(tensor.device.type == "cpu" and tensor.is_contiguous() for tensor in tensors)
            read = tensors[-1]
            guarded = read.new_full((read.numel() + 3,), -7)
            guarded[:read.numel()] = read.reshape(-1)
            kernel(*(ctypes.c_void_p(tensor.data_ptr()) for tensor in (*tensors[:-1], guarded)), *numbers, grid[0], block[0])
            assert (guarded[read.numel():] == -7).all(), "the kernel wrote past its positions"
            read.copy_(guarded[:read.numel()].reshape(read.shape))
        return started


@functools.cache
def several_here(t, from_: int = 2, most: int | None = None, turns: str = TURNS[0], of_their_own: tuple = (), as_amd: bool = False, by_matrices: tuple = (),
                 each_by_matrices: tuple = ()):
    """``here`` with the kernels for several positions at once before it (``card_several.SeveralAtOnce``), their
    text built by itself as a card builds it, and run on this processor. Three places past what a kernel may
    write are looked at after each call. ``of_their_own``: the kinds of run that go by the kernel of their own. ``as_amd``:
    their text taken as AMD's compiler takes it (``built``). ``by_matrices``: pairs of a kind of run and a maker's kernel
    for the matrix instruction (``makers.ByMatrices``) that the kind goes by from the rows and positions it says:
    AMD's with ``as_amd``, else NVIDIA's (each instruction has something standing in for it here). ``each_by_matrices``:
    the same for the kernels that sum each position against the rows of one matrix among several; the kernel that lays
    the pairs for one is built with it (three places past each of its tables are looked at after a laying)."""
    theirs = "".join(card_several.for_sizes(text) for _, text, _ in card_several.OF_THEIR_OWN.values())  # (on a card each is compiled by itself)
    of_matrices = "".join(spec.text + MATRICES_AFTER[kind] for kind, spec in by_matrices) + "".join(spec.text + EACH_AFTER[kind] for kind, spec in each_by_matrices)
    assert len({spec.positions for _, spec in each_by_matrices}) <= 1, "one laying kernel is built here: the kernels it lays for are to take chunks of the same places"
    of_matrices += "".join(card_several.laid_text(spec.positions) + LAID_AFTER for _, spec in each_by_matrices[:1])
    lib = built(pathlib.Path(tempfile.mkdtemp(prefix="kernels_")), turns, card_several.SOURCE + theirs + of_matrices + _several_after(), as_amd=as_amd)
    own = here(t, turns)

    def starts(name):
        def started(size, tensors, numbers, blocks):
            *before, out = [tensor.contiguous() for tensor in tensors]
            assert all(tensor.device.type == "cpu" for tensor in tensors)
            guarded = t.full((out.numel() + 3,), -7, dtype=t.int64)
            getattr(lib, f"{name}_of_{size}_here")(*(ctypes.c_void_p(tensor.data_ptr()) for tensor in (*before, guarded)), *numbers, blocks, card_several.BLOCK)
            assert (guarded[out.numel():] == -7).all(), "the kernel wrote past its rows"
            out.copy_(guarded[:out.numel()].reshape(out.shape))
        return started

    def matrices_start(name):
        def started(tensors, numbers, blocks):
            *before, out = [tensor.contiguous() for tensor in tensors]
            guarded = t.full((out.numel() + 3,), -7, dtype=t.int64)
            getattr(lib, f"{name}_here")(*(ctypes.c_void_p(tensor.data_ptr()) for tensor in (*before, guarded)), *numbers, blocks, card_several.BLOCK)
            assert (guarded[out.numel():] == -7).all(), "the kernel wrote past its rows"
            out.copy_(guarded[:out.numel()].reshape(out.shape))
        return started

    def lays(tensors, numbers):
        which, *tables = [tensor.contiguous() for tensor in tensors]
        guarded = [t.full((table.numel() + 3,), -7, dtype=t.int32) for table in tables]
        lib.pairs_laid_here(*(ctypes.c_void_p(tensor.data_ptr()) for tensor in (which, *guarded)), *numbers, 1, card_several.BLOCK)
        assert all((one[table.numel():] == -7).all() for one, table in zip(guarded, tables)), "the laying wrote past a table"
        for one, table in zip(guarded, tables):
            table.copy_(one[:table.numel()].reshape(table.shape))

    return card_several.SeveralAtOnce(own, starts("runs"), t, "cpu", from_, most, of_their_own={kind: starts(card_several.OF_THEIR_OWN[kind][0]) for kind in of_their_own},
                                      by_matrices={kind: (matrices_start(card_several.BY_MATRICES[kind][0]), spec) for kind, spec in by_matrices},
                                      each_by_matrices={kind: (matrices_start(card_several.EACH_BY_MATRICES[kind][0]), spec, lays) for kind, spec in each_by_matrices})


class OnAProcessor:
    """What ``card_own.OwnKernels`` gives, by the same text run on this processor: called the same way, with
    tensors in the processor's memory."""

    at = staticmethod(card_own.OwnKernels.at)

    def __init__(self, lib: ctypes.CDLL, t) -> None:
        self.lib, self.t = lib, t

    def _call(self, kernel, tensors, *numbers, as_they_lie=False) -> None:
        """Hand the kernel where each tensor lies. Each is kept until the kernel is done: a copy made here only to
        have it lie in one piece would otherwise be given back while the kernel still reads it. ``as_they_lie``: no
        copy is made (the kernel is told how far apart rows are)."""
        held = [tensor.contiguous() for tensor in tensors] if not as_they_lie else tensors
        assert all(tensor.device.type == "cpu" for tensor in held)
        kernel(*(ctypes.c_void_p(tensor.data_ptr()) for tensor in held), *numbers)
        del held

    def _whole(self, value):
        return self.t.tensor([value], dtype=self.t.int64)

    def product_of_one(self, held, values, steps, limit: int):
        t = self.t
        runs, rows, wide = held["bytes"].shape
        top, out = self._whole(limit), t.full((1, rows + 3), -7, dtype=t.int64)  # three more than are written
        self._call(self.lib.product_of_one_here, [held["bytes"], values, steps, held.get("b", top), held["by"], top, out],
                   runs, rows, wide // 4, int("b" in held), (rows * 32 + card_own.BLOCK - 1) // card_own.BLOCK, card_own.BLOCK)
        assert (out[0, rows:] == -7).all(), "the kernel wrote past its rows"
        return out[:, :rows].clone()

    def product_of_each(self, held, values, steps, which, limit: int):
        t = self.t
        runs, all_rows, wide = held["bytes"].shape
        rows, positions = held["rows"], values.shape[1]
        top, out = self._whole(limit), t.full((positions * rows + 3,), -7, dtype=t.int64)  # three more than are written
        self._call(self.lib.product_of_each_here, [held["bytes"], values, steps, which, held.get("b", top), held["by"], top, out],
                   runs, positions, rows, all_rows, wide // 4, int("b" in held), (positions * rows * 32 + card_own.BLOCK - 1) // card_own.BLOCK, card_own.BLOCK)
        assert (out[positions * rows:] == -7).all(), "the kernel wrote past its rows"
        return out[:positions * rows].reshape(positions, rows).clone()

    def runs_ended(self, held, values, steps, offs, limit: int, which=None):
        t, packed = self.t, held["runs"]
        rows, positions = packed["small"].shape[0] if which is None else held["rows"], values.shape[0]
        top, out = self._whole(limit), t.full((positions * rows + 3,), -7, dtype=t.int64)  # three more than are written
        self._call(self.lib.runs_ended_here, [packed["small"], packed.get("run.scale", top), packed.get("run.less", top), packed["block.scale"], packed.get("block.less", top),
                                              values, steps, offs, top if which is None else which, held.get("b", top), held["by"], top, out],
                   packed["kind"], positions, rows, packed["block.scale"].shape[1], int("b" in held), int(which is not None),
                   card_own.blocks_for_rows(packed["kind"], positions, rows), card_own.BLOCK)
        assert (out[positions * rows:] == -7).all(), "the kernel wrote past its rows"
        return out[:positions * rows].reshape(positions, rows).clone()

    def narrowed(self, v, runs: int, run: int, said):
        t = self.t
        positions, cols = v.shape
        values = t.full((positions * runs * run + 3,), -7, dtype=t.int8)  # three more than are written
        steps, offs = (t.full((positions * runs + 3,), -7, dtype=t.int64) for _ in range(2))
        self._call(self.lib.narrowed_here, [v, values, steps, offs, said], positions, cols, runs, run,
                   (positions * runs * 32 + card_own.BLOCK - 1) // card_own.BLOCK, card_own.BLOCK)
        assert all((out[many:] == -7).all() for out, many in ((values, positions * runs * run), (steps, positions * runs), (offs, positions * runs))), "the kernel wrote past its places"
        return values[:positions * runs * run].reshape(positions, runs * run).clone(), steps[:positions * runs].reshape(positions, runs).clone(), offs[:positions * runs].reshape(positions, runs).clone()

    def narrowed_long(self, v, runs: int, run: int, said):
        t, positions = self.t, v.shape[0]
        many = runs * positions
        values, steps = t.full((many * run + 3,), -7, dtype=t.int8), t.full((many + 3,), -7, dtype=t.int64)  # three more than are written
        self._call(self.lib.narrowed_long_here, [v.contiguous(), values, steps, said], positions, v.shape[1], run, many, card_own.threads_to_a_row(run))
        assert (values[many * run:] == -7).all() and (steps[many:] == -7).all(), "the kernel wrote past its places"
        return values[:many * run].reshape(runs, positions, run).clone(), steps[:many].reshape(runs, positions).clone()

    def mixed_and_narrowed(self, v, signs, mix: int, runs: int, run: int, said):
        t, positions = self.t, v.shape[0]
        many = runs * positions
        values, steps = t.full((many * run + 3,), -7, dtype=t.int8), t.full((many + 3,), -7, dtype=t.int64)  # three more than are written
        self._call(self.lib.mixed_and_narrowed_here, [v.contiguous(), signs, values, steps, said], positions, v.shape[1], run, mix, many, card_own.threads_to_mix(run, mix))
        assert (values[many * run:] == -7).all() and (steps[many:] == -7).all(), "the kernel wrote past its places"
        return values[:many * run].reshape(runs, positions, run).clone(), steps[:many].reshape(runs, positions).clone()

    def times_looked_up(self, v, table, limit, to_table: int, by: int):
        rows, cols = v.shape
        out = self.t.full((rows * cols + 3,), -7, dtype=self.t.int64)  # three more than are written
        self._call(self.lib.times_looked_up_here, [v, table, limit, out], rows, cols, v.stride(0), to_table, by, -(-rows * cols // card_own.BLOCK), card_own.BLOCK, as_they_lie=True)
        assert (out[rows * cols:] == -7).all(), "the kernel wrote past its rows"
        return out[:rows * cols].reshape(rows, cols).clone()

    def experts_added(self, made, counts, most):
        positions, chosen = counts.shape
        width = made.shape[1]
        out = self.t.full((positions * width + 3,), -7, dtype=self.t.int64)  # three more than are written
        self._call(self.lib.experts_added_here, [made.contiguous(), counts.contiguous(), out, most], positions, chosen, width, -(-positions * width // card_own.BLOCK), card_own.BLOCK)
        assert (out[positions * width:] == -7).all(), "the kernel wrote past its places"
        return out[:positions * width].reshape(positions, width).clone()

    def multiplied(self, one, other, table, gain, many, by: int):
        out = self.t.full((one.numel() + 3,), -7, dtype=self.t.int64)  # three more than are written
        self._call(self.lib.multiplied_here, [one.contiguous(), other.contiguous(), many if table is None else table, many if gain is None else gain.contiguous(), out, many],
                   int(table is not None), 0 if gain is None else gain.numel(), by, -(-one.numel() // card_own.BLOCK), card_own.BLOCK)
        assert (out[one.numel():] == -7).all(), "the kernel wrote past its places"
        return out[:one.numel()].reshape(one.shape).clone()

    def streams_read(self, weighed, normed, table, streams: int, by: int):
        rows, width = normed.shape[0], normed.shape[1] // streams
        out = self.t.full((rows * width + 3,), -7, dtype=self.t.int64)  # three more than are written
        self._call(self.lib.streams_read_here, [weighed.contiguous(), normed.contiguous(), table, out], rows, streams, width, by, -(-rows * width // card_own.BLOCK), card_own.BLOCK)
        assert (out[rows * width:] == -7).all(), "the kernel wrote past its places"
        return out[:rows * width].reshape(rows, width).clone()

    def joined_back(self, h, made, back, most, by: int, back_by: int):
        rows, streams = back.shape
        out = self.t.full((h.numel() + 3,), -7, dtype=self.t.int64)  # three more than are written
        self._call(self.lib.joined_back_here, [h.contiguous(), made.contiguous(), back.contiguous(), most, out], rows, streams, h.shape[1] // streams, by, back_by,
                   -(-h.numel() // card_own.BLOCK), card_own.BLOCK)
        assert (out[h.numel():] == -7).all(), "the kernel wrote past its places"
        return out[:h.numel()].reshape(h.shape).clone()

    def over_root(self, v, gain, floor, least, bare: int, after: int, wide: bool, doubled: bool):
        t, cols = self.t, v.shape[-1]
        told = floor if gain is None else gain.contiguous()
        out = t.full((v.numel() + 3,), -7, dtype=t.int64)  # three more than are written
        self._call(self.lib.over_root_here, [v.contiguous(), told, out, floor, least], cols, told.numel(), bare, after, int(wide), int(doubled),
                   int(gain is not None), v.numel() // cols, card_own.threads_to_a_row(cols))
        assert (out[v.numel():] == -7).all(), "the kernel wrote past its rows"
        return out[:v.numel()].reshape(v.shape).clone()

    def ended(self, held, sums, steps, limit: int):
        t = self.t
        runs, positions, rows = sums.shape
        top, out = self._whole(limit), t.full((positions * rows + 3,), -7, dtype=t.int64)
        self._call(self.lib.ended_here, [sums, steps, held.get("b", top), held["by"], top, out], runs, positions, rows, int("b" in held),
                   (positions * rows + card_own.BLOCK - 1) // card_own.BLOCK, card_own.BLOCK)
        assert (out[positions * rows:] == -7).all(), "the kernel wrote past its rows"
        return out[:positions * rows].reshape(positions, rows).clone()

    def looked_back(self, q, key_at, value_at, last, exps, row: int, by_scores: int, fine: int, by_mixed: int, looks=None):
        t = self.t
        heads, share, positions, head = q.shape
        units = heads * share * positions
        kept = t.zeros((units, row), dtype=t.int32)
        mixed = t.full((units * head + 3,), -7, dtype=t.int64)
        self._call(self.lib.looked_back_here, [q, key_at, value_at, last, exps, kept, mixed, exps if looks is None else looks], share, positions, head, row,
                   by_scores, fine, by_mixed, card_own.STREAM, card_own.TOP, int(looks is not None), int(card_own.by_eights(head)), units, card_own.threads_to_look(head))
        assert (mixed[units * head:] == -7).all(), "the kernel wrote past its units"
        return mixed[:units * head].reshape(heads, share, positions, head).clone()

    def group_keys(self, small, sum_at, keys_at, begins, more, start, gain, cos, sin, group: int, turned: int, by: int) -> None:
        wide = small.shape[1]
        self._call(self.lib.group_keys_here, [small, sum_at, keys_at, begins, more, start, gain, cos, sin], wide, group, turned, by, card_own.UNIT, card_own.TOP,
                   sum_at.shape[0], -(-wide // 32) * 32)

    def groups_scored(self, q, keys_at, whole_groups, groups: int, by: int, bits: int):
        t = self.t
        positions, queries, wide = q.shape
        order = t.full((positions * groups + 3,), -7, dtype=t.int64)
        self._call(self.lib.groups_scored_here, [q, keys_at, whole_groups, order], queries, wide, groups, by, card_own.STREAM, bits, positions, min(1024, -(-groups // 32) * 32))
        assert (order[positions * groups:] == -7).all(), "the kernel wrote past its positions"
        return order[:positions * groups].reshape(positions, groups).clone()

    def remembered(self, k, v, key_to, value_to) -> None:
        units, head = k.shape
        self._call(self.lib.remembered_here, [k, v, key_to, value_to], units, head, (units * head + card_own.BLOCK - 1) // card_own.BLOCK, card_own.BLOCK)

    def summed_back(self, entering, tail_at, first, place, weights, by):
        t = self.t
        positions, columns = entering.shape
        out = t.full((positions * columns + 3,), -7, dtype=t.int64)
        self._call(self.lib.summed_back_here, [entering, tail_at, first, place, weights, by, out], positions, columns, weights.shape[1], card_own.STREAM,
                   (positions * columns + card_own.BLOCK - 1) // card_own.BLOCK, card_own.BLOCK)
        assert (out[positions * columns:] == -7).all(), "the kernel wrote past its positions"
        return out[:positions * columns].reshape(positions, columns).clone()

    def tail_kept(self, entering, tail_at, begins, more, start, taps: int) -> None:
        jobs, columns = tail_at.shape[0], entering.shape[1]
        self._call(self.lib.tail_kept_here, [entering, tail_at, begins, more, start], jobs, columns, taps, (jobs * columns + card_own.BLOCK - 1) // card_own.BLOCK, card_own.BLOCK)

    def matrix_kept(self, k, q, v, written, keeps, matrix_at, share_at, coarser_at, begins, more, start, finer_read: int):
        t = self.t
        positions, heads, wide = v.shape
        key_heads, key_wide = k.shape[1:]
        read = t.zeros((positions * heads * wide + 3,), dtype=t.int64)
        read[positions * heads * wide:] = -7
        self._call(self.lib.matrix_kept_here, [k, q, v, written, keeps, matrix_at, share_at, coarser_at, begins, more, start, read],
                   heads, heads // key_heads, key_wide, wide, finer_read, card_own.beside(wide), matrix_at.shape[0] * heads, card_own.threads_to_keep(wide))
        assert (read[positions * heads * wide:] == -7).all(), "the kernel wrote past its positions"
        return read[:positions * heads * wide].reshape(positions, heads, wide).clone()
