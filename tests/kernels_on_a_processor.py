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
#if !defined(REAL_THREADS) && !defined(_WIN32)
#if defined(__APPLE__)
#define _XOPEN_SOURCE 700  /* without it this system's header refuses to say what a context is */
#define _DARWIN_C_SOURCE
#endif
#include <ucontext.h>
#endif
#include <cmath>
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
   next. Which thread is running is said again each time one is handed to: they share the system's thread, and
   with it the place where a kernel reads its numbers. */
struct block_of_threads {
    static const size_t STACK = 128 * 1024;
    ucontext_t back;
    std::vector<ucontext_t> each;
    std::vector<char> ended;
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
        swapcontext(&each[me], &each[next]);
    }
    static void a_thread();
    void run(int b, int so_many) {
        block = b; threads = so_many; turn = b % 2 ? -1 : 1;
        each.resize(threads);
        ended.assign(threads, 0);
        if (stacks_for < (size_t)threads) { stacks.reset(new char[(size_t)threads * STACK]); stacks_for = threads; }
        for (int i = 0; i < threads; i++) {
            getcontext(&each[i]);
            each[i].uc_stack.ss_sp = stacks.get() + (size_t)i * STACK;
            each[i].uc_stack.ss_size = STACK;
            each[i].uc_link = &back;
            makecontext(&each[i], a_thread, 0);
        }
        for (int next = turn > 0 ? 0 : threads - 1; next >= 0; next = after(current)) {
            now(next);
            swapcontext(&back, &each[next]);  /* comes back when a thread has ended: ``current`` is that one */
        }
    }
};
static block_of_threads the_block;
void block_of_threads::a_thread() {
    the_block.kernel();
    the_block.ended[the_block.current] = 1;
}

template <typename Kernel> static void in_blocks(int blocks, int threads, Kernel kernel) {
    the_block.kernel = kernel;
    for (int b = 0; b < blocks; b++) the_block.run(b, threads);
}
#endif
static inline void __syncthreads() { the_block.wait(); }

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
    handed[lane] = (long long)value;
    the_block.wait();
    const T got = (T)handed[lane - lane % LANES + ((lane % LANES) ^ (unsigned)far)];
    the_block.wait();
    return got;
}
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
                                 int stream, int top, int listed, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { looked_back(q, key_at, value_at, last, exps, kept, mixed, share, positions, head, row, by_scores, fine, by_mixed, stream, top, looks, listed); });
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
extern "C" void narrowed_here(const whole* v, signed char* values, whole* steps, whole* offs, int positions, int cols, int runs, int run, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { narrowed(v, values, steps, offs, positions, cols, runs, run); });
}
extern "C" void matrix_kept_here(const whole* k, const whole* q, const whole* v, const whole* written, const whole* keeps, const whole* matrix_at,
                                 const whole* share_at, const whole* coarser_at, const whole* from, const whole* more, const whole* start, whole* read,
                                 int heads, int to_a_key, int key_wide, int wide, int finer_read, int blocks, int threads) {
    in_blocks(blocks, threads, [=] { matrix_kept(k, q, v, written, keeps, matrix_at, share_at, coarser_at, from, more, start, read, heads, to_a_key, key_wide, wide, finer_read); });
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
    return "".join(one.replace("SEVERAL", str(size)) for size in card_several.SIZES)


TURNS = ("in one thread", "real threads")  # how a block's threads take turns; the first only where the system has contexts


LANES = 32  # threads that work together on the card stood in for (``BEFORE``)


def built(folder: pathlib.Path, turns: str = TURNS[0], text: str | None = None, lanes: int | None = None, checked: bool = False, as_amd: bool = False) -> ctypes.CDLL:
    """The kernels' text (``card_own``'s, if no other is given) with what stands in for the card around it, compiled into ``folder``.
    ``lanes``: threads that work together (``LANES`` if not said). ``checked``: what the language leaves undefined (a sum past
    what its type holds, a shift it does not define) is written to the error stream when it happens: two compilers may
    make two things of it. ``as_amd``: the text is taken as AMD's compiler takes it, as far as that is known from its headers:
    it has no product of four pairs of bytes and takes a mask of 64 bits only, and reads first what AMD's maker says before a kernel's text (``makers.Amd.kernel_prelude``)."""
    compiler, _, system, suffix = forward.compiling()
    told_first = makers.Amd(None).kernel_prelude() if as_amd else ""
    (folder / "kernels.cpp").write_text(BEFORE + told_first + (card_own.SOURCE + AFTER if text is None else text))
    plus = [*compiler[:-1], "c++"]  # the same compiler, taking C++
    out = folder / f"kernels{suffix}"
    how = {"in one thread": ["-Wno-deprecated-declarations"], "real threads": ["-DREAL_THREADS"]}[turns]
    more = [f"-DLANES={LANES if lanes is None else lanes}", *(["-fsanitize=undefined", "-fno-omit-frame-pointer"] if checked else []), *(["-DAS_AMDS_COMPILER"] if as_amd else [])]
    subprocess.run([*plus, "-std=c++17", "-O1", "-shared", "-pthread", *how, *more, "-o", str(out), str(folder / "kernels.cpp"), *system], check=True)
    return ctypes.CDLL(str(out))


@functools.cache
def here(t, turns: str = TURNS[0], lanes: int | None = None, checked: bool = False, as_amd: bool = False) -> OnAProcessor:
    """The kernels built once for this run of the tests, for tensors of ``t`` (PyTorch)."""
    return OnAProcessor(built(pathlib.Path(tempfile.mkdtemp(prefix="kernels_")), turns, lanes=lanes, checked=checked, as_amd=as_amd), t)


@functools.cache
def several_here(t, from_: int = 2, most: int | None = None, turns: str = TURNS[0]):
    """``here`` with the kernels for several positions at once before it (``card_several.SeveralAtOnce``), their
    text built by itself as a card builds it, and run on this processor. Three places past what a kernel may
    write are looked at after each call."""
    lib = built(pathlib.Path(tempfile.mkdtemp(prefix="kernels_")), turns, card_several.SOURCE + _several_after())
    own = here(t, turns)

    def started(size, tensors, numbers, blocks):
        *before, out = [tensor.contiguous() for tensor in tensors]
        assert all(tensor.device.type == "cpu" for tensor in tensors)
        guarded = t.full((out.numel() + 3,), -7, dtype=t.int64)
        getattr(lib, f"runs_of_{size}_here")(*(ctypes.c_void_p(tensor.data_ptr()) for tensor in (*before, guarded)), *numbers, blocks, card_several.BLOCK)
        assert (guarded[out.numel():] == -7).all(), "the kernel wrote past its rows"
        out.copy_(guarded[:out.numel()].reshape(out.shape))

    return card_several.SeveralAtOnce(own, started, t, "cpu", from_, most)


class OnAProcessor:
    """What ``card_own.OwnKernels`` gives, by the same text run on this processor: called the same way, with
    tensors in the processor's memory."""

    at = staticmethod(card_own.OwnKernels.at)

    def __init__(self, lib: ctypes.CDLL, t) -> None:
        self.lib, self.t = lib, t

    def _call(self, kernel, tensors, *numbers) -> None:
        """Hand the kernel where each tensor lies. Each is kept until the kernel is done: a copy made here only to
        have it lie in one piece would otherwise be given back while the kernel still reads it."""
        held = [tensor.contiguous() for tensor in tensors]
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
                   (positions * rows * 32 + card_own.BLOCK - 1) // card_own.BLOCK, card_own.BLOCK)
        assert (out[positions * rows:] == -7).all(), "the kernel wrote past its rows"
        return out[:positions * rows].reshape(positions, rows).clone()

    def narrowed(self, v, runs: int, run: int):
        t = self.t
        positions, cols = v.shape
        values = t.full((positions * runs * run + 3,), -7, dtype=t.int8)  # three more than are written
        steps, offs = (t.full((positions * runs + 3,), -7, dtype=t.int64) for _ in range(2))
        self._call(self.lib.narrowed_here, [v, values, steps, offs], positions, cols, runs, run,
                   (positions * runs * 32 + card_own.BLOCK - 1) // card_own.BLOCK, card_own.BLOCK)
        assert all((out[many:] == -7).all() for out, many in ((values, positions * runs * run), (steps, positions * runs), (offs, positions * runs))), "the kernel wrote past its places"
        return values[:positions * runs * run].reshape(positions, runs * run).clone(), steps[:positions * runs].reshape(positions, runs).clone(), offs[:positions * runs].reshape(positions, runs).clone()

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
        lanes = min(1024, -(-head // 32) * 32)
        self._call(self.lib.looked_back_here, [q, key_at, value_at, last, exps, kept, mixed, exps if looks is None else looks], share, positions, head, row,
                   by_scores, fine, by_mixed, card_own.STREAM, card_own.TOP, int(looks is not None), units, lanes)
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
                   heads, heads // key_heads, key_wide, wide, finer_read, matrix_at.shape[0] * heads, wide)
        assert (read[positions * heads * wide:] == -7).all(), "the kernel wrote past its positions"
        return read[:positions * heads * wide].reshape(positions, heads, wide).clone()
