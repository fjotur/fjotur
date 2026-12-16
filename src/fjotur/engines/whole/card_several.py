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

``SeveralAtOnce`` stands before what gives the card's own kernels (``card_own.OwnKernels``, or anything with its
``runs_ended``) and takes the calls this is for: every position against every row, from ``from_`` positions. Any
other call, and anything else asked of it, goes to what it stands before.
"""

from __future__ import annotations

import warnings

from . import card_own

SIZES = (2, 4, 8, 16)  # positions the 32 threads take at once: a kernel each
# How many at once, by the kind of run, where it is not the most there is a kernel for. Timed on one card (an RTX
# 4070 Ti, the first 20 layers of a 27B model, 2026-12-16): weights of four bits with scales went faster with each
# doubling up to 16; whole bytes (kind 3), whose every thread sums eight words a row for each position, were fastest
# at 8 and no faster at 16 than a position at a time.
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
    if (unit >= (long long)((positions + SEVERAL - 1) / SEVERAL) * rows) return;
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
        for (int far = 16; far > 0; far /= 2) sum += __shfl_down_sync(0xffffffff, sum, far);
        if (lane == 0 && from + p < positions) out[(from + p) * rows + row] = rounds::summed(sum, biased ? bias[row] : 0, by[row], top[0]);
    }
}
'''
SOURCE = card_own.BEGINNING + "".join(ONE.replace("SEVERAL", str(size)) for size in SIZES)


def size_for(positions: int, most: int) -> int:
    """How many positions at once a pass of so many is summed by: the largest of ``SIZES`` that is no more than
    the pass's positions or ``most``."""
    return max(size for size in SIZES if size <= max(SIZES[0], min(positions, most)))


def blocks_for(positions: int, rows: int, size: int) -> int:
    """The blocks of threads such a pass is given: 32 threads to a row of each few positions."""
    return (-(-positions // size) * rows * 32 + BLOCK - 1) // BLOCK


class SeveralAtOnce:
    """Stands before the card's own kernels (``own``) and gives a product's sums against weights kept in runs for
    every position against every row, from ``from_`` positions, by the kernels above, at most ``most`` positions
    at once (if not said: as many as were found fastest for the product's kind of run, ``AT_ONCE``). ``started``:
    what starts the kernel for a count of positions: called with the count, the tensors and numbers the kernel
    takes, and its blocks of threads. Anything else goes to ``own``."""

    def __init__(self, own, started, t, device, from_: int = 2, most: int | None = None) -> None:
        if from_ < 2 or (most is not None and most not in SIZES):
            raise ValueError(f"several positions are two or more, taken {', '.join(map(str, SIZES))} at once; not from {from_}, {most} at once")
        self.own, self.started, self.t, self.device, self.from_, self.most = own, started, t, device, from_, most
        self._tops: dict = {}

    def __getattr__(self, name):
        return getattr(self.own, name)

    @classmethod
    def here(cls, own, t, device, maker, from_: int = 2, most: int | None = None):
        """``own`` with these kernels before it, compiled for the card that is there by ``maker``'s runtime; or
        ``own`` as it is (with a word) where they cannot be made, or where there is no ``own`` to stand before."""
        if own is None:
            return None
        try:
            compiled = {size: maker.compile_kernel(SOURCE, f"runs_of_{size}") for size in SIZES}
        except Exception as error:  # noqa: BLE001  (whatever the compiler or the driver says: the sums go as they went)
            warnings.warn(f"the card's kernel for several positions' sums against weights kept in runs could not be made here ({type(error).__name__}: "
                          f"{str(error)[:200]}): those sums go a position at a time (the same sums, more slowly)", stacklevel=2)
            return own

        def started(size, tensors, numbers, blocks):
            compiled[size](grid=(blocks, 1, 1), block=(BLOCK, 1, 1), args=[*tensors, *numbers])

        return cls(own, started, t, device, from_, most)

    def runs_ended(self, held, values, steps, offs, limit: int, which=None):
        """As ``card_own.OwnKernels.runs_ended``."""
        positions = values.shape[0]
        if which is not None or positions < self.from_:
            return self.own.runs_ended(held, values, steps, offs, limit, which)
        t, packed = self.t, held["runs"]
        rows = packed["small"].shape[0]
        if limit not in self._tops:
            self._tops[limit] = t.tensor([limit], dtype=t.int64, device=self.device)
        out = t.empty((positions, rows), dtype=t.int64, device=self.device)
        nothing = self._tops[limit]  # (what a kind has not is not read)
        size = size_for(positions, AT_ONCE.get(int(packed["kind"]), SIZES[-1]) if self.most is None else self.most)
        self.started(size, [packed["small"], packed.get("run.scale", nothing), packed.get("run.less", nothing), packed["block.scale"], packed.get("block.less", nothing),
                            values, steps, offs, held.get("b", nothing), held["by"], self._tops[limit], out],
                     [packed["kind"], positions, rows, packed["block.scale"].shape[1], int("b" in held)], blocks_for(positions, rows, size))
        return out
