"""The steps of a layer that keeps a matrix which go position by position in a job's own order, by the library's
operations.

A card's own kernels compute these where each job's memory lies (``card_own``: ``summed_back``, ``matrix_kept``,
``tail_kept``), which takes a maker whose runtime compiles a kernel written by hand. These are the same three
steps of the jobs' memories side by side, as tensors, for a device that has no such kernels: what the reference
defines (``integer_spec.a_position_at_a_time`` and the sums over the positions before of ``integer_spec.Matrix``),
each rounding as the text every core carries has it (``rounding.h``: the numbers below are its).

Nothing here is written where it lies: each function gives what a job remembers afterwards, and whoever calls it
keeps that. A position after another is a turn of a loop here (what a position does to a matrix depends on what
the one before left, and on nothing that can be worked out ahead: whether it is halved or faded is the numbers'
own), over every job and head at once.
"""
from __future__ import annotations

ALL_OF_IT = 1 << 31  # a share of all of a matrix; a half of it is the least a share stays at
LIMIT = 2**31 - 1  # of a number of a matrix, and of what is written before the share divides it
ROOM = 1 << 30  # the most a number of a matrix is when a position begins
COARSEST = 12  # how many times a matrix can have been halved
MAKES_ROOM = 5  # how many times at most a matrix is halved for what one position writes


def _down(n, by: int):
    """n / 2^by to the nearest whole number, halves upward, ``by`` above nothing."""
    return (n + (1 << (by - 1))) >> by


def _shift(t, n, by):
    """n / 2^by to the nearest whole number, halves upward; ``by`` a tensor, of either sign."""
    down, up = t.clamp(by, min=0), t.clamp(-by, min=0)
    half = t.where(by > 0, t.ones_like(by) << t.clamp(down - 1, min=0), t.zeros_like(by))
    return ((n + half) >> down) << up


def summed_back(t, entering, tails, job, first, place, weights, by, stream: int):
    """Every column of the positions' queries, keys and values summed with the same column of the positions
    before it, positions x columns.

    ``entering``: positions x columns, what each position's were summed to. A position's earlier ones are its
    job's: those of this pass from ``first`` on (for each position, the first of the pass that is its job's),
    before those what the job remembers of its last ones (``tails``: jobs x taps - 1 x columns, the earliest
    first; ``job``: each position's), and before the text's first position nothing (``place``: each position's
    place in its text). ``weights``: columns x taps, the earliest position's first, the position's own last;
    ``by``: the shift after each column's sum; ``stream``: what a sum is cut off at."""
    positions, taps = entering.shape[0], weights.shape[1]
    here, weights = t.arange(positions, device=entering.device), weights.to(t.int64)
    total = entering * weights[:, taps - 1]
    for back in range(1, taps):
        earlier = entering[t.clamp(here - back, min=0)]
        remembered = tails[job, t.clamp(taps - 1 - back + here - first, 0, taps - 2)].to(t.int64)
        nothing_before = t.zeros_like(earlier)
        value = t.where((here - back >= first)[:, None], earlier, t.where((place - back >= 0)[:, None], remembered, nothing_before))
        total = total + value * weights[:, taps - 1 - back]
    return t.clamp(_shift(t, total, by), -stream, stream)


def tail_kept(t, entering, tails, begins, more, start):
    """What each job's last positions were summed to, for the positions that come after them: ``tails`` as it
    stands once the pass's positions are read (jobs x taps - 1 x columns, of the kind it was).

    A job's ``more`` positions of this pass begin at ``begins``, after the ``start`` it had read: its last
    taps - 1 are the end of those and of what it remembered, and where that reaches back past the text's first
    position, nothing. A job with no position in the pass keeps what it had."""
    jobs, rows, _ = tails.shape
    if not rows:
        return tails
    row = t.arange(rows, device=tails.device)[None, :]
    back, count = rows - row, more[:, None]  # a row: the position so many before the next one to come
    of_the_pass = entering[t.clamp(begins[:, None] + count - back, 0, entering.shape[0] - 1)].to(tails.dtype)
    further_on = tails[t.arange(jobs, device=tails.device)[:, None], t.clamp(row + count, max=rows - 1)]
    remembered = t.where((start[:, None] + count - back >= 0)[:, :, None], further_on, t.zeros_like(further_on))
    return t.where((more > 0)[:, None, None], t.where((back <= count)[:, :, None], of_the_pass, remembered), tails)


def matrix_kept(t, k, q, v, written, keeps, matrices, shares, coarser, begins, more, start, finer_read: int, turns: int | None = None):
    """Every head of every job through its positions of the pass, in order: what each position reads
    (positions x heads x a value's width), and the jobs' matrices, shares and how coarse they stand afterwards.

    ``k``, ``q``: positions x heads of keys x a key's width, of length one; ``v``: positions x heads x a value's
    width; ``written``, ``keeps``: positions x heads. ``matrices``: jobs x heads x a value's width x a key's
    (32-bit); ``shares``, ``coarser``: jobs x heads. A job's positions of this pass begin at ``begins`` and are
    ``more`` (none for a job that only fills the pass out: it keeps what it had), after the ``start`` it had
    read: a job that had read nothing begins with matrices of nothing, each counting whole. ``turns``: how many
    positions a job has at most, where that is not to be read off ``more`` (a pass of a fixed shape).

    The steps and their order are the reference's (``a_position_at_a_time``), numbered as there."""
    positions, heads, wide = v.shape
    to_a_key = heads // k.shape[1]  # heads of values that a head of keys serves
    anew = ((more > 0) & (start == 0))[:, None]
    kept = t.where(anew[:, :, None, None], t.zeros_like(matrices), matrices).to(t.int64)
    share, coarse = t.where(anew, t.full_like(shares, ALL_OF_IT), shares), t.where(anew, t.zeros_like(coarser), coarser)
    read = v.new_zeros((positions + 1, heads, wide))  # (and a row for the jobs that have no position in a turn)
    for turn in range(int(more.max()) if turns is None else turns):
        has = turn < more
        at = t.where(has, begins + turn, t.zeros_like(begins))
        key, query = (each[at].repeat_interleave(to_a_key, 1)[:, :, None, :] for each in (k, q))  # jobs x heads x 1 x a key's width
        before = kept, share, coarse
        # 1
        once = (kept.abs().amax((2, 3)) > ROOM) & (coarse < COARSEST)
        kept = t.clamp(t.where(once[:, :, None, None], _down(kept, 1), kept), -ROOM, ROOM)
        coarse = coarse + once.to(t.int64)
        # 2
        share = _down(share * keeps[at], 31)
        for _ in range(COARSEST):
            finer = (share <= ALL_OF_IT // 2) & (coarse > 0)
            share, coarse = t.where(finer, share * 2, share), coarse - finer.to(t.int64)
        low = share <= ALL_OF_IT // 2
        kept = t.where(low[:, :, None, None], _down(kept * share[:, :, None, None], 31), kept)
        share = t.where(low, t.full_like(share, ALL_OF_IT), share)
        # 3 and 4
        given = _down(t.clamp(_shift(t, (kept * key).sum(-1), (17 - coarse)[:, :, None]), -LIMIT, LIMIT) * share[:, :, None], 31)
        change = t.clamp(_down((v[at] * 128 - given) * written[at][:, :, None], 16), -LIMIT, LIMIT)
        stored = _down(change * t.div(t.full_like(share, 1 << 62), share, rounding_mode="floor")[:, :, None], 31)
        largest = stored.abs().amax(-1)
        for _ in range(MAKES_ROOM):
            room = (coarse < COARSEST) & (largest >= t.full_like(coarse, ROOM // 4) << coarse)
            kept, coarse = t.where(room[:, :, None, None], _down(kept, 1), kept), coarse + room.to(t.int64)
        # 5 and 6
        kept = t.clamp(kept + _shift(t, key * stored[:, :, :, None], (13 + coarse)[:, :, None, None]), -LIMIT, LIMIT)
        summed = t.clamp(_shift(t, (kept * query).sum(-1), (25 + finer_read - coarse)[:, :, None]), -LIMIT, LIMIT)
        read.index_copy_(0, t.where(has, at, t.full_like(at, positions)), t.clamp(_down(summed * share[:, :, None], 30), -LIMIT, LIMIT))
        kept, share, coarse = t.where(has[:, None, None, None], kept, before[0]), t.where(has[:, None], share, before[1]), t.where(has[:, None], coarse, before[2])
    return read[:positions], kept.to(t.int32), share, coarse
