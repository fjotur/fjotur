"""The steps by which a position's attention chooses the places it looks at, by the library's operations.

A card's own kernels compute these where each job's memory lies (``card_own``: ``group_keys``,
``groups_scored``). These are the same two steps of the jobs' memories side by side, as tensors, for a device
that has no such kernels: what the reference defines (``integer_spec.Choosing``).

Nothing here is written where it lies: each function gives what a job remembers afterwards, and whoever calls it
keeps that. Neither step goes a position after another: a group's key is made of the sum of its positions' small
keys, whole numbers added up in any order, and a group's score is of that key alone.
"""
from __future__ import annotations


def slots(positions: int, group: int) -> int:
    """How many groups a job's ``positions`` of one pass can lie in, from the one it stands in on."""
    return (positions + group - 1) // group + 1


def group_keys(t, small, sums, keys, begins, more, start, group: int, key_of):
    """The positions' small keys joined to their groups: what each job remembers afterwards, the sum of the group
    it stands in (jobs x a key's width) and its groups' keys (of the kind they were). ``keys``: jobs x groups x a
    key's width, each job's from the group it stands in as the pass begins on (``start`` // ``group``), as many
    as its positions can lie in (``slots``; fewer where its memory ends before that).

    ``small``: positions x a key's width. A job's ``more`` positions of this pass begin at ``begins``, after the
    ``start`` it had read; a job with none keeps what it had. A position that is a group's first begins the sum
    anew, the others add to it, and a group whose last position is read gets its key: ``key_of`` of the sums
    (some x a key's width) and of the place of each one's group's first position, which gives the sum brought to
    length one, with its gains, turned as that position is. The sum stays as it is after the last position read:
    of a group made whole as of one that is not."""
    jobs, wide = sums.shape
    most = int(more.max()) if jobs else 0
    if not most:
        return sums, keys
    turn = t.arange(most, device=small.device)[None, :]
    has = turn < more[:, None]
    first = t.div(start, group, rounding_mode="floor")  # the group each job stands in as the pass begins
    lie_in = slots(most, group)
    slot = t.where(has, t.div(start[:, None] + turn, group, rounding_mode="floor") - first[:, None], t.zeros_like(turn))
    read = t.where(has[:, :, None], small[t.clamp(begins[:, None] + turn, max=small.shape[0] - 1)], t.zeros_like(sums[:, None, :]))
    summed = t.zeros((jobs, lie_in, wide), dtype=sums.dtype, device=sums.device).scatter_add(1, slot[:, :, None].expand(jobs, most, wide), read)
    goes_on = ((start % group != 0) & (more > 0))[:, None]  # the group it stood in had positions read before the pass
    summed = t.cat([summed[:, :1] + t.where(goes_on, sums, t.zeros_like(sums))[:, None, :], summed[:, 1:]], 1)
    within = t.arange(lie_in, device=small.device)
    number = first[:, None] + within[None, :]
    end = start + more
    whole = (number + 1) * group <= end[:, None]  # (none of a job that has no position in the pass: the group it stands in ends past where it stands)
    made = key_of(summed.reshape(jobs * lie_in, wide), (number * group).reshape(jobs * lie_in)).reshape(jobs, lie_in, wide).to(keys.dtype)
    # (a group that is not made whole stays as it stood; one past what is handed over cannot be whole: a job's
    # memory has a group for every position it has room for)
    have = min(lie_in, keys.shape[1])
    kept = t.cat([t.where(whole[:, :have, None], made[:, :have], keys[:, :have]), keys[:, have:]], 1)
    last = (t.div(t.clamp(end - 1, min=0), group, rounding_mode="floor") - first)[:, None, None].expand(jobs, 1, wide)
    return t.where((more > 0)[:, None], summed.gather(1, last)[:, 0], sums), kept


def groups_scored(t, q, keys, whole, by, bits: int, limit: int, shift, products):
    """The whole number each position orders its job's groups by, positions x groups: a group's score with its
    number under it, so that of groups scored alike the earlier is the larger, and no two are alike; -1 for a
    group that is not whole yet.

    ``q``: positions x queries x a key's width, each position's small queries; ``keys``: its job's groups' keys,
    groups x a key's width where the positions are one job's, else positions x groups x a key's width;
    ``whole``: how many of its job's groups are whole once each position is read. A group's score is the sum
    over a position's queries of what each makes of the group's key, shifted by ``by`` (``shift``), within
    ``limit`` and not below nothing. ``products``: every one of the queries against every one of the keys, the
    sums of their numbers' products to the last unit, positions x queries x groups (a card need not have floating
    point of 64 bits, which would hold them: the caller says how they are summed exactly there)."""
    groups = keys.shape[-2]
    each = t.clamp(shift(products(q, keys), by), -limit, limit).clamp(min=0).sum(dim=1)
    number = t.arange(groups, device=q.device)
    return t.where(number[None, :] < whole[:, None], each * (1 << bits) + ((1 << bits) - 1 - number), t.full_like(each, -1))
