"""Carrying out training across devices: who computes which update, and how
the copies of a chunk move from one version to the next together.

A chunk that is trained exists as several copies, one per device that holds
it. One of them is writable: it alone decides which updates the chunk takes.
The others follow, by applying exactly what it applied. A copy that did not
follow is at another version, which is another model chunk: nothing here or
elsewhere will use it in place of the others.

This is the plainest way of working together on a step: every device
computes an update on its own share of the data at the same version, and the
updates are applied together, each weighted by how much text it was taken
over. It is the same step one device would take on all the data, so each
step costs what the slowest share costs; whether that reaches a target
quality sooner than the fastest device alone is not something this decides
or checks.

Not here: accepting an update only if a held-out loss improves, updates
computed over several local steps or on an older version, any optimizer but
the plain step, compression, checkpoints.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import count

from .agent import DeviceAgent
from .contract import Array, ChunkRef, Update
from .coordinate import Line, one_pass, stop_and_forget

Copy = tuple[DeviceAgent, ChunkRef]
_ids = count()


def ahead(front: Line, examples: Sequence[tuple], job: str = "features") -> list[tuple[Array, list[int]]]:
    """Turn examples of tokens into examples for the chunk after ``front``:
    the hidden states ``front`` gives for them. ``front`` is not trained, so
    this is plain reading, and any device that holds it can do it."""
    made = []
    for tokens, targets in examples:
        name = f"{job}#{next(_ids)}"
        try:
            made.append((one_pass(front, name, list(tokens)).hidden, list(targets)))
        finally:
            stop_and_forget(front, name)
    return made


@dataclass(frozen=True)
class Stepped:
    """One step taken. ``copies`` is every copy that is at the new version,
    the writable one first; ``left_behind`` names devices whose copy could
    not follow, with why, and ``without`` those whose update did not arrive.
    ``loss`` is the mean over the positions of the updates that were used,
    measured before the step."""

    version: str
    loss: float
    positions: int
    copies: tuple[Copy, ...]
    without: Mapping[str, str]
    left_behind: Mapping[str, str]


def step(
    writer: Copy,
    followers: Sequence[Copy],
    shares: Mapping[str, Sequence[tuple]],
    rate: float,
    job: str = "train",
) -> Stepped:
    """Take one step. ``shares`` gives each device its examples, by device
    name; a device with no share only follows. All compute at once. The
    writable copy must produce its update, or nothing is done; another
    device that fails is left out of this step, and the step is taken with
    what arrived. Every copy must be at the same version."""
    copies = (writer, *followers)
    if len({ref for _, ref in copies}) != 1:
        raise ValueError("the copies are not at the same version")
    if set(shares) - {agent.name for agent, _ in copies}:
        raise ValueError("a share was given to a device that holds no copy")
    updates: dict[str, Update] = {}
    errors: dict[str, Exception] = {}

    def compute(agent: DeviceAgent, ref: ChunkRef) -> None:
        try:
            updates[agent.name] = agent.train_step(f"{job}#{next(_ids)}", ref, job, shares[agent.name])
        except Exception as error:
            errors[agent.name] = error

    threads = [threading.Thread(target=compute, args=copy, daemon=True) for copy in copies if copy[0].name in shares]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if writer[0].name in errors:
        raise errors[writer[0].name]
    used = [updates[agent.name] for agent, _ in copies if agent.name in updates]
    if not used:
        raise ValueError("nobody was given a share")
    positions = sum(update.positions for update in used)
    new = writer[0].apply_update(writer[1], used, rate)
    at, behind = [(writer[0], new)], {}
    for agent, ref in followers:
        try:
            at.append((agent, agent.apply_update(ref, used, rate, expect=new.version)))
        except Exception as error:
            behind[agent.name] = repr(error)
    return Stepped(
        new.version, sum(update.loss * update.positions for update in used) / positions, positions, tuple(at),
        {name: repr(error) for name, error in errors.items()}, behind,
    )


def loss_of(copy: Copy, examples: Sequence[tuple], job: str = "evaluate") -> float:
    """The mean loss of one copy, as it is now, on these examples."""
    agent, ref = copy
    return agent.evaluate(f"{job}#{next(_ids)}", ref, job, examples)[0]
