"""A new pool written down on this machine, which becomes its driver: the pool's key and members, this machine's own
credential, and its settings. ``fjotur pool create`` and the page's "make a pool" both write one this way; neither
asks the owner or the network here: what to write is handed in.
"""

from __future__ import annotations

import os
import pathlib
import secrets as tokens

from . import members
from .models.catalog import Model
from .only_the_owners import write_text
from .setup import MEET_PORT, driver_settings, units_text


def write_secret_text(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)


def yield_text(keep_free_gib: float | None, lend_at_most_gib: float | None, keep_worked_out: bool = False) -> str:
    """A ``[yield]`` section for what the owner keeps and the most lent, where either was said. ``keep_worked_out``: Fjotur
    worked out the first, so it is noted beside it, as beside what a unit lends (``setup.units_text``)."""
    lines = [f"{key} = {value:g}" for key, value in (("keep_free_gib", keep_free_gib), ("lend_at_most_gib", lend_at_most_gib))
             if value is not None]
    if keep_worked_out and keep_free_gib is not None:
        lines.insert(1, f"keep_free_gib_worked_out = {keep_free_gib:g}")
    # input written out as a machine just set up has it: off, so that a later change cannot turn it on by itself
    return "[yield]\ninput = false\n" + "\n".join(lines) + "\n" if lines else ""


def make_pool(settings: pathlib.Path, *, machine: str, model: Model, address: str, network: str, units=(),
              keep_free_gib: float | None = None, lend_at_most_gib: float | None = None, keep_worked_out: bool = False) -> pathlib.Path:
    """Write a new pool with this machine its driver, reached at ``address`` (its meeting point's port is added), and
    return the pool's folder. Never over settings already there: a pool's key and members are not made twice."""
    if settings.exists():
        raise FileExistsError(f"{settings} is there already: this machine has its settings")
    folder = settings.parent
    write_secret_text(folder / "secrets" / "key", tokens.token_urlsafe(32) + "\n")
    pool = members.create(folder / "secrets" / "pool")
    own = members.own(folder / "secrets" / "pool", machine)
    members.write_private(folder / "secrets" / "credential.json", own.to_json())  # as `fjotur join` writes one
    text = driver_settings(machine, model, f"{address}:{MEET_PORT}", network=network)
    for part in (units_text(units) if units else "", yield_text(keep_free_gib, lend_at_most_gib, keep_worked_out)):
        if part:
            text += "\n" + part
    write_text(settings, text)
    return pool
