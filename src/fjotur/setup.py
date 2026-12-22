"""The settings a first-time owner never writes by hand: a new pool's driver (``fjotur pool create``), and what a machine
lends (``fjotur pool create`` and ``fjotur join``), as TOML text the host reads back like any it is given.

Nothing here asks the machine or the network: what it needs (the catalog's model, the address the other machines
reach, the units the machine could lend) is handed in.
"""

from __future__ import annotations

import json
import re
from typing import Callable

from .models.catalog import Model

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # what any machine can start, where no larger one is sure to fit
FOR_REQUESTS_GIB = 1.0  # lent beyond what a model's weights need: what its requests fill, and room to spare
# One request at the 8,192 positions a model is served for, over what placement fills: 0.09, 0.22 and 0.41 GiB for the
# three below by the engine's own count, so at most this. A model that cannot take one is not served at all.
ONE_REQUEST_GIB = 0.5
# Kept back beside what is lent to the model. On a Mac that had served for days the host, the meeting point and the
# front held 0.54 GiB together, so most of this is the peak as a pool starts (the engine built, the model loaded, the
# unit's own Python). Seen on one machine only: of 7.7 GiB, with 3.7 to lend and 1.9 lent, it was 0.1 GiB short.
OWN_PROGRAMS_GIB = 2.0
# The model a new pool serves unless told, by what this machine lends now (its free memory less what its owner keeps,
# with its cards): the first whose least it reaches. Each least is what the model needs lent (its file over what
# placement fills, ``no_pool.needs_gib``: 5.0 and 1.9 GiB) and the two above.
DEFAULTS_BY_LENDABLE = ((8.1, "Qwen/Qwen3.5-4B"), (4.9, "Qwen/Qwen2.5-1.5B-Instruct"), (0.0, DEFAULT_MODEL))


def default_model(lendable_gib: float | None) -> str:
    """The model a new pool serves unless told, for a machine lending ``lendable_gib`` now (None: not known)."""
    if lendable_gib is not None:
        for least, name in DEFAULTS_BY_LENDABLE:
            if lendable_gib >= least:
                return name
    return DEFAULT_MODEL


def larger_default(lendable_gib: float, most_gib: float) -> tuple[str, float] | None:
    """The next larger of the defaults, and how much more must be free for it, where a machine lends ``lendable_gib``
    now and could lend ``most_gib`` with nothing else open; None where it could never, or lends enough for the largest."""
    for least, name in reversed(DEFAULTS_BY_LENDABLE):
        if least > lendable_gib:
            return (name, least - lendable_gib) if least <= most_gib else None
    return None


def smaller_default(model: str, size: Callable[[str], float], lendable_gib: float | None = None) -> str | None:
    """The largest of the defaults that is smaller than ``model``, by ``size``, and that a machine lending
    ``lendable_gib`` now has room for (None: not known, the smallest); None where ``model`` is the smallest."""
    return next((name for least, name in DEFAULTS_BY_LENDABLE if size(name) < size(model) and least <= (lendable_gib or 0.0)), None)


MEET_PORT, HTTP_PORT = 47311, 47312


def machine_name(node: str) -> str:
    """A machine's name in the pool from what the system calls it: letters, digits, '-' and '_' only (a '.' parts a
    machine from its units, so a dotted host name keeps its first part)."""
    name = re.sub(r"\.local$", "", node.strip(), flags=re.IGNORECASE).split(".")[0]
    from .members import MACHINE_NAME_MOST

    name = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-_").lower()[:MACHINE_NAME_MOST].strip("-_")
    return name or "machine"


def driver_settings(machine: str, model: Model, address: str, key_file: str = "secrets/key", pool_folder: str = "secrets/pool",
                    credential_file: str = "secrets/credential.json",
                    network: str = "home network") -> str:
    """A new pool's driver: it runs the meeting point as its own program (reached at ``address``, over ``network``), the
    front with ``model``, and keeps the pool's members; machines come in only with their own credentials, this one
    too (``credential_file``), for the units it lends."""
    return "\n".join([
        "# This machine is the driver of its pool (written by `fjotur pool create`). Its units are below; `fjotur lend` shows them.",
        f"machine = {json.dumps(machine)}",
        f"key_file = {json.dumps(key_file)}",
        f"credential_file = {json.dumps(credential_file)}",
        *([f"context = {model.context}   # positions one request may fill: the prompt, any thinking and the answer"]
          if model.context is not None else []),
        "",
        "[front]",
        f"model = {json.dumps(model.name)}",
        f"layers = {model.layers}",
        f"meet_port = {MEET_PORT}",
        f"http_port = {HTTP_PORT}",
        'args = ["--anyone"]   # every machine that comes with its own credential is taken',
        "",
        "[pool]",
        f"folder = {json.dumps(pool_folder)}",
        f"address = {json.dumps(address)}",
        "accept_shared_secret = false",
        'meeting_point = "its own"',
        f"network = {json.dumps(network)}   # how the others reach it: \"tailnet\", or \"home network\" (the same Wi-Fi or cable)",
        "",
    ])


def units_text(units) -> str:
    """``[[unit]]`` sections for what a machine lends (``host.plan.Unit``s)."""
    sections = []
    for unit in units:
        lines = ["[[unit]]", f"name = {json.dumps(unit.name)}", f"engine = {json.dumps(unit.engine)}"]
        if unit.device:
            lines.append(f"device = {json.dumps(unit.device)}")
        if unit.memory_gib is not None:
            lines.append(f"memory_gib = {unit.memory_gib:g}")
        if unit.threads:
            lines.append(f"threads = {json.dumps(unit.threads)}")
        if unit.node is not None:
            lines.append(f"node = {unit.node}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections) + ("\n" if sections else "")


def lent_lines(units) -> list[str]:
    """What a machine would lend, one line a unit, for its owner to look at before saying yes."""
    return [f"  {unit.name}: the {'card' if (unit.device or '').startswith('cuda') else 'processor' if unit.engine == 'whole' else unit.engine}, "
            f"{unit.memory_gib:g} GiB of its memory" for unit in units]
