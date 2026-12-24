"""Who is calling, said by whatever started this command: one way each (the entry point picks one).

- ``brunna``: the project brunna names in ``BRUNNA_CALLER`` (``owner`` only from its owner's own terminal). Without
  it the caller is not known, and nothing is taken in its name: never taken to be the owner.
- ``local``: run by hand on this machine (``fjotur jobs …``): whoever runs it here is this machine's owner.
"""

from __future__ import annotations

from typing import Callable, Mapping

# The name brunna knows this project by: the sender of its letters and its runtime folder (~/services/<name>). It
# changes only together with brunna-service.yaml's name and brunna's own name for the project, or the letters go to no
# one and the folder is not where brunna keeps it.
BRUNNA_PROJECT = "fjotur"

OWNER = "owner"

# An assistant that reads pages and files can be talked into things by them, and a command job runs as the owner with no
# sandbox: until there is one, what an assistant works out is handed in by the owner.
NOT_BY_AN_ASSISTANT = ("command jobs are not handed in through MCP: they run as this machine's owner, with no sandbox. "
                       "The owner hands one in at a terminal: `fjotur run --memory <GiB> -- <command>`")


def assistant_may_hand_in(caller: str) -> bool:
    """Whether a command job may come in through MCP: only from a project the owner has let in by name (``callers`` in
    [commands]), as brunna says who calls, never as the owner."""
    return caller != OWNER


def from_brunna(environ: Mapping[str, str]) -> str | None:
    return environ.get("BRUNNA_CALLER") or None


def local(environ: Mapping[str, str]) -> str | None:
    return OWNER


WAYS: dict[str, Callable[[Mapping[str, str]], str | None]] = {"brunna": from_brunna, "local": local}
