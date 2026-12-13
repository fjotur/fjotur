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


def from_brunna(environ: Mapping[str, str]) -> str | None:
    return environ.get("BRUNNA_CALLER") or None


def local(environ: Mapping[str, str]) -> str | None:
    return "owner"


WAYS: dict[str, Callable[[Mapping[str, str]], str | None]] = {"brunna": from_brunna, "local": local}
