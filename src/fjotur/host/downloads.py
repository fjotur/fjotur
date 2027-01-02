"""The models a pool's owner had downloaded without serving them (``POST /api/models/<name>/download``): a list in a file beside
the settings, so that a download goes on when a host starts again. The driver's host keeps the files here; its front says the
list to the meeting point, and the pool's other machines fetch what they would run, so that a pool that later serves the model
does not stand still while they do.

Each with the machines it is still to come to: those the pool had when it was asked for, each taken off once it has the files,
and the model with the last of them. So files deleted later are not fetched again, and a machine that joins later fetches nothing
its owner did not ask for there. And with the catalog entry's fingerprint as it was then: another version of the app may pin other
files, which nobody asked for either."""

from __future__ import annotations

import json
import pathlib
import threading
from collections.abc import Iterable, Mapping

from ..only_the_owners import write_text

FILE = "downloads.json"


def _whole(said) -> list[dict]:
    return [{"name": one["name"], "fingerprint": one["fingerprint"], "machines": [m for m in one["machines"] if isinstance(m, str)]}
            for one in (said if isinstance(said, list) else ()) if isinstance(one, dict) and isinstance(one.get("name"), str)
            and isinstance(one.get("fingerprint"), str) and isinstance(one.get("machines"), list)]


def said_in(path: pathlib.Path) -> list[dict]:
    """The list as the file has it: each model's ``name``, ``fingerprint`` and ``machines``. Empty where there is none."""
    try:
        return _whole(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return []


def known(said, pinned: Mapping, machine: str | None = None) -> list[str]:
    """Of a list as ``said_in`` gives it, or as a driver says it, the names this version pins as they were pinned there: those
    still to come to ``machine``, or to any."""
    return [one["name"] for one in _whole(said) if one["name"] in pinned and one["fingerprint"] == pinned[one["name"]].fingerprint
            and (machine is None or machine in one["machines"])]


def has_it(models: Mapping | None, name: str) -> bool:
    """Whether a machine's models, as its host says them, have every file of this one it keeps."""
    roles = (models or {}).get(name) or {}
    return bool(roles) and all(role.get("state") == "ready" for role in roles.values())


class Downloads:
    def __init__(self, path: pathlib.Path, pinned: Mapping):
        self.path, self._pinned, self._lock = path, pinned, threading.Lock()

    def names(self, machine: str | None = None) -> list[str]:
        return known(said_in(self.path), self._pinned, machine)

    def _change(self, changed) -> None:
        """The list with what ``changed`` makes of each model's machines (name -> machines, in place)."""
        said = [one for one in said_in(self.path) if known([one], self._pinned)]
        lists = {one["name"]: one["machines"] for one in said}
        before = json.dumps(lists)
        changed(lists)
        if json.dumps(lists) == before:
            return
        part = self.path.with_name(self.path.name + ".part")
        write_text(part, json.dumps([{"name": name, "fingerprint": self._pinned[name].fingerprint, "machines": machines} for name, machines in lists.items() if machines]))
        part.replace(self.path)

    def add(self, name: str, machines: Iterable[str]) -> None:
        with self._lock:
            self._change(lambda lists: lists.update({name: list(dict.fromkeys([*lists.get(name, ()), *machines]))}))

    def remove(self, name: str) -> bool:
        """Whether it was there."""
        with self._lock:
            there = name in self.names()
            self._change(lambda lists: lists.pop(name, None))
            return there

    def settle(self, models_of: Mapping[str, Mapping | None]) -> None:
        """Take each machine that has a model's files off that model. ``models_of``: by machine, its models as its host says."""
        def off(lists):
            for name, machines in lists.items():
                machines[:] = [m for m in machines if not has_it(models_of.get(m), name)]

        with self._lock:
            if self.names():
                self._change(off)
