"""The models this machine needs, kept on its disk: downloaded in the background, one file at a time, and said as
they stand (for ``status.json``) and as each becomes whole (so that a unit offers only what it has).

What is wanted is a model and a role (``catalog.FRONT``, ``catalog.WHOLE``): the front needs a model's text files, a
whole-number unit its whole-number file (and its layer for guessing, ``catalog.GUESSING``, when one is pinned). A model this version of the app has not pinned is said as such and never
downloaded by name. A download that fails is tried again later, waiting longer each time; one that has no room is
tried again when the disk may have more.

A whole-number file (or layer for guessing) pinned anew while an earlier one is here, whole, is downloaded beside it
(``staged_of``) and the earlier one is offered meanwhile: a unit maps its file while it runs (on Windows it cannot be
replaced then), so the new one takes the earlier one's place only once the units that read it are stopped
(``switch``), and they start again on it at once. Only that moment is lost, not the whole download.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import threading
import time
from typing import Callable, Mapping, Sequence

from ..models import catalog
from .delete_files import Kept, delete_part
from ..models.fetch import FetchError, Mismatch, NoRoom, Stopped, fetch, partial_of, verified

FIRST_WAIT_S, LONGEST_WAIT_S = 30.0, 1800.0
SWITCHED = (catalog.WHOLE, catalog.GUESSING)  # the roles whose files a running unit holds: a new one is put beside it


def staged_of(into: pathlib.Path) -> pathlib.Path:
    """Where a new version of the file at ``into`` is downloaded while the earlier one is still read."""
    return into.with_name(into.name + ".next")


def _earlier_here(into: pathlib.Path) -> bool:
    """Is a file that was once whole here (its mark beside it), of whatever version?"""
    return into.exists() and into.with_name(into.name + ".verified").exists()


class Keeper:
    def __init__(self, models: Mapping[str, catalog.Model], shelf: catalog.Shelf, sources_of, free: Callable, *,
                 say: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic):
        self._models, self._shelf, self._sources_of, self._free, self._say, self._clock = models, shelf, sources_of, free, say, clock
        self._wanted: dict[tuple[str, str], None] = {}  # (model, role), in the order asked
        self._state: dict[tuple[str, str], dict] = {}
        self._lock = threading.Lock()
        self._woken = threading.Event()
        self._stopped = threading.Event()
        self._dropped: set[tuple[str, str]] = set()  # no longer wanted, their download not yet ended

    def want(self, name: str, role: str) -> None:
        with self._lock:
            self._dropped.discard((name, role))
            if (name, role) in self._wanted:
                return
            self._wanted[(name, role)] = None
            model = self._models.get(name)
            if model is None:
                self._state[(name, role)] = {"state": "unknown", "error": f"this version of the app has not pinned {name}"}
            else:
                wanted = catalog.needs(model, role, self._shelf, self._sources_of)
                whole = all(verified(w.into, w.file) for w in wanted)
                total = sum(w.file.size for w in wanted)
                # An earlier version whole here is offered until the new one has come and taken its place.
                earlier = not whole and role in SWITCHED and all(_earlier_here(w.into) for w in wanted)
                staged = earlier and all(verified(staged_of(w.into), w.file) for w in wanted)
                self._state[(name, role)] = {"state": "ready" if whole else "staged" if staged else "waiting",
                                             "done_bytes": total if whole or staged else 0, "total_bytes": total, "error": None,
                                             "next_try": 0.0, "tries": 0, "earlier": earlier}
        self._woken.set()

    def forget_unknown(self, but: Sequence[str]) -> None:
        """Of the names this version has not pinned, only those in ``but`` are still said: a pool that kept saying others
        would have them all remembered here, and told on the page, for as long as this host runs."""
        with self._lock:
            for at in [at for at, state in self._state.items() if state.get("state") == "unknown" and at[0] not in but]:
                del self._state[at], self._wanted[at]

    def drop(self, name: str) -> None:
        """This model is no longer wanted here: a download of it ends, and what came of a file not yet whole goes from the
        disk, where nobody would find it; what is whole stays."""
        with self._lock:
            ending = [at for at in self._wanted if at[0] == name]
            for at in ending:
                if self._state[at]["state"] == "downloading":
                    self._dropped.add(at)  # (whoever downloads it takes it out as it ends)
                else:
                    del self._state[at], self._wanted[at]
            ended = [at for at in ending if at not in self._dropped]
        for at in ended:
            self._leave_no_part(*at)

    def _leave_no_part(self, name: str, role: str) -> None:
        if (model := self._models.get(name)) is None:
            return
        for w in catalog.needs(model, role, self._shelf, self._sources_of):
            for part in (partial_of(w.into), partial_of(staged_of(w.into))):
                try:
                    delete_part(part)
                except (Kept, OSError) as error:
                    self._say(f"NOT REMOVED {part}: {error}")

    def ready(self, name: str, role: str) -> bool:
        """Whether a file of this model is here to be read: the pinned one, or an earlier one while that comes."""
        with self._lock:
            state = self._state.get((name, role), {})
            return state.get("state") == "ready" or bool(state.get("earlier"))

    def staged(self, name: str) -> bool:
        """Whether a new version of this model's files has come and waits for the units reading the earlier one to stop."""
        with self._lock:
            return any(state.get("state") == "staged" for (n, _), state in self._state.items() if n == name)

    def switch(self, name: str) -> None:
        """Put the new version of this model's files that came in the earlier one's place: only once no unit reads them
        (on Windows a file a process maps cannot be replaced, and raises here: tried again later)."""
        model = self._models[name]
        for (n, role), state in list(self._state.items()):
            if n != name or state.get("state") != "staged":
                continue
            for w in catalog.needs(model, role, self._shelf, self._sources_of):
                staged = staged_of(w.into)
                mark, staged_mark = (path.with_name(path.name + ".verified") for path in (w.into, staged))
                mark.unlink(missing_ok=True)  # never a mark beside a file it is not of, should the next step fail
                os.replace(staged, w.into)
                os.replace(staged_mark, mark)
            self._set((n, role), state="ready", earlier=False)
            self._say(f"SWITCHED {name} for the {role} to its new version")

    def where(self, name: str, role: str):
        """The folder (the front's text files) or file (a whole-number model) of a model kept here."""
        model = self._models[name]
        if role == catalog.GUESSING:
            return self._shelf.guessing(model)
        return self._shelf.original(model) if role == catalog.FRONT else self._shelf.whole(model)

    def want_whole(self, name: str) -> None:
        """A model for a whole-number unit: its layer for guessing first, when one is pinned, so that it is there when
        the unit first loads the model (the layer is a few percent of the model, and is read only at loading). Whether
        the unit may offer the model waits only for the model's own file (``WHOLE``): it serves as well without the
        layer, and a layer that cannot be had stops nothing."""
        model = self._models.get(name)
        if model is not None and model.guessing is not None:
            self.want(name, catalog.GUESSING)
        self.want(name, catalog.WHOLE)

    def snapshot(self) -> dict:
        """Each model as it stands here: by model, the roles it is kept for and how far each is. The layer for guessing
        is said inside the whole-number file's entry (``"guessing"``), not as a role: the model is as ready without it,
        and one that could not be had is no failure of the model's."""
        with self._lock:
            found: dict = {}
            for (name, role), state in self._state.items():
                if role != catalog.GUESSING:
                    found.setdefault(name, {})[role] = {k: v for k, v in state.items() if k not in ("next_try", "tries")}
            for (name, role), state in self._state.items():
                if role == catalog.GUESSING and catalog.WHOLE in found.get(name, {}):
                    found[name][catalog.WHOLE]["guessing"] = {k: v for k, v in state.items() if k not in ("next_try", "tries")}
            return found

    def on_disk(self) -> dict:
        """The models this version pins that are not kept now, but whose files for every role this machine keeps models
        for are here whole (a model served before, switched away from): said as ``snapshot`` says a ready one, for the
        page to offer it again without a download."""
        with self._lock:
            roles = sorted({role for _, role in self._wanted if role != catalog.GUESSING})
            kept = {name for name, _ in self._wanted}
        found: dict = {}
        for name, model in self._models.items():
            if name in kept or not roles:
                continue
            states = {}
            for role in roles:
                try:
                    wanted = catalog.needs(model, role, self._shelf, self._sources_of)
                except ValueError:  # this model has no file for that role
                    break
                if not wanted or not all(verified(w.into, w.file) for w in wanted):
                    break
                total = sum(w.file.size for w in wanted)
                states[role] = {"state": "ready", "done_bytes": total, "total_bytes": total, "error": None, "earlier": False}
            else:
                found[name] = states
        return found

    def stop(self) -> None:
        self._stopped.set()
        self._woken.set()

    def run(self) -> None:
        """Download what is wanted and not whole, until stopped."""
        while not self._stopped.is_set():
            due = self._next_due()
            if due is None:
                self._woken.wait(1.0)
                self._woken.clear()
                continue
            self._get(*due)

    def _next_due(self):
        now = self._clock()
        with self._lock:
            for key in self._wanted:
                state = self._state[key]
                if state["state"] in ("waiting", "failed") and state["next_try"] <= now:
                    return key
        return None

    def _set(self, key, **changes) -> None:
        with self._lock:
            self._state[key].update(changes)

    def _get(self, name: str, role: str) -> None:
        key, model = (name, role), self._models[name]
        wanted = catalog.needs(model, role, self._shelf, self._sources_of)
        with self._lock:
            earlier = self._state[key].get("earlier")
        if earlier:  # beside the earlier one, which is read meanwhile
            wanted = [dataclasses.replace(w, into=staged_of(w.into)) for w in wanted]
        self._set(key, state="downloading", error=None)
        self._say(f"DOWNLOADING {name} for the {role}: {sum(w.file.size for w in wanted) / 2**30:.2f} GiB in {len(wanted)} files")
        done_before = 0
        try:
            for w in wanted:
                fetch(w.file, w.into, w.sources, free=self._free,
                      progress=lambda done, before=done_before: self._set(key, done_bytes=before + done),
                      stop=lambda: self._stopped.is_set() or key in self._dropped)
                done_before += w.file.size
        except Stopped:
            with self._lock:
                if dropped := key in self._dropped:
                    self._dropped.discard(key)
                    del self._state[key], self._wanted[key]
                else:
                    self._state[key].update(state="waiting")
            if dropped:
                self._leave_no_part(name, role)
            return
        except Mismatch as e:  # every source gave other bytes than the pinned ones: trying again would fetch them again
            self._set(key, state="failed", error=str(e), next_try=float("inf"))
            self._say(f"DOWNLOAD FAILED {name} for the {role}: {e}; not tried again until the host starts again")
            return
        except FetchError as e:
            with self._lock:
                state = self._state[key]
                state["tries"] += 1
                wait = min(FIRST_WAIT_S * 2 ** (state["tries"] - 1), LONGEST_WAIT_S)
                state.update(state="failed", error=str(e), next_try=self._clock() + wait, no_room=isinstance(e, NoRoom))
            self._say(f"DOWNLOAD FAILED {name} for the {role}: {e}; trying again in {wait:g} s")
            return
        self._set(key, state="staged" if earlier else "ready", done_bytes=done_before, tries=0, no_room=False)
        self._say(f"DOWNLOADED {name} for the {role}: verified" + (", to take the earlier version's place" if earlier else ""))


def with_weights(args, weights) -> tuple[str, ...]:
    """A device's arguments with the models it offers replaced by ``weights``."""
    words, kept = list(args), []
    skip = False
    for word in words:
        if skip:
            skip = False
            continue
        if word == "--weights":
            skip = True
            continue
        kept.append(word)
    for name in weights:
        kept += ["--weights", name]
    return tuple(kept)


def cache_folder(system: str, environ: Mapping[str, str], home, name: str = "fjotur") -> "pathlib.Path":
    """This system's folder for what can be downloaded again."""
    import pathlib

    if system == "Darwin":
        return pathlib.Path(home) / "Library" / "Caches" / name
    if system == "Windows":
        return pathlib.Path(environ.get("LOCALAPPDATA", pathlib.Path(home) / "AppData" / "Local")) / name
    return pathlib.Path(environ.get("XDG_CACHE_HOME", pathlib.Path(home) / ".cache")) / name
