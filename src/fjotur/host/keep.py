"""The models this machine needs, kept on its disk: downloaded in the background, one file at a time, and said as
they stand (for ``status.json``) and as each becomes whole (so that a unit offers only what it has).

What is wanted is a model and a role (``catalog.FRONT``, ``catalog.WHOLE``): the front needs a model's text files, a
whole-number unit its whole-number file (and its layer for guessing, ``catalog.GUESSING``, when one is pinned). A model this version of the app has not pinned is said as such and never
downloaded by name. A download that fails is tried again later, waiting longer each time; one that has no room is
tried again when the disk may have more.
"""

from __future__ import annotations

import threading
import time
from typing import Callable, Mapping

from ..models import catalog
from ..models.fetch import FetchError, Mismatch, NoRoom, Stopped, fetch, verified

FIRST_WAIT_S, LONGEST_WAIT_S = 30.0, 1800.0


class Keeper:
    def __init__(self, models: Mapping[str, catalog.Model], shelf: catalog.Shelf, sources_of, free: Callable, *,
                 say: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic):
        self._models, self._shelf, self._sources_of, self._free, self._say, self._clock = models, shelf, sources_of, free, say, clock
        self._wanted: dict[tuple[str, str], None] = {}  # (model, role), in the order asked
        self._state: dict[tuple[str, str], dict] = {}
        self._lock = threading.Lock()
        self._woken = threading.Event()
        self._stopped = threading.Event()

    def want(self, name: str, role: str) -> None:
        with self._lock:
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
                self._state[(name, role)] = {"state": "ready" if whole else "waiting", "done_bytes": total if whole else 0,
                                             "total_bytes": total, "error": None, "next_try": 0.0, "tries": 0}
        self._woken.set()

    def ready(self, name: str, role: str) -> bool:
        with self._lock:
            return self._state.get((name, role), {}).get("state") == "ready"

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
        self._set(key, state="downloading", error=None)
        self._say(f"DOWNLOADING {name} for the {role}: {sum(w.file.size for w in wanted) / 2**30:.2f} GiB in {len(wanted)} files")
        done_before = 0
        try:
            for w in wanted:
                fetch(w.file, w.into, w.sources, free=self._free,
                      progress=lambda done, before=done_before: self._set(key, done_bytes=before + done),
                      stop=self._stopped.is_set)
                done_before += w.file.size
        except Stopped:
            self._set(key, state="waiting")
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
        self._set(key, state="ready", done_bytes=done_before, tries=0, no_room=False)
        self._say(f"DOWNLOADED {name} for the {role}: verified")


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
