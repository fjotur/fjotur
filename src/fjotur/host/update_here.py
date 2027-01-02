"""Updating this one machine, as its page asks for it and is told of it (docs/auto-update.md, "how one machine is updated").

The page says only "update": which version that is comes from what the owner signed, never from the request. What it is told is
put together here from the lists below and from nothing else, so that no text of an error (a path of this machine's, say)
goes out with it: that is in the host's log. ``Updater`` does the work, in the background.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Iterable, Mapping
from typing import Protocol

from .page import PageError

# Each state, and what is said beside it and the version it is about.
STATES: dict[str, tuple[str, ...]] = {
    "current": (), "available": (), "fetching": ("done_bytes", "total_bytes"), "checking": (), "waiting": (), "restarting": (),
    "watching": (), "updated": ("from",), "failed": ("code", "short_bytes"), "restart_computer": (), "repair": ("code",)}
UNDER_WAY = frozenset({"fetching", "checking", "waiting", "restarting", "watching", "restart_computer"})  # another is not begun beside it
CODES = frozenset({"no_room", "not_fetched", "not_ours", "withdrawn", "cannot_run", "did_not_start", "kept_ending", "cut_short", "driver_first"})
NO_NEW_JOBS = frozenset({"fetching", "checking", "waiting", "restarting"})  # not while watched: the new version runs by then, ten minutes long
UPDATING = "this machine is being updated"  # as a job waiting for it says
VERSION = re.compile(r"\d{1,6}\.\d{1,6}\.\d{1,6}")


class Busy(Exception):
    """An update is under way already."""


class Updater(Protocol):
    def begin(self, to: str | None = None) -> None: ...  # to the newest signed version; returns at once; raises Busy
    def said(self) -> Mapping: ...  # {"state", "version", ...}


def _is(name: str, value) -> bool:
    if name in ("version", "from"):
        return isinstance(value, str) and VERSION.fullmatch(value) is not None
    if name == "code":
        return isinstance(value, str) and value in CODES
    return type(value) is int and value >= 0


def view(said: Mapping) -> dict | None:
    """What the page is told of ``said``: a state it knows, with what belongs to it; None where it is none of them."""
    state = said.get("state")
    if not isinstance(state, str) or state not in STATES:
        return None
    return {"state": state, **{name: said[name] for name in ("version", *STATES[state]) if name in said and _is(name, said[name])}}


class UpdateHere:
    def __init__(self, updater: Updater, at_work: Callable[[], dict], say: Callable[[str], None]):
        """``at_work``: the command jobs and batches running or waiting here, by kind, where there are any: an update would
        end them. A question being answered is waited for by the update itself."""
        self._updater, self._at_work, self._say = updater, at_work, say
        self._beginning = threading.Lock()  # each request comes on a thread of its own: two at once are one after the other

    def status(self) -> dict:
        """The status' ``update``; nothing where it cannot be said."""
        try:
            told = view(self._updater.said())
        except Exception as error:  # noqa: BLE001 - the rest of the status is not to go with it
            self._say(f"UPDATE: how it stands cannot be said: {type(error).__name__}: {error}")
            told = None
        return {} if told is None else {"update": told}

    def no_new_jobs(self) -> str | None:
        """Why no command job is to start here now: it would be ended when the new version takes over. None else, and where
        it cannot be said (``status`` says that)."""
        try:
            told = view(self._updater.said())
        except Exception:  # noqa: BLE001 - jobs are not kept waiting for what is not known
            return None
        return UPDATING if told is not None and told["state"] in NO_NEW_JOBS else None

    def begin(self, body: Mapping) -> dict:
        if body:  # no version, address or path is taken from a page
            raise PageError("bad_request", "send {}: which version it is comes from what is signed")
        with self._beginning:
            if self.status().get("update", {}).get("state") in UNDER_WAY:
                raise PageError("updating", "an update is under way already", 409)
            if found := {kind: what for kind, what in self._at_work().items() if what}:
                raise PageError("busy", "command jobs or batches run or wait here: update once they have ended", 409, **found)
            try:
                self._updater.begin()
            except Busy:
                raise PageError("updating", "an update is under way already", 409) from None
            except Exception as error:  # noqa: BLE001 - what went wrong may name what is on this machine: it is in the log
                self._say(f"UPDATE: not begun: {type(error).__name__}: {error}")
                raise PageError("not_begun", "the update could not be begun; this machine's log says why (`fjotur logs`)", 500) from None
            return {**self.status(), "started": True}


class HoldNewJobs:
    """Tells this machine's workers that run command jobs whether new ones may start, at each turn of the host's loop. One
    started again meanwhile has heard nothing, so while none may it is said each time; that they may again, until heard."""

    def __init__(self, why: Callable[[], str | None], workers: Iterable[str], tell: Callable[[str, str], bool]):
        self._why, self._workers, self._tell = why, tuple(workers), tell
        self._held: set[str] = set()

    def look(self) -> str | None:
        why = self._why()
        for worker in self._workers:
            if why is None and worker not in self._held:
                continue
            heard = self._tell(worker, json.dumps({"no_new_jobs": why}))
            if why is not None:
                self._held.add(worker)
            elif heard:
                self._held.discard(worker)
        return why
