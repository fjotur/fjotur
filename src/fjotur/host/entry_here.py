"""The pool's LLM entry at this machine's own address, on a machine that is not the driver: opened while the driver says
this machine may ask it, closed when it no longer does, with a key of this machine's own.

What the driver says decides only whether the address is there. Each request is looked at again on the driver, so an
address still open here a moment longer lets nothing through."""

from __future__ import annotations

import json
import pathlib
import secrets
import threading
from collections.abc import Callable

from ..members import ROLES, write_private
from .local_entry import Channel, LocalEntry, key_check

# Why there is no address here, in a word the page has its own sentence for, and in words for everyone else.
WHY = {
    "not_told": "the pool's driver has not been reached yet",
    "driver_older": "the pool's driver runs a version that does not take API requests from other machines: update it first",
    "off": "the API is off for this machine: turn it on for it on the API access page of the machine that made the pool, or there with `fjotur pool api <this machine's name> on`",
    "lends_only": "this machine only lends to the pool: whoever made the pool invited it as someone else's, whose programs do not use the pool's API",
    "port_taken": "another program on this machine listens at the API's port",
}


class EntryHere:
    def __init__(self, channel: Channel, key_file: pathlib.Path, port: int, say: Callable[[str], None],
                 opened: Callable[..., LocalEntry] = LocalEntry):
        self._channel, self._key_file, self._port, self._say, self._opened = channel, key_file, port, say, opened
        self._open: LocalEntry | None = None
        self._lock = threading.Lock()
        self.why: str | None = "not_told"

    def told(self, answer: dict) -> None:
        """What the pool said to this machine just now (``members.ask_pool``)."""
        why = "driver_older" if "entry" not in answer else None if answer["entry"] is True else "off"
        if why == "off" and "asks" not in ROLES.get(answer.get("role") or "owner", ()):
            why = "lends_only"  # nothing its owner could turn on
        with self._lock:
            if why is None and self._open is None:
                try:
                    self.key()  # made before the address is there
                    self._open = self._opened(self._channel, key_check(lambda: self.key().encode()), port=self._port)
                except OSError as error:
                    why = "port_taken"
                    if self.why != why:
                        self._say(f"API not opened on this machine: port {self._port}: {error}")
                else:
                    self._say(f"API the pool answers at {self.url} on this machine too")
            elif why is not None and self._open is not None:
                self._close()
                self._say(f"API no longer at this machine's address: {WHY[why]}")
            self.why = why

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._port}/v1"

    def key(self) -> str:
        """This machine's own key, made the first time it is wanted; it goes to no other machine."""
        try:
            return str(json.loads(self._key_file.read_text(encoding="utf-8"))["key"])
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            return self.new_key()

    def new_key(self) -> str:
        made = secrets.token_urlsafe(32)
        write_private(self._key_file, {"key": made})
        return made

    def _close(self) -> None:
        open_, self._open = self._open, None
        if open_ is not None:
            open_.close()

    def close(self) -> None:
        with self._lock:
            self._close()
