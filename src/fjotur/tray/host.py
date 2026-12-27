"""The host as the icon reaches it on this machine: what it writes beside its settings, and its pause file."""

from __future__ import annotations

import pathlib
import time

from .. import snapshot
from ..host.page import PAGE_PORT
from ..host.plan import entry_url, pause_file_of, read_settings
from ..host.way_in import opening


class LocalHost:
    """Reads the host's settings each time it is asked, so a change made on the page shows without restarting."""

    def __init__(self, settings_path: pathlib.Path, clock=time.time):
        self.path, self.clock = settings_path, clock

    def _settings(self):
        """None on a machine in no pool yet: its host runs only the page then, on its usual port."""
        try:
            return read_settings(self.path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return None

    def status(self):
        return snapshot.read(self.path.parent / "status.json", self.clock)

    def pool(self):
        return snapshot.read(self.path.parent / "pool.json", self.clock)

    def page(self) -> str:
        """What opens the page in the owner's browser, with what lets it in."""
        settings = self._settings()
        return opening(self.path, settings.page_port if settings else PAGE_PORT)

    def entry(self) -> str | None:
        settings = self._settings()
        return entry_url(settings) if settings else None

    def pause(self) -> None:
        if settings := self._settings():  # in no pool, nothing is lent to pause
            pause_file_of(self.path, settings).touch()

    def resume(self) -> None:
        if settings := self._settings():
            pause_file_of(self.path, settings).unlink(missing_ok=True)
