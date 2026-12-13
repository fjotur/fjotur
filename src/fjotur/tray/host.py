"""The host as the icon reaches it on this machine: what it writes beside its settings, and its pause file."""

from __future__ import annotations

import pathlib
import time

from .. import snapshot
from ..host.plan import entry_url, pause_file_of, read_settings


class LocalHost:
    """Reads the host's settings each time it is asked, so a change made on the page shows without restarting."""

    def __init__(self, settings_path: pathlib.Path, clock=time.time):
        self.path, self.clock = settings_path, clock

    def _settings(self):
        return read_settings(self.path.read_text(encoding="utf-8-sig"))

    def status(self):
        return snapshot.read(self.path.parent / "status.json", self.clock)

    def pool(self):
        return snapshot.read(self.path.parent / "pool.json", self.clock)

    def page(self) -> str:
        return f"http://127.0.0.1:{self._settings().page_port}/"

    def entry(self) -> str | None:
        return entry_url(self._settings())

    def pause(self) -> None:
        pause_file_of(self.path, self._settings()).touch()

    def resume(self) -> None:
        pause_file_of(self.path, self._settings()).unlink(missing_ok=True)
