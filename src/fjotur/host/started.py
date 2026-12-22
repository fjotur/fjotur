"""That this host came up, for whoever put it there: ``fjotur upgrade`` and the installers wait for it, and go back to the
version before where it does not come (``install_release``, which reads this file and shares only its form).

Written once the host's loop turns, and again for its first minute: how long it has been turning, and from which
environment. A host that ends as it begins, or hangs before its loop, never says it.
"""

from __future__ import annotations

import pathlib
import sys
import time

from .. import snapshot

FILE = "host-started.json"  # beside the settings
SAID_FOR_S, EVERY_S = 60.0, 2.0


class Started:
    def __init__(self, folder: pathlib.Path, clock=time.monotonic, prefix: str = sys.prefix):
        self._path, self._clock, self._env = folder / FILE, clock, pathlib.Path(prefix).resolve().name
        self._began: float | None = None
        self._said: float | None = None

    def turn(self) -> None:
        """At each turn of the host's loop."""
        now = self._clock()
        self._began = now if self._began is None else self._began
        if now - self._began > SAID_FOR_S or (self._said is not None and now - self._said < EVERY_S):
            return
        self._said = now
        try:
            snapshot.write(self._path, {"env": self._env, "turning_s": round(now - self._began, 1)})
        except OSError as error:  # an upgrade then goes back for nothing; the host goes on
            print(f"STARTED could not be written: {error}", flush=True)
