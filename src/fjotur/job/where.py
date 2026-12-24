"""Where this machine's job service keeps its jobs, and whether there is one: the same answer for whoever hands a job in
(``fjotur run``, ``fjotur jobs``, the MCP tools) as for the host that starts the service, both from the host's settings.
"""

from __future__ import annotations

import json
import pathlib
import time
import tomllib

PROGRAMS = "programs"  # the unit a member lends to the driver's command jobs (``fjotur lend commands``)
FOLDER = "jobs"  # beside the settings, where [commands] names no other (``host.plan.Commands``)


def _data(settings: pathlib.Path) -> dict:
    return tomllib.loads(settings.read_text(encoding="utf-8-sig"))


def folder_by(settings: pathlib.Path) -> pathlib.Path:
    """The jobs' folder by the host's settings, which the host resolves the same way."""
    named = (_data(settings).get("commands") or {}).get("folder", FOLDER)
    return (settings.parent / pathlib.Path(named).expanduser()).resolve()


def settings_here(environ) -> pathlib.Path:
    """This machine's settings, found as every ``fjotur`` command finds them."""
    import platform

    from ..app import settings_folder, settings_path

    return settings_path(None, environ, settings_folder(platform.system(), environ, pathlib.Path.home()))


def driver_of(settings: pathlib.Path) -> str | None:
    """The name of the pool's driver, as this machine's host last heard it."""
    try:
        return json.loads((settings.parent / "pool.json").read_text(encoding="utf-8")).get("via")
    except (OSError, ValueError):
        return None


def service_runs(folder: pathlib.Path) -> bool:
    """Whether a job service runs on this folder now: it writes the machines it has there every few seconds."""
    from .run import MACHINES_FILE
    from .store import read_json

    return time.time() - float((read_json(folder / MACHINES_FILE) or {}).get("at", 0)) < 60


def no_one_takes(settings: pathlib.Path) -> str | None:
    """Why a job handed in on this machine would never be run, and what its owner does about it, on which machine; None
    where a job service runs here by the settings."""
    if not settings.exists():
        return ("this machine is in no pool yet, so nothing would run it: `fjotur pool create` makes one here, and "
                "`fjotur lend commands` then lets this machine run command jobs")
    data = _data(settings)
    if "commands" in data:
        return None
    if "front" in data:
        return ("no machine of this pool takes command jobs, so it would wait for ever. They are off until you turn them on, since they "
                f"run as you, with no sandbox: `fjotur lend commands` on this machine ({data.get('machine')}) says what that means and asks")
    driver = driver_of(settings)
    return (f"command jobs are handed in on the pool's driver{f', {driver}' if driver else ''}, not here: run it there. (There, "
            "`fjotur lend commands` turns them on; here, it lets this machine run some of them)")
