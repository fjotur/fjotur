"""What a device process is, for telling whether what was measured of it still holds.

Measurements of a device (how long a layer takes, how fast it writes several jobs at once) belong to the code that
computes, how it was started, and the machine it runs on. A device process says a short fingerprint of those three in
its hello; a front that has measured a process with the same fingerprint before keeps what it measured, as compilers
and kernel libraries keep their tuning under the hardware and the version they were tuned on.

Pure functions over what they are given: whoever starts the device reads the files and the machine.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import platform
from collections.abc import Iterable, Mapping

# The code that decides how fast a device computes: the engines, and what drives them on the device.
CODE = ("engines", "agent.py", "measure.py", "contract.py")
CODE_SUFFIXES = (".py", ".c", ".h", ".m", ".metal", ".cu", ".swift")


def fingerprint(code: Iterable[tuple[str, bytes]], settings: Mapping[str, object], machine: Mapping[str, object]) -> str:
    """A short hash of the code (name and content of each file), how the device was started, and the machine."""
    digest = hashlib.sha256()
    for name, data in sorted(code):
        digest.update(name.encode() + b"\0" + data + b"\0")
    digest.update(json.dumps(dict(settings), sort_keys=True, default=str).encode())
    digest.update(json.dumps(dict(machine), sort_keys=True, default=str).encode())
    return digest.hexdigest()[:16]


def files_now(paths: Iterable[pathlib.Path]) -> dict[str, list]:
    """Each file's size and when it last changed, by its name (empty where it is not there yet). A model file put in
    place of another changes what is measured of a device with the same code (how far a job can grow on it, how large
    its layers are): a 1.5B file of 8,192 positions was taken for its 2,048-position predecessor, and the device left
    out of the layout."""
    found = {}
    for path in paths:
        try:
            stat = path.stat()
            found[path.name] = [stat.st_size, stat.st_mtime_ns]
        except OSError:
            found[path.name] = []
    return found


def code_of(package: pathlib.Path) -> list[tuple[str, bytes]]:
    """The files of ``CODE`` under the package, by their path in it."""
    found = []
    for part in CODE:
        path = package / part
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in CODE_SUFFIXES)
        found += [(str(f.relative_to(package)), f.read_bytes()) for f in files]
    return found


def this_machine() -> dict:
    """What the machine is, as far as its speed goes."""
    return {"system": platform.system(), "machine": platform.machine(), "processor": platform.processor(),
            "cpus": os.cpu_count(), "python": platform.python_version()}
