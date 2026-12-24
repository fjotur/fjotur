"""Each model this machine's processor computes, laid out once as the processor's core maps it (``engines.whole.image``).

Mapped from such a file a model loads in a fraction of a second and gives its memory back the moment it is let go;
from its file of numbers it takes seconds (14B: 15 s) and, on macOS, the allocator keeps a gigabyte of what was let
go. So once a model's numbers are here and verified, the host lays it out beside them, in a program of its own (it
takes the whole model in memory while it works, which the host should not keep), at low priority, and only when
the machine is not held for its owner, has the memory to do it and the disk for a second copy. Where it cannot,
it says why once and the units go on loading from the numbers, as before.

A unit about to start waits for it (``coming``): started from the numbers it would be started again moments later, just
as a new pool has said it is ready and is asked its first question.
"""

from __future__ import annotations

import pathlib
import subprocess
import threading
from typing import Callable, Iterable, Sequence

from ..engines.whole.image_format import VERSION, version_of

DISK_SPARE = 2 * 2**30  # bytes left free on the disk after the laid-out copy
MEMORY_TIMES = 1.25  # laying a model out takes about this many times its size in memory, besides what the system needs


def image_of(numbers: pathlib.Path) -> pathlib.Path:
    """Where the processor's core looks for a model laid out (``forward.beside``)."""
    return numbers.with_suffix(".img")


def wanted(numbers: pathlib.Path, version: int = VERSION) -> bool:
    """Whether this model still has to be laid out: there is no copy, the one there is older than its numbers, or it is
    of another layout than this build writes (``image_format``: the core changed its records since, and refuses it).
    The last is why a new version of the core needs nobody to lay every model out again by hand."""
    image = image_of(numbers)
    try:
        if image.stat().st_mtime_ns < numbers.stat().st_mtime_ns:
            return True
    except FileNotFoundError:
        return True
    return version_of(image) != version


class Images:
    """Lays out, one at a time, the models that still need it. ``lay`` runs the laying out (a program of its own)
    and raises with what went wrong; ``free_disk`` and ``memory`` are this machine's (bytes); ``held`` says whether
    the machine is held for its owner now."""

    def __init__(self, lay: Callable[[pathlib.Path], None], free_disk: Callable[[pathlib.Path], int], memory: int,
                 held: Callable[[], bool], say: Callable[[str], None] = print):
        self.lay, self.free_disk, self.memory, self.held, self.say = lay, free_disk, memory, held, say
        self.why_not: dict[str, str] = {}  # model file -> why it is not laid out (said once)
        self.failed: set[str] = set()  # tried and failed: not tried again until its numbers change

    def _not(self, numbers: pathlib.Path, why: str) -> None:
        if self.why_not.get(str(numbers)) != why:
            self.why_not[str(numbers)] = why
            self.say(f"IMAGE {numbers.name} not laid out: {why}; it loads from its numbers, more slowly")

    def _short(self, size: int, folder: pathlib.Path) -> str | None:
        """What this machine is short of for laying out a model of ``size`` bytes."""
        if self.memory < size * MEMORY_TIMES + 2 * 2**30:
            return f"this machine's {self.memory / 2**30:.0f} GiB of memory is too little to lay a {size / 2**30:.1f} GiB model out"
        if self.free_disk(folder) < size + DISK_SPARE:
            return f"the disk has too little room for a second copy ({size / 2**30:.1f} GiB)"
        return None

    @staticmethod
    def _key(numbers: pathlib.Path) -> str:
        return f"{numbers}:{numbers.stat().st_mtime_ns}"

    def coming(self, models: Iterable[pathlib.Path]) -> pathlib.Path | None:
        """The first of ``models`` that is about to be laid out (``step`` would, now); None where none is, or none can be."""
        if self.held():
            return None
        for numbers in models:
            if (numbers.exists() and wanted(numbers) and self._key(numbers) not in self.failed
                    and self._short(numbers.stat().st_size, numbers.parent) is None):
                return numbers
        return None

    def step(self, models: Iterable[pathlib.Path]) -> list[pathlib.Path]:
        """Lay out the first model that needs it and can be, now; the ones laid out (none, or one)."""
        for numbers in models:
            if not numbers.exists() or not wanted(numbers):
                self.why_not.pop(str(numbers), None)
                continue
            key = self._key(numbers)
            if key in self.failed:
                continue
            size = numbers.stat().st_size
            if short := self._short(size, numbers.parent):
                self._not(numbers, short)
                continue
            if self.held():
                return []  # not while the owner uses the machine: next time
            self.say(f"IMAGE laying {numbers.name} out for the processor ({size / 2**30:.1f} GiB)")
            try:
                self.lay(numbers)
            except Exception as error:  # noqa: BLE001 - said; the model loads from its numbers
                self.failed.add(key)
                self._not(numbers, f"laying it out failed ({error})")
                continue
            self.why_not.pop(str(numbers), None)
            self.say(f"IMAGE {numbers.name} laid out: it now loads mapped")
            return [numbers]
        return []


class Laying:
    """The layout program, run for one model at a time (``Images``' ``lay``), and stopped when the host ends.

    A host that ends, or starts again with other settings, takes it with it: left running, it holds the whole model
    in memory beside the next host's, which lays the same model out again. What it had written under a name of its
    own (``engines.whole.image.lay``: the image's name and a process number) goes too. ``command`` is the program
    for a model; ``end`` ends a process and whatever it started (where a program's Python is a launcher that
    starts another, ending the launcher alone leaves the other running)."""

    def __init__(self, command: Callable[[pathlib.Path], Sequence[str]], end: Callable[[subprocess.Popen], None],
                 timeout: float = 3600.0, **popen):
        self.command, self.end, self.timeout, self.popen = command, end, timeout, popen
        self._lock = threading.Lock()
        self._running: tuple[subprocess.Popen, pathlib.Path] | None = None
        self._stopped = False

    def __call__(self, numbers: pathlib.Path) -> None:
        with self._lock:
            if self._stopped:
                raise RuntimeError("the host is stopping")
            process = subprocess.Popen(list(self.command(numbers)), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", **self.popen)
            self._running = (process, numbers)
        try:
            out, err = process.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            self.end(process)
            process.communicate()
            _forget_partial(numbers)
            raise RuntimeError(f"it took more than {self.timeout / 60:.0f} minutes") from None
        finally:
            with self._lock:
                self._running = None
        if self._stopped:
            raise RuntimeError("the host stopped before it was done")
        if process.returncode or "NOT USED" in out:
            raise RuntimeError((err or out).strip()[-300:] or f"ended with {process.returncode}")

    def stop(self) -> None:
        """End the program if one runs, and remove what it had half written. Nothing is laid out after."""
        with self._lock:
            self._stopped, running = True, self._running
        if running is not None:
            process, numbers = running
            self.end(process)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
            _forget_partial(numbers)


def _forget_partial(numbers: pathlib.Path) -> None:
    image = image_of(numbers)
    for part in image.parent.glob(f"{image.name}.*"):
        if part.suffix[1:].isdigit():
            part.unlink(missing_ok=True)


def end_one(process: subprocess.Popen) -> None:
    """Where a program is one process."""
    process.kill()


def end_tree(process: subprocess.Popen) -> None:
    """Windows, where a virtual environment's ``python.exe`` starts the real one: the process and all it started."""
    from ..install_release import whole_path

    subprocess.run(whole_path(["taskkill", "/PID", str(process.pid), "/T", "/F"]), capture_output=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    process.kill()
