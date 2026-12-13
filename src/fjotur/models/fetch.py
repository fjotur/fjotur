"""One pinned file onto this machine's disk: resumed where it stopped, kept only when its sha256 is the pinned one.

The bytes come from a ``Source`` (where they are is a point of variation: the original's host, a machine of the
pool that has the file, a mirror); ``fetch`` tries the sources it is given in turn. What has come so far is kept in
``<file>.partial``; a later fetch reads that part once for the hash and asks only for the rest. The whole file's
sha256 is compared with the pin before the file takes its name (a rename in the same folder, so no half file is ever
under the real name), and a mark beside it (``<file>.verified``: its size and sha256) lets a later start see it is
whole without reading gigabytes again.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
from dataclasses import dataclass
from typing import Callable, Iterator, Protocol, Sequence

SPARE_DISK = 2 * 2**30  # left free beside what a download still needs
CHUNK = 1 << 20
TRIES = 5  # connections in a row that brought nothing, before a source is given up


@dataclass(frozen=True)
class Pinned:
    """A file as the catalog pins it: where it sits in its origin, how large it is, and its sha256."""

    path: str
    size: int
    sha256: str


class Source(Protocol):
    name: str

    def read(self, path: str, offset: int) -> Iterator[bytes]:
        """The file's bytes from ``offset`` on; raises ``OSError`` when the connection is lost."""


class FetchError(Exception):
    """A file could not be had: said in words, for the machine's status."""


class NoRoom(FetchError):
    pass


class Mismatch(FetchError):
    pass


class Stopped(FetchError):
    pass


def _mark_of(into: pathlib.Path) -> pathlib.Path:
    return into.with_name(into.name + ".verified")


def _partial_of(into: pathlib.Path) -> pathlib.Path:
    return into.with_name(into.name + ".partial")


def verified(into: pathlib.Path, file: Pinned) -> bool:
    """Is the file there, whole, with the mark of the pinned sha256 beside it? (Nothing is read but the mark.)"""
    try:
        mark = json.loads(_mark_of(into).read_text(encoding="utf-8"))
        return mark == {"size": file.size, "sha256": file.sha256} and into.stat().st_size == file.size
    except (OSError, ValueError):
        return False


def _mark(into: pathlib.Path, file: Pinned) -> None:
    _mark_of(into).write_text(json.dumps({"size": file.size, "sha256": file.sha256}), encoding="utf-8")


def _hash_of(path: pathlib.Path, stop: Callable[[], bool]) -> tuple[object, int]:
    digest, read = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            if stop():
                raise Stopped("stopped")
            digest.update(chunk)
            read += len(chunk)
    return digest, read


def adopt(into: pathlib.Path, file: Pinned, stop: Callable[[], bool] = lambda: False) -> bool:
    """A file already at ``into`` without a mark (put there by hand, or before marks were kept): read it once and mark
    it when it is the pinned one. A file of another size or hash is left as it is, and False said."""
    if verified(into, file):
        return True
    try:
        if into.stat().st_size != file.size:
            return False
    except OSError:
        return False
    digest, _ = _hash_of(into, stop)
    if digest.hexdigest() != file.sha256:
        return False
    _mark(into, file)
    return True


def fetch(
    file: Pinned,
    into: pathlib.Path,
    sources: Sequence[Source],
    *,
    free: Callable[[pathlib.Path], int],
    progress: Callable[[int], None] = lambda done: None,
    stop: Callable[[], bool] = lambda: False,
    spare: int = SPARE_DISK,
) -> None:
    """Have ``file`` at ``into``, whole and verified. ``free(folder)`` says how many bytes that folder's disk has left;
    ``progress(done)`` hears the bytes there so far; ``stop()`` true ends it (what came is kept for next time)."""
    if verified(into, file):
        progress(file.size)
        return
    if adopt(into, file, stop):
        progress(file.size)
        return
    if not sources:
        raise FetchError(f"{file.path}: nowhere to download it from")
    into.parent.mkdir(parents=True, exist_ok=True)
    partial = _partial_of(into)
    reasons, mismatched = [], []
    for source in sources:
        try:
            _from(source, file, partial, free=free, progress=progress, stop=stop, spare=spare)
        except Mismatch as e:  # what came is not the pinned file: none of it is kept, and the next source is asked
            partial.unlink(missing_ok=True)
            reasons.append(str(e))
            mismatched.append(source.name)
            continue
        except (NoRoom, Stopped):
            raise
        except FetchError as e:
            reasons.append(str(e))
            continue
        os.replace(partial, into)
        _mark(into, file)
        return
    if mismatched and len(mismatched) == len(reasons):
        raise Mismatch("; ".join(reasons))
    raise FetchError("; ".join(reasons))


def _from(source: Source, file: Pinned, partial: pathlib.Path, *, free, progress, stop, spare) -> None:
    have = partial.stat().st_size if partial.exists() else 0
    if have > file.size:
        partial.unlink()
        have = 0
    needed = file.size - have + spare
    left = free(partial.parent)
    if left < needed:
        raise NoRoom(f"{file.path} needs {needed / 2**30:.1f} GiB free (with {spare / 2**30:.0f} GiB to spare); the disk has {left / 2**30:.1f} GiB")
    digest, have = _hash_of(partial, stop) if have else (hashlib.sha256(), 0)
    progress(have)
    fruitless = 0
    with open(partial, "ab") as out:
        while have < file.size:
            began = have
            try:
                for chunk in source.read(file.path, have):
                    if stop():
                        raise Stopped("stopped")
                    chunk = chunk[: file.size - have]
                    out.write(chunk)
                    digest.update(chunk)
                    have += len(chunk)
                    progress(have)
                    if have >= file.size:
                        break
            except OSError as e:
                out.flush()
                fruitless = 0 if have > began else fruitless + 1
                if fruitless >= TRIES:
                    raise FetchError(f"{file.path} from {source.name}: {e} ({have} of {file.size} bytes kept for next time)") from e
                continue
            if have < file.size:  # the source ended early without an error
                fruitless = 0 if have > began else fruitless + 1
                if fruitless >= TRIES:
                    raise FetchError(f"{file.path} from {source.name}: it ends at {have} of {file.size} bytes")
    if digest.hexdigest() != file.sha256:
        raise Mismatch(f"{file.path} from {source.name}: its sha256 is {digest.hexdigest()}, not the pinned {file.sha256}")
