"""A working folder made into the code a command job takes: which files go, which are refused and why, and one tar of
them that is the same bytes whenever the same files are packed, so that its hash names the program.

What the folder has is asked of a ``Listing``: a git checkout says what it tracks, what is new and what it ignores; a
folder outside git has no such list, so what goes is said by name. The packing itself is the same for both.

What is refused is refused before anything is packed, each with its path and why: links and other special files,
git submodules, git-lfs pointers (the data is not in the folder), two paths that differ only in letter case or Unicode
form (one would overwrite the other on a Mac), names that look like secrets unless each is let through by name, and a
folder or a file over the limits. These catch common mistakes; they do not prove the code holds no secret.

Each file is read once, hashed as it is read, and checked unchanged afterwards; the tar holds exactly those bytes.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import gzip
import hashlib
import io
import os
import pathlib
import stat
import subprocess
import tarfile
import unicodedata
from typing import Callable, Protocol

ALWAYS_LEFT = (".venv", "node_modules", "__pycache__", ".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build",
               ".ipynb_checkpoints", "fjotur-out")  # any path with one of these as a part
SECRET_LIKE = (".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*", "id_ecdsa*", "credentials*", ".netrc", ".npmrc",
               ".pypirc")  # a file's own name
SECRET_FOLDERS = (".aws", ".ssh", ".gnupg")  # any path with one of these as a part
LFS_POINTER = b"version https://git-lfs.github.com/spec/"
MAX_TOTAL = 200 * 2**20
MAX_FILE = 50 * 2**20
MAX_LOOSE_FOLDER = 50 * 2**20  # a folder outside git, packed whole


@dataclasses.dataclass(frozen=True)
class Listed:
    """What a folder holds, as its listing sees it: paths relative to the root, with ``/``."""
    files: tuple[str, ...]  # what goes unless refused
    untracked: tuple[str, ...] = ()  # new, not ignored: goes only when asked for
    skipped: int = 0  # ignored by the listing: never goes
    refused: tuple[tuple[str, str], ...] = ()  # (path, why) the listing itself knows of (a submodule)
    whole_folder: bool = False  # nothing chose these files: the folder's size limit holds


class Listing(Protocol):
    def list(self, root: pathlib.Path) -> Listed: ...


class GitListing:
    """A git checkout: what it tracks, as it is on disk now (a tracked file deleted does not go), what is new and not
    ignored, and how many paths it ignores."""

    def __init__(self, run: Callable[..., subprocess.CompletedProcess] = subprocess.run, git: str = "git"):
        self.run, self.git = run, git

    def _z(self, root: pathlib.Path, *args: str) -> list[str]:
        done = self.run([self.git, "-C", str(root), *args], capture_output=True, check=True)
        return [p.decode("utf-8", "surrogateescape") for p in done.stdout.split(b"\0") if p]

    def list(self, root: pathlib.Path) -> Listed:
        staged = self._z(root, "ls-files", "-z", "--stage")  # "mode hash stage\tpath"
        deleted = set(self._z(root, "ls-files", "-z", "--deleted"))
        files, refused = [], []
        for line in staged:
            head, _, path = line.partition("\t")
            mode = head.split(" ")[0]
            if mode == "160000":
                refused.append((path, "a git submodule: its files are not packed"))
            elif path not in deleted:
                files.append(path)
        untracked = self._z(root, "ls-files", "-z", "--others", "--exclude-standard")
        skipped = len(self._z(root, "ls-files", "-z", "--others", "--ignored", "--exclude-standard", "--directory"))
        return Listed(tuple(sorted(set(files))), tuple(sorted(untracked)), skipped, tuple(refused))


class NamedListing:
    """A folder outside git: the paths named (files, or folders taken whole), or, with none named, the whole folder,
    which its own size limit then holds."""

    def __init__(self, named: tuple[str, ...] = ()):
        self.named = named

    def list(self, root: pathlib.Path) -> Listed:
        found: list[str] = []
        for start in [root / n for n in self.named] or [root]:
            if start.is_dir() and not start.is_symlink():
                for folder, dirs, names in os.walk(start):
                    dirs[:] = sorted(d for d in dirs if d not in ALWAYS_LEFT)
                    found += [(pathlib.Path(folder) / n).relative_to(root).as_posix() for n in names]
            else:
                found.append(start.relative_to(root).as_posix())
        return Listed(tuple(sorted(set(found))), whole_folder=not self.named)


@dataclasses.dataclass(frozen=True)
class Packed:
    tar: pathlib.Path
    sha256: str  # of the tar's bytes: the program's name
    files: tuple[tuple[str, int, str, bool], ...]  # (path, bytes, sha256, executable)
    total: int
    untracked: tuple[str, ...]  # new files, and whether they went
    untracked_went: bool
    skipped: int
    left: tuple[str, ...]  # tracked or named but always left out (a cache, a former output, an input sent apart)


class Refused(Exception):
    """Nothing is packed: ``reasons`` is (path, why) for each, or ("", why) for the whole."""

    def __init__(self, reasons: list[tuple[str, str]]):
        super().__init__("; ".join(f"{p}: {w}" if p else w for p, w in reasons))
        self.reasons = reasons


class Undecided(Exception):
    """New files are there and nobody said whether they go: ``untracked`` lists them."""

    def __init__(self, untracked: tuple[str, ...]):
        super().__init__(f"{len(untracked)} new files not in git: say whether they go")
        self.untracked = untracked


def _left_out(path: str, apart: set[str]) -> bool:
    return path in apart or any(part in ALWAYS_LEFT for part in path.split("/"))


def _secret_like(path: str) -> bool:
    parts = path.split("/")
    return any(part in SECRET_FOLDERS for part in parts[:-1]) or any(fnmatch.fnmatch(parts[-1], p) for p in SECRET_LIKE)


def choose(root: pathlib.Path, listed: Listed, untracked: bool | None, allowed: set[str] = frozenset(),
           apart: set[str] = frozenset()) -> tuple[list[str], list[str]]:
    """The files that go and those left out, or ``Refused`` / ``Undecided``. ``untracked``: whether new files go (None:
    not said); ``allowed``: secret-like paths let through by name; ``apart``: paths sent as inputs of their own."""
    if listed.untracked and untracked is None:
        candidates = tuple(p for p in listed.untracked if not _left_out(p, apart))
        if candidates:
            raise Undecided(candidates)
    wanted = list(listed.files) + (list(listed.untracked) if untracked else [])
    going = [p for p in wanted if not _left_out(p, apart)]
    left = [p for p in wanted if _left_out(p, apart)]
    reasons = list(listed.refused)
    folded: dict[str, str] = {}
    for path in going:
        full = root / path
        try:
            mode = os.lstat(full).st_mode
        except FileNotFoundError:
            reasons.append((path, "listed, but not on disk"))
            continue
        if stat.S_ISLNK(mode):
            reasons.append((path, "a link: links are not packed"))
        elif not stat.S_ISREG(mode):
            reasons.append((path, "not a plain file"))
        elif _secret_like(path) and path not in allowed:
            reasons.append((path, "looks like a secret: let it through by name if it must go"))
        else:
            with open(full, "rb") as f:
                if f.read(len(LFS_POINTER)) == LFS_POINTER:
                    reasons.append((path, "a git-lfs pointer: the data it points to is not in the folder"))
        key = unicodedata.normalize("NFC", path).casefold()
        if key in folded:
            reasons.append((path, f"the same name as {folded[key]} but for letter case or Unicode form"))
        folded.setdefault(key, path)
    if reasons:
        raise Refused(reasons)
    return going, left


def pack(root: pathlib.Path, going: list[str], into: pathlib.Path, whole_folder: bool = False,
         max_total: int = MAX_TOTAL, max_file: int = MAX_FILE, max_loose: int = MAX_LOOSE_FOLDER,
         level: int = 6) -> tuple[str, list, int]:
    """One gzipped tar of ``going``, the same bytes for the same files: paths sorted, times and owners nought, modes
    644 or 755, no extended attributes, no time in the gzip header. Its sha256, the files (path, bytes, sha256,
    executable), the total; ``Refused`` over the limits or when a file changes while it is read."""
    sizes = {p: os.lstat(root / p).st_size for p in going}
    total = sum(sizes.values())
    reasons = [(p, f"{s / 2**20:.0f} MiB, over the {max_file // 2**20} MiB a file may be") for p, s in sizes.items() if s > max_file]
    limit = max_loose if whole_folder else max_total
    if total > limit:
        reasons.append(("", f"{total / 2**20:.0f} MiB of code, over the {limit // 2**20} MiB"
                            + (" a folder outside git may be packed whole: name what goes" if whole_folder else "")))
    if reasons:
        raise Refused(reasons)
    files = []
    hashed = hashlib.sha256()
    with open(into, "wb") as raw:
        hashing = _Hashing(raw, hashed)
        with gzip.GzipFile(filename="", mode="wb", fileobj=hashing, mtime=0, compresslevel=level) as zipped:
            with tarfile.open(fileobj=zipped, mode="w", format=tarfile.PAX_FORMAT) as tar:
                for path in sorted(going, key=lambda p: p.encode("utf-8", "surrogateescape")):
                    full = root / path
                    before = os.lstat(full)
                    with open(full, "rb") as f:
                        data = f.read()
                    after = os.lstat(full)
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or len(data) != after.st_size:
                        raise Refused([(path, "changed while it was read: pack again")])
                    executable = bool(before.st_mode & 0o111)
                    info = tarfile.TarInfo(path)
                    info.size, info.mode, info.mtime = len(data), 0o755 if executable else 0o644, 0
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    tar.addfile(info, io.BytesIO(data))
                    files.append((path, len(data), hashlib.sha256(data).hexdigest(), executable))
    return hashed.hexdigest(), files, total


class _Hashing(io.RawIOBase):
    """Writes through, hashing what passes."""

    def __init__(self, raw, hashed):
        self.raw, self.hashed = raw, hashed

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        self.hashed.update(data)
        return self.raw.write(data)


def snapshot(root: pathlib.Path, listing: Listing, into: pathlib.Path, untracked: bool | None = None,
             allowed: set[str] = frozenset(), apart: set[str] = frozenset()) -> Packed:
    """The folder at ``root`` packed into ``into`` as ``listing`` sees it; ``Refused`` or ``Undecided`` instead."""
    listed = listing.list(root)
    going, left = choose(root, listed, untracked, allowed, apart)
    sha, files, total = pack(root, going, into, listed.whole_folder)
    return Packed(into, sha, tuple(files), total, listed.untracked, bool(untracked), listed.skipped, tuple(left))
