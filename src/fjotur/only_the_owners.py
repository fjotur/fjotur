"""What a host keeps is for its owner's account alone: on a machine that several people have accounts on, another could read
the jobs handed in, what their programs printed, and the host's log. The folder itself is closed (0700), so that whatever is
written in it later is behind it too, by whichever program; the jobs and the log are closed again by themselves.

Only a folder of Fjotur's own making is closed: settings may be named anywhere, and somebody's home or a project's folder is
not Fjotur's to close. There its own folders and files in it are, by their names. Windows keeps a user's folder from the others by itself.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable, Iterable, MutableMapping

TEMPORARY = "temporary"
COMPILED = "compiled"
FOLDERS = ("secrets", "asks", "jobs", "programs", "requests", TEMPORARY)  # Fjotur's own, wherever the settings are
BY_ITSELF = (COMPILED,)  # ... and those a host's start does not close with the others: how one was left says whether what is in it is trusted (``for_compiled``)
# What the host and the commands write beside the settings, by its name there. (``tests/test_host_starts.py`` looks at what a
# pool's hosts really leave there: a file that is not named here fails it.)
FILES = ("host.log", "host-????-??-??*.log", "batches.db*", "pause", "left-pool", "not-kept",
         *(f"{name}.json" for name in ("status", "pool", "measured", "record", "record-copy", "usage", "serve_change", "downloads", "removals", "creating", "creating-step", "host-started",
                                       "release-seen", "stock", "stock-built", "front-alive", "joining")))
SEEN_BY_OTHERS = ("other accounts of this computer can come into {folder}, the folder you keep Fjotur's settings in. Fjotur closes its own "
                  "files there; to close the folder: chmod 700 {folder}")


def opened(path, flags: int) -> int:
    """An ``opener`` for ``open``: a file made by it is its owner's alone."""
    return os.open(path, flags, 0o600)


def write_text(path: pathlib.Path, text: str) -> None:
    """``path`` written anew, for its owner alone from the first byte."""
    with open(path, "w", encoding="utf-8", opener=opened) as file:
        if os.name == "posix":
            try:
                os.fchmod(file.fileno(), 0o600)  # one that was there before keeps its own mode
            except OSError:
                pass  # (another's file this account may write, or a disk without modes)
        file.write(text)


def others_come_in(folder: pathlib.Path, system: str = sys.platform) -> bool:
    """Whether some other account of the machine can come into ``folder``: into it, and into each one above it."""
    if system == "win32":
        return False
    folder = folder.resolve()
    try:
        return all(each.stat().st_mode & 0o011 for each in (folder, *folder.parents))
    except OSError:
        return False


def close_to_others(path: pathlib.Path, say: Callable[[str], None], system: str = sys.platform) -> bool:
    """Take what others may do with ``path`` away, where it is this account's; whether anything was changed. A link is
    left as it is, with what it leads to: that is somewhere its owner chose."""
    if system == "win32":
        return False
    try:
        if stat.S_ISLNK(os.lstat(path).st_mode):
            say(f"PRIVATE: {path} is a link: who may read what it leads to is left as it is")
            return False
        handle = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)  # what is looked at is what is changed, whatever happens to the name
    except FileNotFoundError:
        return False
    except OSError as error:
        say(f"PRIVATE: {path} could not be looked at: {error.strerror}")
        return False
    try:
        now = os.fstat(handle)
        if now.st_uid != os.getuid():
            say(f"PRIVATE: {path} is another account's: who may read it is left as it is")
            return False
        if not stat.S_IMODE(now.st_mode) & 0o077:
            return False
        os.fchmod(handle, stat.S_IMODE(now.st_mode) & 0o700)
        return True
    except OSError as error:  # a file system that keeps no such rights
        say(f"PRIVATE: who may read {path} could not be changed: {error.strerror}")
        return False
    finally:
        os.close(handle)


def own_folders(root: pathlib.Path, names: Iterable[str], say: Callable[[str], None], system: str = sys.platform) -> None:
    """The folders ``names`` in ``root``, there and closed before anything is put in them: for whoever keeps its work in
    a folder the settings name, which the host's start has not closed or found there yet. ``root`` stays as it is."""
    for name in names:
        (root / name).mkdir(parents=True, exist_ok=True)
        close_to_others(root / name, say, system)


def _alone_in(root: pathlib.Path, name: str, system: str) -> pathlib.Path:
    """The folder ``name`` in ``root``, where it is this account's and no other can put anything in its place; else
    ``PermissionError``, or another ``OSError``."""
    folder = root / name
    if system != "win32" and (stat.S_IMODE((there := os.stat(root)).st_mode) & 0o022 or there.st_uid != os.getuid()):
        raise PermissionError(f"other accounts can write in {root}")
    if os.path.lexists(folder):
        seen = os.lstat(folder)
        if not stat.S_ISDIR(seen.st_mode) or (system != "win32" and seen.st_uid != os.getuid()):
            raise PermissionError(f"{folder} is a link, or another account's")
    return folder


def _made(folder: pathlib.Path, system: str) -> None:
    folder.mkdir(mode=0o700, exist_ok=system == "win32")
    if system != "win32":
        os.chmod(folder, 0o700)


def for_temporary(root: pathlib.Path, say: Callable[[str], None], system: str = sys.platform,
                  at_the_end: Callable[[Callable[[], None]], object] = lambda done: None) -> dict[str, str]:
    """What is added to the environment of a process that computes, for its temporary files to be where no other account
    comes: AMD's compiler writes the kernels it makes there and reads them again before they run, and so does PyTorch on
    Windows; in the system's own folder another account could put others in their place. A folder in ``root``, made anew and empty at every start; where
    what is there is a link, another account's, or in a folder others may write in, one of this account's own beside the
    system's others, of a name nobody can know before: that one is new at every start, so ``at_the_end`` is given what
    takes it away again."""
    try:
        folder = _alone_in(root, TEMPORARY, system)
        if os.path.lexists(folder):
            shutil.rmtree(folder, ignore_errors=system == "win32")  # (Windows: a file still open somewhere stays)
        _made(folder, system)
    except OSError as error:
        folder = pathlib.Path(tempfile.mkdtemp(prefix="fjotur-"))  # (made for this account alone)
        at_the_end(lambda: shutil.rmtree(folder, ignore_errors=True))
        say(f"PRIVATE: temporary files go to {folder}: {error}")
    return {"TEMP": str(folder), "TMP": str(folder)} if system == "win32" else {"TMPDIR": str(folder)}


def _is_this_accounts_alone(folder: pathlib.Path) -> bool:
    """Whether ``folder`` is a folder no other account can come into, nor put another in the place of."""
    try:
        seen, above = os.lstat(folder), os.stat(folder.parent)
    except (OSError, ValueError):
        return False
    replaced = above.st_uid not in (0, os.getuid()) or (above.st_mode & 0o022 and not above.st_mode & stat.S_ISVTX)
    return folder.is_absolute() and stat.S_ISDIR(seen.st_mode) and seen.st_uid == os.getuid() and not seen.st_mode & 0o077 and not replaced


def own_temporary(environ: MutableMapping[str, str], at_the_end: Callable[[Callable[[], None]], object], system: str = sys.platform) -> None:
    """The same for a process that is there already, before it loads what computes: one a host started has its folder and
    keeps it, and so does one whose ``TMPDIR`` is this account's alone (a Mac's is). Any other is given one of its own,
    of a name nobody can know before, which ``at_the_end`` is given what takes away; ``OSError`` where none can be made
    that is this account's alone. Windows has one for each account."""
    if system == "win32" or _is_this_accounts_alone(pathlib.Path(environ.get("TMPDIR", ""))):
        return
    folder = tempfile.mkdtemp(prefix="fjotur-")  # (made for this account alone)
    if not _is_this_accounts_alone(pathlib.Path(folder)):  # where it was made, others may put another in its place
        shutil.rmtree(folder, ignore_errors=True)
        raise PermissionError(f"other accounts can change what is in {os.path.dirname(folder)}")
    at_the_end(lambda: shutil.rmtree(folder, ignore_errors=True))
    environ["TMPDIR"] = folder
    tempfile.tempdir = None  # Python's own answer, where it was asked before, is asked for anew


def for_compiled(root: pathlib.Path, say: Callable[[str], None], system: str = sys.platform) -> dict[str, str]:
    """The same, for the kernels AMD's compiler keeps from one start to the next and runs as it finds them: it has a folder
    of its own for them in the user's cache, whatever the temporary one is. A folder in ``root`` instead, which stays; one
    others could come into until now is emptied, since the compiler lets a group write what it makes, and what is in it need
    not be ours. Where no folder there is this
    account's alone, none are kept: they are made again at every start."""
    try:
        folder = _alone_in(root, COMPILED, system)
        if system != "win32" and folder.exists() and stat.S_IMODE(os.lstat(folder).st_mode) & 0o077:
            say(f"PRIVATE: other accounts could come into {folder}: the kernels kept there are made again")
            shutil.rmtree(folder)
        if not folder.exists():
            _made(folder, system)
    except OSError as error:
        say(f"PRIVATE: the kernels of an AMD card are made again at every start: {error}")
        return {"AMD_COMGR_CACHE": "0"}
    return {"AMD_COMGR_CACHE": "1", "AMD_COMGR_CACHE_DIR": str(folder)}


def keep_private(settings: pathlib.Path, own: pathlib.Path, say: Callable[[str], None], system: str = sys.platform) -> None:
    """At a host's start: its folder closed to other accounts, where the settings are in ``own``, the folder Fjotur makes for
    them; and in any case its own folders and files in there."""
    folder = settings.parent
    closed = []
    if own.exists() and own.resolve() == folder.resolve():
        closed += [own] if close_to_others(own, say, system) else []
    files = [path for name in (settings.name, settings.name + ".*", *FILES) for path in sorted(folder.glob(name)) if not path.is_dir()]
    closed += [path for path in (*(folder / name for name in FOLDERS), *files) if close_to_others(path, say, system)]
    if closed:
        say(f"PRIVATE: only this account can read {', '.join(map(str, closed))} from now on")
