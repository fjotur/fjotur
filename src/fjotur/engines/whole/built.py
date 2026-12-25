"""Where the C side is kept once it is built, and how it is loaded from there.

The C side is built on the machine it runs on (``forward.build``), once for each form of it, and the file made is
loaded again at every start. What is loaded from that file runs as this user, so the file is kept in a folder of
this user's own that nobody else may write to, made for the user alone, and both the folder and the file are looked
at before anything is loaded from them: each has to be what it is taken for (a folder, a file; no link to one),
this user's, and nobody else's to write to. One that is not is refused with the reason, and nothing is kept or
looked for anywhere else instead.

How that is looked at differs by system, so there is one keeper for each: ``Own`` where a folder can be opened and
asked whose it is, ``OnWindows`` where it cannot. ``own`` gives this system's.
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import platform
import stat

FOR_THE_USER_ALONE = 0o700
OTHERS_WRITE = stat.S_IWGRP | stat.S_IWOTH


class Refused(RuntimeError):
    """The folder the C side is kept in, or the file of it there, is not this user's alone; or cannot be made so."""


def where(system: str | None = None, environ=os.environ, home=pathlib.Path.home) -> pathlib.Path:
    """The folder the C side is kept in: under this system's folder for what a user's programs can make again."""
    system = system or platform.system()
    if system == "Darwin":
        base = pathlib.Path(home()) / "Library" / "Caches"
    elif system == "Windows":
        base = pathlib.Path(environ.get("LOCALAPPDATA") or pathlib.Path(home()) / "AppData" / "Local")
    else:  # (a path that does not start at the root is to be taken as not said: the XDG Base Directory Specification)
        said = environ.get("XDG_CACHE_HOME", "")
        base = pathlib.Path(said) if os.path.isabs(said) else pathlib.Path(home()) / ".cache"
    return base / "fjotur" / "built"


def to_keep_it_elsewhere(system: str | None = None) -> str:
    """What a user sets to have the C side kept in another folder, in a few words; nothing where there is no such thing."""
    return {"Linux": "set XDG_CACHE_HOME to a folder of this user's own", "Windows": "set LOCALAPPDATA to a folder of this user's own"}.get(system or platform.system(), "")


def _making(folder: pathlib.Path) -> None:
    """Make the folder where there is none, and every folder above it that is not there either, each for this user
    alone (the XDG Base Directory Specification asks that of a folder made for it): under a mask that lets others
    write, one made by the mask could have the folder in it put aside by another user. One that is there already is
    left as it is: whether it will do is for whoever opens it to say."""
    try:
        for each in reversed([each for each in (folder, *folder.parents) if not os.path.lexists(each)]):
            try:
                os.mkdir(each, FOR_THE_USER_ALONE)
            except FileExistsError:
                continue
            os.chmod(each, FOR_THE_USER_ALONE)  # (said outright: a mask may take from the user's own share too)
    except OSError as error:
        raise Refused(f"{folder}, where the C side is kept, could not be made ({error.strerror or error})") from None


class Own:
    """The folder, opened: what is asked of it and of the files in it is asked of the folder that was opened, whatever
    is given its name meanwhile. ``uid``: the user it has to be of. ``looked``: what says whose a file is and who may
    write to it (``os.stat``, which takes an opened folder's number, or a name in one)."""

    def __init__(self, folder: pathlib.Path, uid: int, looked=os.stat) -> None:
        self.folder, self.uid, self._looked = pathlib.Path(folder), uid, looked
        _making(self.folder)
        try:
            self.at = os.open(self.folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as error:
            raise Refused(f"{self.folder}, where the C side is kept, is not a folder, or is a link to one ({error.strerror or error})") from None
        try:
            seen = looked(self.at)
            self._refuse_another_users(seen, str(self.folder))
            self._refuse_others_writing(seen, str(self.folder))
        except BaseException:
            self.close()
            raise

    def _refuse_another_users(self, seen, what: str) -> None:
        if seen.st_uid != self.uid:
            raise Refused(f"{what} is another user's (user {seen.st_uid}; this is user {self.uid}): the C side is kept and loaded only where this user alone writes")

    def _refuse_others_writing(self, seen, what: str) -> None:
        if stat.S_IMODE(seen.st_mode) & OTHERS_WRITE:
            raise Refused(f"{what} may be written to by others than its user (its mode is {stat.S_IMODE(seen.st_mode):o}): the C side is kept and loaded only where this user alone writes")

    def _seen(self, name: str):
        return self._looked(name, dir_fd=self.at, follow_symlinks=False)

    def has(self, name: str) -> bool:
        try:
            self._seen(name)
        except FileNotFoundError:
            return False
        return True

    def being_made(self, name: str) -> pathlib.Path:
        """Where to make the file called ``name``: in the folder, under a name of this process's own, so that another
        process never loads half of one."""
        return self.folder / _of_this_process(name)

    def take(self, made: pathlib.Path, name: str) -> None:
        """Give what was made at ``made`` (``being_made``) its name, for this user alone to write."""
        try:
            file = os.open(made.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=self.at)
        except OSError as error:
            raise Refused(f"{made}: what was built is not in the folder it was built into, or is a link ({error.strerror or error})") from None
        try:
            seen = self._looked(file)
            if not stat.S_ISREG(seen.st_mode):
                raise Refused(f"{made}: what was built is not a file")
            self._refuse_another_users(seen, str(made))
            os.fchmod(file, FOR_THE_USER_ALONE)  # (not left to the mask it was made under, which may let a group write)
        finally:
            os.close(file)
        try:
            os.replace(made.name, name, src_dir_fd=self.at, dst_dir_fd=self.at)
        except OSError:  # another process made it meanwhile and has it open: theirs is the same
            if not self.has(name):
                raise
            self.discard(made)

    def discard(self, made: pathlib.Path) -> None:
        try:
            os.unlink(made.name, dir_fd=self.at)
        except FileNotFoundError:
            pass

    def load(self, name: str) -> ctypes.CDLL:
        """The file called ``name``, loaded, once it is seen to be a file of this user's that nobody else may write to."""
        what = str(self.folder / name)
        try:
            seen = self._seen(name)
        except OSError as error:
            raise Refused(f"{what}: {error.strerror or error}") from None
        if not stat.S_ISREG(seen.st_mode):
            raise Refused(f"{what} is not a file, or is a link to one: the C side is loaded only from a file of its own")
        self._refuse_another_users(seen, what)
        self._refuse_others_writing(seen, what)
        # Loaded through the folder that was opened and looked at, where the system gives a way to (Linux): the
        # folder's name is then not followed again. The file's name says which form of the C side it is, so two
        # forms never go by one name to the system's loader, which gives back what it loaded under a name before.
        through = f"/proc/self/fd/{self.at}/{name}"
        return ctypes.CDLL(through if os.path.exists(through) else what)

    def close(self) -> None:
        if getattr(self, "at", None) is not None:
            os.close(self.at)
            self.at = None


class OnWindows:
    """The folder where a folder cannot be opened and asked whose it is: it lies under the user's own application
    data, which the system keeps for that user, and it and the file are looked at by name (a folder, a file; no link
    or junction) before anything is loaded."""

    def __init__(self, folder: pathlib.Path) -> None:
        self.folder = pathlib.Path(folder)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise Refused(f"{self.folder}, where the C side is kept, could not be made ({error.strerror or error})") from None
        if _is_link(self.folder) or not self.folder.is_dir():
            raise Refused(f"{self.folder}, where the C side is kept, is not a folder, or is a link to one")

    def has(self, name: str) -> bool:
        return os.path.lexists(self.folder / name)

    def being_made(self, name: str) -> pathlib.Path:
        return self.folder / _of_this_process(name)

    def take(self, made: pathlib.Path, name: str) -> None:
        try:
            os.replace(made, self.folder / name)
        except OSError:  # another process made it meanwhile and has it open (Windows will not have it replaced): theirs is the same
            if not self.has(name):
                raise
            self.discard(made)

    def discard(self, made: pathlib.Path) -> None:
        pathlib.Path(made).unlink(missing_ok=True)

    def load(self, name: str) -> ctypes.CDLL:
        what = self.folder / name
        if _is_link(what) or not what.is_file():
            raise Refused(f"{what} is not a file, or is a link to one: the C side is loaded only from a file of its own")
        return ctypes.CDLL(str(what))

    def close(self) -> None:
        pass


def _of_this_process(name: str) -> str:
    """``name`` with this process's number before its ending (a compiler may go by the ending)."""
    stem, ending = os.path.splitext(name)
    return f"{stem}.{os.getpid()}{ending}"


def _is_link(path: pathlib.Path) -> bool:
    return os.path.islink(path) or os.path.isjunction(path)


def own(system: str | None = None, environ=os.environ, home=pathlib.Path.home):
    """This system's keeper of the C side, on the folder this user has for it (``where``)."""
    system = system or platform.system()
    folder = where(system, environ, home)
    return OnWindows(folder) if system == "Windows" else Own(folder, os.getuid())
