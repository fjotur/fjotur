"""The files of a model that is not run, deleted from a machine: asked for on the driver's page, done by each machine's host for itself.

What is asked is a name of the catalog, never a path. Each machine finds the name in its own catalog and works out from that alone
which files those are: no folder is listed, nothing is matched by a pattern. Only what Fjotur downloaded into its own folder of
models goes: not where its owner named a folder of models, no link and nothing behind one, no other account's file, and of the
model's own files only those as large as the mark beside them says. The texts (``original/``) stay: several models share them, and they
are small.

``Removals`` is what a host keeps of it, in a file beside its settings: on the driver what was asked of the other machines, which its
front says to the meeting point; on each machine which asks it has done, how each went, and what its owner has not yet seen was deleted
from another machine."""

from __future__ import annotations

import json
import os
import pathlib
import secrets
import stat
import sys
import threading
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass

from ..engines.whole.image_format import MAGIC
from ..models.catalog import Model, Shelf
from ..only_the_owners import write_text

FILE = "removals.json"
STANDS_S = 60.0  # an ask not come to a machine by then is not done: files must not go days later, when a laptop is opened
SAID_LATE_S = 30.0  # ... and how it went may be said so much later still
KEPT_ASKS, SAID_S = 200, 86400.0  # the asks a machine remembers having done; how long what became of one is told
MARK_MOST = 4096  # bytes of a mark: a size and a hash

# Why a machine kept the files: they are being read or written; its owner named the folder; it is to run the model itself; they are not
# what Fjotur downloaded; a link lies on the way; the ask came too late; this version has no such model; or what the system said.
IN_USE, OWN_FOLDER, OWN_USE, NOT_OURS, LINK, EXPIRED, UNKNOWN, ERROR = "in_use", "own_folder", "own_use", "not_ours", "link", "expired", "unknown_model", "error"


class Kept(Exception):
    """The files stay, and why: one of the codes above, and the words."""

    def __init__(self, code: str, words: str):
        super().__init__(words)
        self.code = code


@dataclass(frozen=True)
class _Name:
    name: str
    marked: bool = False  # of the size its mark says (``….verified``)
    laid_out: bool = False  # a model laid out by Fjotur, which says so in its first bytes


def names_of(model: Model) -> tuple[_Name, ...]:
    """The files a machine may have of a model in the folder of whole-number models, in the order they go: a mark after what it is
    of, so that whatever is left after an error is still known for what it is."""
    # Looked at as it is said, before a path is made of it: Windows takes a "\\" for the end of a folder's name, and what is
    # left after the last one would pass for a file's.
    if set(model.name) & set("\\:\0"):
        raise ValueError(f"{model.name}: its files would not lie in the folder of models")
    shelf, found = Shelf(pathlib.Path("models")), []
    for into, there in ((shelf.whole(model), model.whole is not None), (shelf.guessing(model), model.guessing is not None)):
        if not there:
            continue
        name = into.name
        found += [_Name(into.with_suffix(".img").name, laid_out=True), _Name(name + ".partial"), _Name(name + ".next.partial")]
        for whole in (name + ".next", name):
            found += [_Name(whole, marked=True), _Name(whole + ".verified")]
    if any(pathlib.PurePath(one.name).name != one.name or one.name in ("", ".", "..") or any(c in one.name for c in "/\\:\0") for one in found):
        raise ValueError(f"{model.name}: its files would not lie in the folder of models")
    return tuple(found)


def _is_link(seen: os.stat_result) -> bool:
    return stat.S_ISLNK(seen.st_mode) or bool(getattr(seen, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


class _Folder:
    """The folder of whole-number models, held open: what is looked at and deleted in it is in it, whatever becomes of its name
    meanwhile. Windows has no such way: there every step is by path, each part looked at for a link or a junction first."""

    def __init__(self, folder: pathlib.Path, held: int | None):
        self.folder, self.held = folder, held

    def _at(self, name: str):
        return (name, {"dir_fd": self.held}) if self.held is not None else (self.folder / name, {})

    def seen(self, name: str) -> os.stat_result | None:
        path, by = self._at(name)
        try:
            return os.stat(path, follow_symlinks=False, **by)
        except FileNotFoundError:
            return None

    def first_bytes(self, name: str, count: int) -> bytes:
        path, by = self._at(name)
        handle = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0), **by)
        try:
            return os.read(handle, count)
        finally:
            os.close(handle)

    def delete(self, name: str) -> None:
        path, by = self._at(name)
        os.unlink(path, **by)


@contextmanager
def _held(above: pathlib.Path, name: str):
    """The folder ``name`` in ``above``, held open; None where there is none. Above it the owner may have links of their own;
    it is itself to be none."""
    if os.open in os.supports_dir_fd and os.unlink in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
        outer = held = None
        try:
            try:
                outer = os.open(above, os.O_RDONLY | os.O_DIRECTORY)
                if _is_link(os.stat(name, dir_fd=outer, follow_symlinks=False)):
                    raise Kept(LINK, f"{above / name} is a link")
                held = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=outer)
            except FileNotFoundError:
                pass
            yield None if held is None else _Folder(above / name, held)
        finally:
            for one in (held, outer):
                if one is not None:
                    os.close(one)
        return
    try:
        seen = os.lstat(above / name)
    except FileNotFoundError:
        yield None
        return
    if _is_link(seen):
        raise Kept(LINK, f"{above / name} is a link")
    yield _Folder(above / name, None)


def _is_ours(seen: os.stat_result) -> bool:
    return stat.S_ISREG(seen.st_mode) and not _is_link(seen) and (not hasattr(os, "getuid") or seen.st_uid == os.getuid())


def delete_part(part: pathlib.Path) -> None:
    """Delete what came of a file not yet whole, by the same way: a link stays, as does another account's file. Raises ``Kept``
    or ``OSError`` where it cannot."""
    with _held(part.parent.parent, part.parent.name) as folder:
        seen = folder.seen(part.name) if folder is not None else None
        if seen is not None and not _is_ours(seen):
            raise Kept(NOT_OURS, f"{part.name} is not a download of Fjotur's")
        if seen is not None:
            folder.delete(part.name)


def _there(folder: _Folder, model: Model) -> list[tuple[_Name, int]]:
    """Which of the model's files are there, each with what deleting it frees. Raises ``Kept`` where one is not Fjotur's own."""
    found = []
    for one in names_of(model):
        seen = folder.seen(one.name)
        if seen is None:
            continue
        if _is_link(seen):
            raise Kept(LINK, f"{one.name} is a link")
        if not stat.S_ISREG(seen.st_mode):
            raise Kept(NOT_OURS, f"{one.name} is no file")
        if hasattr(os, "getuid") and seen.st_uid != os.getuid():
            raise Kept(NOT_OURS, f"{one.name} is another account's")
        if one.marked:
            mark = folder.seen(one.name + ".verified")
            if mark is not None and _is_link(mark):
                raise Kept(LINK, f"{one.name}.verified is a link")
            try:
                said = json.loads(folder.first_bytes(one.name + ".verified", MARK_MOST)) if mark is not None else None
            except (OSError, ValueError):
                said = None
            if not isinstance(said, dict) or said.get("size") != seen.st_size:
                raise Kept(NOT_OURS, f"{one.name} is not as Fjotur downloaded it" if said else f"{one.name} has no mark of Fjotur's download beside it")
        if one.laid_out and folder.first_bytes(one.name, len(MAGIC)) != MAGIC:
            raise Kept(NOT_OURS, f"{one.name} was not written by Fjotur")
        found.append((one, seen.st_size if seen.st_nlink == 1 else 0))  # (another name of the same file keeps its bytes)
    return found


def frees(models: pathlib.Path, model: Model) -> int:
    """How much deleting the model's files here would free; 0 where there are none, or they would be kept."""
    try:
        with _held(models, "whole") as folder:
            return sum(size for _, size in _there(folder, model)) if folder is not None else 0
    except (Kept, OSError, ValueError):
        return 0


def delete(models: pathlib.Path, model: Model) -> int:
    """Delete the model's files from ``models``, Fjotur's own folder of models here: how many bytes that freed. All are looked at
    before the first goes. Raises ``Kept``, with ``freed`` for what went before an error."""
    freed = 0
    try:
        with _held(models, "whole") as folder:
            for one, size in _there(folder, model) if folder is not None else ():
                try:
                    folder.delete(one.name)
                except FileNotFoundError:
                    continue
                freed += size
    except Kept:
        raise
    except PermissionError as error:
        why = Kept(IN_USE if sys.platform == "win32" else ERROR, str(error))
        why.freed = freed
        raise why from None
    except OSError as error:
        why = Kept(ERROR, str(error))
        why.freed = freed
        raise why from None
    return freed


def asks_said(said) -> list[dict]:
    """Of what a driver says is to be deleted, the asks that are whole: an id, a name, and how long each still stands."""
    return [{"id": one["id"], "model": one["model"], "left_s": float(one["left_s"])} for one in (said if isinstance(said, list) else ()) if isinstance(one, dict)
            and isinstance(one.get("id"), str) and 16 <= len(one["id"]) <= 64 and isinstance(one.get("model"), str)
            and isinstance(one.get("left_s"), (int, float)) and not isinstance(one.get("left_s"), bool)]


def standing(path: pathlib.Path, now: float) -> list[dict]:
    """The driver's asks that stand yet, for its front to say, with how long each does: whoever is told may go by another clock."""
    return [{"id": ask["id"], "model": ask["model"], "left_s": ask["until"] - now, "machines": ask["machines"]} for ask in _read(path)["asks"] if ask["until"] > now]


def _read(path: pathlib.Path) -> dict:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        found = {}
    found = found if isinstance(found, dict) else {}
    return {"asks": found.get("asks") or [], "done": found.get("done") or [], "removals": found.get("removals") or {}, "gone": found.get("gone") or []}


class Removals:
    """``models``: Fjotur's own folder of models here; None where this machine's owner named one."""

    def __init__(self, path: pathlib.Path, catalog: Mapping[str, Model], models: pathlib.Path | None, clock: Callable[[], float],
                 say: Callable[[str], None] = print):
        self.path, self._catalog, self._models, self._clock, self._say = path, catalog, models, clock, say
        self._lock = threading.Lock()

    def _change(self, change: Callable[[dict], object]):
        with self._lock:
            kept = _read(self.path)
            out = change(kept)
            now = self._clock()
            kept["asks"] = [ask for ask in kept["asks"] if now - ask["until"] < SAID_S]
            kept["done"] = kept["done"][-KEPT_ASKS:]
            kept["removals"] = {name: how for name, how in kept["removals"].items() if now - how["at"] < SAID_S}
            part = self.path.with_name(self.path.name + ".part")
            write_text(part, json.dumps(kept))
            part.replace(self.path)
            return out

    # -- the driver

    def ask(self, model: str, by: str, machines: list[str]) -> dict:
        """Ask the pool's ``machines`` to delete the model's files; the ask, which this machine does as well (``do``)."""
        now = self._clock()
        ask = {"id": secrets.token_hex(16), "model": model, "by": by, "at": now, "until": now + STANDS_S, "machines": list(machines)}
        self._change(lambda kept: kept["asks"].append(ask))
        return ask

    def awaited(self, machines: Mapping[str, dict]) -> dict[str, dict]:
        """By machine, what became of each model asked of it that it has not answered: it is waited for, or it did nothing in time.
        ``machines``: what each last said (``model_files``)."""
        now, found = self._clock(), {}
        for ask in _read(self.path)["asks"]:
            for machine in ask["machines"]:
                how = (((machines.get(machine) or {}).get("model_files") or {}).get(ask["model"]) or {}).get("removal") or {}
                if how.get("id") == ask["id"]:
                    found.get(machine, {}).pop(ask["model"], None)
                    continue
                late = now > ask["until"] + SAID_LATE_S
                found.setdefault(machine, {})[ask["model"]] = {"state": "failed" if late else "waiting", "id": ask["id"], "at": ask["at"], "by": ask["by"],
                                                               **({"why": EXPIRED, "words": "it did not answer in time"} if late else {})}
        return found

    # -- every machine

    def do(self, ask: Mapping, by: str, *, in_use: Callable[[str], str | None], drop: Callable[[str], bool], own: bool) -> dict | None:
        """Do an ask once, however often it is said: how it went; None where it was done before. ``in_use``: why this machine is to go
        on having the model, if it is; ``drop``: end a download of it here, whether that has ended. ``own``: this machine's owner asked."""
        id_, name = ask["id"], ask["model"]
        if not self._change(lambda kept: id_ not in kept["done"] and (kept["done"].append(id_) or True)):
            return None
        freed, why = 0, None
        try:
            if ask["left_s"] <= 0:
                raise Kept(EXPIRED, "the ask came too late")
            if (model := self._catalog.get(name)) is None:
                raise Kept(UNKNOWN, f"this version of the app has no model {name[:200]!r}")
            if used := in_use(name):
                raise Kept(OWN_USE, used)
            if self._models is None:
                raise Kept(OWN_FOLDER, "the folder of models is one its owner named")
            if not drop(name):
                raise Kept(IN_USE, "a download of it has not ended yet")
            freed = delete(self._models, model)
        except Kept as kept_:
            freed, why = getattr(kept_, "freed", 0), kept_
        how = {"state": "done" if why is None else "failed", "id": id_, "at": self._clock(), "by": by, "freed_bytes": freed,
               **({"why": why.code, "words": str(why)} if why is not None else {})}

        def keep(kept):
            if why is None or why.code != UNKNOWN:  # (a name of nothing here is not remembered)
                kept["removals"][name] = how
            if freed and not own:
                kept["gone"] = [*kept["gone"], {"model": name, "freed_bytes": freed, "at": how["at"], "by": by}][-50:]

        self._change(keep)
        self._say(f"FILES of {name[:200]!r}: " + (f"deleted, {freed / 2**30:.2f} GiB freed" if why is None else f"kept: {why}") + f" (asked on {by or 'this machine'})")
        return how

    def files(self) -> dict[str, dict]:
        """By model, what its files here take (``disk_bytes``) and what became of the last ask to delete them (``removal``), as this
        machine says them of itself."""
        removals = _read(self.path)["removals"]
        found = {}
        for name, model in self._catalog.items():
            size = frees(self._models, model) if self._models is not None else 0
            if size or name in removals:
                found[name] = {"disk_bytes": size, **({"removal": removals[name]} if name in removals else {})}
        return found

    def gone(self) -> list[dict]:
        """What was deleted here on another machine's ask, until this machine's owner has seen it."""
        return _read(self.path)["gone"]

    def seen(self) -> None:
        if self.gone():
            self._change(lambda kept: kept.update(gone=[]))
