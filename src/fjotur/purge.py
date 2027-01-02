"""Taking Fjotur off a machine whole (``fjotur uninstall --purge``).

The installer and the host leave files in each system's own places: the settings folder (with the pool's keys and
members on the machine that made the pool), the cache of downloaded models, the folder the program and its
environments are installed in, the ``fjotur`` command, and on macOS the app the host runs inside. This says which of
them are on this machine and how big each is; removing them is the caller's, once its owner has said yes. Folders this
did not make are left, even when Fjotur used them: uv's own cache and the Pythons uv keeps may serve other programs.
"""

from __future__ import annotations

import base64
import dataclasses
import os
import pathlib
import re
import secrets
import stat
import subprocess
import time
from typing import Callable, Mapping, Sequence

from .host.keep import cache_folder
from .install_release import whole_path


@dataclasses.dataclass(frozen=True)
class Place:
    path: pathlib.Path
    what: str


def data_folder(system: str, environ: Mapping[str, str], home: pathlib.Path) -> pathlib.Path:
    """Where the installer puts the program: its uv, and one environment for each release installed."""
    if system == "Windows":
        return pathlib.Path(environ.get("LOCALAPPDATA", home / "AppData" / "Local")) / "fjotur"
    return pathlib.Path(environ.get("XDG_DATA_HOME", home / ".local" / "share")) / "fjotur"


def tool_folder(environ: Mapping[str, str], home: pathlib.Path, system: str = "Linux") -> pathlib.Path:
    """Where the installer puts what is not a release (a wheel built from a checkout, the package by its name): uv's
    own tool environment of that name."""
    if environ.get("UV_TOOL_DIR"):
        return pathlib.Path(environ["UV_TOOL_DIR"]) / "fjotur"
    if system == "Windows":
        return pathlib.Path(environ.get("APPDATA") or home / "AppData" / "Roaming") / "uv" / "tools" / "fjotur"
    data_home = pathlib.Path(environ.get("XDG_DATA_HOME") or home / ".local" / "share")
    return data_home / "uv" / "tools" / "fjotur"


def _from_tool(command: pathlib.Path, windows: bool, tool: pathlib.Path) -> bool:
    """Whether the command is the one uv made for its tool environment ``tool``: a link into it, or on Windows (where uv
    copies a small launcher, not a link) that environment there with uv's own record of having installed it."""
    if command.is_symlink():
        return pathlib.Path(os.readlink(command)).is_relative_to(tool)
    return windows and command.name.lower() == "fjotur.exe" and (tool / "uv-receipt.toml").exists()


def is_ours(command: pathlib.Path, data: pathlib.Path, windows: bool, tool: pathlib.Path | None = None) -> bool:
    """Whether the ``fjotur`` command found is the one the installer made, not another program of that name: a link
    into the installed environments (or into uv's tool environment, for what was not a release), or on Windows the
    copy the installer keeps beside a note of it."""
    if tool is not None and _from_tool(command, windows, tool):
        return True
    if command.is_symlink():
        return pathlib.Path(os.readlink(command)).is_relative_to(data)
    return windows and command.name.lower() == "fjotur.exe" and note_of(data).exists()


REMOVED = "removed"  # what the note beside the command says while the program is gone and the command had to stay


def note_of(data: pathlib.Path) -> pathlib.Path:
    """Where the installer notes which environment the ``fjotur`` command runs (``install_release.Places.current``)."""
    return data / "envs" / "command"


def keep_known(data: pathlib.Path) -> None:
    """Where the ``fjotur.exe`` of a Windows machine had to stay and the program is gone: put back the note by which it is
    known for Fjotur's own. Without it the installer takes it for another program of that name and refuses, and the next
    removal passes it over. It says too that the command there is still the removed one: an install writes its own
    environment in it before it changes the command (``install_release.link``)."""
    note = note_of(data)
    if not note.exists():
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(REMOVED, encoding="utf-8")


def places(system: str, environ: Mapping[str, str], home: pathlib.Path, settings_folder: pathlib.Path,
           command: pathlib.Path | None) -> list[Place]:
    """What Fjotur keeps on this machine, those that are there."""
    data = data_folder(system, environ, home)
    found = [Place(settings_folder, "settings, and the pool's keys and members if this machine made the pool"),
             Place(cache_folder(system, environ, home), "downloaded models"),
             Place(data, "the installed program and its environments")]
    if system == "Darwin":
        found.append(Place(home / "Applications" / "Fjotur.app", "the app the host runs inside"))
    tool = tool_folder(environ, home, system)
    if command is not None and is_ours(command, data, system == "Windows", tool):
        if _from_tool(command, system == "Windows", tool):
            found.append(Place(tool, "the installed program (not a release)"))
        found.append(Place(command, "the fjotur command"))
    if system == "Windows":  # what an earlier removal moved aside and could not delete
        for folder in dict.fromkeys(path.parent for path in (*(place.path for place in found), tool, home / ".local" / "bin" / "fjotur.exe")):
            try:
                names = sorted(name for name in os.listdir(folder) if ASIDE.fullmatch(name))
            except OSError:
                continue
            found += [Place(folder / name, "left by an earlier removal") for name in names if not (folder / name).is_symlink() and not (folder / name).is_junction()]
    seen, kept = set(), []
    for place in found:  # on Windows the models and the program share one folder
        if place.path not in seen and (place.path.exists() or place.path.is_symlink()):
            seen.add(place.path)
            kept.append(place)
    return kept


def size(path: pathlib.Path) -> int:
    """Bytes under ``path`` (a link counted as itself), what cannot be read left out."""
    if path.is_symlink() or path.is_file():
        return path.lstat().st_size
    total = 0
    for folder, _, files in os.walk(path):
        for name in files:
            try:
                total += (pathlib.Path(folder) / name).lstat().st_size
            except OSError:
                pass
    return total


def remove(place: Place, rmtree: Callable, unlink: Callable) -> str | None:
    """Remove one place; why not, where it could not be (on Windows, the command that is running now). One that is gone
    already is removed: stopping the host takes Fjotur.app away itself, after what is there was listed."""
    try:
        if place.path.is_dir() and not place.path.is_symlink():
            rmtree(place.path)
        else:
            unlink(place.path)
    except FileNotFoundError as error:
        return str(error) if os.path.lexists(place.path) else None
    except OSError as error:
        return str(error)
    return None


def old_engines(temporary: pathlib.Path, user: int | None = None) -> list[pathlib.Path]:
    """The engine's C side as versions up to 1.11.0 built it and kept it, in the temporary folder: this user's own, by
    name and by owner, files and no links, in that folder itself. A folder every account may write to may hold anything
    under such a name: what is not all of that is left where it is. On Windows a file's owner is always given as 0, and
    says nothing: there the temporary folder is each user's own, and that is what this rests on."""
    user = getattr(os, "getuid", lambda: 0)() if user is None else user  # (as they were named: 0 where a system has no such number)
    name = re.compile(rf"integer_forward_{user}_[0-9a-f]{{16}}(\.\d+)?\.(so|dll)")
    found = []
    try:
        for entry in os.scandir(temporary):
            try:
                about = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if name.fullmatch(entry.name) and stat.S_ISREG(about.st_mode) and about.st_uid == user:
                found.append(pathlib.Path(entry.path))
    except OSError:
        pass
    return sorted(found)


def remove_old_engines(temporary: pathlib.Path, user: int | None = None) -> list[tuple[pathlib.Path, str]]:
    """Remove them, each looked at anew; those that could not be, and why. ``unlink`` takes a name away and follows
    nothing, so whatever took a file's place meanwhile, no other file is touched."""
    left = []
    for path in old_engines(temporary, user):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as error:
            left.append((path, str(error)))
    return left


WAIT_S = 300  # how long the removal after exit waits for the command that started it, and then tries again
ASIDE = re.compile(r"fjotur-removed-[0-9a-f]{8}")  # what a removal has moved out of the way and is still to delete


def beside(path: pathlib.Path) -> pathlib.Path:
    """A name in ``path``'s own folder, so on its own disk, that nothing else uses: what is moved there is only ever deleted."""
    return path.with_name(f"fjotur-removed-{secrets.token_hex(4)}")


def move_aside(path: pathlib.Path, aside: pathlib.Path, rename: Callable = os.rename) -> list[tuple[pathlib.Path, str]]:
    """Move ``path`` to ``aside``; what could not be moved, and why. Tried on Windows 10.0.26300: a folder in
    which a program runs was moved whole, and one with a file held open in it was not. Then what the folder holds is
    moved piece by piece, and the folder goes once it is empty. A link is moved as itself, and never looked into."""
    try:
        if not os.path.lexists(aside):  # (a folder begun by an earlier try is added to, not replaced)
            rename(path, aside)
            return []
        why = f"{aside} is there already"
    except FileNotFoundError as error:
        return [(path, str(error))] if os.path.lexists(path) else []
    except OSError as error:
        why = str(error)
    if path.is_symlink() or path.is_junction() or not path.is_dir():
        return [(path, why)]
    left = []
    try:
        aside.mkdir(exist_ok=True)
        for name in sorted(os.listdir(path)):
            left += move_aside(path / name, aside / name, rename)
        if not left:
            path.rmdir()
    except OSError as error:
        left.append((path, str(error)))
    return left


def _quoted(path: pathlib.Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def after_exit_script(asides: Sequence[pathlib.Path], pid: int, wait_s: int = WAIT_S, *, stayed: pathlib.Path | None = None,
                      note: pathlib.Path | None = None) -> str:
    """The PowerShell that deletes ``asides`` once the command that moved them there, ``pid``, has ended: on Windows the
    files of a program that runs cannot be deleted, and the uninstall itself runs on some of them. What is installed
    meanwhile is in Fjotur's own places, of which it knows one: ``stayed``, the ``fjotur.exe`` that could not be moved
    because it is the command that runs. That is deleted only while ``note`` says that the command there is the removed
    one (``keep_known``), and then the note and its two folders, if they are empty. Another program that still runs from
    there is waited for by trying again; what is left then goes with the next removal. Of a link or a junction (models
    kept on another disk) the link alone is deleted, never what it points to."""
    quoted = ", ".join(_quoted(path) for path in asides)
    known = stayed is not None and note is not None
    exe = f"""
$exe = {_quoted(stayed)}
$note = {_quoted(note)}
function Test-Removed {{ try {{ [IO.File]::ReadAllText($note).Trim() -eq '{REMOVED}' }} catch {{ $false }} }}""" if known else ""
    delete_exe = f"""
    if (Test-Removed) {{
        try {{ [IO.File]::Delete($exe) }} catch {{ }}
        if (-not [IO.File]::Exists($exe)) {{
            try {{
                [IO.File]::Delete($note)
                [IO.Directory]::Delete({_quoted(note.parent)}, $false)
                [IO.Directory]::Delete({_quoted(note.parent.parent)}, $false)
            }} catch {{ }}
        }}
    }}""" if known else ""
    done = "(-not ($paths | Where-Object { Get-Item -LiteralPath $_ -Force })" + (" -and -not (Test-Removed))" if known else ")")
    return f"""$ErrorActionPreference = 'SilentlyContinue'
$paths = @({quoted}){exe}
$command = Get-Process -Id {pid:d}
if ($command) {{ $null = $command.WaitForExit({wait_s * 1000:d}) }}
$until = (Get-Date).AddSeconds({wait_s:d})
while ($true) {{{delete_exe}
    foreach ($path in $paths) {{
        try {{
            $item = Get-Item -LiteralPath $path -Force
            if ($item -is [IO.DirectoryInfo]) {{ [IO.Directory]::Delete($path, -not ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) }}
            elseif ($item) {{ [IO.File]::Delete($path) }}
        }} catch {{ }}
    }}
    if ({done} -or (Get-Date) -gt $until) {{ break }}
    Start-Sleep 1
}}
"""


def start_detached(argv: list[str]) -> None:
    """Start a program on its own, with no window, that goes on after this one has ended (Windows). Not detached from
    any console: PowerShell started with none ends at once, having done nothing."""
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    try:  # out of a job that ends its processes with it (an SSH session's, a CI step's), where the job allows that
        subprocess.Popen(argv, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB, close_fds=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        subprocess.Popen(argv, creationflags=flags, close_fds=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def remove_after_exit(paths: Sequence[pathlib.Path], start: Callable[[list[str]], None] = start_detached, *, rename: Callable = os.rename,
                      sleep: Callable[[float], None] = time.sleep, command: pathlib.Path | None = None,
                      note: pathlib.Path | None = None) -> list[tuple[pathlib.Path, str]]:
    """Take ``paths`` out of Fjotur's places now, and have what they held deleted once this command has ended: what
    stays where it was, and why. They are moved before this ends, so that whoever installs again right after finds the
    places empty, and what is deleted later is never what they installed.

    ``command``, the ``fjotur.exe`` this was started with, is the one thing Windows does not let be moved while it runs
    (seen on 10.0.26300, and as ``fjotur upgrade`` met it: ``install_release.SWAP``). It stays, and is deleted in its place
    once this has ended, unless ``note`` says by then that an install has put its own there."""
    asides, left, stayed = [], [], None
    for path in paths:
        aside = beside(path)
        for again in range(3):  # (a virus scanner may hold a file for a moment)
            if not (stay := move_aside(path, aside, rename)):
                break
            if again < 2:
                sleep(0.5)
        if stay and path == command and note is not None:
            stayed, stay = path, []
        left += stay
        if os.path.lexists(aside):
            asides.append(aside)
    if not asides and stayed is None:
        return left
    encoded = base64.b64encode(after_exit_script(asides, os.getpid(), stayed=stayed, note=note).encode("utf-16-le")).decode("ascii")
    try:
        start(whole_path(["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-ExecutionPolicy", "Bypass",
                          "-EncodedCommand", encoded]))
    except OSError as error:
        left += [(path, str(error)) for path in (*asides, *([stayed] if stayed else []))]
    return left
