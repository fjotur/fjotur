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
import subprocess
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
    return windows and command.name.lower() == "fjotur.exe" and (data / "envs" / "command").exists()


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


WAIT_S = 300  # how long what is removed later waits for the programs running from it before it goes on anyway


def after_exit_script(paths: Sequence[pathlib.Path], wait_s: int = WAIT_S) -> str:
    """The PowerShell that removes ``paths`` once no program runs from them: on Windows a running program's own files
    cannot be removed, and the uninstall itself runs on the fjotur command and the Python in Fjotur's folder."""
    quoted = ", ".join("'" + str(path).replace("'", "''") + "'" for path in paths)
    return f"""$ErrorActionPreference = 'SilentlyContinue'
$paths = @({quoted})
$until = (Get-Date).AddSeconds({wait_s})
function Running {{ Get-Process | Where-Object {{ $p = $_.Path; $p -and ($paths | Where-Object {{ $p.StartsWith($_, [StringComparison]::OrdinalIgnoreCase) }}) }} }}
while ((Running) -and (Get-Date) -lt $until) {{ Start-Sleep -Milliseconds 500 }}
for ($i = 0; $i -lt 30; $i++) {{
    foreach ($path in $paths) {{ if (Test-Path -LiteralPath $path) {{ Remove-Item -LiteralPath $path -Recurse -Force }} }}
    if (-not ($paths | Where-Object {{ Test-Path -LiteralPath $_ }})) {{ break }}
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


def remove_after_exit(paths: Sequence[pathlib.Path], start: Callable[[list[str]], None] = start_detached) -> str | None:
    """Have ``paths`` removed once the programs running from them have ended; why not, where that could not start."""
    encoded = base64.b64encode(after_exit_script(paths).encode("utf-16-le")).decode("ascii")
    try:
        start(whole_path(["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-ExecutionPolicy", "Bypass",
                          "-EncodedCommand", encoded]))
    except OSError as error:
        return str(error)
    return None
