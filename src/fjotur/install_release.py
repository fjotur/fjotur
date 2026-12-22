"""Installing a release: what a published installer runs once it has uv, Python and the release's files.

    python -I check.pyz install --files DIR --seen FILE --uv UV --bin DIR --envs DIR --settings-folder DIR

The release's manifest must be signed by a key this code trusts, its release not older than what this machine has
accepted, and its signature not expired. Then every file it installs is one the manifest lists: the wheel, and the list
of the packages it needs (``pylock.<backend>.toml``: each package's file, by its address and sha256), the one for this
machine's graphics card (``backend``). uv installs that list into a new environment, building nothing from source and
refusing any file whose hash is not listed, then the wheel by its hash alone. Only then does the ``fjotur`` command
point at the new environment, the resident host move to it (``fjotur install``), and this machine take nothing older.

``release.py`` packs this file, ``release_manifest`` and ``signed`` into one zip (``check.pyz``) carried inside each
published installer, so it runs on the Python the installer has just put there, with nothing else installed.
"""

from __future__ import annotations

import argparse
import io
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from typing import Callable

from fjotur import release_manifest, signed

# What a person pastes to install Fjotur, or to install it again over what is there: as the README says it.
INSTALL = {True: 'powershell -ExecutionPolicy ByPass -c "irm {0}/releases/latest/download/install.ps1 | iex"',
           False: "curl -LsSf {0}/releases/latest/download/install.sh | sh"}
FILES = ("signed.py", "release_manifest.py", "install_release.py")
MANIFEST = "manifest.json"
# The CUDA a card's driver must run at least for each list built for a card, newest first; a machine with no NVIDIA
# card takes "none". PyTorch publishes each release for a few CUDAs only (cu132 has torch 2.15, cu126 has 2.14).
# The engine on a card has run on cu132's (2026-12-08, driver 617.42); cu126's, a different torch, not yet.
BACKENDS = (((13, 2), "cu132"), ((12, 6), "cu126"))
NONE = "none"


class NotHere(Exception):
    """A release that is what it says, and cannot be installed on this machine as it is: installing it another way would
    meet the same."""


class NotFinished(Exception):
    """A release that is what it says, whose installing stopped part way."""


def pylock(backend: str) -> str:
    return f"pylock.{backend}.toml"


def pack(folder: pathlib.Path) -> bytes:
    """The zip an installer carries, from the package folder ``folder``: the same bytes wherever it is made."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as archive:  # stored: compressing differs between zlib builds
        entries = {"fjotur/__init__.py": b"", "__main__.py": b"from fjotur.install_release import main\n\nmain()\n"}
        entries |= {f"fjotur/{name}": (folder / name).read_bytes() for name in FILES}
        for name, data in sorted(entries.items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr, info.create_system = 0o644 << 16, 3  # 3: as made on Unix, whichever system makes it
            archive.writestr(info, data)
    return out.getvalue()


def nvidia_smi() -> str | None:
    """What ``nvidia-smi`` says, or None on a machine with no NVIDIA card (or no driver)."""
    try:
        done = subprocess.run(["nvidia-smi"], capture_output=True, text=True, errors="replace", timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


def backend(said: str | None) -> str:
    """The list for this machine, from what ``nvidia-smi`` said (None: no card)."""
    if said is None:
        return NONE
    # "CUDA Version: 13.2"; newer drivers say "CUDA UMD Version: 13.4" (the CUDA their user-mode driver runs)
    found = re.search(r"CUDA(?: UMD)? Version:\s*(\d+)\.(\d+)", said)
    if not found:
        raise NotHere("nvidia-smi does not say which CUDA this card's driver runs")
    runs = (int(found.group(1)), int(found.group(2)))
    for least, name in BACKENDS:
        if runs >= least:
            return name
    least = ".".join(map(str, BACKENDS[-1][0]))
    raise NotHere(f"this card's driver runs CUDA {runs[0]}.{runs[1]}; Fjotur needs a driver that runs {least} or "
                     "newer: update the card's driver, then install again")


@dataclass(frozen=True)
class Places:
    envs: pathlib.Path  # where the environments are, one per release installed
    bin: pathlib.Path  # where the ``fjotur`` command is (uv's folder for commands, on the PATH)
    settings: pathlib.Path  # this machine's settings folder (``settings-path`` there: its host is kept running)
    windows: bool

    def command(self) -> pathlib.Path:
        return self.bin / ("fjotur.exe" if self.windows else "fjotur")

    def in_env(self, env: pathlib.Path) -> pathlib.Path:
        return env / ("Scripts/fjotur.exe" if self.windows else "bin/fjotur")

    def current(self) -> str | None:
        """The environment the command runs now, as this wrote it."""
        noted = self.envs / "command"
        return noted.read_text(encoding="utf-8").strip() if noted.exists() else None


def ours(places: Places, path: pathlib.Path, *, tool: bool) -> bool:
    """Whether the ``fjotur`` command at ``path`` is Fjotur, installed by this or the earlier way (``uv tool``, ``tool``:
    uv lists it), not another program of the same name."""
    if path.is_symlink():
        target = pathlib.Path(os.readlink(path))
        return target.is_relative_to(places.envs) or (tool and "tools" in target.parts and "fjotur" in target.parts)
    return tool or places.current() is not None


# Windows: the ``fjotur.exe`` that is doing the upgrade can be neither overwritten nor moved until it has ended. So this is
# left running after it, by the Python of the version just installed: tried again until it goes, ten minutes at most. It
# ends with nothing done where that version is no longer the one that runs (upgraded again, or Fjotur removed). The new
# command is whole beside the old one before that is moved, and the old one goes back where the new one cannot take its place.
SWAP = """import os, shutil, sys, time
new, command, noted, env = sys.argv[1:]
old, whole = (command[:-4] + "." + str(time.time_ns()) + end for end in (".old", ".new"))
def still():
    try:
        with open(noted, encoding="utf-8") as f:
            return f.read().strip() == env
    except OSError:
        return False
def swap():
    shutil.copy2(new, whole)
    moved = os.path.exists(command)
    if moved:
        os.replace(command, old)
    try:
        os.replace(whole, command)
    except OSError:
        if moved:
            os.replace(old, command)
        raise
try:
    for _ in range(1200):
        if not still():
            break
        try:
            swap()
            break
        except OSError:
            time.sleep(0.5)
finally:
    for left in (old, whole):
        for _ in range(20):
            try:
                os.unlink(left)
            except FileNotFoundError:
                break
            except OSError:
                time.sleep(0.5)
            else:
                break
"""


def once_ended(words: list[str]) -> None:
    """Start a program that goes on after this one has ended, with no window and nothing of its input or output."""
    flags = sum(getattr(subprocess, name, 0) for name in ("CREATE_NO_WINDOW", "CREATE_NEW_PROCESS_GROUP"))
    subprocess.Popen(words, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)


def link(places: Places, env: pathlib.Path, later: Callable = once_ended) -> bool:
    """Point the ``fjotur`` command at ``env``'s: in one step on macOS and Linux. On Windows it is a copy, put in its
    place now, or, where the command is the one doing this, once that has ended (``later``). Whether it is done."""
    done = True
    places.bin.mkdir(parents=True, exist_ok=True)
    command = places.command()
    if places.windows:
        try:
            if command.exists():
                command.replace(command.with_name(f"fjotur.{time.time_ns()}.old"))
            shutil.copy2(places.in_env(env), command)
        except PermissionError:
            later([str(env / "Scripts" / "python.exe"), "-I", "-c", SWAP, str(places.in_env(env)), str(command),
                   str(places.envs / "command"), str(env)])
            done = False
        for old in places.bin.glob("fjotur.*.old"):
            try:
                old.unlink()
            except OSError:  # still running: the next install removes it
                pass
    else:
        partial = places.bin / ".fjotur.partial"
        partial.unlink(missing_ok=True)
        partial.symlink_to(places.in_env(env))
        partial.replace(command)
    (places.envs / "command").write_text(str(env), encoding="utf-8")
    return done


def install(release: release_manifest.Release, files: pathlib.Path, places: Places, *, uv: str, run: Callable,
            said_by_card: str | None, say=print) -> pathlib.Path:
    """Install ``release`` from its files downloaded to ``files``, into a new environment; returns it."""
    chosen = backend(said_by_card)
    wheels = [name for name in release.files if name.endswith(".whl")]
    if len(wheels) != 1:
        raise signed.Bad(f"release {release.version} lists {len(wheels)} wheels, not one")
    for name in (wheels[0], pylock(chosen)):
        release.check_file(name, (files / name).read_bytes())

    places.envs.mkdir(parents=True, exist_ok=True)
    number = 1
    while (env := places.envs / f"{release.version}-{chosen}-{number}").exists():
        number += 1  # a release installed again goes beside the one that may be running
    say(f"installing Fjotur {release.version} ({'no graphics card' if chosen == NONE else chosen})")
    own = files / "fjotur.txt"
    own.write_text(f"fjotur @ {(files / wheels[0]).resolve().as_uri()} --hash=sha256:{release.files[wheels[0]]['sha256']}\n",
                   encoding="utf-8")
    try:
        run([uv, "venv", "--quiet", "--python", sys.executable, str(env)])
        # pylock: installing from one is a preview of uv 0.13 (the uv pinned, so it does not change under us)
        run([uv, "pip", "install", "--preview-features", "pylock", "--python", str(env), "--no-build", "-r",
             str(files / pylock(chosen))])
        run([uv, "pip", "install", "--python", str(env), "--no-build", "--no-deps", "--require-hashes", "-r", str(own)])
    except subprocess.CalledProcessError as e:
        shutil.rmtree(env, ignore_errors=True)
        raise NotFinished(f"uv could not install it (it says why above): {' '.join(map(str, e.cmd[1:3]))}") from e
    return env


def switch(places: Places, env: pathlib.Path, *, uv: str, run: Callable, tool: bool, say=print) -> None:
    """Make ``env`` the one that runs: the command, the resident host if this machine keeps one, and nothing left of
    an install made the earlier way (``tool``: ``uv tool install``)."""
    if tool:
        say("removing the Fjotur installed the earlier way (uv tool)")
        try:
            run([uv, "tool", "uninstall", "fjotur"])
        except subprocess.CalledProcessError:
            say("  some of it is in use and stays until the next restart; it is not run any more")
    previous = places.current()
    if not link(places, env):
        say("the fjotur command itself is changed for the new one a moment after this one ends")
    if (places.settings / "settings-path").exists():  # its host is kept running: from now on, from the new environment
        run([str(places.in_env(env)), "install"])
    for old in places.envs.iterdir():
        if old.is_dir() and str(old) not in (str(env), previous):  # the one before stays, to go back to
            shutil.rmtree(old, ignore_errors=True)


def put_in_place(release: release_manifest.Release, files: pathlib.Path, places: Places, *, uv: str, run: Callable,
                 said_by_card: str | None, listed: Callable, which: Callable, say=print) -> pathlib.Path:
    """Install a checked ``release`` and make it the one that runs, unless another program has Fjotur's name here; the
    caller accepts it into what this machine has seen once this returns."""
    tool = re.search(r"^fjotur ", listed(uv), re.M) is not None
    for found in {pathlib.Path(p) for p in (which("fjotur"), places.command()) if p and os.path.lexists(p)}:
        if not ours(places, found, tool=tool):
            raise NotHere(f"another program called fjotur is already here ({found}), not this one; it is left as it is")
    env = install(release, files, places, uv=uv, run=run, said_by_card=said_by_card, say=say)
    switch(places, env, uv=uv, run=run, tool=tool, say=say)
    return env


def tools(uv: str) -> str:
    """What ``uv tool list`` says: whether Fjotur was installed the earlier way."""
    return subprocess.run([uv, "tool", "list"], capture_output=True, text=True, errors="replace").stdout


def main(argv=None, now=time.time, trusted=None, run=None, said_by_card=nvidia_smi, windows=sys.platform == "win32",
         listed=tools, which=shutil.which) -> None:
    parser = argparse.ArgumentParser(prog="check.pyz", description="Check a Fjotur release, then install it.")
    parser.add_argument("action", choices=("check", "install"))
    parser.add_argument("--files", type=pathlib.Path, required=True, help="the release's files, downloaded")
    parser.add_argument("--seen", type=pathlib.Path, required=True, help="where this machine keeps the newest release it took")
    parser.add_argument("--channel", default="stable")
    parser.add_argument("--uv")
    parser.add_argument("--bin", type=pathlib.Path)
    parser.add_argument("--envs", type=pathlib.Path)
    parser.add_argument("--settings-folder", type=pathlib.Path)
    args = parser.parse_args(argv)
    run = run or (lambda words: subprocess.run(words, check=True))
    keys = [signed.public_key(line) for line in (release_manifest.TRUSTED if trusted is None else trusted)]
    seen = release_manifest.Seen(args.seen)
    try:
        release = release_manifest.check((args.files / MANIFEST).read_bytes(),
                                         (args.files / (MANIFEST + ".sig")).read_text(encoding="ascii"), keys, seen,
                                         channel=args.channel)
        if release.expired(now()):
            raise signed.Bad(f"release {release.version}'s signature has expired: a newer release may be kept from this "
                             "machine; try again later, or ask where Fjotur is published")
        print(f"release {release.version}: signed by its owner")
        if args.action == "check":
            return
        if None in (args.uv, args.bin, args.envs, args.settings_folder):
            parser.error("install needs --uv, --bin, --envs and --settings-folder")
        places = Places(args.envs.resolve(), args.bin, args.settings_folder, windows=windows)
        put_in_place(release, args.files, places, uv=args.uv, run=run, said_by_card=said_by_card(), listed=listed,
                     which=which)
        seen.accept(release)  # from now on this machine takes nothing older
    except (OSError, signed.Bad, NotHere, NotFinished) as e:
        sys.exit(f"not installed: {e}")
