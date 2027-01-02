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
import json
import ntpath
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
from fjotur.amd_names import ids_name

# What a person pastes to install Fjotur, or to install it again over what is there: as the README says it.
INSTALL = {True: 'powershell -ExecutionPolicy ByPass -c "irm {0}/releases/latest/download/install.ps1 | iex"',
           False: "curl -LsSf {0}/releases/latest/download/install.sh | sh"}
FILES = ("signed.py", "release_manifest.py", "install_release.py", "amd_names.py")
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


def whole_path(words: list[str], system: str = sys.platform, environ=os.environ, there: Callable[[str], bool] = os.path.isfile) -> list[str]:
    """``words`` with a program of Windows' own, or its NVIDIA driver's, named by its whole path. Windows looks for one
    named by its name alone in the folder this is run in first (Downloads, say), where anything may have been put. One
    not found where it belongs is named where it would be, so that starting it fails as for a program that is not there."""
    if system != "win32" or ntpath.dirname(words[0]):
        return words
    folder = ntpath.join(environ.get("SystemRoot", "C:\\Windows"), "System32")
    name = words[0].lower().removesuffix(".exe")
    places = {"powershell": [ntpath.join(folder, "WindowsPowerShell", "v1.0", "powershell.exe")],
              "nvidia-smi": [ntpath.join(folder, "nvidia-smi.exe"),
                             ntpath.join(environ.get("ProgramFiles", "C:\\Program Files"), "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe")],
              }.get(name, [ntpath.join(folder, f"{name}.exe")])
    return [next((place for place in places if there(place)), places[0]), *words[1:]]


def nvidia_smi() -> str | None:
    """What ``nvidia-smi`` says, or None on a machine with no NVIDIA card (or no driver)."""
    try:
        done = subprocess.run(whole_path(["nvidia-smi"]), capture_output=True, text=True, errors="replace", timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


MAKERS = {"0x1002": "AMD", "0x8086": "Intel"}  # by PCI vendor number: whose graphics no engine here computes on yet


def _ran(words: list[str]) -> str:
    try:
        done = subprocess.run(whole_path(words), capture_output=True, text=True, errors="replace", timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout if done.returncode == 0 else ""


def _amd_name(device: pathlib.Path) -> str | None:
    """By AMD's own table where the machine has it: ``lspci``'s may be older than the card."""
    try:
        return ids_name(lambda path: pathlib.Path(path).read_text(encoding="utf-8", errors="replace"),
                        *((device / leaf).read_text(encoding="ascii").strip() for leaf in ("device", "revision")))
    except (OSError, ValueError):
        return None


def graphics_unused(system: str = sys.platform, run: Callable[[list[str]], str] = _ran, drm: pathlib.Path = pathlib.Path("/sys/class/drm")) -> list[str]:
    """The AMD and Intel graphics of this machine, by name (``an AMD graphics card`` where none is said), for its owner to
    be told that they are there and not used yet; empty where there are none, or the system does not say."""
    found = []
    if system == "win32":
        said = run(["powershell", "-NoProfile", "-NonInteractive", "-Command", "(Get-CimInstance Win32_VideoController).Name"])
        found = [line.strip() for line in said.splitlines() if re.search(r"\b(AMD|Radeon|Intel)\b", line, re.IGNORECASE)]
    elif system.startswith("linux"):
        try:
            devices = sorted({(card / "device").resolve() for card in drm.glob("card[0-9]*") if card.name[4:].isdigit()})
        except OSError:
            devices = []
        for device in devices:
            try:
                maker = MAKERS.get((device / "vendor").read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                continue
            if maker:  # 03:00.0 "VGA compatible controller" "<maker>" "Navi 44 [Radeon RX 9060 XT]" ...
                if maker == "AMD" and (named := _amd_name(device)):
                    found.append(named)
                    continue
                fields = re.findall(r'"([^"]*)"', run(["lspci", "-mm", "-s", device.name]))
                model = fields[2] if len(fields) > 2 and not re.fullmatch(r"Device [0-9a-fA-F]{4}|", fields[2]) else None
                sold_as = re.search(r"\[([^\]]+)\]\s*$", model or "")
                found.append(f"{maker} {sold_as.group(1) if sold_as else model}" if model else f"an {maker} graphics card")
    return list(dict.fromkeys("".join(letter for letter in name if letter.isprintable()) for name in found))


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
    for _ in range(3600):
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
    place now, or, where the command is the one doing this, once that has ended (``later``). Whether it is done.

    Which environment is the one here is written down before what is left running is started: that looks whether it is
    still this one, and would go away for good if it looked first. The copy is made whole beside the command before
    anything of the command is moved, so that a disk that is full leaves the command there was."""
    done, before = True, places.current()
    noted = places.envs / "command"
    places.bin.mkdir(parents=True, exist_ok=True)
    command = places.command()
    if places.windows:
        stamp = time.time_ns()
        whole, old = (command.with_name(f"fjotur.{stamp}.{end}") for end in ("new", "old"))
        try:
            shutil.copy2(places.in_env(env), whole)
            noted.write_text(str(env), encoding="utf-8")
            moved = command.exists()
            if moved:
                command.replace(old)
            try:
                whole.replace(command)
            except OSError:
                if moved:
                    old.replace(command)
                raise
        except PermissionError:
            whole.unlink(missing_ok=True)
            noted.write_text(str(env), encoding="utf-8")
            later([str(env / "Scripts" / "python.exe"), "-I", "-c", SWAP, str(places.in_env(env)), str(command),
                   str(places.envs / "command"), str(env)])
            done = False
        except OSError:
            whole.unlink(missing_ok=True)
            if before is None:
                noted.unlink(missing_ok=True)
            else:
                noted.write_text(before, encoding="utf-8")
            raise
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
        noted.write_text(str(env), encoding="utf-8")
    return done


def install(release: release_manifest.Release, files: pathlib.Path, places: Places, *, uv: str, run: Callable,
            said_by_card: str | None, say=print, unused: Callable[[], list[str]] = graphics_unused) -> pathlib.Path:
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
    others = unused() if chosen == NONE else []
    say(f"installing Fjotur {release.version}" + (f" ({chosen})" if chosen != NONE else ""))
    for name in others:
        say(f"found {name}: Fjotur does not use it yet, and computes on the processor here")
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


STARTS_AT_LOGIN = 75  # how ``fjotur install`` ends where what ran before does not: nothing was started beside it
STARTED = "host-started.json"  # what a host says once it is up, beside its settings (``host.started``)
UP_FOR_S = 10.0  # it has turned this long: not one that ends as it begins
WAIT_FOR_S = 600.0  # a slow machine builds its engine and takes stock before its host turns


def came_up(places: Places, env: pathlib.Path, *, clock=time.monotonic, sleep=time.sleep, say=print) -> bool:
    """Whether the host of ``env`` says it is up, waited for. That is the host alone: not that the front or a unit it
    starts goes on running, or that a model answers."""
    said = started_file(places)
    until, told = clock() + WAIT_FOR_S, False
    while True:
        try:
            found = json.loads(said.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            found = {}
        if found.get("env") == env.name and float(found.get("turning_s") or 0) >= UP_FOR_S:
            return True
        if clock() >= until:
            return False
        if not told:
            say(f"waiting for the new version's host to be up ({WAIT_FOR_S / 60:.0f} minutes at most; the version before is put back if it is not)")
            told = True
        sleep(1.0)


LEFT = "left-pool"  # beside the settings: this machine left its pool (``fjotur leave``), until it joins one again
STOPPED = "not-kept"  # beside the settings: its owner stopped keeping its host running (``fjotur uninstall``)
NOT_KEPT = (LEFT, STOPPED)


def host_kept(places: Places) -> bool:
    """Whether this machine's host was ever kept running: ``fjotur install`` notes where its settings are."""
    return (places.settings / "settings-path").exists()


def started_file(places: Places) -> pathlib.Path:
    noted = places.settings / "settings-path"  # where this machine's settings are, as `fjotur install` noted it
    return pathlib.Path(noted.read_text(encoding="utf-8").strip()).parent / STARTED


def _back_to(places: Places, previous: str | None, env: pathlib.Path, why: str, *, run: Callable, still_runs: bool = False) -> NotFinished:
    """After ``env``'s host did not come up: the version before is the one that runs again, its host too, and ``env`` is
    taken away. Tried once; what came of it, to be raised. ``still_runs``: it is because the version before does not end
    that ``env``'s host was not started, so that one goes on, and is only written down again as what runs here.

    The version before then reads what the new one may have written beside the settings by then (``host.toml``,
    ``measured.json``, ``batches.db``, ``pool.json``). A change of form in any of them has to be one the version before
    can read or passes over, or it could not start again (1.10.1 was seen to read this version's, 2026-12-22)."""
    why = "the Fjotur that ran here did not end, so the new version was not started" if still_runs else \
        f"the new version's host did not come up ({why}); its log says more (`fjotur logs`)"
    before = pathlib.Path(previous) if previous else None
    if before is None or before == env or not places.in_env(before).exists():
        return NotFinished(f"{why}. There is no version before to go back to: {env.name} stays, and its host is not running")
    try:
        if not still_runs:
            run([str(places.in_env(env)), "uninstall"])  # its host ended, and not started again by the system meanwhile
    except (OSError, subprocess.CalledProcessError):
        pass  # (the version before writes the same service, whatever is left of this one)
    (started_file(places).parent / STOPPED).unlink(missing_ok=True)  # stopped by this, not by its owner
    try:
        link(places, before)
        try:
            run([str(places.in_env(before)), "install"])
        except subprocess.CalledProcessError as error:
            if not still_runs or error.returncode != STARTS_AT_LOGIN:  # (it says the same of itself: it runs)
                raise
    except (OSError, subprocess.CalledProcessError) as error:
        try:
            link(places, env)
            now = env.name
        except OSError:
            now = "neither"
        return NotFinished(f"{why}. The version before ({before.name}) could not be started again either ({error}). Restart the "
                           f"computer and log in, then run `fjotur install`: until then Fjotur may not run here, or an earlier one may still. "
                           f"The command is {now}'s, and settings and models are as they were")
    shutil.rmtree(env, ignore_errors=True)
    if still_runs:
        return NotFinished(f"{why}. {before.name} is still the version here, and goes on running. To try again, restart the computer, log in, "
                           "and run the same command")
    return NotFinished(f"{why}. The version before ({before.name}) is put back, and its host asked to start again (`fjotur status` says where it stands)")


def switch(places: Places, env: pathlib.Path, *, uv: str, run: Callable, tool: bool, say=print, up: Callable = came_up) -> None:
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
    stopped = next((mark for mark in NOT_KEPT if host_kept(places) and (started_file(places).parent / mark).exists()), None)
    if stopped is not None:  # its owner stopped its host: a new version is no reason to start it
        say("Fjotur is not kept running on this machine, and stays so"
            + (": it left its pool" if stopped == LEFT else "") + " (`fjotur install` starts it)")
    elif host_kept(places):  # from now on, from the new environment
        try:
            started_file(places).unlink(missing_ok=True)
            run([str(places.in_env(env)), "install"])
            why = None if up(places, env, say=say) else f"it did not say so within {WAIT_FOR_S / 60:.0f} minutes"
        except subprocess.CalledProcessError as error:
            if error.returncode == STARTS_AT_LOGIN:
                raise _back_to(places, previous, env, str(error), run=run, still_runs=True) from None
            why = str(error)
        except OSError as error:  # the program itself could not be run
            why = str(error)
        except KeyboardInterrupt:  # whoever waits had enough of it, which says nothing of the host
            say(f"not waited for any longer: {env.name} is the version here now, and its host may still be starting (`fjotur status`)")
            raise
        if why is not None:
            raise _back_to(places, previous, env, why, run=run)
    for old in places.envs.iterdir():
        if old.is_dir() and str(old) not in (str(env), previous):  # the one before stays, to go back to
            shutil.rmtree(old, ignore_errors=True)


def runs_here(places: Places) -> bool:
    """Whether this machine keeps its host running: it does unless it never did, or its owner stopped it."""
    return host_kept(places) and not any((started_file(places).parent / mark).exists() for mark in NOT_KEPT)


def put_in_place(release: release_manifest.Release, files: pathlib.Path, places: Places, *, uv: str, run: Callable,
                 said_by_card: str | None, listed: Callable, which: Callable, seen: release_manifest.Seen, say=print) -> pathlib.Path:
    """Install a checked ``release`` and make it the one that runs, unless another program has Fjotur's name here; it is
    accepted into what this machine has ``seen`` where it is the version that is here afterwards, and not where the one
    before was put back."""
    tool = re.search(r"^fjotur ", listed(uv), re.M) is not None
    for found in {pathlib.Path(p) for p in (which("fjotur"), places.command()) if p and os.path.lexists(p)}:
        if not ours(places, found, tool=tool):
            raise NotHere(f"another program called fjotur is already here ({found}), not this one; it is left as it is")
    env = install(release, files, places, uv=uv, run=run, said_by_card=said_by_card, say=say)
    try:
        switch(places, env, uv=uv, run=run, tool=tool, say=say)
    finally:
        if places.current() == str(env):  # however that ended, this is the version here: from now on nothing older is taken
            seen.accept(release)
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
                     which=which, seen=seen)
    except (OSError, signed.Bad, NotHere, NotFinished) as e:
        sys.exit(f"not installed: {e}")
