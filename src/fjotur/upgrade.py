"""``fjotur upgrade``: the newest release, checked as the installer checks one, then installed beside this one.

Once a machine has installed Fjotur, its upgrades no longer trust GitHub alone: the newest release's manifest must be
signed by the owner's key written in this code, newer than what this machine has, and not expired, and every file it
installs is the one the manifest lists (``install_release``, the same code the installer carries). Only a Fjotur that
an installer put in place can upgrade itself; one installed another way (from a checkout, by ``uv tool``) is told to
run the installer.
"""

from __future__ import annotations

import http.client
import pathlib
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Callable

from . import install_release, release_manifest, signed

REPOSITORY = "https://github.com/fjotur/fjotur"
TIMEOUT_S = 120


def fetch(opener: Callable, url: str, into: pathlib.Path) -> None:
    try:
        with opener(url, timeout=TIMEOUT_S) as answer, open(into, "wb") as f:
            headers = getattr(answer, "headers", None)
            said = str(headers.get("Content-Length") or "") if headers else ""
            whole = int(said) if said.isascii() and said.isdigit() else None  # not said, or not a length: nothing to go by
            had = 0
            while chunk := answer.read(1 << 20):
                f.write(chunk)
                had += len(chunk)
            # A connection that ends early ends the reading as if that were all: told apart here, by the length the server
            # said, from a file that is not the one signed. Whatever came whole is still checked against the signature.
            if whole is not None and had < whole:
                raise OSError(f"the download of {into.name} broke off ({had} of {whole} bytes)")
    except http.client.HTTPException as e:  # not an OSError: the connection ended before all of it was here, say
        raise OSError(f"the download of {into.name} broke off ({type(e).__name__})") from e


def uv_beside(envs: pathlib.Path, windows: bool) -> str | None:
    """The uv the installer put beside the environments (the newest, if there are several)."""
    found = sorted((envs.parent / "uv").glob("*/uv.exe" if windows else "*/uv"),
                   key=lambda p: tuple(int(x) for x in p.parent.name.split(".") if x.isdigit()))
    return str(found[-1]) if found else None


def uv_here(prefix: pathlib.Path, windows: bool, which: Callable[[str], str | None] | None = None, home: pathlib.Path | None = None) -> str | None:
    """A uv on this machine, by its path: the installer's own where one put this here, else the one on the PATH, else
    where uv's installer and Homebrew put theirs (a service's PATH has neither). None where none is found."""
    import shutil

    if prefix.resolve().parent.name == "envs" and (own := uv_beside(prefix.resolve().parent, windows)):
        return own
    if found := (which or shutil.which)("uv"):
        return found
    name, home = "uv.exe" if windows else "uv", home or pathlib.Path.home()
    return next((str(at / name) for at in (home / ".local" / "bin", home / ".cargo" / "bin", pathlib.Path("/opt/homebrew/bin"), pathlib.Path("/usr/local/bin"))
                 if (at / name).exists()), None)


def bin_of(uv: str) -> pathlib.Path:
    """Where the installer put the ``fjotur`` command: uv's folder for commands."""
    return pathlib.Path(subprocess.run([uv, "tool", "dir", "--bin"], capture_output=True, text=True, check=True).stdout.strip())


def upgrade(say, *, version: str, settings_folder: pathlib.Path, prefix: pathlib.Path = pathlib.Path(sys.prefix),
            opener: Callable = urllib.request.urlopen, run: Callable = None, said_by_card=install_release.nvidia_smi,
            listed=install_release.tools, which=None, bin_dir=bin_of, trusted=None, now=time.time, windows=sys.platform == "win32",
            repository: str = REPOSITORY) -> int:
    import shutil

    run = run or (lambda words: subprocess.run(words, check=True))
    which = which or shutil.which
    env = prefix.resolve()
    envs = env.parent
    uv = uv_beside(envs, windows)
    if envs.name != "envs" or not (envs / "command").exists() or uv is None:
        say("this Fjotur was not put here by its installer (it runs from a checkout, or uv installed it), so it cannot "
            f"check an upgrade itself. The installer does:\n  {install_release.INSTALL[windows].format(repository)}")
        return 2
    keys = [signed.public_key(line) for line in (release_manifest.TRUSTED if trusted is None else trusted)]
    seen = release_manifest.Seen(settings_folder / "release-seen.json")
    with tempfile.TemporaryDirectory(prefix="fjotur-upgrade-") as folder:
        files, here = pathlib.Path(folder), False
        try:
            for name in (install_release.MANIFEST, install_release.MANIFEST + ".sig"):
                fetch(opener, f"{repository}/releases/latest/download/{name}", files / name)
            release = release_manifest.check((files / install_release.MANIFEST).read_bytes(),
                                             (files / (install_release.MANIFEST + ".sig")).read_text(encoding="ascii"),
                                             keys, seen)
            if release.expired(now()):
                say(f"not upgraded: the newest release's signature ({release.version}) has expired, so a newer one may "
                    "be kept from this machine; try again later")
                return 2
            if release_manifest.version_key(release.version) <= release_manifest.version_key(version):
                say(f"Fjotur {version} is the newest release")
                return 0
            say(f"Fjotur {release.version} is out (this is {version}), signed by its owner")
            for name in release.files:
                if name.endswith(".whl") or name.startswith("pylock."):
                    fetch(opener, f"{repository}/releases/download/v{release.version}/{name}", files / name)
            here = True  # all of it: what goes wrong from now on is this machine's, not what it was given
            places = install_release.Places(envs, bin_dir(uv), settings_folder, windows=windows)
            env = install_release.put_in_place(release, files, places, uv=uv, run=run, said_by_card=said_by_card(),
                                         listed=listed, which=which, seen=seen, say=say)
        except signed.Bad as e:
            # Not the owner's, or not as the owner signed it. The installer would come from the same place, and nothing
            # checks it before it runs: who changed the one could have changed the other. So it is not offered here.
            say(f"not upgraded: {e}")
            say(f"Fjotur {version} goes on as it was. What was offered is not what Fjotur's owner signed: do not install Fjotur again for now, "
                f"and please report this (how: {repository}/security/policy)")
            return 2
        except install_release.NotHere as e:
            say(f"not upgraded: {e}")
            return 2
        except (OSError, install_release.NotFinished, subprocess.CalledProcessError) as e:
            reached = not isinstance(e, urllib.error.URLError) or isinstance(e, urllib.error.HTTPError)
            say(f"not upgraded: {e}" if reached else
                f"not upgraded: the download page cannot be reached ({e.reason}): is this machine on the internet?")
            if not here:  # whoever keeps a file back may want the installer fetched instead, which nothing checks: not offered
                say(f"Fjotur {version} goes on as it was; try again later")
            else:
                say(f"To upgrade another way, paste the install command; settings and models stay:\n  {install_release.INSTALL[windows].format(repository)}")
            return 2
    say(f"upgraded to {release.version}; the one before is kept beside it")
    if install_release.runs_here(places):  # its page, as the installer opens it: by the new version, which knows how
        try:
            run([str(places.in_env(env)), "open", "--wait"])
        except (OSError, subprocess.CalledProcessError, KeyboardInterrupt):  # the upgrade is done, however this went
            say("its page: `fjotur open`")
    return 0
