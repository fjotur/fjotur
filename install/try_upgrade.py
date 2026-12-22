"""Upgrade this machine to the commit checked out here, as its release would, before there is one: for the install check.

    <the Python an installer put there> install/try_upgrade.py --uv <the uv it put there>

A wheel given to the installer by FJOTUR_SOURCE goes another way than a release (``uv tool``), so it says nothing of what
an upgrade does. This goes the release's: the wheel and the lists of packages are made from the checkout, listed in a
manifest, signed, and handed to ``install_release``, the code the published installer carries. What signs is a key made
here for this one run and thrown away with its folder; nothing installed trusts it, and nothing can be told to.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
import tempfile
import tomllib

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path[:0] = [str(HERE), str(PROJECT / "src")]

import release  # noqa: E402 - install/release.py, beside this
from fjotur import install_release, release_manifest  # noqa: E402


def places(environ, home: pathlib.Path, windows: bool) -> tuple[pathlib.Path, pathlib.Path]:
    """Where the installers put the environments, and the settings folder: as install.ps1 and install.sh say them."""
    if windows:
        return pathlib.Path(environ["LOCALAPPDATA"]) / "fjotur" / "envs", pathlib.Path(environ["APPDATA"]) / "fjotur"
    data = pathlib.Path(environ.get("XDG_DATA_HOME") or home / ".local" / "share") / "fjotur" / "envs"
    if sys.platform == "darwin":
        return data, home / "Library" / "Application Support" / "fjotur"
    return data, pathlib.Path(environ.get("XDG_CONFIG_HOME") or home / ".config") / "fjotur"


def main(argv=None, run=subprocess.run) -> None:
    parser = argparse.ArgumentParser(description="Upgrade this machine to this checkout as its release would.")
    parser.add_argument("--uv", required=True)
    args = parser.parse_args(argv)
    version = tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    envs, settings = places(os.environ, pathlib.Path.home(), sys.platform == "win32")
    commands = run([args.uv, "tool", "dir", "--bin"], capture_output=True, text=True, check=True).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="fjotur-try-") as folder:
        files, key = pathlib.Path(folder) / "files", pathlib.Path(folder) / "key"
        files.mkdir()
        run([args.uv, "build", "--quiet", "--wheel", "--out-dir", str(files), str(PROJECT)], check=True)
        (files / ".gitignore").unlink(missing_ok=True)  # (uv writes one into a folder it builds to)
        release.write_lists(PROJECT, files, uv=args.uv)
        listed = {path.name: path.read_bytes() for path in files.iterdir()}
        (files / install_release.MANIFEST).write_bytes(release_manifest.write(version, listed))
        run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "try", "-f", str(key)], check=True)
        run(["ssh-keygen", "-q", "-Y", "sign", "-f", str(key), "-n", release_manifest.NAMESPACE, str(files / install_release.MANIFEST)], check=True)
        install_release.main(["install", "--files", str(files), "--seen", str(settings / "release-seen.json"), "--uv", args.uv,
                              "--bin", commands, "--envs", str(envs), "--settings-folder", str(settings)],
                             trusted=[key.with_suffix(".pub").read_text(encoding="ascii").strip()])


if __name__ == "__main__":
    main()
