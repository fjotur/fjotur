"""The commit checked out here as the release it would be, and its own install command run on this machine: for the
install check, on GitHub's machines only.

    python3 install/try_release.py [--spoil wheel|key|expired]

What a person pastes to install or to upgrade is run as they paste it, with the installers ``release.py`` writes. Two
things are other than in the release: whose signature is believed (a key made here for this one run), and where the files
come from (this machine, on 127.0.0.1). Both are changed in copies in a folder of their own, which is removed however
this ends; the installers and the keys of this repository are as they are, nothing here can be told to change them, and
the wheel installed is the repository's own. ``--spoil``: a release with one thing wrong. Three are to be refused
(``wheel``, ``key``, ``expired``); two are taken and then gone back from (``dies``, ``silent``), and for those the wheel
is made from a copy whose host does not come up.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path[:0] = [str(HERE), str(PROJECT / "src")]

import release  # noqa: E402 - install/release.py, beside this
from fjotur import install_release, release_manifest  # noqa: E402

REPOSITORY_LINES = {"install.sh": 'REPOSITORY="{}"', "install.ps1": '$repository = "{}"'}
TRUSTED = re.compile(r"^TRUSTED: tuple\[str, \.\.\.\] = \(\n(?:    \"[^\"\n]+\",\n)+\)$", re.M)
SPOILS = ("wheel", "key", "expired", "dies", "silent")
# A host that ends as it begins, and one that begins and never comes to its loop: put into a copy of what the wheel is made of.
HOSTS = {"dies": 'raise SystemExit("spoiled: this host ends as it begins")', "silent": "import time\n        time.sleep(3600)"}


def once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"`{old}` is there {text.count(old)} times, not once: change this together with the installers")
    return text.replace(old, new)


def believing(package: pathlib.Path, key: str, copy: pathlib.Path) -> pathlib.Path:
    """A copy of what the checker is made of, believing ``key`` and no other."""
    copy.mkdir(parents=True)
    for name in install_release.FILES:
        shutil.copy(package / name, copy / name)
    manifest = copy / "release_manifest.py"
    text = manifest.read_text(encoding="utf-8")
    if len(TRUSTED.findall(text)) != 1:
        raise SystemExit("the keys believed are not written in release_manifest.py as this expects them")
    manifest.write_text(TRUSTED.sub(lambda _: f'TRUSTED: tuple[str, ...] = (\n    "{key}",\n)', text), encoding="utf-8")
    return copy


def installers(version: str, address: str, package: pathlib.Path) -> dict[str, str]:
    """The installers as ``release.py`` publishes them, with the checker made of ``package`` and their files at ``address``."""
    values = {"SOURCE": release.wheel_address(version, address), "RELEASE": f"v{version}", "CHECKER": release.checker(package)}
    made = {}
    for name in release.LINES:
        text = release.published(name, (HERE / name).read_text(encoding="utf-8"), values)
        made[name] = once(text, REPOSITORY_LINES[name].format(release.REPOSITORY), REPOSITORY_LINES[name].format(address))
        if release.REPOSITORY in made[name]:
            raise SystemExit(f"{name} would still fetch from {release.REPOSITORY}")
    return made


def with_a_host_that(does: str, copy: pathlib.Path) -> pathlib.Path:
    shutil.copytree(PROJECT, copy, ignore=shutil.ignore_patterns(".git", ".venv", "node_modules", "__pycache__"))
    main = copy / "src" / "fjotur" / "host" / "__main__.py"
    begins = "    settings_path = pathlib.Path(args.settings).resolve()\n"
    main.write_text(once(main.read_text(encoding="utf-8"), begins, f"{begins}    if args.what == 'run':\n        {does}\n"), encoding="utf-8")
    return copy


def signed_by(folder: pathlib.Path, name: str) -> tuple[pathlib.Path, str]:
    key = folder / name
    subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "try", "-f", str(key)], check=True)
    return key, key.with_suffix(".pub").read_text(encoding="ascii").strip()


def build(files: pathlib.Path, folder: pathlib.Path, address: str, version: str, spoil: str | None, run=subprocess.run) -> None:
    """The files of the release into ``files``, signed by a key that is gone again when this returns."""
    project = PROJECT if spoil not in HOSTS else with_a_host_that(HOSTS[spoil], folder / "project")
    run(["uv", "build", "--quiet", "--wheel", "--out-dir", str(files), str(project)], check=True)
    (files / ".gitignore").unlink(missing_ok=True)  # (uv writes one into a folder it builds to)
    release.write_lists(PROJECT, files)
    key, public = signed_by(folder, "key")
    for name, text in installers(version, address, believing(PROJECT / "src" / "fjotur", public, folder / "fjotur")).items():
        (files / name).write_text(text, encoding="utf-8", newline="\n")
    listed = {path.name: path.read_bytes() for path in files.iterdir()}
    manifest = files / install_release.MANIFEST
    now = time.time() - (release_manifest.DAYS + 1) * 86400 if spoil == "expired" else None
    manifest.write_bytes(release_manifest.write(version, listed, now=now))
    signer = signed_by(folder, "another")[0] if spoil == "key" else key
    run(["ssh-keygen", "-q", "-Y", "sign", "-f", str(signer), "-n", release_manifest.NAMESPACE, str(manifest)], check=True)
    for left in (*folder.glob("key*"), *folder.glob("another*")):
        left.unlink()
    if spoil == "wheel":
        [wheel] = files.glob("*.whl")
        data = bytearray(wheel.read_bytes())
        data[len(data) // 2] ^= 1
        wheel.write_bytes(data)


class Files(http.server.SimpleHTTPRequestHandler):
    """GitHub's addresses of a release's files, answered from one folder; what was given is kept in ``server.given``."""

    def translate_path(self, path: str) -> str:
        found = re.fullmatch(r"/releases/(?:latest/download|download/v[0-9.]+)/(\w[\w.-]*)", path)
        return str(pathlib.Path(self.directory) / (found.group(1) if found else "not here"))

    def do_GET(self) -> None:
        if pathlib.Path(self.translate_path(self.path)).is_file():
            self.server.given.append(self.path.rsplit("/", 1)[1])
        super().do_GET()

    def log_message(self, *said) -> None:
        pass


def main(argv=None, run=subprocess.run, environ=os.environ) -> int:
    parser = argparse.ArgumentParser(description="Install this checkout on this machine as its release would be.")
    parser.add_argument("--spoil", choices=SPOILS, help="something wrong with the release: it must be refused")
    args = parser.parse_args(argv)
    if environ.get("GITHUB_ACTIONS") != "true":
        raise SystemExit("not run: this puts a Fjotur nobody signed for release on the machine, so only GitHub's machines run it")
    version = tomllib.loads((PROJECT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    with tempfile.TemporaryDirectory(prefix="fjotur-try-", ignore_cleanup_errors=True) as temporary:
        folder = pathlib.Path(temporary)
        files = folder / "files"
        files.mkdir()
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Files, directory=str(files)))
        server.given = []
        address = f"http://127.0.0.1:{server.server_port}"
        build(files, folder, address, version, args.spoil, run)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            command = install_release.INSTALL[sys.platform == "win32"].format(address)
            print(f"as {version} would be{f', spoiled ({args.spoil})' if args.spoil else ''}: {command}", flush=True)
            code = run(command, shell=True).returncode
        finally:
            server.shutdown()
            server.server_close()
        given = sorted(set(server.given))
    print(f"the installer ended with {code}; it was given {', '.join(given)}", flush=True)
    missing = {install_release.MANIFEST, install_release.MANIFEST + ".sig", install_release.pylock(install_release.NONE)} - set(given)
    if missing or not any(name.endswith(".whl") for name in given):
        raise SystemExit("it did not take the release's files from here, so this saw something else installed")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
