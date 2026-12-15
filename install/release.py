"""Write the installers a release publishes: install.sh and install.ps1, each installing that release's own wheel once
it has checked the release's signed manifest.

    python3 install/release.py --tag v1.3.0 --out dist

The installers in this folder install the package by name when nothing says otherwise; the published copies say which
wheel, by its address on the release, so `.../releases/latest/download/install.sh` installs the latest release and
nothing else. The tag must be the version in pyproject.toml, so the address names a wheel the release really has.
Standard library only: it runs before anything is installed.
"""

from __future__ import annotations

import argparse
import base64
import pathlib
import re
import subprocess
import sys
import tomllib

HERE = pathlib.Path(__file__).resolve().parent
REPOSITORY = "https://github.com/fjotur/fjotur"

# Where each installer says what to install, as each line is written there unpublished: (before, unpublished, after).
# SOURCE: the wheel (nothing, unpublished: the installer then refuses). RELEASE: the tag whose signed manifest the installer checks
# (none: nothing to check). CHECKER: the code that checks and installs it, a zip in base64 (install_release.py).
LINES = {
    "install.sh": {
        "SOURCE": ('FJOTUR_SOURCE="${FJOTUR_SOURCE:-', "", '}"'),
        "RELEASE": ('FJOTUR_RELEASE="${FJOTUR_RELEASE-', "", '}"'),
        "CHECKER": ("FJOTUR_CHECKER='", "", "'"),
    },
    "install.ps1": {
        "SOURCE": ('{ $env:FJOTUR_SOURCE } else { "', "", '" }'),
        "RELEASE": ('$release = if ($null -ne $env:FJOTUR_RELEASE) { $env:FJOTUR_RELEASE } else { "', "", '" }'),
        "CHECKER": ("$checker = '", "", "'"),
    },
}


def wheel_address(version: str, repository: str = REPOSITORY) -> str:
    return f"{repository}/releases/download/v{version}/fjotur-{version}-py3-none-any.whl"


def checker(package: pathlib.Path) -> str:
    sys.path.insert(0, str(package.parent))
    from fjotur import install_release

    return base64.b64encode(install_release.pack(package)).decode("ascii")


def pinned_uv() -> str:
    """The uv the installers use: the one that writes a release's lists, so a list comes out the same wherever it is
    written."""
    found = re.search(r'^UV_VERSION="([0-9.]+)"$', (HERE / "install.sh").read_text(encoding="utf-8"), re.M)
    if not found:
        raise SystemExit("install.sh does not say UV_VERSION=\"<version>\" on a line of its own")
    return found.group(1)


def write_lists(project: pathlib.Path, out: pathlib.Path, uv: str = "uv", run=subprocess.run) -> list[str]:
    """Each list of the packages a machine installs (``pylock.<backend>.toml``), from the project's ``uv.lock`` alone:
    every package's file by its address and sha256, for the machines with no graphics card and for each CUDA."""
    sys.path.insert(0, str(project / "src"))
    from fjotur import install_release

    said = run([uv, "--version"], capture_output=True, text=True, check=True).stdout.split()
    if said[1:2] != [pinned_uv()]:
        raise SystemExit(f"this is uv {' '.join(said[1:2])}; a release's lists are written by uv {pinned_uv()}, the one "
                         "the installers use, so that they come out the same wherever they are written")
    names = []
    for backend in (install_release.NONE, *(name for _, name in install_release.BACKENDS)):
        name = install_release.pylock(backend)
        extras = ["--extra", "whole", "--extra", "front", "--extra", "tray"] + ([] if backend == install_release.NONE else ["--extra", backend])
        run([uv, "export", "--quiet", "--frozen", "--no-dev", "--no-emit-project", "--no-header", "--format", "pylock.toml",
             *extras, "-o", str(out.resolve() / name)], cwd=project, check=True)
        names.append(name)
    return names


def published(name: str, text: str, values: dict[str, str]) -> str:
    """The installer ``name`` with each of its lines in ``LINES`` given its value; each must be there exactly once."""
    for key, value in values.items():
        before, unpublished, after = LINES[name][key]
        line = before + unpublished + after
        if text.count(line) != 1:
            raise SystemExit(f"{name}: `{line}` is not written there exactly once; change LINES here together with the installer")
        text = text.replace(line, before + value + after)
    return text


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Write a release's installers.")
    parser.add_argument("--tag", required=True, help="the release's tag, v<version>")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args(argv)
    version = tomllib.loads((HERE.parent / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    if args.tag != f"v{version}":
        raise SystemExit(f"tag {args.tag} is not v{version}, the version in pyproject.toml")
    args.out.mkdir(parents=True, exist_ok=True)
    values = {"SOURCE": wheel_address(version), "RELEASE": args.tag, "CHECKER": checker(HERE.parent / "src" / "fjotur")}
    for name in LINES:
        (args.out / name).write_text(published(name, (HERE / name).read_text(encoding="utf-8"), values), encoding="utf-8")
    lists = write_lists(HERE.parent, args.out)
    print(f"installers for {args.tag} and {', '.join(lists)} written to {args.out}")


if __name__ == "__main__":
    main()
