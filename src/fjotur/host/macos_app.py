"""Fjotur.app on macOS: what the host and the icon run inside, so that the system asks about "Fjotur".

macOS asks before a program reaches other machines on the local network, and remembers the answer for the app
responsible for it. A Python started straight by launchd is its own responsible program, and the question names
"python3.13"; started by Fjotur.app's program (``macos/launcher.c``, which only runs the command it is given), it is
Fjotur's, and so is everything it starts in turn. The answer follows the app's bundle id (measured on macOS 26.6: a
copy elsewhere, a changed Info.plist, a new icon, a rebuilt program kept it), so the app is written again on every
install and an upgrade never asks again.
"""

from __future__ import annotations

import hashlib
import pathlib
import plistlib
import shutil
from typing import Callable

BUNDLE_ID = "com.fjotur.Fjotur"
NAME = "Fjotur"
HERE = pathlib.Path(__file__).resolve().parent
PROGRAM = HERE / "macos" / NAME  # built from macos/launcher.c, for both kinds of Mac
ICON = HERE.parent / "tray" / f"{NAME}.icns"  # the app's icon, where there is one


def info(version: str, icon: bool, made_from: str) -> bytes:
    return plistlib.dumps({
        "CFBundleExecutable": NAME,
        "CFBundleIdentifier": BUNDLE_ID,
        "CFBundleName": NAME,
        "CFBundleDisplayName": NAME,
        "CFBundlePackageType": "APPL",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleShortVersionString": version,
        "CFBundleVersion": version,
        "LSMinimumSystemVersion": "11.0",
        "LSUIElement": True,  # no Dock icon: the menu bar icon is the only one
        "NSLocalNetworkUsageDescription": "Fjotur connects to your other computers on this network to pool them.",
        **({"CFBundleIconFile": NAME} if icon else {}),
        # What the app was made from (its program and icon, before signing, which rewrites the program): an app
        # made from the same is not made again.
        "FjoturMadeFrom": made_from,
    })


def place(app: pathlib.Path, *, version: str, run: Callable[[list[str]], str], program: pathlib.Path = PROGRAM,
          icon: pathlib.Path = ICON) -> pathlib.Path:
    """Fjotur.app at ``app``, signed as itself; the program to start a command inside it. An app already made from
    the same is left as it is: the host and the icon both run from it, and one may be starting while the other is
    installed (a program started from an app deleted and written again under it was seen never to begin). A changed
    one is made beside it and put in its place whole."""
    digest = hashlib.sha256(program.read_bytes())
    if icon.exists():
        digest.update(icon.read_bytes())
    plist = info(version, icon.exists(), digest.hexdigest())
    inside = app / "Contents" / "MacOS" / NAME
    made = app / "Contents" / "Info.plist"
    if made.exists() and made.read_bytes() == plist and (app / "Contents" / "_CodeSignature").exists() and inside.exists():
        return inside
    new = app.with_name(app.name + ".new")
    if new.exists():
        shutil.rmtree(new)
    (new / "Contents" / "MacOS").mkdir(parents=True)
    shutil.copyfile(program, new / "Contents" / "MacOS" / NAME)
    (new / "Contents" / "MacOS" / NAME).chmod(0o755)
    if icon.exists():
        (new / "Contents" / "Resources").mkdir()
        shutil.copyfile(icon, new / "Contents" / "Resources" / icon.name)
    (new / "Contents" / "Info.plist").write_bytes(plist)
    # Signed by no one ("-"): what macOS needs to run it and to know it as this bundle id; no Apple account involved.
    run(["/usr/bin/codesign", "--force", "--sign", "-", str(new)])
    if app.exists():
        shutil.rmtree(app)
    new.rename(app)
    return inside


def remove(app: pathlib.Path) -> None:
    if app.exists():
        shutil.rmtree(app)


def default_gateway(run: Callable[[list[str]], str]) -> str | None:
    """The home network's router, as the routing table names it (``route -n get default``)."""
    try:
        said = run(["/sbin/route", "-n", "get", "default"])
    except OSError:
        return None
    for line in said.splitlines():
        key, _, value = line.strip().partition(":")
        if key == "gateway" and value.strip():
            return value.strip()
    return None


def local_network_blocked(run: Callable[[list[str]], str], connect: Callable, timeout: float = 1.0) -> bool:
    """Whether macOS keeps this program off the local network (Privacy & Security > Local Network): not allowed, or
    its owner not yet asked or not yet answered. Then even the router is "no route to host", at once; a router that
    refuses, or says nothing, is reached. Nothing to ask (no router): not known to be blocked."""
    import errno

    gateway = default_gateway(run)
    if not gateway:
        return False
    try:
        connect((gateway, 9), timeout=timeout).close()
    except OSError as e:
        return e.errno == errno.EHOSTUNREACH
    return False
