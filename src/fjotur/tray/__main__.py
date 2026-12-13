"""``python -m fjotur.tray --settings <the host's settings>``: show the icon until the owner quits it.

Started at login beside the host (``fjotur.host install-service`` installs both); on a system with no icon of its own
here (Linux, or no screen) it says so and ends.
"""

from __future__ import annotations

import argparse
import pathlib
import platform
import webbrowser

from .host import LocalHost
from .menu import Menu
from .words import words_for


def _macos():
    from . import macos

    return macos.MenuBar(), macos.preferred_languages()


def _windows():
    from . import windows

    return windows.NotificationArea(), windows.preferred_languages()


SHELVES = {"Darwin": _macos, "Windows": _windows}  # each imports only its own system's calls


def shelf_for(system: str):
    """This system's way of showing the icon, and the languages its owner reads; (None, []) where it has none here."""
    return SHELVES[system]() if system in SHELVES else (None, [])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m fjotur.tray")
    parser.add_argument("--settings", required=True, help="the host's settings file")
    args = parser.parse_args(argv)
    shelf, languages = shelf_for(platform.system())
    if shelf is None:
        print(f"no icon on {platform.system()}: the page (`fjotur open`) shows how this machine stands")
        return 0
    host = LocalHost(pathlib.Path(args.settings).resolve())
    shelf.run(Menu(host, words_for(languages), copy=shelf.copy, open_page=webbrowser.open, quit=shelf.quit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
