"""The languages a system shows itself in, most preferred first (``zh-TW``, ``ja-JP``…): what is said to the owner is
said in the language of the dialogs the system itself shows them, whose buttons it may name. Each system has its own
way to ask; the program's entry point picks the one for the system it runs on (``for_system``)."""

from __future__ import annotations

from typing import Callable, Mapping


def macos() -> list[str]:
    from Foundation import NSLocale

    return [str(tag) for tag in NSLocale.preferredLanguages()]


def windows() -> list[str]:
    """The language Windows shows itself in (not the one it formats dates in)."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetUserDefaultUILanguage.restype = wintypes.WORD
    kernel32.LCIDToLocaleName.argtypes = [wintypes.DWORD, wintypes.LPWSTR, ctypes.c_int, wintypes.DWORD]
    name = ctypes.create_unicode_buffer(85)
    kernel32.LCIDToLocaleName(kernel32.GetUserDefaultUILanguage(), name, 85, 0)
    return [name.value] if name.value else []


def from_environment(environ: Mapping[str, str]) -> list[str]:
    """Where neither system above is: the locale the environment names (``zh_TW.UTF-8``)."""
    return [value.split(".")[0] for value in (environ.get(k) for k in ("LC_ALL", "LC_MESSAGES", "LANG")) if value]


def for_system(system: str, environ: Mapping[str, str]) -> Callable[[], list[str]]:
    """How to ask this system, not yet asked: asking may load a framework, and most commands say nothing translated."""
    return {"Darwin": macos, "Windows": windows}.get(system, lambda: from_environment(environ))
