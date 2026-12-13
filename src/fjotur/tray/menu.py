"""What the icon shows and what its menu does, kept apart from any system's way of drawing it."""

from __future__ import annotations

import dataclasses
from typing import Callable, Protocol

STALE_S = 45.0  # a report this old is the last known, not the current one (the page draws the same line)

STATES = ("computing", "idle", "yielded", "paused", "offline")
FADED = frozenset({"yielded", "paused", "offline"})  # the icon fades for these; computing does not move or blink


class Host(Protocol):
    """What the icon reads of the host and asks of it: only what the host already offers."""

    def status(self) -> tuple[dict | None, float | None]: ...  # this machine's report and its age in seconds
    def pool(self) -> tuple[dict | None, float | None]: ...  # the pool as this machine knows it, and its age
    def page(self) -> str: ...  # the local page's address
    def entry(self) -> str | None: ...  # the API address, on the driver; None elsewhere
    def pause(self) -> None: ...
    def resume(self) -> None: ...


@dataclasses.dataclass(frozen=True)
class Item:
    key: str | None  # what choosing it does; None: it is only read (the status line)
    label: str


SEPARATOR = Item(None, "")


@dataclasses.dataclass(frozen=True)
class Shown:
    state: str
    faded: bool
    line: str
    items: tuple[Item, ...]


def state_of(status: dict | None, age: float | None, pool: dict | None) -> str:
    """This machine's state, the most telling first, by the same rules as the page's."""
    if status is None or age is None or age > STALE_S:
        return "offline"
    if status.get("paused"):
        return "paused"
    if (status.get("yielding") or {}).get("held"):
        return "yielded"
    units = set(status.get("lent") or {})
    for model in ((pool or {}).get("models") or {}).values():
        if (model.get("warmth") or {}).get("state") != "cold" and model.get("working") and units & set(model.get("devices") or ()):
            return "computing"
    return "idle"


def served(pool: dict | None) -> str | None:
    """The short name of the model the pool serves first (``Qwen4-35B-A3B`` of ``Qwen/Qwen4-35B-A3B``)."""
    names = list(((pool or {}).get("models") or {}))
    return names[0].rsplit("/", 1)[-1] if names else None


def reason_of(status: dict | None, words: Callable[[str], str]) -> str | None:
    """Why this machine is not lending for now (``yielding.for``, as the page reads it), or None when it does not say or
    there are no words for it."""
    held_for = ((status or {}).get("yielding") or {}).get("for")
    if not held_for:
        return None
    try:
        return words(f"heldFor.{held_for}") or None
    except KeyError:
        return None


def shown(host: Host, words: Callable[[str], str]) -> Shown:
    status, age = host.status()
    pool, pool_age = host.pool()
    state = state_of(status, age, pool)
    line = words(f"state.{state}")
    if state != "offline":
        from ..members import ROLES

        driver = bool(status.get("driver"))
        sees = "sees_pool" in ROLES.get(status.get("role") or "owner", ())  # a supplier is not shown the pool
        if not driver and sees and (pool is None or pool_age is None or pool_age > STALE_S):
            line = words("unreachable").format(driver=(pool or {}).get("via") or (status or {}).get("join") or "?")
        elif state == "yielded":
            # Why, in the page's words, in place of the model: why it is not lending says more, and the line stays short.
            reason = reason_of(status, words)
            if reason:
                line = f"{line} · {reason}"
        elif served(pool):
            line = f"{line} · {served(pool)}"
    items = [Item(None, line), SEPARATOR, Item("open", words("open"))]
    if host.entry() is not None:
        items.append(Item("copy", words("copy")))
    items.append(Item("resume", words("resume")) if (status or {}).get("paused") else Item("pause", words("pause")))
    items += [SEPARATOR, Item("quit", words("quit"))]
    return Shown(state, state in FADED, line, tuple(items))


class Menu:
    """The icon's menu and what each choice does. The system's side (copying text, opening a page, ending its own
    loop) is given, so that this is the same on every system."""

    def __init__(self, host: Host, words: Callable[[str], str], *, copy: Callable[[str], None],
                 open_page: Callable[[str], object], quit: Callable[[], None]):
        self.host, self.words, self._copy, self._open, self._quit = host, words, copy, open_page, quit

    def shown(self) -> Shown:
        return shown(self.host, self.words)

    def choose(self, key: str) -> None:
        if key == "open":
            self._open(self.host.page())
        elif key == "copy":
            entry = self.host.entry()
            if entry is not None:
                self._copy(entry)
        elif key == "pause":
            self.host.pause()
        elif key == "resume":
            self.host.resume()
        elif key == "quit":
            self._quit()


class Shelf(Protocol):
    """One system's way of showing the icon and its menu: it asks ``menu.shown()`` again every few seconds and when
    the menu opens, draws the icon faded or not, and hands each choice to ``menu.choose``."""

    def run(self, menu: Menu) -> None: ...
    def copy(self, text: str) -> None: ...
    def quit(self) -> None: ...
