"""Where the pool's meeting point is, for everything on a machine that connects to it.

Two ways, one small interface. ``Given``: an address that does not change (a tailnet's), used as it is, as before.
``Found``: looked up on the home network (``find``, a Bonjour browse, say), since a router may give the driver another
address any day; the one found is kept, and looked up again only after a connection to it failed, and then no more
often than every ``every`` seconds, so that a pool whose driver is away does not ask the network every second. Until
something is found, the address kept from before (the one in the invite) is used.

Whoever connects asks ``now()`` before each connection and says ``failed(address)`` when it could not reach it. What
a look-up finds is trusted no further than any address: a connection to it must still pass the handshake with the
pool's secret, so a false answer only costs a failed connection, after which the kept address is tried again.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

Address = tuple[str, int]


class Where(Protocol):
    def now(self) -> Address:
        """The address to connect to now."""

    def failed(self, address: Address) -> None:
        """A connection to ``address`` (as ``now`` gave it) could not be made."""


def where_of(address: Address | Where) -> Where:
    """An address as given (``Given``), or a way of finding one as it is."""
    return address if hasattr(address, "now") else Given(tuple(address))


def said(address: Address) -> str:
    return f"{address[0]}:{address[1]}"


@dataclass(frozen=True)
class Given:
    address: Address

    def now(self) -> Address:
        return self.address

    def failed(self, address: Address) -> None:
        pass

    def __str__(self) -> str:
        return said(self.address)


class Found:
    def __init__(self, find: Callable[[], Address | None], kept: Address, *, every: float = 10.0,
                 clock: Callable[[], float] = time.monotonic, told: Callable[[Address], object] | None = None) -> None:
        """``told``: called with an address found that differs from the one used before (to keep it, and to say so)."""
        self._find, self._address, self._every, self._clock, self._told = find, tuple(kept), every, clock, told
        self._stale, self._next = True, float("-inf")  # looked up at the first use
        self._lock = threading.Lock()

    def now(self) -> Address:
        with self._lock:
            if self._stale and self._clock() >= self._next:
                self._next = self._clock() + self._every
                try:
                    found = self._find()
                except Exception:  # noqa: BLE001 - a look-up that fails finds nothing: the address kept is used
                    found = None
                if found is not None:
                    found, before = tuple(found), self._address
                    self._address, self._stale = found, False
                    if found != before and self._told is not None:
                        self._told(found)
            return self._address

    def failed(self, address: Address) -> None:
        with self._lock:
            if tuple(address) == self._address:
                self._stale = True

    def __str__(self) -> str:
        return f"{said(self._address)} (looked up on the home network)"
