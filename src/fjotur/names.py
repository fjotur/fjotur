"""Names on the home network (``something.local``) looked up by Fjotur.app, where a process runs inside it on macOS.

macOS lets a program reach the other machines on the local network only once its owner allowed it, and judges a
connection by the app the program runs inside, but a look-up of a ``.local`` name by the program that asks: Python, run
inside Fjotur.app, may connect to the pool's driver but not find it by the name its invite gives. The app's own program
looks such a name up when asked (``Fjotur --resolve NAME``), and tells every process it starts where it is
(``FJOTUR_APP``); a process given that has its ``.local`` names looked up there, and every other name as before.
"""

from __future__ import annotations

import socket
import subprocess
from typing import Callable

TIMEOUT_S = 10


def local(host) -> bool:
    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    return isinstance(host, str) and host.rstrip(".").lower().endswith(".local")


def usable(addresses: list[str]) -> list[str]:
    """The addresses to try, best first: a ``.local`` name is a machine on this network, whose meeting point takes
    only connections from it (``reach.on_home_network``); a home's global IPv6 address, which such names also have,
    is refused there. So the home network's own addresses, IPv4 first; a link-local IPv6 one (``fe80::``) is left
    out, for without its interface it cannot be connected to; the rest only where there is nothing else."""
    from .reach import on_home_network

    import ipaddress

    home = [a for a in addresses if on_home_network(a) and not ipaddress.ip_address(a).is_link_local]
    home.sort(key=lambda a: ipaddress.ip_address(a).version)
    return home or addresses


def through_app(app: str, real: Callable = socket.getaddrinfo, run: Callable = subprocess.run) -> Callable:
    """``socket.getaddrinfo``, with ``.local`` names looked up by the app at ``app``."""

    def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
        if not local(host):
            return real(host, port, family, type, proto, flags)
        name = host.decode() if isinstance(host, bytes) else host
        try:
            said = run([app, "--resolve", name], capture_output=True, text=True, timeout=TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise socket.gaierror(socket.EAI_FAIL, f"{name}: Fjotur.app could not look it up ({e})") from e
        found = []
        for address in usable(said.stdout.split() if said.returncode == 0 else []):
            try:
                found += real(address, port, family, type, proto, flags | socket.AI_NUMERICHOST)
            except socket.gaierror:
                pass  # an address of a family not asked for
        if not found:
            raise socket.gaierror(socket.EAI_NONAME, f"{name}: not found on this network ({said.stderr.strip()})")
        return found

    return getaddrinfo


def install(environ, system: str) -> None:
    """Where Fjotur.app started this process (on macOS, ``FJOTUR_APP``), its ``.local`` names are looked up there."""
    app = environ.get("FJOTUR_APP")
    if system == "darwin" and app and getattr(socket.getaddrinfo, "__module__", "") != __name__:
        socket.getaddrinfo = through_app(app)
