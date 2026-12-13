"""Whether this machine reaches its pool by wire or by Wi-Fi: the interface the route to the pool goes out on.

A route that goes out on no interface of the machine's own (the pool's address is the machine's own, or reached
through a tunnel such as a VPN's) says nothing about the link, so the interface of the route to elsewhere is taken:
the one the tunnel itself goes out on.

Each system tells this its own way, so each has its own ``Links``; which one is used is chosen where the host starts.
What a command printed is read here, so the reading is the same whether the command was run or recorded.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

WIRED, WIFI = "wired", "wifi"
ELSEWHERE = "1.1.1.1"  # an address off every local network: only its route is looked up, nothing is sent to it

Run = Callable[[list[str]], str]  # a command's words -> what it printed (raises OSError when it cannot be run)

# Where macOS keeps these: a service's PATH (launchd's) often has neither /sbin nor /usr/sbin.
ROUTE, NETWORKSETUP = "/sbin/route", "/usr/sbin/networksetup"


class Links(Protocol):
    def kind_toward(self, address: str) -> str | None:
        """``WIRED`` or ``WIFI`` for the link the route to ``address`` goes out on; None where the routes go out on no
        link of the machine's own. Raises ``OSError`` where a command it needs cannot be run: that is said, not taken
        for an answer."""


def _first(*kinds: Callable[[], str | None]) -> str | None:
    for kind in kinds:
        found = kind()
        if found is not None:
            return found
    return None


class MacLinks:
    """macOS: ``route -n get`` names the interface; ``networksetup -listallhardwareports`` says what it is."""

    def __init__(self, run: Run) -> None:
        self._run = run

    def kind_toward(self, address: str) -> str | None:
        ports = mac_ports(self._run([NETWORKSETUP, "-listallhardwareports"]))
        return _first(*(lambda a=a: ports.get(mac_interface(self._run([ROUTE, "-n", "get", a]))) for a in (address, ELSEWHERE)))


def mac_interface(printed: str) -> str | None:
    return next((line.split(":", 1)[1].strip() for line in printed.splitlines() if line.strip().startswith("interface:")), None)


def mac_ports(printed: str) -> dict[str, str]:
    """Device -> its kind, for the machine's hardware ports (a bridge of other ports is none of them)."""
    kinds, port = {}, None
    for line in printed.splitlines():
        if line.startswith("Hardware Port:"):
            port = line.split(":", 1)[1].strip()
        elif line.startswith("Device:") and port is not None:
            device = line.split(":", 1)[1].strip()
            if port in ("Wi-Fi", "AirPort"):
                kinds[device] = WIFI
            elif "Bridge" not in port:
                kinds[device] = WIRED
            port = None
    return kinds


class WindowsLinks:
    """Windows: ``Find-NetRoute`` names the interface; ``Get-NetAdapter`` says its physical medium."""

    def __init__(self, run: Run) -> None:
        self._run = run

    def kind_toward(self, address: str) -> str | None:
        def medium(a: str) -> str | None:
            script = (f"$r = Find-NetRoute -RemoteIPAddress '{a}' -ErrorAction SilentlyContinue | Select-Object -First 1; "
                      "if ($r) { (Get-NetAdapter -InterfaceIndex $r.InterfaceIndex -ErrorAction SilentlyContinue).PhysicalMediaType }")
            return windows_kind(self._run(["powershell", "-NoProfile", "-Command", script]))
        return _first(lambda: medium(address), lambda: medium(ELSEWHERE))


def windows_kind(printed: str) -> str | None:
    medium = printed.strip()
    if medium == "802.3":
        return WIRED
    if "802.11" in medium:
        return WIFI
    return None  # a tunnel's or a virtual adapter's "Unspecified", or nothing


class LinuxLinks:
    """Linux: ``ip route get`` names the interface; a wireless one has ``/sys/class/net/<it>/wireless``, and one of
    the machine's own hardware has ``/sys/class/net/<it>/device``."""

    def __init__(self, run: Run, exists: Callable[[str], bool]) -> None:
        self._run, self._exists = run, exists

    def kind_toward(self, address: str) -> str | None:
        def kind(a: str) -> str | None:
            name = linux_interface(self._run(["ip", "route", "get", a]))
            if name is None:
                return None
            if self._exists(f"/sys/class/net/{name}/wireless"):
                return WIFI
            return WIRED if self._exists(f"/sys/class/net/{name}/device") else None
        return _first(lambda: kind(address), lambda: kind(ELSEWHERE))


def linux_interface(printed: str) -> str | None:
    words = printed.split()
    return words[words.index("dev") + 1] if "dev" in words[:-1] else None


def host_of(join: str | None) -> str | None:
    """The address part of ``host:port`` (an IPv6 address in brackets loses them)."""
    if not join:
        return None
    host = join.rpartition(":")[0] if ":" in join else join
    return host.strip("[]") or None
