"""How the other machines of the pool reach this one: a point of variation, so each way is one implementation of the
same small interface.

``Tailscale``: the meeting point listens on 127.0.0.1 only, and the machine's own tailscaled forwards its port
(``tailscale serve --tcp``), reachable on the tailnet only; the app's own process listens on no outside interface.

``HomeNetwork``: the machines are on the same home network, with nothing to install. The meeting point listens on every
address of the machine itself (``meet --home-network``), and closes connections from beyond that network before
reading anything (``on_home_network``). The others reach it by the name the machine has on that network (its Bonjour
name, ``something.local``), which their systems resolve to whatever address the router gives it today.
"""

from __future__ import annotations

import ipaddress
import json
import shutil
import subprocess
from typing import Callable, Protocol, Sequence

from .install_release import whole_path

DOWNLOAD = "https://tailscale.com/download"


def on_home_network(address: str) -> bool:
    """Whether a connection from ``address`` comes from this machine or the network it is on: a private or link-local
    address (192.168.x.x, 10.x.x.x, fe80::…), never one from beyond the router."""
    try:
        found = ipaddress.ip_address(address)
    except ValueError:
        return False
    if getattr(found, "ipv4_mapped", None):
        found = found.ipv4_mapped
    return found.is_loopback or found.is_link_local or (found.is_private and not found.is_multicast and not found.is_unspecified)


class Reach(Protocol):
    name: str

    def problems(self) -> list[str]:
        """What keeps the other machines from reaching this one, each with what the owner does about it; none: ready."""

    def address(self) -> str | None:
        """This machine's address as the other machines use it."""

    def open(self, port: int) -> None:
        """Make 127.0.0.1:``port`` reachable at ``address()``:``port`` (raises ``RuntimeError`` in words)."""

    def opened(self, port: int) -> bool:
        ...


class Firewall(Protocol):
    """Whether the system lets the machines on this network reach a port of this one, and asking it to."""

    def allowed(self, port: int) -> bool: ...

    def allow(self, port: int) -> None:
        """Let them reach ``port`` (raises ``RuntimeError`` in words, saying what the owner does)."""
        ...


class NoFirewall:
    """A system whose firewall lets a program listen without a rule first (a Mac: its firewall is off unless the owner
    turned it on, and then it asks the owner itself)."""

    def allowed(self, port: int) -> bool:
        return True

    def allow(self, port: int) -> None:
        pass


class WindowsFirewall:
    """Windows Defender Firewall: one inbound rule for the meeting point's TCP port, from this network only
    (``LocalSubnet``), on every profile, since Windows calls a newly joined home network "Public" until its owner says
    otherwise. Adding it needs an administrator's approval once (the system asks); the host never runs as one."""

    def __init__(self, run: Callable = subprocess.run):
        self._run = run

    @staticmethod
    def rule(port: int) -> str:
        return f"fjotur-meeting-point-{port}"

    def _powershell(self, script: str, *, elevated: bool = False):
        import base64

        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        if elevated:
            # Start-Process -Verb RunAs is how a program asks for the administrator's approval (the system's own prompt).
            itself = whole_path(["powershell"])[0].replace("'", "''")
            script = (f"Start-Process '{itself}' -Verb RunAs -Wait -WindowStyle Hidden "
                      f"-ArgumentList '-NoProfile','-NonInteractive','-EncodedCommand','{encoded}'")
            encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        return self._run(whole_path(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded]),
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)

    def allowed(self, port: int) -> bool:
        try:
            done = self._powershell(f"(Get-NetFirewallRule -Name '{self.rule(port)}' -ErrorAction SilentlyContinue | "
                                    "Where-Object { $_.Enabled -eq 'True' -and $_.Action -eq 'Allow' } | Measure-Object).Count")
        except (OSError, subprocess.TimeoutExpired):
            return False
        return done.returncode == 0 and done.stdout.strip() not in ("", "0")

    def allow(self, port: int) -> None:
        if self.allowed(port):
            return
        script = (f"New-NetFirewallRule -Name '{self.rule(port)}' -DisplayName 'Fjotur: the machines on this network reach the "
                  f"pool (TCP {port})' -Direction Inbound -Protocol TCP -LocalPort {port} -RemoteAddress LocalSubnet "
                  "-Profile Any -Action Allow | Out-Null")
        try:
            self._powershell(script, elevated=True)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(f"Windows Firewall could not be asked to let this network in: {e}") from e
        if not self.allowed(port):
            raise RuntimeError(f"Windows Firewall does not let the other machines on this network reach port {port}: "
                               "approve the administrator's prompt when it asks (it is asked once)")


class HomeNetwork:
    name = "home network"
    setting = "home network"  # the pool's ``network`` setting it goes with

    def __init__(self, local_name: Callable[[], str | None], local_address: Callable[[], str | None],
                 firewall: Firewall | None = None):
        """``local_name``: this machine's name on the home network (``something.local``), or None where it has none;
        ``local_address``: the address the router gave it, or None; ``firewall``: the system's, which may have to be
        asked to let this network in."""
        self._name, self._address = local_name, local_address
        self._firewall = firewall or NoFirewall()

    def problems(self) -> list[str]:
        found = self._address()
        if found is None or not on_home_network(found):
            return ["this machine is on no home network (no address from a router): connect it to the same Wi-Fi or cable as the others"]
        return []

    def address(self) -> str | None:
        """Its name where it has one, so that a new address from the router changes nothing; else the address itself."""
        return self._name() or self._address()

    def opened(self, port: int) -> bool:
        return self._firewall.allowed(port)  # nothing to forward: the meeting point listens on the home network itself

    def open(self, port: int) -> None:
        self._firewall.allow(port)


def local_address(toward: str = "192.0.2.1") -> str | None:
    """The address this machine has on the network its traffic leaves by: what a datagram towards the outside would go
    out from (none is sent; ``connect`` on a datagram socket only picks the way). ``toward``: an address set aside for
    documentation, never reached; another, for the network that one is on."""
    import socket

    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect((toward, 9))
        return probe.getsockname()[0]
    except OSError:
        return None
    finally:
        probe.close()


def behind_name(address: str, here: Callable[[], str | None] = local_address) -> str | None:
    """The numbers behind this machine's own ``address`` where that is a home network's name (``something.local:47311``),
    for an invite: not every machine can look such a name up. None for any other address, which all of them can use."""
    return here() if address.rpartition(":")[0].lower().endswith(".local") else None


def local_name(system: str, run: Callable = subprocess.run) -> str | None:
    """This machine's Bonjour name, as the others resolve it: on a Mac, its local host name (System Settings, Sharing);
    elsewhere none is relied on yet, and the address is used."""
    if system != "Darwin":
        return None
    try:
        done = run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    name = done.stdout.strip()
    return f"{name}.local" if done.returncode == 0 and name else None


NETWORKS = ("tailnet", "home network")  # the pool's ``network`` setting: how the others reach the driver


def reach_for(network: str, system: str) -> Reach:
    """The way the other machines reach this one, by the pool's ``network`` setting."""
    if network == "home network":
        return HomeNetwork(lambda: local_name(system), local_address, WindowsFirewall() if system == "Windows" else NoFirewall())
    if network == "tailnet":
        return Tailscale(tailscale_cli(system))
    raise ValueError(f"no network {network!r}: one of {', '.join(map(repr, NETWORKS))}")


def tailscale_cli(system: str, which: Callable[[str], str | None] = shutil.which,
                  exists: Callable[[str], bool] = lambda path: __import__("os").path.exists(path)) -> list[str] | None:
    """The tailscale command line here: on the PATH, or where the Mac app (App Store or download) and the Windows
    installer put it, which is not on the PATH."""
    found = which("tailscale")
    if found:
        return [found]
    for path in {"Darwin": ["/Applications/Tailscale.app/Contents/MacOS/Tailscale"],
                 "Windows": [r"C:\Program Files\Tailscale\tailscale.exe"]}.get(system, []):
        if exists(path):
            return [path]
    return None


class Tailscale:
    name = "tailscale"
    setting = "tailnet"

    def __init__(self, cli: Sequence[str] | None, run: Callable = subprocess.run):
        self._cli, self._run = list(cli) if cli else None, run

    def _ask(self, *words: str) -> dict:
        done = self._run([*self._cli, *words], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        if done.returncode:
            raise RuntimeError((done.stderr or done.stdout).strip() or f"tailscale {' '.join(words)} ended with {done.returncode}")
        return json.loads(done.stdout or "{}")

    def _status(self) -> dict:
        return self._ask("status", "--json")

    def problems(self) -> list[str]:
        if self._cli is None:
            return [f"Tailscale is not installed: install it from {DOWNLOAD}, open it and log in (the same account on every machine)"]
        try:
            status = self._status()
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as e:
            return [f"Tailscale does not answer ({e}): open the Tailscale app"]
        state = status.get("BackendState")
        if state == "Running":
            return [] if self.address() else ["Tailscale runs but gave this machine no address yet: wait a moment"]
        if state == "NeedsLogin":
            return ["Tailscale is not logged in: open it and log in (the same account on every machine)"]
        if state == "NeedsMachineAuth":
            return ["this machine waits to be approved in the Tailscale admin console"]
        return [f"Tailscale is {state or 'not running'}: open the Tailscale app and connect"]

    def address(self) -> str | None:
        if self._cli is None:
            return None
        try:
            ips = self._status().get("Self", {}).get("TailscaleIPs") or []
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
            return None
        return next((ip for ip in ips if ":" not in ip), None)  # the IPv4 one: the shorter to type and read

    def tailnet(self) -> str | None:
        """Which tailnet this machine is on (its name), so two machines can be told they are on different ones."""
        try:
            return (self._status().get("CurrentTailnet") or {}).get("Name")
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
            return None

    def opened(self, port: int) -> bool:
        try:
            forward = (self._ask("serve", "status", "--json").get("TCP") or {}).get(str(port)) or {}
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
            return False
        return forward.get("TCPForward") == f"127.0.0.1:{port}"

    def open(self, port: int) -> None:
        if self.opened(port):
            return
        done = self._run([*self._cli, "serve", "--bg", "--tcp", str(port), f"tcp://127.0.0.1:{port}"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
        if done.returncode or not self.opened(port):
            said = (done.stderr or done.stdout or "").strip()
            raise RuntimeError(f"Tailscale would not forward port {port} to this machine's meeting point" + (f": {said}" if said else ""))
