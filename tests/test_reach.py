import json
import subprocess

from fjotur.reach import Tailscale, tailscale_cli


class FakeTailscale:
    """Answers as the tailscale command line does, from a state the test sets."""

    def __init__(self, state="Running", ips=("100.64.0.7", "fd7a::7"), forwards=None, refuse_serve=None):
        self.state, self.ips, self.forwards, self.refuse_serve, self.asked = state, list(ips), dict(forwards or {}), refuse_serve, []

    def __call__(self, words, **kwargs):
        self.asked.append(words[1:])
        if words[1:3] == ["status", "--json"]:
            out = {"BackendState": self.state, "Self": {"TailscaleIPs": self.ips}, "CurrentTailnet": {"Name": "someone@example.com"}}
        elif words[1:4] == ["serve", "status", "--json"]:
            out = {"TCP": {port: {"TCPForward": to} for port, to in self.forwards.items()}}
        elif words[1:3] == ["serve", "--bg"]:
            if self.refuse_serve:
                return subprocess.CompletedProcess(words, 1, "", self.refuse_serve)
            self.forwards[words[4]] = words[5].removeprefix("tcp://")
            return subprocess.CompletedProcess(words, 0, "", "")
        else:
            return subprocess.CompletedProcess(words, 2, "", "unknown")
        return subprocess.CompletedProcess(words, 0, json.dumps(out), "")


def test_the_command_line_is_found_where_each_system_puts_it():
    assert tailscale_cli("Darwin", which=lambda name: "/opt/homebrew/bin/tailscale") == ["/opt/homebrew/bin/tailscale"]
    app = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
    assert tailscale_cli("Darwin", which=lambda name: None, exists=lambda path: path == app) == [app]
    assert tailscale_cli("Windows", which=lambda name: None, exists=lambda path: path.endswith("tailscale.exe")) == [r"C:\Program Files\Tailscale\tailscale.exe"]
    assert tailscale_cli("Linux", which=lambda name: None, exists=lambda path: True) is None


def test_each_state_says_what_the_owner_does():
    assert Tailscale(None).problems()[0].startswith("Tailscale is not installed: install it from https://tailscale.com/download")
    assert "log in" in Tailscale(["ts"], FakeTailscale("NeedsLogin")).problems()[0]
    assert "approved" in Tailscale(["ts"], FakeTailscale("NeedsMachineAuth")).problems()[0]
    assert "Stopped" in Tailscale(["ts"], FakeTailscale("Stopped")).problems()[0]
    running = Tailscale(["ts"], FakeTailscale())
    assert running.problems() == [] and running.address() == "100.64.0.7" and running.tailnet() == "someone@example.com"


def test_the_meeting_point_is_forwarded_once_and_a_refusal_is_said():
    fake = FakeTailscale()
    reach = Tailscale(["ts"], fake)
    assert not reach.opened(47311)
    reach.open(47311)
    assert reach.opened(47311) and fake.forwards == {"47311": "127.0.0.1:47311"}
    reach.open(47311)  # already: not asked again
    assert sum(1 for words in fake.asked if words[:2] == ["serve", "--bg"]) == 1
    refusing = Tailscale(["ts"], FakeTailscale(refuse_serve="serve is not enabled on your tailnet"))
    try:
        refusing.open(47311)
        raise AssertionError("not refused")
    except RuntimeError as e:
        assert "serve is not enabled on your tailnet" in str(e)


def test_what_counts_as_the_home_network_is_this_machine_and_the_addresses_a_router_gives_out():
    from fjotur.reach import on_home_network

    for near in ("127.0.0.1", "192.168.1.80", "10.0.0.7", "172.20.3.4", "169.254.10.1", "fe80::1", "fd00::5", "::1", "::ffff:192.168.1.9"):
        assert on_home_network(near), near
    for far in ("8.8.8.8", "100.101.102.103", "2001:4860:4860::8888", "224.0.0.251", "0.0.0.0", "not an address"):
        assert not on_home_network(far), far


def test_a_meeting_point_on_the_home_network_closes_a_connection_from_beyond_it_before_reading_anything():
    import pytest

    if not hasattr(__import__("ssl").SSLContext, "set_psk_server_callback"):
        pytest.skip("this Python cannot do pre-shared-key TLS")
    from fake_engine import FakeEngine

    from fjotur.agent import DeviceAgent
    from fjotur.transport import AgentServer, MeetingPoint

    secret = b"a secret only these tests know"
    near = MeetingPoint(secret, only_from=lambda address: True)
    far = MeetingPoint(secret, only_from=lambda address: False)  # as if the connection came from beyond the router
    servers = [AgentServer(DeviceAgent(name, FakeEngine(), 1000), secret, allowed_weights={"m"}, join=point.address, spare=1)
               for name, point in (("a", near), ("b", far))]
    try:
        assert near.came("a", 5)
        assert not far.came("b", 2) and any("not on this network" in why for why in far.turned_away)
    finally:
        for server in servers:
            server.close()
        near.close()
        far.close()


def test_on_the_home_network_the_others_reach_this_machine_by_its_name_there_or_else_its_address():
    from fjotur.reach import HomeNetwork, local_name, reach_for

    named = HomeNetwork(lambda: "studio.local", lambda: "192.168.1.20")
    assert named.problems() == [] and named.address() == "studio.local" and named.opened(47311)
    unnamed = HomeNetwork(lambda: None, lambda: "192.168.1.20")
    assert unnamed.address() == "192.168.1.20"
    away = HomeNetwork(lambda: None, lambda: "100.101.102.103")  # an address no router at home gives out
    assert away.problems() and "no home network" in away.problems()[0]

    class Done:
        def __init__(self, out, code=0):
            self.stdout, self.returncode = out, code

    assert local_name("Darwin", run=lambda *a, **k: Done("Studio-Mac\n")) == "Studio-Mac.local"
    assert local_name("Darwin", run=lambda *a, **k: Done("", 1)) is None and local_name("Windows") is None
    assert reach_for("home network", "Darwin").setting == "home network" and reach_for("tailnet", "Darwin").setting == "tailnet"


def test_a_driver_on_the_home_network_runs_its_meeting_point_listening_there():
    from fjotur.host.plan import plan, read_settings
    from fjotur.models import catalog
    from fjotur.setup import DEFAULT_MODEL, driver_settings

    model = catalog.shipped()[DEFAULT_MODEL]
    home = read_settings('join = "127.0.0.1:47311"\nweights = []\n' + driver_settings("studio", model, "studio.local:47311", network="home network"))
    tailnet = read_settings('join = "127.0.0.1:47311"\nweights = []\n' + driver_settings("studio", model, "100.1.2.3:47311", network="tailnet"))
    assert home.pool.home_network and not tailnet.pool.home_network
    stock = {"processor": {"memory_bytes": 16 * 2**30}}
    assert "--home-network" in plan(home, stock).meet and "--home-network" not in plan(tailnet, stock).meet


def test_a_pool_made_for_a_model_that_thinks_at_length_gives_its_requests_room_for_it():
    from dataclasses import replace

    from fjotur.host.plan import plan, read_settings
    from fjotur.models import catalog
    from fjotur.setup import DEFAULT_MODEL, driver_settings

    models = catalog.shipped()
    stock = {"processor": {"memory_bytes": 16 * 2**30}}
    qwen4 = read_settings('join = "127.0.0.1:47311"\nweights = []\n' + driver_settings("studio", models["Qwen/Qwen4-35B-A3B"], "100.1.2.3:47311"))
    assert qwen4.context == 8192 and "--context" in (made := plan(qwen4, stock).front) and made[made.index("--context") + 1] == "8192"
    plain = read_settings('join = "127.0.0.1:47311"\nweights = []\n' + driver_settings("studio", replace(models[DEFAULT_MODEL], context=None), "100.1.2.3:47311"))
    assert plain.context is None and "--context" not in plan(plain, stock).front  # the front's own default
    # How long a request may be is the pool's setting, not part of what the pool agrees the model is.
    entry = {"layers": 2, "original": {"repo": "o/m", "revision": "a" * 40, "files": {}}}
    assert catalog.parse(json.dumps({"models": {"o/m": entry}}))["o/m"].fingerprint == \
        catalog.parse(json.dumps({"models": {"o/m": {**entry, "context": 8192}}}))["o/m"].fingerprint


class FakePowerShell:
    """Windows' PowerShell as the firewall uses it: a rule appears once the elevated script that adds it runs (unless
    the owner declines the prompt)."""

    def __init__(self, approve=True):
        self.approve, self.rules, self.scripts = approve, set(), []

    def __call__(self, argv, **_):
        import base64
        import re
        import subprocess as sp

        script = base64.b64decode(argv[-1]).decode("utf-16-le")
        self.scripts.append(script)
        inner = re.search(r"'-EncodedCommand','([^']+)'", script)
        if inner:  # the elevated one: the system asks the owner
            if self.approve:
                added = base64.b64decode(inner.group(1)).decode("utf-16-le")
                self.rules.add(re.search(r"-Name '([^']+)'", added).group(1))
            return sp.CompletedProcess(argv, 0, "", "")
        name = re.search(r"-Name '([^']+)'", script).group(1)
        return sp.CompletedProcess(argv, 0, "1\n" if name in self.rules else "0\n", "")


def test_a_windows_driver_on_the_home_network_asks_once_for_its_port_from_this_network_only():
    from fjotur.reach import HomeNetwork, WindowsFirewall

    shell = FakePowerShell()
    home = HomeNetwork(lambda: None, lambda: "192.168.1.20", WindowsFirewall(run=shell))
    assert not home.opened(47311)
    home.open(47311)
    assert home.opened(47311)
    elevated = [s for s in shell.scripts if "RunAs" in s]
    assert len(elevated) == 1
    import base64
    import re

    added = base64.b64decode(re.search(r"'-EncodedCommand','([^']+)'", elevated[0]).group(1)).decode("utf-16-le")
    assert "-LocalPort 47311" in added and "-RemoteAddress LocalSubnet" in added and "-Direction Inbound" in added
    assert "-Protocol TCP" in added
    home.open(47311)  # there already: not asked again
    assert len([s for s in shell.scripts if "RunAs" in s]) == 1


def test_a_declined_prompt_says_what_to_do():
    import pytest

    from fjotur.reach import HomeNetwork, WindowsFirewall

    home = HomeNetwork(lambda: None, lambda: "192.168.1.20", WindowsFirewall(run=FakePowerShell(approve=False)))
    with pytest.raises(RuntimeError, match="approve the administrator's prompt"):
        home.open(47311)


def test_only_windows_has_a_firewall_to_ask():
    from fjotur.reach import NoFirewall, WindowsFirewall, reach_for

    assert isinstance(reach_for("home network", "Windows")._firewall, WindowsFirewall)
    assert isinstance(reach_for("home network", "Darwin")._firewall, NoFirewall)
