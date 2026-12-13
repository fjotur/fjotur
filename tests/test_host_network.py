"""Whether a machine reaches its pool by wire or by Wi-Fi, read from what each system's commands print."""

import pytest

from fjotur.front import with_trips
from fjotur.host.network import ELSEWHERE, WIFI, WIRED, LinuxLinks, MacLinks, WindowsLinks, host_of

MAC_PORTS = """
Hardware Port: Ethernet
Device: en0
Ethernet Address: 00:00:00:00:00:01

Hardware Port: Wi-Fi
Device: en1
Ethernet Address: 00:00:00:00:00:02

Hardware Port: Thunderbolt Bridge
Device: bridge0
Ethernet Address: 00:00:00:00:00:03
"""


def mac(routes):
    def run(words):
        if words[0].endswith("networksetup"):
            return MAC_PORTS
        return f"   route to: {words[-1]}\n  interface: {routes[words[-1]]}\n      flags: <UP,DONE>\n"
    return MacLinks(run)


def test_a_mac_says_the_port_its_route_to_the_pool_goes_out_on():
    assert mac({"10.0.0.2": "en0"}).kind_toward("10.0.0.2") == WIRED
    assert mac({"10.0.0.2": "en1"}).kind_toward("10.0.0.2") == WIFI


def test_a_pool_reached_through_a_tunnel_or_at_the_machines_own_address_is_told_by_the_route_to_elsewhere():
    assert mac({"100.64.0.1": "utun0", ELSEWHERE: "en1"}).kind_toward("100.64.0.1") == WIFI  # a VPN over Wi-Fi
    assert mac({"100.64.0.1": "lo0", ELSEWHERE: "en0"}).kind_toward("100.64.0.1") == WIRED
    assert mac({"100.64.0.1": "utun0", ELSEWHERE: "utun1"}).kind_toward("100.64.0.1") is None


def test_windows_says_the_physical_medium_of_the_adapter_the_route_goes_out_on():
    said = {"10.0.0.2": "Unspecified\r\n", ELSEWHERE: "Native 802.11\r\n"}
    links = WindowsLinks(lambda words: next(medium for a, medium in said.items() if f"'{a}'" in words[-1]))
    assert links.kind_toward("10.0.0.2") == WIFI
    said[ELSEWHERE] = "802.3\r\n"
    assert links.kind_toward("10.0.0.2") == WIRED
    said["10.0.0.2"] = "Native 802.11"
    assert links.kind_toward("10.0.0.2") == WIFI


def test_linux_says_wireless_by_the_interfaces_own_folder_and_a_virtual_one_is_not_a_link():
    routes = {"10.0.0.2": "10.0.0.2 dev wlp2s0 src 10.0.0.5 uid 1000\n    cache\n", ELSEWHERE: "1.1.1.1 via 10.0.0.1 dev enp3s0 src 10.0.0.5\n"}
    folders = {"/sys/class/net/wlp2s0/wireless", "/sys/class/net/wlp2s0/device", "/sys/class/net/enp3s0/device"}
    links = LinuxLinks(lambda words: routes[words[-1]], folders.__contains__)
    assert links.kind_toward("10.0.0.2") == WIFI
    routes["10.0.0.2"] = "10.0.0.2 dev tailscale0 src 100.64.0.5\n"
    assert links.kind_toward("10.0.0.2") == WIRED


def test_a_command_that_cannot_be_run_is_said_not_taken_for_an_answer():
    def run(words):
        raise FileNotFoundError(words[0])
    for links in (MacLinks(run), WindowsLinks(run), LinuxLinks(run, lambda path: True)):
        with pytest.raises(OSError):
            links.kind_toward("10.0.0.2")


def test_a_mac_runs_its_tools_where_macos_keeps_them_whatever_the_path():
    ran = []
    MacLinks(lambda words: ran.append(words[0]) or "").kind_toward("10.0.0.2")
    assert set(ran) == {"/sbin/route", "/usr/sbin/networksetup"}


def test_the_pools_address_is_the_host_part_of_where_it_is_joined():
    assert host_of("100.104.0.1:47311") == "100.104.0.1" and host_of("[fd00::1]:47311") == "fd00::1"
    assert host_of(None) is None and host_of("pool.local") == "pool.local"


def test_the_driver_adds_its_round_trip_to_a_machine_that_said_its_link():
    reports = {"pc": {"network": {"kind": "wired"}, "os": "Windows"}, "mbp": {"network": {"kind": "wifi"}}, "old": {"os": "macOS"}}
    trips = {"pc.card": 2.04, "pc.cpu": 1.96, "old.cpu": 5.0, "gone.cpu": 9.0}
    shown = with_trips(reports, trips, {"pc.card": "pc", "pc.cpu": "pc", "old.cpu": "old"}.get)
    assert shown["pc"] == {"network": {"kind": "wired", "round_trip_ms": 2.0}, "os": "Windows"}
    assert shown["mbp"] == {"network": {"kind": "wifi"}}  # none of its devices measured yet
    assert shown["old"] == {"os": "macOS"}  # a host that does not say its link is shown as it said
    assert reports["pc"] == {"network": {"kind": "wired"}, "os": "Windows"}
