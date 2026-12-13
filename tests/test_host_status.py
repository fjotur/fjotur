import json
import types

from fjotur.host.actions import HostActions
from fjotur.host.plan import PoolSettings


def actions(tmp_path, pool):
    (tmp_path / "status.json").write_text(json.dumps({"machine": "m", "network": {"kind": "wifi"}}))
    return HostActions(tmp_path / "host.toml", types.SimpleNamespace(pool=pool), catalog_text=lambda: "{}",
                       pause_file=tmp_path / "pause", restart=lambda why: None, clock=lambda: 0.0)


def test_the_driver_says_which_network_its_pool_is_joined_over(tmp_path):
    assert actions(tmp_path, PoolSettings("pool", home_network=True)).status()["pool_network"] == "home network"
    assert actions(tmp_path, PoolSettings("pool")).status()["pool_network"] == "tailnet"


def test_another_machine_says_no_network(tmp_path):
    found = actions(tmp_path, None).status()
    assert found["machine"] == "m" and "pool_network" not in found


def test_the_pools_network_leaves_this_machines_link_as_it_is(tmp_path):
    assert actions(tmp_path, PoolSettings("pool", home_network=True)).status()["network"] == {"kind": "wifi"}
