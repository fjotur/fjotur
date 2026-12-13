import struct

from fjotur.host.numa import OneNode, WindowsNodes, by_node, cpu_sets
from fjotur.host.plan import GIB, Settings, Unit, lendable, plan, propose, read_settings
from fjotur.setup import units_text


def record(ident, group, node, size=32):
    data = struct.pack("<IIIHBBBBBBIQ", size, 0, ident, group, ident % 64, 0, 0, node, 0, 0, 0, 0)
    return data + b"\0" * (size - len(data))


def test_the_nodes_are_read_from_windows_cpu_sets_across_processor_groups():
    data = b"".join(record(256 + i, i // 64, i // 48) for i in range(96))  # 96 logical processors: 2 groups, 2 nodes
    data += record(999, 0, 0, size=40)  # a longer entry, as a later Windows may write, is read by its own size
    sets = cpu_sets(data)
    assert len(sets) == 97 and sets[0] == (256, 0, 0) and sets[95] == (351, 1, 1)
    nodes = by_node(sets)
    assert [len(n) for n in nodes] == [49, 48] and nodes[1][0] == 304  # node 1 spans both groups (304..351)


def test_a_machine_of_one_node_has_nothing_to_split():
    nodes = WindowsNodes(kernel32=object())
    nodes._sets = lambda: [(256 + i, 0, 0) for i in range(16)]
    assert nodes.counts() == () and OneNode().counts() == ()


DUAL = {"processor": {"system": "Windows", "arch": "AMD64", "model": "Xeon", "logical_cores": 96, "memory_bytes": 256 * GIB,
                      "nodes": [48, 48]},
        "cards": [], "engines": [{"engine": "whole-cpu", "usable": True, "reason": ""}]}


def test_a_machine_of_two_sockets_lends_a_processor_unit_a_node():
    first, second = propose(DUAL)
    assert (first.name, first.node, first.memory_gib) == ("cpu0", 0, 32.0) and (second.name, second.node) == ("cpu1", 1)
    found = lendable(DUAL)
    assert found["cpu1"] == {"kind": "cpu", "model": "Xeon", "node": 1, "threads": 48, "memory_total_bytes": 128 * GIB}
    planned = plan(Settings("pc", "h:1", ("w",), "D:/m"), DUAL)
    assert [w.device for w in planned.workers] == ["pc.cpu0", "pc.cpu1"]
    args = planned.workers[1].args
    assert args[args.index("--node") + 1] == "1"


def test_the_node_is_kept_in_the_settings_and_one_not_here_is_refused():
    text = 'machine = "pc"\njoin = "h:1"\nweights = ["w"]\nwhole_models = "D:/m"\n\n' + units_text(propose(DUAL))
    units = read_settings(text).units
    assert [(u.name, u.node) for u in units] == [("cpu0", 0), ("cpu1", 1)]
    settings = Settings("pc", "h:1", ("w",), "D:/m", units=(Unit("cpu2", "whole", node=2, memory_gib=1),
                                                          Unit("c", "whole", device="cuda", node=0, memory_gib=1)))
    with_card = {**DUAL, "engines": DUAL["engines"] + [{"engine": "whole-card", "usable": True, "reason": ""}]}
    assert dict(plan(settings, with_card).refused) == {"cpu2": "there is no node 2 here: this machine has 2",
                                                 "c": "'node' is for the whole-number engine on the processor"}


def test_each_processor_unit_of_a_node_says_what_it_runs_on():
    from fjotur.host.catalog_report import hardware_of

    found = hardware_of({"pc.cpu0": None, "pc.cpu1": None}, lendable(DUAL))
    assert found["pc.cpu1"]["threads"] == 48 and found["pc.cpu0"]["model"] == "Xeon"
