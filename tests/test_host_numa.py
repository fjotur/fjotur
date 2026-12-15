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


class Sys:
    """/sys/devices/system/node of a machine, and the affinity set of the process asking."""

    def __init__(self, nodes, allowed):
        self.nodes, self.allowed, self.set = nodes, set(allowed), None

    def listdir(self, path):
        if self.nodes is None:
            raise FileNotFoundError(path)
        return [f"node{n}" for n in self.nodes] + ["has_cpu", "online", "possible"]

    def read(self, path):
        return self.nodes[int(path.split("/node")[-1].split("/")[0])] + "\n"

    def linux(self):
        from fjotur.host.numa import LinuxNodes

        return LinuxNodes(self.listdir, self.read, lambda: self.allowed, lambda ids: setattr(self, "set", ids))


def test_linux_reads_its_nodes_from_sys_counting_only_the_processors_this_process_may_use():
    from fjotur.host.numa import cpu_list

    assert cpu_list("0-3,8-11") == [0, 1, 2, 3, 8, 9, 10, 11] and cpu_list("5") == [5]
    machine = Sys({0: "0-23,48-71", 1: "24-47,72-95"}, range(96))
    assert machine.linux().counts() == (48, 48)
    assert machine.linux().bind(1) == 48 and machine.set == set(range(24, 48)) | set(range(72, 96))
    assert Sys({0: "0-23,48-71", 1: "24-47,72-95"}, range(48)).linux().counts() == (24, 24)  # a taskset of half each
    assert Sys({0: "0-3", 1: ""}, range(4)).linux().counts() == ()  # a node of memory alone is not lent
    assert Sys(None, range(4)).linux().counts() == ()  # a kernel without NUMA: one node


def test_linux_refuses_a_node_it_does_not_have():
    import pytest

    with pytest.raises(ValueError, match="no node 2"):
        Sys({0: "0-3", 1: "4-7"}, range(8)).linux().bind(2)
