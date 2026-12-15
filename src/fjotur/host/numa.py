"""A machine's NUMA nodes (on a machine with more than one processor socket, each socket and the memory beside it), and
keeping a process on one of them.

A processor unit that spreads its threads over two sockets reads half its weights from the other socket's memory, which
is slower, and the engine's pool of threads stops at 63 however many cores there are. So a machine with several nodes
lends one processor unit a node, and each unit's process keeps itself, and every thread it starts, on its node; memory
then comes from that node too, since a page is placed beside the processor that first writes it.

Each platform asks and binds its own way, behind one interface (``Nodes``); the program's entry point picks one.
"""

from __future__ import annotations

import struct
from typing import Protocol


class Nodes(Protocol):
    def counts(self) -> tuple[int, ...]:
        """Logical processors in each node, in node order; one entry or none: nothing to split."""
        ...

    def bind(self, node: int) -> int:
        """Keep this process, and the threads it starts from now on, on node ``node`` (a place in ``counts``); the
        logical processors it then has."""
        ...


class OneNode:
    """A machine that is one node as far as this program goes (an Apple chip; a platform not written for yet)."""

    def counts(self) -> tuple[int, ...]:
        return ()

    def bind(self, node: int) -> int:
        raise ValueError("this machine is not split into nodes here: a unit with 'node' is for a machine of several sockets")


# SYSTEM_CPU_SET_INFORMATION (Windows 10 and later): Size, Type, then for a CPU set: Id, Group, LogicalProcessorIndex,
# CoreIndex, LastLevelCacheIndex, NumaNodeIndex, EfficiencyClass, AllFlags, Reserved, AllocationTag.
_CPU_SET = struct.Struct("<IIIHBBBBBBIQ")
CPU_SET_TYPE = 0  # CpuSetInformation


def cpu_sets(data: bytes) -> list[tuple[int, int, int]]:
    """(CPU set id, processor group, NUMA node) for each logical processor, from what GetSystemCpuSetInformation wrote.
    Entries are read by the size each says it has, so a later Windows that makes them longer is still read."""
    found, at = [], 0
    while at + 8 <= len(data):
        size, kind = struct.unpack_from("<II", data, at)
        if size < 8:
            break
        if kind == CPU_SET_TYPE and at + _CPU_SET.size <= len(data):
            _, _, ident, group, _, _, _, node, *_ = _CPU_SET.unpack_from(data, at)
            found.append((ident, group, node))
        at += size
    return found


def by_node(sets: list[tuple[int, int, int]]) -> list[list[int]]:
    """The CPU set ids of each node, nodes in the order of their numbers."""
    nodes: dict[int, list[int]] = {}
    for ident, _, node in sets:
        nodes.setdefault(node, []).append(ident)
    return [nodes[n] for n in sorted(nodes)]


class WindowsNodes:
    """Windows: the nodes from the system's CPU sets, and a process kept on one by making that node's CPU sets the
    default of every thread it starts (and of the thread asking). CPU sets reach across processor groups, so a machine
    of more than 64 logical processors needs nothing more, on Windows 10 as on 11."""

    def __init__(self, kernel32=None):
        if kernel32 is None:
            import ctypes
            from ctypes import POINTER, c_ulong, c_void_p, c_int

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            # Handles are pointer-wide: said so, or ctypes would pass them as 32-bit numbers.
            kernel32.GetCurrentProcess.restype = kernel32.GetCurrentThread.restype = c_void_p
            kernel32.GetSystemCpuSetInformation.argtypes = [c_void_p, c_ulong, POINTER(c_ulong), c_void_p, c_ulong]
            for name in ("SetProcessDefaultCpuSets", "SetThreadSelectedCpuSets"):
                getattr(kernel32, name).argtypes = [c_void_p, POINTER(c_ulong), c_ulong]
            for name in ("GetSystemCpuSetInformation", "SetProcessDefaultCpuSets", "SetThreadSelectedCpuSets"):
                getattr(kernel32, name).restype = c_int
        self.k = kernel32

    def _sets(self) -> list[tuple[int, int, int]]:
        import ctypes

        needed = ctypes.c_ulong(0)
        self.k.GetSystemCpuSetInformation(None, 0, ctypes.byref(needed), None, 0)  # says how much room it needs
        if not needed.value:
            return []
        buffer = ctypes.create_string_buffer(needed.value)
        if not self.k.GetSystemCpuSetInformation(buffer, needed.value, ctypes.byref(needed), None, 0):
            raise OSError(ctypes.get_last_error(), "GetSystemCpuSetInformation failed")
        return cpu_sets(buffer.raw[:needed.value])

    def counts(self) -> tuple[int, ...]:
        nodes = by_node(self._sets())
        return tuple(len(ids) for ids in nodes) if len(nodes) > 1 else ()

    def bind(self, node: int) -> int:
        import ctypes

        nodes = by_node(self._sets())
        if not 0 <= node < len(nodes):
            raise ValueError(f"there is no node {node} here: this machine has {len(nodes)}")
        ids = (ctypes.c_ulong * len(nodes[node]))(*nodes[node])
        if not self.k.SetProcessDefaultCpuSets(self.k.GetCurrentProcess(), ids, len(ids)):
            raise OSError(ctypes.get_last_error(), "SetProcessDefaultCpuSets failed")
        # The thread asking was started before: it loads the weights, so it goes there too (its pages land on the node).
        if not self.k.SetThreadSelectedCpuSets(self.k.GetCurrentThread(), ids, len(ids)):
            raise OSError(ctypes.get_last_error(), "SetThreadSelectedCpuSets failed")
        return len(ids)


def cpu_list(text: str) -> list[int]:
    """The logical processors a kernel's list names: ``0-3,8-11`` (a range's ends included), as in ``cpulist``."""
    found = []
    for part in text.strip().split(","):
        if not part:
            continue
        first, _, last = part.partition("-")
        found.extend(range(int(first), int(last or first) + 1))
    return found


class LinuxNodes:
    """Linux: the nodes from ``/sys/devices/system/node`` (each one's ``cpulist``), only the logical processors this
    process may run on counted (a container's or ``taskset``'s); a process kept on one by its affinity. Memory follows
    by the kernel's first touch: a page lands beside the processor that first writes it. The affinity set is the
    calling thread's, which the threads it starts afterwards take: so it is bound before the engine starts any."""

    ROOT = "/sys/devices/system/node"

    def __init__(self, listdir=None, read=None, allowed=None, set_allowed=None):
        import os

        self._listdir = listdir or os.listdir
        self._read = read or (lambda path: open(path, encoding="utf-8").read())
        self._allowed = allowed or (lambda: os.sched_getaffinity(0))
        self._set = set_allowed or (lambda ids: os.sched_setaffinity(0, ids))

    def _nodes(self) -> list[list[int]]:
        try:
            names = self._listdir(self.ROOT)
        except OSError:  # a kernel built without NUMA: one node
            return []
        numbered = sorted(int(n[4:]) for n in names if n.startswith("node") and n[4:].isdigit())
        allowed = set(self._allowed())
        nodes = [[i for i in cpu_list(self._read(f"{self.ROOT}/node{n}/cpulist")) if i in allowed] for n in numbered]
        return [ids for ids in nodes if ids]  # a node of memory alone, or none of whose processors are ours, is not lent

    def counts(self) -> tuple[int, ...]:
        nodes = self._nodes()
        return tuple(len(ids) for ids in nodes) if len(nodes) > 1 else ()

    def bind(self, node: int) -> int:
        nodes = self._nodes()
        if not 0 <= node < len(nodes):
            raise ValueError(f"there is no node {node} here: this machine has {len(nodes)}")
        self._set(set(nodes[node]))
        return len(nodes[node])


def nodes_for(system: str) -> Nodes:
    """The platform's way of asking for and keeping to nodes (``platform.system()``'s name)."""
    return {"Windows": WindowsNodes, "Linux": LinuxNodes}.get(system, OneNode)()
