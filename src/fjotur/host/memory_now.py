"""How much memory this machine has free now, and what one process holds of it, one way per system.

``available`` is what the system can give without trouble. ``holds`` is what of one process is already missing from
it: on macOS and Linux a model's mapped weight pages count as available (file cache), so that is the memory it has of
its own; on Windows mapped pages in use are not available, so it is everything the process has in memory. A model's
share less what it holds is what of the share the system still counts as available.
"""

from __future__ import annotations

import ctypes
import dataclasses
import pathlib
import sys

from .limits import CgroupLimits


@dataclasses.dataclass(frozen=True)
class Reading:
    total_bytes: int
    available_bytes: int
    pressure: str | None = None  # "normal", "warn", "critical"; None where the system does not say
    commit_left_bytes: int | None = None  # Windows: what programs can still be promised before none can have more
    # Linux, where the group this program runs in is limited (a container's --memory, a service's MemoryMax): the most
    # it may have, and what it may still take. The two above stay the whole machine's: what an owner keeps is of that.
    limit_bytes: int | None = None
    limit_left_bytes: int | None = None
    # Linux, where ``pressure`` is told from how long programs waited (PSI): the shares of the last 10 s some and all of
    # them did, in percent. That is time and not an amount: it says nothing of how much is left, which the caller weighs.
    waited: tuple[float, float] | None = None
    room_known: bool = True  # False: whether a limit holds here, or what it leaves, could not be read

    def all_free(self) -> Reading:
        """This machine as it would be with nothing else running: none of its memory in use, and none of its limit."""
        return dataclasses.replace(self, available_bytes=self.total_bytes, limit_left_bytes=self.limit_bytes)

    def room(self, keep_bytes: float, reserved_bytes: float = 0) -> float:
        """What is left to lend: of what is available, less what the owner keeps and what is promised already; and no
        more than the limit leaves, less what is promised. What the owner keeps is not taken from the limit too."""
        left = self.available_bytes - reserved_bytes - keep_bytes
        return left if self.limit_left_bytes is None else min(left, self.limit_left_bytes - reserved_bytes)


class _VMStatistics64(ctypes.Structure):  # <mach/vm_statistics.h> vm_statistics64
    _fields_ = ([(n, ctypes.c_uint32) for n in ("free_count", "active_count", "inactive_count", "wire_count")]
                + [(n, ctypes.c_uint64) for n in ("zero_fill_count", "reactivations", "pageins", "pageouts", "faults", "cow_faults",
                                                  "lookups", "hits", "purges")]
                + [(n, ctypes.c_uint32) for n in ("purgeable_count", "speculative_count")]
                + [(n, ctypes.c_uint64) for n in ("decompressions", "compressions", "swapins", "swapouts")]
                + [(n, ctypes.c_uint32) for n in ("compressor_page_count", "throttled_count", "external_page_count",
                                                  "internal_page_count")]
                + [("total_uncompressed_pages_in_compressor", ctypes.c_uint64)])


class MacMemory:
    """Available as Activity Monitor counts it: all of memory but what programs hold of their own (anonymous pages, less
    the purgeable), what is wired and what the compressor keeps. File cache, a model's mapped weights among it, counts
    as available. ``kern.memorystatus_level`` (what ``memory_pressure`` prints as free) is not used: measured on a
    64 GiB Mac it stayed at 91% while 8 GiB was taken and given back. ``kern.memorystatus_vm_pressure_level`` is the
    level the system itself acts on (1 normal, 2 warn, 4 critical)."""

    PRESSURE = {1: "normal", 2: "warn", 4: "critical"}

    def __init__(self):
        self._libc = ctypes.CDLL("/usr/lib/libc.dylib", use_errno=True)
        self._libc.mach_host_self.restype = ctypes.c_uint32
        self._host = self._libc.mach_host_self()
        self._page = self._number("hw.pagesize")

    def _number(self, name: str) -> int:
        value, size = ctypes.c_uint64(0), ctypes.c_size_t(8)
        if self._libc.sysctlbyname(name.encode(), ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
            raise OSError(ctypes.get_errno(), f"sysctl {name}")
        return value.value if size.value == 8 else value.value & 0xFFFFFFFF

    def now(self) -> Reading:
        total = self._number("hw.memsize")
        vm, count = _VMStatistics64(), ctypes.c_uint32(ctypes.sizeof(_VMStatistics64) // 4)
        if self._libc.host_statistics64(self._host, 4, ctypes.byref(vm), ctypes.byref(count)) != 0:  # HOST_VM_INFO64
            raise OSError("host_statistics64 failed")
        used = (vm.internal_page_count - vm.purgeable_count + vm.wire_count + vm.compressor_page_count) * self._page
        return Reading(total, max(0, total - used), self.PRESSURE.get(self._number("kern.memorystatus_vm_pressure_level")))

    def holds(self, pid: int) -> int | None:
        from ..job.here import footprint

        return footprint(pid) or None  # phys_footprint: its own pages, compressed and swapped ones too; not mapped files


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32), ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64), ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64)]


class _ProcessMemoryCountersEx(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                             "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                             "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]


class _PerformanceInformation(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in ("CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
                                             "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")] + [
        (name, ctypes.c_uint32) for name in ("HandleCount", "ProcessCount", "ThreadCount")]


class _ProcessEntry32W(ctypes.Structure):  # <tlhelp32.h> PROCESSENTRY32W
    _fields_ = [("dwSize", ctypes.c_uint32), ("cntUsage", ctypes.c_uint32), ("th32ProcessID", ctypes.c_uint32),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", ctypes.c_uint32), ("cntThreads", ctypes.c_uint32),
                ("th32ParentProcessID", ctypes.c_uint32), ("pcPriClassBase", ctypes.c_long), ("dwFlags", ctypes.c_uint32),
                ("szExeFile", ctypes.c_wchar * 260)]


def family(pid: int, parents: dict[int, int]) -> list[int]:
    """``pid`` and every process it started, and they started, from each process's parent (``parents``: child to
    parent). A process whose parent is itself (the idle process) is not its own child."""
    children: dict[int, list[int]] = {}
    for child, parent in parents.items():
        if child != parent:
            children.setdefault(parent, []).append(child)
    found, waiting = [], [pid]
    while waiting:
        one = waiting.pop()
        if one not in found:
            found.append(one)
            waiting += children.get(one, [])
    return found


class WindowsMemory:
    """Available is what Task Manager shows as available: the standby list (file cache) counts as free. Commit left is
    what can still be promised, for the whole system (``GetPerformanceInfo``; ``GlobalMemoryStatusEx`` says it of the
    calling process only): once none is, programs cannot have more memory, however much is available."""

    def __init__(self):
        from ctypes import wintypes

        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
        self._kernel.GlobalMemoryStatusEx.restype = wintypes.BOOL
        self._kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self._kernel.OpenProcess.restype = wintypes.HANDLE
        self._kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self._psapi = ctypes.WinDLL("psapi", use_last_error=True)
        self._psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessMemoryCountersEx), wintypes.DWORD]
        self._psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        self._psapi.GetPerformanceInfo.argtypes = [ctypes.POINTER(_PerformanceInformation), wintypes.DWORD]
        self._psapi.GetPerformanceInfo.restype = wintypes.BOOL
        self._kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        self._kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        for walk in (self._kernel.Process32FirstW, self._kernel.Process32NextW):
            walk.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry32W)]
            walk.restype = wintypes.BOOL

    def now(self) -> Reading:
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        if not self._kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        info = _PerformanceInformation()
        info.cb = ctypes.sizeof(info)
        if not self._psapi.GetPerformanceInfo(ctypes.byref(info), info.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return Reading(status.ullTotalPhys, status.ullAvailPhys, None, (info.CommitLimit - info.CommitTotal) * info.PageSize)

    def holds(self, pid: int) -> int | None:
        """What ``pid`` and the processes it started have in memory. The Python of a virtual environment on Windows is
        a launcher that starts the real one as its child: the launcher's own pages are a few MiB, its child's the
        model's. Counted alone, a loading model would seem to hold none of its share, and have it set aside for it
        again on top of what it already takes from available."""
        own = self._working_set(pid)
        if own is None:
            return None
        return own + sum(self._working_set(child) or 0 for child in family(pid, self._parents())[1:])

    def _parents(self) -> dict[int, int]:
        snapshot = self._kernel.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
        if snapshot in (None, ctypes.c_void_p(-1).value):
            return {}
        try:
            entry = _ProcessEntry32W()
            entry.dwSize = ctypes.sizeof(entry)
            parents, more = {}, self._kernel.Process32FirstW(snapshot, ctypes.byref(entry))
            while more:
                parents[entry.th32ProcessID] = entry.th32ParentProcessID
                more = self._kernel.Process32NextW(snapshot, ctypes.byref(entry))
            return parents
        finally:
            self._kernel.CloseHandle(snapshot)

    def _working_set(self, pid: int) -> int | None:
        handle = self._kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            counters = _ProcessMemoryCountersEx()
            counters.cb = ctypes.sizeof(counters)
            if not self._psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return None
            return counters.WorkingSetSize  # all it has in memory, its mapped weights too: none of it is available
        finally:
            self._kernel.CloseHandle(handle)


class LinuxMemory:
    def __init__(self, proc: pathlib.Path = pathlib.Path("/proc"), limits: CgroupLimits | None = None):
        self.proc, self.limits = proc, limits or CgroupLimits(proc)

    def now(self) -> Reading:
        info = {}
        for line in (self.proc / "meminfo").read_text().splitlines():
            key, _, rest = line.partition(":")
            info[key] = int(rest.split()[0]) * 1024
        limit = self.limits.memory()
        if limit is None or limit.limit_bytes >= info["MemTotal"]:
            said = self._waited(self.proc / "pressure" / "memory")
            return Reading(info["MemTotal"], info["MemAvailable"], self._pressure(said), waited=said, room_known=not self.limits.unsure)
        # In a limited group the machine can have plenty while the group's own programs wait: the worse of the two.
        said = [w for path in (self.proc / "pressure" / "memory", limit.stalls) if path is not None and (w := self._waited(path)) is not None]
        worst = max(said, key=lambda w: (("normal", "warn", "critical").index(self._pressure(w)), w[1], w[0]), default=None)
        return Reading(info["MemTotal"], info["MemAvailable"], self._pressure(worst), limit_bytes=limit.limit_bytes, limit_left_bytes=limit.left_bytes,
                       waited=worst, room_known=not self.limits.unsure)

    @staticmethod
    def _waited(path: pathlib.Path) -> tuple[float, float] | None:
        try:
            rows = {line.split()[0]: dict(word.split("=") for word in line.split()[1:])
                    for line in path.read_text().splitlines() if line.strip()}
            return float(rows["some"]["avg10"]), float(rows.get("full", {}).get("avg10", 0))
        except (OSError, KeyError, ValueError):
            return None

    @staticmethod
    def _pressure(waited: tuple[float, float] | None) -> str | None:
        """From the share of the last 10 s tasks waited for memory (PSI): some waiting is pressure, all of them waiting
        at once (full) is distress."""
        if waited is None:
            return None
        some, full = waited
        return "critical" if full >= 10 else "warn" if some >= 20 else "normal"

    def holds(self, pid: int) -> int | None:
        try:
            for line in (self.proc / str(pid) / "status").read_text(errors="replace").splitlines():
                if line.startswith("RssAnon:"):  # its own pages, not the files it maps
                    return int(line.split()[1]) * 1024
        except OSError:
            return None
        return None

    def holds_with_all_it_started(self, pid: int) -> int:
        """What a process and everything started from it have of their own: a job service with its command jobs."""
        started: dict[int, list[int]] = {}
        for entry in self.proc.iterdir():
            if entry.name.isdigit():
                try:  # "pid (its name, which may hold anything, a character cut short too) state parent …"
                    parent = int((entry / "stat").read_text(errors="replace").rpartition(")")[2].split()[1])
                except (OSError, ValueError, IndexError):  # ended meanwhile
                    continue
                started.setdefault(parent, []).append(int(entry.name))
        held, left = 0, [pid]
        while left:
            one = left.pop()
            held += self.holds(one) or 0
            left += started.pop(one, [])
        return held


def memory_here():
    """This system's reader, or None where there is none."""
    kind = {"darwin": MacMemory, "win32": WindowsMemory, "linux": LinuxMemory}.get(sys.platform)
    return kind() if kind else None
