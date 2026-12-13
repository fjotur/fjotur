"""A long run that looks at the machine's memory while it works, and ends itself before the machine runs out.

Writing a large model's file, or reading texts through one, holds tens of GiB for hours on a machine that others
use too. A run that takes the last of the memory takes the machine with it: this one says every so often how much
is free, and where the least it was told to leave is passed, says where it was working and ends.

How much of a machine's memory is free is asked of the system, each kind of system its own way (``FREE``).
"""
import faulthandler
import os
import subprocess
import sys
import threading
import time


def _free_windows():
    import ctypes
    from ctypes import wintypes

    class Status(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [(name, ctypes.c_ulonglong) for name in
                    ("total", "available", "total_page", "available_page", "total_virtual", "available_virtual", "extended")]

    status = Status()
    status.length = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.available


def _free_linux():
    with open("/proc/meminfo", encoding="ascii") as opened:
        for line in opened:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise OSError("/proc/meminfo does not say how much memory is available")


def _free_mac():
    """Pages nobody holds, and pages held that the system gives up when asked (a file's, read a while ago)."""
    said = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout.splitlines()
    page = int(said[0].split("page size of")[1].split()[0])
    pages = {line.split(":")[0]: int(line.split(":")[1].strip().rstrip(".")) for line in said[1:] if ":" in line and line.split(":")[1].strip().rstrip(".").isdigit()}
    return page * sum(pages.get(kind, 0) for kind in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"))


# How a kind of system (``sys.platform``) is asked how many bytes of its memory are free.
FREE = {"win32": _free_windows, "linux": _free_linux, "darwin": _free_mac}


def free_gib():
    """How much of the machine's memory is free, in GiB."""
    if sys.platform not in FREE:
        raise OSError(f"how much memory is free is not asked of a system of this kind here ({sys.platform})")
    return FREE[sys.platform]() / 2**30


def given_back():
    """Pages of mapped files this process has touched count as its own until they are given back (on Windows: what
    is free there looks less than it is while a mapped file has been read through). Given back, they are read again
    from the file when next touched."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
        ctypes.windll.psapi.EmptyWorkingSet(ctypes.windll.kernel32.GetCurrentProcess())


def peak_gib():
    """The most memory this process has held, in GiB."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(name, ctypes.c_size_t) for name in
                        ("peak_working", "working", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
        return counters.peak_working / 2**30
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)


def watch(least, trace, every=30, holds=None, look_again_below=8.0, ended=os._exit):
    """From now on, in a thread of its own: every ``every`` seconds a line on what this process has held at most
    and how much of the machine's memory is free (and what ``holds()`` says, if given: a few words on what the
    run is holding); every fourth time, where every thread is working, into ``trace`` (a path). With less than
    ``least`` GiB free the run has said where it was and is ended (``ended``: by default the process, at once,
    with status 3). Below ``look_again_below`` GiB the mapped pages are given back first and the memory looked at
    again: they are not what runs a machine out. Gives what stops the looking."""
    began, stopped = time.time(), threading.Event()
    free_gib()  # (a system this cannot ask is refused now, not after hours)

    def look():
        count = 0
        with open(trace, "w", encoding="utf-8") as out:
            while not stopped.wait(every):
                count += 1
                left = free_gib()
                if left < look_again_below:
                    given_back()
                    left = free_gib()
                more = ""
                if holds is not None:
                    try:  # (read while the main thread writes it: a miss is no matter)
                        more = "; " + holds()
                    except Exception as error:  # noqa: BLE001
                        more = f"; ({type(error).__name__})"
                print(f"[{time.time() - began:5.0f} s] peak {peak_gib():.1f} GiB, the machine has {left:.1f} GiB free{more}", flush=True)
                if count % 4 == 0 or left < least:
                    out.write(f"--- {time.time() - began:.0f} s, peak {peak_gib():.1f} GiB, free {left:.1f} GiB\n")
                    faulthandler.dump_traceback(out, all_threads=True)
                    out.flush()
                if left < least:
                    print(f"ENDED: the machine has {left:.1f} GiB free, less than the {least:.1f} it was to leave; where it was is in {trace}", flush=True)
                    ended(3)
                    return

    threading.Thread(target=look, daemon=True).start()
    return stopped.set
