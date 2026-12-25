"""A test that hands an engine numbers no model has runs within ``held_to``. Were the engine to take such a number
for a size (the very thing the test is there to see refused), the process would ask for memory until the machine
had none left for whatever else runs on it; within ``held_to`` it ends itself first, and says so."""
import contextlib
import os
import sys
import threading

import pytest

ENDED = 70  # the exit code of a process that ended itself here


def _most_held() -> int:
    """The most memory this process has held at once so far, in bytes."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak", "now", "paged_peak", "paged", "nonpaged_peak", "nonpaged", "file", "file_peak")]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        counters = Counters(cb=ctypes.sizeof(Counters))
        if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.peak
    if sys.platform.startswith("linux"):
        # (not what ``getrusage`` says: there a process begins with the most the one that started it had held)
        with open("/proc/self/status") as status:
            return next(int(line.split()[1]) * 1024 for line in status if line.startswith("VmHWM:"))
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


@contextlib.contextmanager
def held_to(more: int = 4 * 2**30):
    """Within this, the process ends itself (exit code ``ENDED``) once it holds ``more`` bytes above the most it had
    held when this began."""
    most, over = _most_held() + more, threading.Event()

    def watch() -> None:
        while not over.wait(0.02):
            if _most_held() > most:
                os.write(2, f"\nheld more than {more} bytes above what it held before a test that hands an engine numbers no model has: ended\n".encode())
                os._exit(ENDED)

    watching = threading.Thread(target=watch, daemon=True)
    watching.start()
    try:
        yield
    finally:
        over.set()
        watching.join()


@pytest.fixture
def within_memory():
    """(asked for last by a test, so that what its other fixtures open is held before this begins)"""
    with held_to():
        yield
