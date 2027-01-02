"""Starting the host again with its settings as they are now (what the machine lends changed, say).

Where a process can be replaced in place (macOS, Linux), the host replaces itself and the service manager goes on
watching the same process. Windows has no such call: ``os.execv`` there starts a new process and ends this one, so
Task Scheduler would take the host for ended while the new one runs on out of its reach, and a later start would
run a second host beside it. So on Windows the host runs under a small parent, the process the service manager
watches: the host ends with ``AGAIN`` and the parent starts it again. The parent also holds a job object that ends
every process in it when the parent ends, so ending the task ends the host and its units too, not the parent alone.
"""

from __future__ import annotations

import pathlib
from typing import Callable

AGAIN = 75  # what the host ends with to have its parent start it again
UNDER_PARENT = "FJOTUR_HOST_UNDER_PARENT"  # set for the host its parent starts


def again_and_again(start: Callable[[], int]) -> int:
    """Start the host until it ends for any reason but to be started again; what it ended with."""
    while True:
        ended_with = start()
        if ended_with != AGAIN:
            return ended_with


def behind_no_window(python: str, exists: Callable[[pathlib.Path], bool] = pathlib.Path.exists, no_window: int = 0x08000000) -> tuple[str, dict]:
    """Windows: the Python the host is started with, and how. The parent of an installed host is ``pythonw.exe``, which
    has no console; and a console program (PowerShell, a compiler) that is started from one without a console is given a
    new one, which on Windows 11 Windows Terminal opens: each waits for it, half a minute where it does not come up (seen
    while the Store was updating it), and may flash a window. So the host gets one console that nobody sees
    (``CREATE_NO_WINDOW``, which only a console program takes: ``python.exe``), and what it starts, and what that starts
    in its turn, shares it. A host run by hand in a terminal keeps that one: Ctrl+C reaches it there."""
    this = pathlib.Path(python)
    with_console = this.with_name("python.exe")
    if this.name.lower() != "pythonw.exe" or not exists(with_console):
        return python, {}
    return str(with_console), {"creationflags": no_window}


def tie_to_this_process() -> object | None:
    """Windows: a job object holding this process and every process started from it, set to end them all when its
    last handle closes, which is when this process ends. The handle is returned to be kept for as long as this
    process runs; None where the job cannot be made (the host then runs as before, only without that guarantee)."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    extended_limits, end_on_close = 9, 0x2000  # JobObjectExtendedLimitInformation, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes, kernel32.CreateJobObjectW.restype = [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE
        kernel32.GetCurrentProcess.argtypes, kernel32.GetCurrentProcess.restype = [], wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes, kernel32.AssignProcessToJobObject.restype = [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL
        kernel32.CloseHandle.argtypes, kernel32.CloseHandle.restype = [wintypes.HANDLE], wintypes.BOOL
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        limits = Extended()
        limits.BasicLimitInformation.LimitFlags = end_on_close
        if not (kernel32.SetInformationJobObject(job, extended_limits, ctypes.byref(limits), ctypes.sizeof(limits))
                and kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())):
            kernel32.CloseHandle(job)
            return None
        return job
    except (OSError, AttributeError, ctypes.ArgumentError):  # the host runs all the same, only without the job
        return None
