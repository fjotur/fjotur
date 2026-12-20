"""Every module of the program loads where ``os`` has none of what only POSIX systems give: the host, the tray and the
device run on Windows, and one name looked up as a module loads (``os.getuid`` in a default argument) stopped the
host there before it wrote a line. Run in a process of its own, so that nothing already loaded here hides it."""

import pathlib
import subprocess
import sys

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"

# What Windows' ``os`` lacks of what macOS and Linux give, among what a program like this would reach for.
POSIX_ONLY = ("getuid", "geteuid", "getgid", "getegid", "getpgid", "getpgrp", "getppid", "getsid", "setsid", "setpgid",
              "fork", "forkpty", "killpg", "uname", "getloadavg", "sysconf", "pathconf", "statvfs", "fchown", "lchown",
              "chown", "chroot", "mkfifo", "nice", "sync", "getgroups", "initgroups", "setuid", "setgid", "wait3", "wait4",
              "WNOHANG", "sched_getaffinity", "posix_spawn", "openpty", "ttyname", "major", "minor", "O_NOCTTY", "O_NONBLOCK")

LOADER = """
import os, pkgutil, importlib, sys, traceback
# The standard library is loaded first: on Windows it is its own, which reads none of these; here some of it does.
for module in sorted(sys.stdlib_module_names - {"antigravity", "this", "idlelib", "tkinter", "turtle", "turtledemo"}):
    try:
        importlib.import_module(module)
    except BaseException:
        pass
# So are the libraries the engines use, where they are here: theirs for Windows are other builds (numpy asks Linux for its name).
for module in ("numpy", "torch", "safetensors", "transformers"):
    try:
        importlib.import_module(module)
    except ImportError:
        pass
for name in sys.argv[1].split(","):
    if hasattr(os, name):
        delattr(os, name)
import fjotur
failed = []
for info in pkgutil.walk_packages(fjotur.__path__, "fjotur."):
    try:
        importlib.import_module(info.name)
    except ModuleNotFoundError as error:  # a library this machine has not got (a card's, another platform's): not ours to see
        if not (error.name or "").startswith("fjotur"):
            continue
        failed.append(f"{info.name}: {error!r}")
    except AttributeError as error:
        if "module 'os'" in str(error):
            failed.append(f"{info.name}: {traceback.format_exc(limit=-3)}")
    except BaseException:  # anything else is another test's to find, on this platform
        continue
print("\\n".join(failed))
sys.exit(1 if failed else 0)
"""


def test_every_module_loads_without_what_only_posix_systems_give():
    done = subprocess.run([sys.executable, "-c", LOADER, ",".join(POSIX_ONLY)], capture_output=True, text=True,
                          cwd=SRC, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr[-3000:]
