"""The runner's tools on a real machine: processes, fetching, copies, environments, memory, letters. What is the same
on every POSIX system is ``PosixTools``; how a system is asked about itself (its platform, processor, free memory)
and how it copies cheaply is one subclass a system: macOS and Linux (where a PC's WSL runs the program unit).

The system's own programs are named by their full paths: a service is started with a short PATH (brunna's has no
/usr/sbin), and which program runs must not depend on it. uv and brunna are found on the PATH the host is given."""

from __future__ import annotations

import json
import os
import pathlib
import platform as platform_module
import shutil
import signal
import subprocess
import time
import urllib.request
from collections.abc import Mapping

# What building an environment is given of this process's own variables: where things are, how the network is reached, and
# what uv and a compiler are told. Building runs programs of whoever handed the job in (a project's build backend), as the
# job's command itself does (``execute``'s ``_variables``), and what the host gives the job service is not for them.
FOR_BUILDS = frozenset("""PATH HOME USER LOGNAME SHELL TMPDIR LANG LANGUAGE TZ XDG_CACHE_HOME XDG_CONFIG_HOME XDG_DATA_HOME
    HTTP_PROXY HTTPS_PROXY ALL_PROXY NO_PROXY http_proxy https_proxy all_proxy no_proxy SSL_CERT_FILE SSL_CERT_DIR SSL_CLIENT_CERT
    CC CXX CPP AR LD CFLAGS CXXFLAGS CPPFLAGS LDFLAGS PKG_CONFIG_PATH SDKROOT DEVELOPER_DIR MACOSX_DEPLOYMENT_TARGET CUDA_HOME""".split())


def for_builds(environ: Mapping[str, str]) -> dict[str, str]:
    return {name: value for name, value in environ.items() if name in FOR_BUILDS or name.startswith(("UV_", "LC_"))}


from ..only_the_owners import opened


from ..only_the_owners import opened


def _say(words: list[str], **kw) -> str:
    done = subprocess.run(words, capture_output=True, text=True, **kw)
    if done.returncode:
        raise RuntimeError(f"{' '.join(words[:3])} failed ({done.returncode}): {(done.stderr or done.stdout).strip()[-2000:]}")
    return done.stdout


class PosixTools:
    def __init__(self, machine: str, uv: str = "uv", notify_with: str = "brunna", environ: Mapping[str, str] = os.environ):
        self.machine, self.uv, self.notify_with, self._environ = machine, uv, notify_with, environ

    def _build(self, words: list[str], also: Mapping[str, str] | None = None, **kw) -> str:
        """Run uv, or a Python of an environment it made: what the job's owner wrote may run in either (``FOR_BUILDS``)."""
        return _say(words, env={**for_builds(self._environ), **(also or {})}, **kw)

    system = ""  # macos | linux

    def busiest(self, by: str, most: int = 3) -> list[str]:
        """The programs using the most CPU or memory now, as ``ps`` says: name, pid, and how much."""
        done = subprocess.run(["/bin/ps", "-axo", "pid=,pcpu=,rss=,comm="], capture_output=True, text=True, timeout=10)
        rows = []
        for line in done.stdout.splitlines():
            parts = line.split(None, 3)
            if len(parts) == 4 and int(parts[0]) != os.getpid():
                rows.append((int(parts[0]), float(parts[1]), int(parts[2]) / 2**20, os.path.basename(parts[3])))
        rows.sort(key=lambda r: r[1] if by == "cpu" else r[2], reverse=True)
        return [f"{name} (pid {pid}, {cpu:.0f}% CPU, {gib:.1f} GiB)" for pid, cpu, gib, name in rows[:most]]

    def load(self) -> tuple[float, float, int] | None:
        """Asked of the system itself, not of a program a service's PATH may not reach."""
        one, five, _ = os.getloadavg()
        return one, five, os.cpu_count() or 1

    def platform(self) -> str:
        arch = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x86_64", "AMD64": "x86_64"}.get(platform_module.machine(), platform_module.machine())
        return f"{self.system}-{arch}"

    def free_disk_gib(self, where: pathlib.Path) -> float:
        return shutil.disk_usage(where).free / 2**30

    def fetch(self, url: str, into: pathlib.Path) -> None:
        with urllib.request.urlopen(url, timeout=60) as answer, open(into, "wb") as f:
            shutil.copyfileobj(answer, f, 1 << 20)

    def build_environment(self, python: str, folder: pathlib.Path) -> pathlib.Path:
        self._build([self.uv, "sync", "--frozen", "--no-install-project", "--python", python], {"UV_PROJECT_ENVIRONMENT": str(folder / ".venv")},
                    cwd=folder)
        return folder / ".venv" / "bin"

    def build_project(self, shared: pathlib.Path, project: pathlib.Path, folder: pathlib.Path) -> pathlib.Path:
        """A thin environment that sees ``shared``'s packages (a .pth), the project at ``project`` installed in it
        without its dependencies: those are the shared environment's, from the lock."""
        where = "import sysconfig; print(sysconfig.get_paths()['purelib'])"
        self._build([self.uv, "venv", "--quiet", "--python", str(shared / "python"), str(folder / ".venv")])
        thin = folder / ".venv" / "bin" / "python"
        shared_site = self._build([str(shared / "python"), "-c", where]).strip()
        pathlib.Path(self._build([str(thin), "-c", where]).strip(), "_fjotur_shared.pth").write_text(shared_site + "\n")
        self._build([self.uv, "pip", "install", "--quiet", "--no-deps", "--python", str(thin), str(project)])
        return folder / ".venv" / "bin"

    def packages(self, bin_folder: pathlib.Path) -> dict:
        python = str(bin_folder / "python")
        version = self._build([python, "-c", "import sys; print(sys.version.split()[0])"]).strip()
        listed = json.loads(self._build([self.uv, "pip", "list", "--format", "json", "--python", python]))
        return {"python_version": version, "packages": {p["name"]: p["version"] for p in listed}}

    def start(self, argv, cwd, env, log):
        with open(log, "ab", opener=opened) as out:  # the child keeps its own copy of the descriptor
            return subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                    start_new_session=True)

    def end(self, process, grace_s: float = 4.0) -> None:
        """Ask the whole group to stop (SIGTERM), and end it (SIGKILL) if it has not within ``grace_s``."""
        self.end_group(process.pid, reap=process.poll, grace_s=grace_s)

    def finished(self, process) -> tuple[int | None, float | None]:
        """Its exit code once it has ended (None while it runs), and the most memory it held, as the system kept it
        for the process and the children it waited for (a short command is over before it is ever measured). Linux
        keeps the figure through the start of a program, so there it is never less than this runner itself held."""
        if process.returncode is not None:
            return process.returncode, None
        pid, status, usage = os.wait4(process.pid, os.WNOHANG)
        if pid == 0:
            return None, None
        process.returncode = os.waitstatus_to_exitcode(status)  # waited for here: the Popen must not wait for it again
        return process.returncode, usage.ru_maxrss / (2**30 if self.system == "macos" else 2**20)  # bytes; kilobytes on Linux

    def end_group(self, pgid: int, reap=lambda: None, grace_s: float = 4.0) -> None:
        for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 2.0)):
            try:
                os.killpg(pgid, sig)
            except (ProcessLookupError, PermissionError):  # gone; macOS says "not permitted" of a group of the dead
                return
            for _ in range(int(wait / 0.1)):
                reap()  # a child of ours is gone only once waited for
                try:
                    os.killpg(pgid, 0)
                except (ProcessLookupError, PermissionError):
                    return
                time.sleep(0.1)

    def started_at(self, pid: int) -> str | None:
        done = subprocess.run(["/bin/ps", "-o", "lstart=", "-p", str(pid)], capture_output=True, text=True)
        return done.stdout.strip() or None

    def memory_gib(self, process) -> float:
        rows = _say(["/bin/ps", "-A", "-o", "pgid=,rss="])
        return sum(int(rss) for pgid, rss in (r.split() for r in rows.splitlines() if r.strip()) if int(pgid) == process.pid) / 2**20

    def group(self, pgid: int) -> list[int]:
        """The processes of a group now."""
        rows = _say(["/bin/ps", "-A", "-o", "pgid=,pid="])
        return [int(pid) for group, pid in (r.split() for r in rows.splitlines() if r.strip()) if int(group) == pgid]

    def notify(self, caller: str, kind: str, text: str) -> None:
        # Named: the runner runs in the runtime folder, which brunna does not take for this project's.
        from .callers import BRUNNA_PROJECT

        _say([self.notify_with, "send", "--from", BRUNNA_PROJECT, "--to", caller, "--type", kind, "--text", text])


class MacTools(PosixTools):
    system = "macos"

    def memory_gib(self, process) -> float:
        """What the command's processes hold, as macOS counts it against the machine (``phys_footprint``, the memory
        Activity Monitor shows): the pages it has compressed or put out to swap too. Resident pages leave those out, and
        on a Mac short of memory that is much of it: a command over what it was lent went on, counted far under."""
        return sum(footprint(pid) for pid in self.group(process.pid)) / 2**30

    def processor(self) -> str:
        return _say(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]).strip()

    def free_memory_gib(self) -> float:
        """Available as Activity Monitor counts it (``host.memory_now.MacMemory``): file cache counts as free. The
        system's own free share (``kern.memorystatus_level``) was used before; it did not move while 8 GiB was taken."""
        from ..host.memory_now import MacMemory

        return MacMemory().now().available_bytes / 2**30

    def place(self, source: pathlib.Path, into: pathlib.Path) -> None:
        """A copy-on-write clone where the file system can (APFS), else a copy: cheap for large inputs, and the command
        changing it never reaches the original."""
        if source.is_dir():
            done = subprocess.run(["/bin/cp", "-c", "-R", str(source), str(into)], capture_output=True)
            if done.returncode:
                shutil.copytree(source, into)
            return
        done = subprocess.run(["/bin/cp", "-c", str(source), str(into)], capture_output=True)
        if done.returncode:
            shutil.copyfile(source, into)


def footprint(pid: int) -> int:
    """A process's ``phys_footprint`` in bytes, from the kernel (``proc_pid_rusage``); 0 for one gone or not ours."""
    import ctypes

    global _proc
    if _proc is None:
        _proc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    info = _RusageV0()
    return info.ri_phys_footprint if _proc.proc_pid_rusage(pid, 0, ctypes.byref(info)) == 0 else 0  # 0: RUSAGE_INFO_V0


def _rusage_v0():
    import ctypes

    u64 = ctypes.c_uint64

    class RusageV0(ctypes.Structure):  # <sys/resource.h> rusage_info_v0
        _fields_ = [("ri_uuid", ctypes.c_uint8 * 16), ("ri_user_time", u64), ("ri_system_time", u64),
                    ("ri_pkg_idle_wkups", u64), ("ri_interrupt_wkups", u64), ("ri_pageins", u64),
                    ("ri_wired_size", u64), ("ri_resident_size", u64), ("ri_phys_footprint", u64),
                    ("ri_proc_start_abstime", u64), ("ri_proc_exit_abstime", u64)]
    return RusageV0


_proc = None
_RusageV0 = _rusage_v0()


class LinuxTools(PosixTools):
    system = "linux"

    def processor(self) -> str:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
        return platform_module.processor()

    def free_memory_gib(self) -> float:
        """Available as the kernel counts it, and no more than a container's or a service's limit leaves."""
        from ..host.memory_now import LinuxMemory

        return LinuxMemory().now().room(0) / 2**30

    def place(self, source: pathlib.Path, into: pathlib.Path) -> None:
        """A copy-on-write clone where the file system can, else a copy."""
        done = subprocess.run(["/bin/cp", "--reflink=auto", "-R", str(source), str(into)], capture_output=True)
        if done.returncode:
            (shutil.copytree if source.is_dir() else shutil.copyfile)(source, into)


def tools_here(machine: str, uv: str = "uv", notify_with: str = "brunna") -> PosixTools:
    """This system's tools."""
    import sys

    kinds = {"darwin": MacTools, "linux": LinuxTools}
    if sys.platform not in kinds:
        raise SystemExit(f"command jobs run on macOS and Linux (WSL on Windows) so far, not {sys.platform}")
    return kinds[sys.platform](machine, uv=uv, notify_with=notify_with)

