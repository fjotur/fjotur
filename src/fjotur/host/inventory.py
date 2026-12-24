"""What a machine has to compute with, and which engines can use it.

Taking stock is asked of the system in a different way on each platform
(``sysctl`` and ``system_profiler`` on macOS, CIM queries and ``nvidia-smi`` on
Windows, ``/proc`` and ``nvidia-smi`` on Linux), so each platform is one ``Prober``; which one runs is chosen where the
program starts. A prober only asks: it is handed the way to run a command, so
nothing here runs a system tool by itself and tests hand it canned answers.

What an engine can do on this machine is asked of the engine: for the
whole-number engine, ``engines.whole.here`` (which instructions its compiler
names, which ways of products its library takes, what a card offers). Nothing
here detects a processor's instructions a second way: the machine's own facts
(its processor's name, cores, memory, cards' drivers) are asked here, what the
engine will do is asked of it. Every "cannot" carries the reason.
"""

from __future__ import annotations

import dataclasses
import json
import platform
import re
import shutil
import subprocess
import time
from typing import Callable, Protocol

Run = Callable[[list[str]], str]  # a command's words -> what it printed; raises OSError or CalledProcessError when it
# cannot, TimeoutExpired when it does not answer in time (a busy machine: system_profiler under launchd took minutes)


@dataclasses.dataclass(frozen=True)
class Processor:
    system: str  # Darwin | Windows | Linux
    arch: str  # arm64 | x86_64 ...
    model: str | None
    physical_cores: int | None
    logical_cores: int | None
    memory_bytes: int | None
    nodes: tuple[int, ...] = ()  # logical processors in each NUMA node, where there are several (sockets); else empty


@dataclasses.dataclass(frozen=True)
class Card:
    kind: str  # cuda | metal
    name: str | None
    memory_bytes: int | None  # None for metal: it shares the machine's memory
    free_bytes: int | None
    driver: str | None = None
    cuda: str | None = None
    compute_capability: str | None = None
    maker: str | None = None  # nvidia | amd: whose runtime reaches it (a ROCm PyTorch calls AMD's cards cuda too)


@dataclasses.dataclass(frozen=True)
class EngineCheck:
    engine: str
    usable: bool | None  # None: not known without building (see ``detail``)
    reason: str  # why not, or what it found
    detail: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Inventory:
    processor: Processor
    cards: tuple[Card, ...]
    disk_free_bytes: int | None
    engines: tuple[EngineCheck, ...]
    problems: tuple[str, ...]  # what could not be asked, and why
    # The parts whose answer is missing or partial because asking failed or took too long ("processor", "cards",
    # "engine:<name>"): a host that kept a whole stock from before starts from that instead.
    incomplete: tuple[str, ...] = ()
    took_s: dict = dataclasses.field(default_factory=dict)  # how long each part took to ask, so a slow one is seen

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1, ensure_ascii=False)


class Prober(Protocol):
    def processor(self) -> Processor: ...
    def cards(self) -> list[Card]: ...


def _int(text):
    try:
        return int(str(text).strip())
    except (TypeError, ValueError):
        return None


class MacProber:
    """macOS: ``sysctl`` for the processor and memory, ``system_profiler`` for the graphics chip."""

    def __init__(self, run: Run, arch: str):
        self.run, self.arch = run, arch

    def _sysctl(self, name):
        try:
            return self.run(["/usr/sbin/sysctl", "-n", name]).strip()  # by its full path: a service's PATH may not have /usr/sbin
        except (OSError, subprocess.SubprocessError):  # the field is then missing, and take_stock says so
            return None

    def processor(self) -> Processor:
        return Processor("Darwin", self.arch, self._sysctl("machdep.cpu.brand_string"), _int(self._sysctl("hw.physicalcpu")),
                         _int(self._sysctl("hw.logicalcpu")), _int(self._sysctl("hw.memsize")))

    def cards(self) -> list[Card]:
        """The graphics chip. A system_profiler that does not answer in time is not "no chip": that is raised."""
        try:
            shown = json.loads(self.run(["/usr/sbin/system_profiler", "-json", "SPDisplaysDataType"]))
        except (OSError, subprocess.CalledProcessError, ValueError):
            return []
        found = []
        for chip in shown.get("SPDisplaysDataType", []):
            metal = str(chip.get("spdisplays_mtlgpufamilysupport", "")) or str(chip.get("spdisplays_metal", ""))
            if metal:
                found.append(Card("metal", chip.get("sppci_model") or chip.get("_name"), None, None))
        return found


def nvidia_cards(run: Run) -> list[Card]:
    """NVIDIA cards as ``nvidia-smi`` sees them (no administrator rights needed); none where it is not there. One
    that does not answer in time is not "no card": that is raised."""
    try:
        listed = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                      "--format=csv,noheader,nounits"])
        header = run(["nvidia-smi"])
    except (OSError, subprocess.CalledProcessError):
        return []
    cuda = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", header)  # newer drivers print "CUDA UMD Version"
    found = []
    for line in listed.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        name, total, free, driver, capability = parts[:5]
        mib = 1024 * 1024
        found.append(Card("cuda", name, _int(total) * mib if _int(total) is not None else None,
                          _int(free) * mib if _int(free) is not None else None, driver, cuda.group(1) if cuda else None, capability,
                          "nvidia"))
    return found


AMD = "0x1002"  # AMD's PCI vendor number


def amd_cards(run: Run, read: Callable[[str], str], listdir: Callable[[str], list[str]], drm: str = "/sys/class/drm") -> list[Card]:
    """AMD cards as the amdgpu driver shows them under ``/sys/class/drm`` (no administrator rights, no ROCm
    needed): their memory from ``mem_info_vram_*``; their name from the table of AMD's own driver (``amdgpu.ids``,
    by PCI number and revision, which tells a 9060 XT from a 9060), else from ``lspci``, else the PCI number.
    The processor's own graphics is left out: its memory is the processor's. The driver shows ``board_info`` on
    every card but those (``amdgpu_board_attrs_is_visible``), and the maker of the memory chips only where there are
    some; a card with neither is the processor's (a kernel too old for ``board_info`` still shows a card's chips)."""
    try:
        names = sorted(n for n in listdir(drm) if re.fullmatch(r"card\d+", n))
    except OSError:
        return []
    found = []
    for name in names:
        device = f"{drm}/{name}/device"

        def field(leaf):
            try:
                return read(f"{device}/{leaf}").strip()
            except OSError:
                return None

        if field("vendor") != AMD or (field("board_info") is None and field("mem_info_vram_vendor") is None):
            continue
        total, used = _int(field("mem_info_vram_total")), _int(field("mem_info_vram_used"))
        if total is None:  # (not a card amdgpu computes on)
            continue
        named = _ids_name(read, field("device"), field("revision")) or _pci_name(run, read, device)
        found.append(Card("cuda", named or f"AMD card {field('device')}", total,
                          total - used if used is not None else None, field("driver/module/version"), maker="amd"))
    return found


# Where AMD's driver packages keep their table of cards' names (ROCm's first: the system's may be older than the card)
AMD_IDS = ("/opt/amdgpu/share/libdrm/amdgpu.ids", "/usr/share/libdrm/amdgpu.ids")


def _ids_name(read: Callable[[str], str], device: str | None, revision: str | None) -> str | None:
    """The card's name in AMD's own table (lines ``7590,\tC0,\tAMD Radeon RX 9060 XT``), by PCI number and revision."""
    if not device or not revision:
        return None
    key = (device.lower().removeprefix("0x"), revision.lower().removeprefix("0x"))
    for path in AMD_IDS:
        try:
            table = read(path)
        except OSError:
            continue
        for line in table.splitlines():
            parts = [part.strip() for part in line.split(",", 2)]
            if len(parts) == 3 and (parts[0].lower(), parts[1].lower()) == key:
                return parts[2]
    return None


def _pci_name(run: Run, read: Callable[[str], str], device: str) -> str | None:
    """The card's model as ``lspci`` names it from its PCI numbers (``Navi 44 [Radeon RX 9060 XT]``)."""
    try:
        slot = read(f"{device}/uevent")
        address = re.search(r"^PCI_SLOT_NAME=(\S+)", slot, re.M)
        if not address:
            return None
        fields = re.findall(r'"([^"]*)"', run(["lspci", "-mm", "-s", address.group(1)]))
    except (OSError, subprocess.CalledProcessError):
        return None
    if len(fields) < 3:
        return None
    model = re.search(r"\[([^\]]+)\]", fields[2])  # the marketing name, where the PCI table gives one
    if model:
        return f"AMD {model.group(1)}"
    return None if re.fullmatch(r"Device [0-9a-fA-F]{4}", fields[2]) else fields[2]  # (a table too old for the card)


class WindowsProber:
    """Windows: CIM queries through PowerShell for the processor and memory, ``nvidia-smi`` for cards."""

    def __init__(self, run: Run, arch: str, nodes=None):
        self.run, self.arch, self._nodes = run, arch, nodes

    def _cim(self, query):
        try:
            return json.loads(self.run(["powershell", "-NoProfile", "-Command", f"{query} | ConvertTo-Json -Compress"]))
        except (OSError, subprocess.SubprocessError, ValueError):  # the fields are then missing, and take_stock says so
            return None

    def processor(self) -> Processor:
        cpu = self._cim("Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors")
        if isinstance(cpu, list):  # one entry a socket
            cpu = {"Name": cpu[0].get("Name"), "NumberOfCores": sum(c.get("NumberOfCores") or 0 for c in cpu),
                   "NumberOfLogicalProcessors": sum(c.get("NumberOfLogicalProcessors") or 0 for c in cpu)}
        system = self._cim("Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory")
        cpu = cpu or {}
        nodes = ()
        try:
            from .numa import WindowsNodes

            nodes = (self._nodes or WindowsNodes()).counts()
        except (OSError, AttributeError, ValueError):  # a Windows without CPU sets (before 10) is taken as one node
            nodes = ()
        return Processor("Windows", self.arch, (cpu.get("Name") or "").strip() or None, _int(cpu.get("NumberOfCores")),
                         _int(cpu.get("NumberOfLogicalProcessors")), _int((system or {}).get("TotalPhysicalMemory")), tuple(nodes))

    def cards(self) -> list[Card]:
        return nvidia_cards(self.run)


def read_text(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as found:
        return found.read()


class LinuxProber:
    """Linux: ``/proc`` for the processor and memory; ``nvidia-smi`` for NVIDIA's cards, ``/sys/class/drm`` for AMD's.

    The logical processors are those this process may run on (``sched_getaffinity``): a container or a ``taskset``
    gives fewer than the machine has, and those are the ones lent. So with the time a container or a service may use of
    them and the memory it may have (``limits``): no more than those is this machine's to lend."""

    def __init__(self, run: Run, arch: str, read: Callable[[str], str] = read_text, allowed: Callable[[], set[int]] | None = None,
                 nodes=None, listdir: Callable[[str], list[str]] | None = None, limits=None):
        import os

        from .limits import CgroupLimits

        self.run, self.arch, self.read, self._nodes, self.listdir = run, arch, read, nodes, listdir or os.listdir
        self.allowed = allowed or (lambda: os.sched_getaffinity(0))
        self.limits = limits or CgroupLimits()

    def _file(self, path: str) -> str | None:
        try:
            return self.read(path)
        except OSError:  # the field is then missing, and take_stock says so
            return None

    def processor(self) -> Processor:
        from .limits import whole_processors

        info = self._file("/proc/cpuinfo") or ""
        model = next((line.split(":", 1)[1].strip() for line in info.splitlines()
                      if line.split(":", 1)[0].strip() in ("model name", "Model") and ":" in line), None)
        cores = physical_cores(info)
        allowed = self.allowed()
        memory = re.search(r"^MemTotal:\s+(\d+)\s+kB", self._file("/proc/meminfo") or "", re.M)
        total, limit = int(memory.group(1)) * 1024 if memory else None, self.limits.memory()
        try:
            from .numa import LinuxNodes

            nodes = (self._nodes or LinuxNodes()).counts()
        except (OSError, ValueError):
            nodes = ()
        return Processor("Linux", self.arch, model or None, cores,
                         whole_processors(len(allowed), self.limits.processors()) if allowed else None,
                         total if total is None or limit is None else min(total, limit.limit_bytes), tuple(nodes))

    def cards(self) -> list[Card]:
        return nvidia_cards(self.run) + amd_cards(self.run, self.read, self.listdir)


def physical_cores(cpuinfo: str) -> int | None:
    """Cores, from ``/proc/cpuinfo``: one for each socket and core id. None where it does not say them (most Arm
    kernels), rather than taking logical processors for cores."""
    seen, socket, core = set(), None, None
    for line in [*cpuinfo.splitlines(), ""]:
        key, _, value = line.partition(":")
        key = key.strip()
        if key == "physical id":
            socket = value.strip()
        elif key == "core id":
            core = value.strip()
        elif not line.strip():  # the end of one logical processor's lines
            if core is not None:
                seen.add((socket, core))
            socket, core = None, None
    return len(seen) or None


def prober_for(system: str, run: Run, arch: str) -> Prober:
    """The prober of a platform. One that has none is said, not guessed at."""
    probers = {"Darwin": MacProber, "Windows": WindowsProber, "Linux": LinuxProber}
    if system not in probers:
        raise NotImplementedError(f"taking stock is not written for {system} yet (only macOS, Windows and Linux)")
    return probers[system](run, arch)


# --- engines ---------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Looks:
    """How engine checks look at this Python environment: handed in, so a test can say what is installed."""
    find_spec: Callable[[str], object]  # importlib.util.find_spec
    import_module: Callable[[str], object]  # importlib.import_module


def check_mlx(processor: Processor, looks: Looks) -> EngineCheck:
    if processor.system != "Darwin" or processor.arch != "arm64":
        return EngineCheck("mlx", False, "MLX runs on Apple silicon only")
    if looks.find_spec("mlx") is None:
        return EngineCheck("mlx", False, "the mlx package is not installed in this environment (uv sync --group mlx)")
    try:
        mx = looks.import_module("mlx.core")
        if not mx.metal.is_available():
            return EngineCheck("mlx", False, "mlx is installed but Metal is not available")
    except Exception as error:  # noqa: BLE001 - any failure to load is the reason
        return EngineCheck("mlx", False, f"mlx is installed but did not load: {error}")
    return EngineCheck("mlx", True, "Metal is available")


def _torch(looks: Looks):
    if looks.find_spec("torch") is None:
        return None, "the torch package is not installed in this environment (uv sync --group torch)"
    try:
        return looks.import_module("torch"), ""
    except Exception as error:  # noqa: BLE001
        return None, f"torch is installed but did not load: {error}"


def check_torch(torch, why: str) -> list[EngineCheck]:
    if torch is None:
        return [EngineCheck("torch-cuda", False, why), EngineCheck("torch-mps", False, why), EngineCheck("torch-cpu", False, why)]
    version = {"torch": str(getattr(torch, "__version__", "?"))}
    cuda = torch.cuda.is_available()
    mps = bool(getattr(getattr(torch, "backends", None), "mps", None) and torch.backends.mps.is_available())
    return [
        EngineCheck("torch-cuda", cuda, "a CUDA card is available" if cuda else
                    f"torch {version['torch']} sees no CUDA card (a build without CUDA, or no NVIDIA card)",
                    {**version, "cuda": getattr(torch.version, "cuda", None)}),
        EngineCheck("torch-mps", mps, "Metal is available to torch" if mps else "torch sees no Metal device", version),
        EngineCheck("torch-cpu", True, "torch computes on the processor", version),
    ]


def _here(looks: Looks):
    if looks.find_spec("numpy") is None:
        return None, "numpy is not installed in this environment (uv sync --group torch)"
    return looks.import_module("fjotur.engines.whole.here"), ""


def check_whole_processor(looks: Looks, build: bool) -> EngineCheck:
    """The whole-number engine on the processor, as the engine says: usable when one of its ways is, unknown when
    the ways are known only once built (asked without ``build``), and otherwise not, with the engine's reason."""
    here, why = _here(looks)
    if here is None:
        return EngineCheck("whole-cpu", False, why)
    said = here.processor(build=build)
    usable = [way["usable"] for way in said["ways"]]
    if said.get("features_why_not"):
        return EngineCheck("whole-cpu", False, said["features_why_not"], said)
    if True in usable:
        return EngineCheck("whole-cpu", True, "ways it takes: " + ", ".join(w["name"] for w in said["ways"] if w["usable"]), said)
    if None in usable:
        return EngineCheck("whole-cpu", None, next(w["why_not"] for w in said["ways"] if w["usable"] is None), said)
    return EngineCheck("whole-cpu", False, "; ".join(filter(None, (w["why_not"] for w in said["ways"]))) or "no way usable", said)


def check_whole_card(looks: Looks) -> EngineCheck:
    """The whole-number engine on a card, as the engine says. Asking opens the card (a few hundred MiB held until
    the process ends): a resident host asks from a short-lived process (this module's command line is one)."""
    here, why = _here(looks)
    if here is None:
        return EngineCheck("whole-card", False, why)
    said = here.cards(memory=True)
    if not said.get("cards"):
        return EngineCheck("whole-card", False, said.get("why_not") or "no card the engine can use", said)
    slow = [c["name"] for c in said["cards"] if not c["byte_product"]["usable"]]
    if slow:
        return EngineCheck("whole-card", True, "usable, but on " + ", ".join(slow) + " the card's library for products of bytes "
                           "cannot be reached: those products go by floating point (the same sums, more slowly)", said)
    return EngineCheck("whole-card", True, "usable, with the card's library for products of bytes", said)


def _engine_checks(processor: Processor, looks: Looks, build: bool):
    """Each engine's check by name, as a way to ask it: each is asked on its own, so one that fails does not take the
    others with it."""
    torch_checks = {}

    def torch_check(name):
        if not torch_checks:
            torch_checks.update({c.engine: c for c in check_torch(*_torch(looks))})
        return torch_checks[name]

    return [("mlx", lambda: check_mlx(processor, looks)),
            *[(name, lambda name=name: torch_check(name)) for name in ("torch-cuda", "torch-mps", "torch-cpu")],
            ("whole-cpu", lambda: check_whole_processor(looks, build)), ("whole-card", lambda: check_whole_card(looks))]


def engines(processor: Processor, looks: Looks, build: bool = False) -> list[EngineCheck]:
    return [ask() for _, ask in _engine_checks(processor, looks, build)]


def take_stock(prober: Prober, looks: Looks, disk_path: str, build: bool = False,
               clock: Callable[[], float] = time.monotonic) -> Inventory:
    """What the machine has, each part asked on its own and timed: a part that fails or does not answer in time is
    said (``problems``, ``incomplete``) and the others are still asked."""
    problems, incomplete, took = [], [], {}

    def timed(part, ask):
        start = clock()
        try:
            return ask(), None
        except Exception as error:  # noqa: BLE001 - whatever stopped this part is its reason; the rest go on
            return None, error
        finally:
            took[part] = round(clock() - start, 3)

    processor, error = timed("processor", prober.processor)
    if processor is None:
        processor = Processor(platform.system(), platform.machine().lower(), None, None, None, None)
        problems.append(f"the processor could not be asked of the system: {error}")
    missing = [f for f in ("model", "physical_cores", "logical_cores", "memory_bytes") if getattr(processor, f) is None]
    problems += [f"the processor's {field} could not be asked of the system" for field in missing if error is None]
    if missing:
        incomplete.append("processor")
    cards, error = timed("cards", prober.cards)
    if error is not None:
        problems.append(f"the cards could not be asked of the system: {error}")
        incomplete.append("cards")
    disk = None
    try:
        disk = shutil.disk_usage(disk_path).free
    except OSError as error:
        problems.append(f"free disk space at {disk_path} could not be read: {error}")
    checks = []
    for name, ask in _engine_checks(processor, looks, build):
        check, error = timed(f"engine:{name}", ask)
        if error is not None:
            check = EngineCheck(name, False, f"checking it failed: {error}")
            incomplete.append(f"engine:{name}")
        checks.append(check)
    return Inventory(processor, tuple(cards or ()), disk, tuple(checks), tuple(problems), tuple(incomplete), took)


def system_run(words: list[str]) -> str:
    """Run a system tool and give what it printed (the one place a command is really run)."""
    from ..install_release import whole_path

    return subprocess.run(whole_path(words), capture_output=True, text=True, errors="replace", check=True, timeout=60).stdout


def main(argv=None):
    import argparse
    import importlib
    import importlib.util
    import pathlib

    parser = argparse.ArgumentParser(description="What this machine has to compute with, and which engines can use it.")
    parser.add_argument("--build", action="store_true", help="also build the whole-number engine's C side to see which ways this processor takes")
    # This command opens the card to ask what it offers (see check_whole_card): run it as a process of its own.
    parser.add_argument("--disk", default=str(pathlib.Path.home()), help="where to read free disk space")
    args = parser.parse_args(argv)
    arch = platform.machine().lower().replace("amd64", "x86_64").replace("aarch64", "arm64")
    prober = prober_for(platform.system(), system_run, arch)
    looks = Looks(importlib.util.find_spec, importlib.import_module)
    print(take_stock(prober, looks, args.disk, args.build).to_json())


if __name__ == "__main__":
    main()
