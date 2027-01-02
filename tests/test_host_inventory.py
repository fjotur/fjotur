import json
import subprocess
import types

import pytest

from fjotur.host import inventory as inv


def canned(answers):
    """A ``run`` that answers from a table keyed by the command's words; anything else is a tool not found."""

    def run(words):
        key = " ".join(words)
        for start, answer in answers.items():
            if key.startswith(start):
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise FileNotFoundError(words[0])

    return run


MAC = {
    "/usr/sbin/sysctl -n machdep.cpu.brand_string": "Apple M4 Pro\n",
    "/usr/sbin/sysctl -n hw.physicalcpu": "14\n",
    "/usr/sbin/sysctl -n hw.logicalcpu": "14\n",
    "/usr/sbin/sysctl -n hw.memsize": str(64 * 2**30) + "\n",
    "/usr/sbin/system_profiler -json SPDisplaysDataType": json.dumps({"SPDisplaysDataType": [
        {"_name": "Apple M4 Pro", "sppci_model": "Apple M4 Pro", "spdisplays_mtlgpufamilysupport": "spdisplays_metal3"}]}),
}

SMI_LIST = "NVIDIA GeForce RTX 4070 Ti, 12282, 11058, 576.88, 8.9\n"
SMI_HEADER = "| NVIDIA-SMI 576.88   Driver Version: 576.88   CUDA Version: 12.9 |\n"


def test_mac_processor_and_chip():
    prober = inv.MacProber(canned(MAC), "arm64")
    cpu = prober.processor()
    assert (cpu.model, cpu.physical_cores, cpu.logical_cores, cpu.memory_bytes) == ("Apple M4 Pro", 14, 14, 64 * 2**30)
    assert prober.cards() == [inv.Card("metal", "Apple M4 Pro", None, None)]


def test_windows_processor_memory_and_card():
    answers = {
        "powershell -NoProfile -Command Get-CimInstance Win32_Processor": json.dumps(
            {"Name": "12th Gen Intel(R) Core(TM) i7-12700K  ", "NumberOfCores": 12, "NumberOfLogicalProcessors": 20}),
        "powershell -NoProfile -Command Get-CimInstance Win32_ComputerSystem": json.dumps({"TotalPhysicalMemory": 68_400_000_000}),
        "nvidia-smi --query-gpu": SMI_LIST,
        "nvidia-smi": SMI_HEADER,
    }
    prober = inv.WindowsProber(canned(answers), "x86_64")
    cpu = prober.processor()
    assert (cpu.model, cpu.physical_cores, cpu.logical_cores, cpu.memory_bytes) == ("12th Gen Intel(R) Core(TM) i7-12700K", 12, 20, 68_400_000_000)
    (card,) = prober.cards()
    assert (card.kind, card.name, card.memory_bytes, card.free_bytes) == ("cuda", "NVIDIA GeForce RTX 4070 Ti", 12282 * 2**20, 11058 * 2**20)
    assert (card.driver, card.cuda, card.compute_capability) == ("576.88", "12.9", "8.9")


def test_newer_drivers_say_cuda_umd_version():
    header = "| NVIDIA-SMI 617.42      KMD Version: 617.42      CUDA UMD Version: 13.4     |\n"
    (card,) = inv.nvidia_cards(canned({"nvidia-smi --query-gpu": SMI_LIST, "nvidia-smi": header}))
    assert card.cuda == "13.4"


def test_no_nvidia_smi_is_no_cards():
    assert inv.nvidia_cards(canned({})) == []


def test_a_platform_without_a_prober_is_said():
    with pytest.raises(NotImplementedError, match="FreeBSD"):
        inv.prober_for("FreeBSD", canned({}), "amd64")


# Two sockets of two cores, each core two logical processors, as /proc/cpuinfo lists them (trimmed).
CPUINFO = "".join(f"processor\t: {n}\nmodel name\t: Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz\nphysical id\t: {n // 4}\n"
                  f"core id\t\t: {n % 2}\n\n" for n in range(8))
MEMINFO = "MemTotal:       16070000 kB\nMemFree:         1000000 kB\n"


class TwoNodes:
    def counts(self):
        return (4, 4)


def test_linux_takes_stock_from_proc_and_its_cards_from_nvidia_smi():
    files = {"/proc/cpuinfo": CPUINFO, "/proc/meminfo": MEMINFO}
    smi = {"nvidia-smi --query-gpu": "Tesla T4, 15360, 14930, 570.86.15, 7.5\n", "nvidia-smi": "| CUDA Version: 12.8 |\n"}
    prober = inv.prober_for("Linux", canned(smi), "x86_64")
    prober.read, prober.allowed, prober._nodes = files.__getitem__, lambda: {0, 1, 2, 3, 4, 5}, TwoNodes()
    prober.listdir = lambda path: []  # (no other cards)
    prober.limits = types.SimpleNamespace(memory=lambda: None, processors=lambda: None)  # (none here, whatever the tests are held to)
    cpu = prober.processor()
    assert cpu == inv.Processor("Linux", "x86_64", "Intel(R) Xeon(R) Platinum 8259CL CPU @ 2.50GHz", 4, 6,
                                16070000 * 1024, (4, 4))  # the logical processors this process may run on: 6 of 8
    [card] = prober.cards()
    assert card.kind == "cuda" and card.name == "Tesla T4" and card.memory_bytes == 15360 * 2**20 and card.cuda == "12.8"
    assert card.maker == "nvidia"


def sysfs(cards):
    """``read`` and ``listdir`` over a ``/sys/class/drm`` said by hand: {card name: {file: text}}."""
    files = {f"/sys/class/drm/{card}/device/{leaf}": text for card, leaves in cards.items() for leaf, text in leaves.items()}

    def read(path):
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    return read, lambda path: [*cards, "card1-DP-1", "renderD128", "version"]


RADEON = {"vendor": "0x1002\n", "device": "0x7590\n", "revision": "0xc0\n", "mem_info_vram_total": str(16 << 30),
          "mem_info_vram_used": str(1 << 30), "board_info": "type : cem\n", "mem_info_vram_vendor": "hynix\n",
          "uevent": "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:03:00.0\n", "driver/module/version": "6.14.4\n"}
# The processor's own graphics (a Ryzen 9000's, beside a 9060 XT on the test machine): no board, no memory chips of its own
RYZENS = {"vendor": "0x1002\n", "device": "0x13c0\n", "revision": "0xc6\n", "mem_info_vram_total": str(512 << 20),
          "mem_info_vram_used": str(44 << 20), "uevent": "DRIVER=amdgpu\nPCI_SLOT_NAME=0000:0e:00.0\n", "driver/module/version": "6.14.4\n"}
IDS = "# List of AMDGPU IDs\n1.0.0\n7590,\tC0,\tAMD Radeon RX 9060 XT\n7590,\tC7,\tAMD Radeon RX 9060\n"
LSPCI = '03:00.0 "VGA compatible controller" "Advanced Micro Devices, Inc. [AMD/ATI]" "Navi 44 [Radeon RX 9060 XT]" -rc0 "ASUSTeK" "Device 05c1"\n'


def test_amds_cards_are_found_by_their_driver_with_their_memory_and_name():
    read, listdir = sysfs({"card1": RADEON, "card0": {"vendor": "0x8086\n"}})
    [card] = inv.amd_cards(canned({"lspci -mm -s 0000:03:00.0": LSPCI}), read, listdir)
    assert card == inv.Card("cuda", "AMD Radeon RX 9060 XT", 16 << 30, 15 << 30, "6.14.4", maker="amd")
    [unnamed] = inv.amd_cards(canned({}), read, listdir)  # no lspci: the PCI number
    assert unnamed.name == "AMD card 0x7590"
    old_table = LSPCI.replace("Navi 44 [Radeon RX 9060 XT]", "Device 7590")  # (Ubuntu 24.04's PCI table, older than the card)
    [unnamed] = inv.amd_cards(canned({"lspci -mm -s 0000:03:00.0": old_table}), read, listdir)
    assert unnamed.name == "AMD card 0x7590"


def test_amds_own_table_names_a_card_by_its_revision_before_lspci_does():
    def with_ids(table_at):
        cards_read, listdir = sysfs({"card1": RADEON})
        return (lambda path: table_at[path] if path in table_at else cards_read(path)), listdir

    read, listdir = with_ids({"/opt/amdgpu/share/libdrm/amdgpu.ids": IDS})
    old_table = LSPCI.replace("Navi 44 [Radeon RX 9060 XT]", "Device 7590")
    [card] = inv.amd_cards(canned({"lspci -mm -s 0000:03:00.0": old_table}), read, listdir)
    assert card.name == "AMD Radeon RX 9060 XT"
    read, listdir = with_ids({"/usr/share/libdrm/amdgpu.ids": IDS.replace("C0,", "C1,")})  # the system's table lacks this revision
    assert inv.amd_cards(canned({"lspci -mm -s 0000:03:00.0": LSPCI}), read, listdir)[0].name == "AMD Radeon RX 9060 XT"  # (lspci's)
    cards_read, listdir = sysfs({"card1": {**RADEON, "revision": "0xc7\n"}})
    read = lambda path: IDS if path == "/usr/share/libdrm/amdgpu.ids" else cards_read(path)
    assert inv.amd_cards(canned({}), read, listdir)[0].name == "AMD Radeon RX 9060"


def test_the_processors_own_graphics_is_left_out_as_the_driver_shows_it():
    read, listdir = sysfs({"card0": RADEON, "card1": RYZENS})
    assert [card.name for card in inv.amd_cards(canned({}), read, listdir)] == ["AMD card 0x7590"]
    without_board = {leaf: text for leaf, text in RADEON.items() if leaf != "board_info"}  # (a kernel from before board_info)
    read, listdir = sysfs({"card0": without_board})
    assert len(inv.amd_cards(canned({}), read, listdir)) == 1


def test_no_drm_is_no_amd_cards_and_linux_lists_both_makers():
    def nowhere(path):
        raise FileNotFoundError(path)

    assert inv.amd_cards(canned({}), lambda path: "", nowhere) == []
    read, listdir = sysfs({"card1": RADEON})
    smi = {"nvidia-smi --query-gpu": "Tesla T4, 15360, 14930, 570.86.15, 7.5\n", "nvidia-smi": "| CUDA Version: 12.8 |\n"}
    prober = inv.LinuxProber(canned(smi), "x86_64", read=read, allowed=lambda: {0}, nodes=types.SimpleNamespace(counts=lambda: ()), listdir=listdir)
    assert [card.maker for card in prober.cards()] == ["nvidia", "amd"]


def test_linux_says_no_cores_where_its_kernel_does_not_list_them_and_nothing_where_proc_cannot_be_read():
    arm = "processor\t: 0\nBogoMIPS\t: 50.00\nCPU implementer\t: 0x41\n\nprocessor\t: 1\nBogoMIPS\t: 50.00\n\n"
    assert inv.physical_cores(arm) is None  # not the logical processors taken for cores

    def unreadable(path):
        raise PermissionError(path)

    prober = inv.LinuxProber(canned({}), "aarch64", read=unreadable, allowed=lambda: {0, 1}, nodes=types.SimpleNamespace(counts=lambda: ()),
                             listdir=lambda path: ["card0"])
    assert prober.processor() == inv.Processor("Linux", "aarch64", None, None, 2, None, ())
    assert prober.cards() == []


def looks(installed, modules=None):
    return inv.Looks(lambda name: object() if name in installed else None, lambda name: modules[name])


def fake_torch(cuda=False, mps=False):
    return types.SimpleNamespace(__version__="2.6", version=types.SimpleNamespace(cuda="12.6" if cuda else None),
                                 cuda=types.SimpleNamespace(is_available=lambda: cuda),
                                 backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps)))


MAC_CPU = inv.Processor("Darwin", "arm64", "Apple M4 Pro", 14, 14, 64 * 2**30)
PC_CPU = inv.Processor("Windows", "x86_64", "i7", 12, 20, 2**36)


def test_engines_not_installed_say_how_to_install():
    checks = {c.engine: c for c in inv.engines(MAC_CPU, looks(set()))}
    assert checks["mlx"].usable is False and "uv sync --group mlx" in checks["mlx"].reason
    assert checks["torch-cuda"].usable is False and "uv sync --group torch" in checks["torch-cuda"].reason
    assert checks["whole-cpu"].usable is False and "numpy" in checks["whole-cpu"].reason
    assert checks["whole-card"].usable is False


def test_mlx_only_on_apple_silicon():
    assert inv.check_mlx(PC_CPU, looks({"mlx"})).reason == "MLX runs on Apple silicon only"
    metal = types.SimpleNamespace(metal=types.SimpleNamespace(is_available=lambda: True))
    assert inv.check_mlx(MAC_CPU, looks({"mlx"}, {"mlx.core": metal})).usable is True


def test_torch_on_a_card_and_not():
    by = {c.engine: c for c in inv.check_torch(fake_torch(cuda=True), "")}
    assert by["torch-cuda"].usable and by["torch-cuda"].detail["cuda"] == "12.6"
    by = {c.engine: c for c in inv.check_torch(fake_torch(mps=True), "")}
    assert not by["torch-cuda"].usable and by["torch-mps"].usable and by["torch-cpu"].usable


HERE = "fjotur.engines.whole.here"


def fake_here(ways=None, features_why_not=None, cards=None):
    asked = []

    def processor(build=False):
        asked.append(build)
        return {"features_why_not": features_why_not,
                "ways": ways(build) if callable(ways) else (ways or [{"name": "own", "usable": True, "why_not": None}])}

    return types.SimpleNamespace(processor=processor, cards=lambda memory=True: cards or {"cards": [], "why_not": "no CUDA here"},
                                 asked=asked)


def test_whole_processor_goes_by_what_the_engine_says():
    unbuilt = lambda build: [{"name": "own", "usable": True, "why_not": None},  # noqa: E731
                             {"name": "sixteens, 8-bit", "usable": True if build else None, "why_not": None if build else "known once built"}]
    here = fake_here(unbuilt)
    check = inv.check_whole_processor(looks({"numpy"}, {HERE: here}), build=False)
    assert check.usable is True and here.asked == [False]  # building is the engine's to do, and only when asked
    assert "own" in check.reason and "sixteens" not in check.reason
    check = inv.check_whole_processor(looks({"numpy"}, {HERE: here}), build=True)
    assert "sixteens, 8-bit" in check.reason and check.detail["ways"][1]["usable"] is True


def test_whole_processor_with_the_compiler_failing_says_the_engines_reason():
    here = fake_here(features_why_not="the compiler would not say what this processor has")
    check = inv.check_whole_processor(looks({"numpy"}, {HERE: here}), build=True)
    # An engine that belongs here and could not be made, which `fjotur join` stops at: not one this machine has no use for.
    assert check.usable is None and check.reason == "the compiler would not say what this processor has"
    assert inv.check_whole_processor(looks({"numpy"}, {HERE: here}), build=False).usable is False
    from fjotur.host.plan import propose

    stock = {"processor": {"memory_bytes": 8 * 2**30}, "engines": [{"engine": "whole-cpu", "usable": None, "reason": check.reason}]}
    assert propose(stock) == ()  # and nothing is lent by it meanwhile


def test_whole_card_with_and_without_the_byte_library():
    for usable, slow in ((True, False), (False, True)):
        said = {"cards": [{"name": "RTX", "byte_product": {"usable": usable, "why_not": None}}], "why_not": None}
        check = inv.check_whole_card(looks({"numpy"}, {HERE: fake_here(cards=said)}))
        assert check.usable is True and ("floating point" in check.reason) is slow
    check = inv.check_whole_card(looks({"numpy"}, {HERE: fake_here()}))
    assert check.usable is False and check.reason == "no CUDA here"


def test_take_stock_names_what_could_not_be_asked(tmp_path):
    prober = inv.MacProber(canned({k: v for k, v in MAC.items() if "brand_string" not in k}), "arm64")
    stock = inv.take_stock(prober, looks(set()), str(tmp_path))
    assert stock.processor.model is None and any("model" in p for p in stock.problems)
    assert stock.disk_free_bytes and json.loads(stock.to_json())["processor"]["physical_cores"] == 14


def test_a_failing_tool_is_not_an_answer():
    run = canned({"/usr/sbin/sysctl": subprocess.CalledProcessError(1, "/usr/sbin/sysctl")})
    assert inv.MacProber(run, "arm64").processor().physical_cores is None


def ticking(step=1.0):
    now = [0.0]

    def clock():
        now[0] += step
        return now[0]

    return clock


def test_a_chip_query_that_does_not_answer_in_time_is_said_and_the_rest_is_still_asked(tmp_path):
    run = canned({**MAC, "/usr/sbin/system_profiler -json SPDisplaysDataType": subprocess.TimeoutExpired("system_profiler", 60)})
    stock = inv.take_stock(inv.MacProber(run, "arm64"), looks(set()), str(tmp_path), clock=ticking())
    assert stock.cards == () and stock.incomplete == ("cards",)
    assert any("cards could not be asked" in p and "60" in p for p in stock.problems)
    assert stock.processor.memory_bytes == 64 * 2**30 and len(stock.engines) == 6
    assert stock.took_s["cards"] == 1.0 and "engine:mlx" in stock.took_s


def test_a_sysctl_that_does_not_answer_in_time_leaves_its_field_out():
    run = canned({**MAC, "/usr/sbin/sysctl -n hw.memsize": subprocess.TimeoutExpired("sysctl", 60)})
    assert inv.MacProber(run, "arm64").processor().memory_bytes is None


def test_a_missing_processor_field_makes_the_stock_incomplete(tmp_path):
    prober = inv.MacProber(canned({k: v for k, v in MAC.items() if "memsize" not in k}), "arm64")
    assert inv.take_stock(prober, looks(set()), str(tmp_path)).incomplete == ("processor",)


def test_an_engine_check_that_fails_is_said_and_the_others_still_answer(tmp_path):
    def broken(name):
        raise RuntimeError("the engine's library would not load")

    stock = inv.take_stock(inv.MacProber(canned(MAC), "arm64"),
                           inv.Looks(lambda name: object() if name == "numpy" else None, broken), str(tmp_path))
    checks = {c.engine: c for c in stock.engines}
    assert checks["whole-cpu"].usable is False and "would not load" in checks["whole-cpu"].reason
    assert "engine:whole-cpu" in stock.incomplete and checks["mlx"].reason == "the mlx package is not installed in this environment (uv sync --group mlx)"


def test_a_whole_stock_is_not_incomplete(tmp_path):
    stock = inv.take_stock(inv.MacProber(canned(MAC), "arm64"), looks(set()), str(tmp_path))
    assert stock.incomplete == () and json.loads(stock.to_json())["incomplete"] == []


def test_pytorch_s_cublaslt_is_found_where_nvidia_s_packages_put_it_before_cuda_13_and_after(tmp_path):
    from fjotur.engines.whole.card_bytes import library_files

    site = tmp_path / "site-packages"
    lib = site / "torch" / "lib"
    lib.mkdir(parents=True)
    for folder in ("cu13", "cublas"):
        (site / "nvidia" / folder / "lib").mkdir(parents=True)
    (site / "nvidia" / "cu13" / "lib" / "libcublasLt.so.13").write_bytes(b"")
    assert [p.rsplit("nvidia", 1)[1] for p in library_files(str(lib), False)] == ["/cu13/lib/libcublasLt.so.13"]
    (lib / "cublasLt64_13.dll").write_bytes(b"")
    assert library_files(str(lib), True) == [str(lib / "cublasLt64_13.dll")]
