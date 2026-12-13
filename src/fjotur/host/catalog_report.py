"""The device catalog's report: one standard test on the pool, said in fields chosen one by one (docs/device-catalog.md).

The owner shares it in public, so nothing goes into it that was not picked for it: no machine's name (it often holds a
person's), no address, no path, no key, nothing anyone asked. Devices are numbered, not named. What the report needs
of the machines and of the answer is given to ``build``; it reads nothing itself.
"""

from __future__ import annotations

import hashlib
import platform as _platform
from typing import Callable, Mapping

REPORT_FORMAT = 1
# The same question everywhere, written the same way: at temperature 0 the whole-number engine writes the same text on
# every vendor's hardware, so everyone's answer hash should agree.
PROMPT = "Explain in plain words how a bridge carries the weight of the cars that cross it."
MAX_TOKENS = 256
MODELS = ("Qwen/Qwen2.5-14B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct")  # the largest the pool serves now is tested


class ReportFailed(Exception):
    def __init__(self, code: str, message: str, next_step: str | None = None):
        super().__init__(message)
        self.code, self.next_step = code, next_step


def standard_ask(served: list[str]) -> dict:
    """The question the test asks, of the largest standard model the pool serves now."""
    for model in MODELS:
        if model in served:
            return {"model": model, "prompt": PROMPT, "max_tokens": MAX_TOKENS, "temperature": 0}
    raise ReportFailed("no_standard_model", f"the pool serves neither of the test's models ({', '.join(MODELS)})",
                       f"add {MODELS[-1]} on the models page, wait until it is served, and run the test again")


def os_name(system: str, mac_release: str = "", windows_version: str = "", os_release: Mapping[str, str] | None = None) -> str | None:
    """The system's name and major version, as people say it: macOS 26, Windows 11, Ubuntu 24.04."""
    if system == "Darwin" and mac_release:
        return f"macOS {mac_release.split('.')[0]}"
    if system == "Windows" and windows_version:
        build = int((windows_version.split(".") + ["0", "0"])[2] or 0)
        return "Windows 11" if build >= 22000 else "Windows 10"  # Windows 11 still says release 10; its build says 11
    if system == "Linux":
        found = os_release or {}
        return " ".join(x for x in (found.get("NAME"), found.get("VERSION_ID")) if x) or "Linux"
    return system or None


def this_os() -> str | None:
    system = _platform.system()
    try:
        found = _platform.freedesktop_os_release() if system == "Linux" else {}
    except OSError:
        found = {}
    return os_name(system, _platform.mac_ver()[0], _platform.version() if system == "Windows" else "", found)


def hardware_of(units: Mapping[str, str | None], lendable: Mapping[str, dict]) -> dict[str, dict]:
    """Each lent unit (by the name the pool knows it, its engine's device: ``cuda`` or none) and what it runs on, from
    what this machine could lend (``plan.lendable``): its kind, model, memory and threads, nothing else."""
    found = {}
    for name, device in units.items():
        what = next((w for w in lendable.values() if device and w.get("device") == device), None)
        if what is None and not device:  # a processor unit of one node: by its own name (cpu0, cpu1)
            what = lendable.get(name.rpartition(".")[2]) if name.rpartition(".")[2] != "cpu" else None
        if what is None:  # the processor's; or a card named by "cuda" on a machine that has several (the first)
            what = lendable.get("cpu") if not device else lendable.get("card") or lendable.get("card0")
        what = what or {}
        found[name] = {k: what.get(k) for k in ("kind", "model", "memory_total_bytes", "threads") if what.get(k) is not None}
    return found


def _gib(n) -> int | None:
    return round(n / 2**30) if isinstance(n, (int, float)) else None


def build(answer: dict, machines: Mapping[str, dict], version: str, prompt: str = PROMPT) -> dict:
    """The report, from the test's answer (``asks``' shape) and what each machine says of itself (by machine: ``os``
    and ``hardware`` by unit name). Refused when the answer was cut short (a device was held for its owner, the
    pool lost one): half a test's numbers are not shared."""
    if answer.get("interrupted"):
        raise ReportFailed("yielded", "the test was cut short: a device stepped aside for its owner, or left the pool",
                           "run it again when no one is using the machines")
    if answer.get("finish_reason") not in ("stop", "length"):
        raise ReportFailed("failed", f"the test did not finish ({answer.get('finish_reason')})", "run it again")
    served = answer.get("served_by") or {}
    names = sorted(machines, key=len, reverse=True)

    def facts(device: str) -> dict:
        machine = next((m for m in names if device.startswith(m + ".")), None)
        found = machines.get(machine, {}) if machine else {}
        hardware = (found.get("hardware") or {}).get(device, {})
        return {"kind": hardware.get("kind"), "model": hardware.get("model"), "memory_gb": _gib(hardware.get("memory_total_bytes")),
                **({"threads": hardware["threads"]} if hardware.get("threads") else {}), "os": found.get("os"),
                "_machine": machine}

    devices, seen = [], {}
    for stage in served.get("layers") or []:
        devices.append({**facts(stage["device"]), "layers": [stage["first"], stage["last"]], "helper": False})
        seen[stage["device"]] = True
    for helper in served.get("helpers") or []:
        if helper not in seen:
            devices.append({**facts(helper), "layers": None, "helper": True})
    machine_count = len({d["_machine"] for d in devices if d["_machine"]})
    for number, device in enumerate(devices, start=1):  # numbered, never named
        device.pop("_machine")
        devices[number - 1] = {"device": number, **device}
    metrics = answer.get("metrics") or {}
    first, total = metrics.get("first_token_ms"), metrics.get("total_ms")
    inputs, outputs = metrics.get("input_tokens"), metrics.get("output_tokens")
    read = round(inputs / (first / 1000), 1) if inputs and first else None
    write = round((outputs - 1) / ((total - first) / 1000), 1) if outputs and outputs > 1 and total and first is not None and total > first else None
    return {
        "format": REPORT_FORMAT,
        "fjotur": version,
        "test": {"model": answer.get("model"), "revision": answer.get("model_revision"), "temperature": 0,
                 "max_tokens": MAX_TOKENS, "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest()},
        "machines": machine_count,
        "devices": devices,
        "speed": {"read_tokens_per_s": read, "write_tokens_per_s": write, "input_tokens": inputs, "output_tokens": outputs},
        "answer_sha256": hashlib.sha256((answer.get("text") or "").encode("utf-8")).hexdigest(),
    }


def run(start: Callable[[dict], str], status: Callable[[str], str], result: Callable[[str], dict], served: list[str],
        machines: Callable[[], Mapping[str, dict]], version: str, clock: Callable[[], float], limit_s: float = 900.0) -> dict:
    """Ask the standard question by the pool's usual way (its devices step aside as they always do), wait for it, and
    make the report. ``status`` waits a while and says the ask's state."""
    job = start(standard_ask(served))
    began = clock()
    while (state := status(job)) not in ("done", "failed", "cancelled", "lost"):
        if clock() - began > limit_s:
            raise ReportFailed("timeout", f"the test took longer than {limit_s / 60:g} minutes", "run it again when the pool is free")
    if state != "done":
        raise ReportFailed("yielded" if state in ("lost", "cancelled") else "failed", f"the test ended {state}", "run it again")
    return build(result(job), machines(), version)
