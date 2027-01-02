"""Which workers a machine runs: from its owner's settings and its stock.

The owner says, in a settings file, which units of this machine are lent and with how much; this turns that and
the machine's stock (``inventory``) into one ``serve`` command a unit, or refuses a unit with the reason (an engine
this machine cannot run, more memory than it has). Where the settings name no units, it proposes some from the
stock, for the owner to look at: what is lent is the owner's call, so a proposal is lean and says so.

Nothing here runs anything: it takes the stock as data and gives commands as data.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import tomllib
from typing import Collection

NAME = re.compile(r"^[A-Za-z0-9._-]+$")  # the characters the meeting point takes in a device's name
from .inventory import NAMELESS  # noqa: E402
from ..transport import NAME as POOL_NAME  # noqa: E402 - and how long a name it takes
from .hours import Hours  # noqa: E402
GIB = 2**30


COMMANDS = "commands"  # in [yield] units: what this machine lends to command jobs


@dataclasses.dataclass(frozen=True)
class Unit:
    """One unit the owner lends, as the settings say it."""
    name: str  # within the machine; the device is called "<machine>.<name>"
    engine: str  # whole | mlx | torch
    device: str | None = None  # whole: cuda for the card, none for the processor; torch: cpu | mps | cuda
    dtype: str | None = None  # torch only
    memory_gib: float | None = 8.0  # a program unit may say none: command jobs take what room there is
    threads: str | None = None  # whole on the processor: "one position,several"
    node: int | None = None  # whole on the processor of a machine of several NUMA nodes (sockets): the one it keeps to
    weights: tuple[str, ...] = ()  # empty: the machine's list
    one_token_a_pass: bool = False  # whole: write one token a pass, without guessing ahead from the text (for measuring)
    program: "ProgramRun | None" = None  # engine "program": a program unit lending this machine to command jobs
    hours: str | None = None  # "08:00-24:00": lent only then, by this machine's clock (``hours.Hours``); none: all day
    # The amount Fjotur itself worked out for ``memory_gib``, as it wrote it beside it (``memory_gib_worked_out``). The
    # amount and not a mark: a ``memory_gib`` its owner has changed since, by hand too, is another one.
    memory_worked_out: float | None = dataclasses.field(default=None, compare=False)

    @property
    def owner_set(self) -> bool:
        """Whether ``memory_gib`` is its owner's: no amount Fjotur is known to have worked out. Settings written before
        that was noted do not say, and count as the owner's."""
        return self.memory_gib is not None and self.memory_gib != self.memory_worked_out

    @property
    def does(self) -> str:
        """What it is lent for, as the pool's page says it: ``commands`` (command jobs) or ``model`` (a model's layers).
        Not what it runs on: a program unit and a model unit may share one processor."""
        return "commands" if self.engine == "program" else "model"


@dataclasses.dataclass(frozen=True)
class ProgramRun:
    """Where a program unit runs and keeps its work: here, or inside a Linux of this machine (WSL on Windows)."""
    folder: str  # its work and caches, as the program unit sees the file system
    wsl: str | None = None  # the WSL distribution to run it in; none: on this machine as it is
    wsl_user: str | None = None
    python: str | None = None  # inside WSL: the Python to run it with
    code: str | None = None  # inside WSL: the folder holding fjotur
    credential: str | None = None  # inside WSL: this machine's credential, as the unit sees it (else the settings')
    uv: str | None = None  # the uv that builds the jobs' environments (else the one on the PATH)


@dataclasses.dataclass(frozen=True)
class Front:
    """The front this machine runs, where it is the one the pool's devices come to."""
    model: str
    layers: int
    meet_port: int
    http_port: int
    args: tuple[str, ...] = ()  # anything more for ``python -m fjotur.front`` (--anyone, --also, --guesser ...)
    idle_minutes: float | None = None  # how long a model stays loaded after its last request; None: the front's own default


@dataclasses.dataclass(frozen=True)
class Commands:
    """What this machine lends to command jobs other projects hand in (docs/job-contract.md), and where they are kept."""
    threads: int
    memory_gib: float | None  # None: no more than the room the host says there is (``host.memory``)
    callers: tuple[str, ...]  # the projects whose jobs are taken: they run their own programs here
    folder: str = "jobs"  # relative to the settings file's folder


@dataclasses.dataclass(frozen=True)
class PoolSettings:
    """On the driver: where the pool's members are kept, and the address other machines reach its meeting point at."""
    folder: str  # relative to the settings file's folder
    address: str | None = None  # HOST:PORT for invites
    accept_shared_secret: bool = True  # still take machines that have no credential yet
    own_meeting_point: bool = False  # the meeting point runs as a program of its own, which the front comes to
    home_network: bool = False  # the others reach it on the home network, not a tailnet: it listens there itself (``reach``)


@dataclasses.dataclass(frozen=True)
class Settings:
    machine: str
    join: str  # the front's meeting point, HOST:PORT
    weights: tuple[str, ...]
    whole_models: str | None = None
    units: tuple[Unit, ...] = ()
    direct: bool = True  # the units hand work to each other directly, not through the front's meeting point
    front: Front | None = None
    secret_file: str | None = None  # the secret the devices share, read from this file (never written in the settings)
    key_file: str | None = None  # the key callers of the front's HTTP entry bring, read from this file
    yield_units: tuple[str, ...] = ()  # units held while the owner uses the machine ([yield] units, "commands" among them; empty: none)
    yield_active_s: float = 60.0  # input this recent means the owner is using it
    yield_away_s: float = 600.0  # no input for this long lets the units go again
    pause_file: str | None = None  # while this file exists the units to yield are held
    commands: Commands | None = None  # [commands]: this machine takes command jobs
    credential_file: str | None = None  # this machine's credential in the pool (``fjotur join``); relative to the settings
    pool: PoolSettings | None = None  # [pool]: this machine is the driver and keeps the pool's members
    models_folder: str | None = None  # where the app keeps the models it downloads (else this system's cache folder)
    yield_full_screen: bool = True  # [yield] full_screen: held while something fills the screen
    yield_on_battery: bool = True  # [yield] on_battery: held while the machine runs on its battery
    page_port: int = 47315  # the local page and its interface, on 127.0.0.1
    # positions one request may fill, the prompt and the answer together: the front plans each seat for it and
    # refuses longer prompts, and a whole-number unit makes each job's memory that long. Given to both, so they
    # agree; the same on every machine of a pool. None: each program's own default.
    context: int | None = None
    # [yield] keep_free_gib: at least this much memory stays for the owner, whatever is lent (None: this machine's
    # default, ``keep_free_default``); lend_at_most_gib: all that is lent together, models and command jobs (None: no
    # cap but what is free); short_of_memory: who gives way first when memory runs short (``SHORT_OF_MEMORY``).
    keep_free_gib: float | None = None
    lend_at_most_gib: float | None = None
    short_of_memory: str = "by_busy"


# When memory runs short, after new command jobs stop being taken: by_busy stops command jobs first while the model is
# answering and moves the model first while it is idle; stop_commands always stops command jobs first; move_model
# always moves the model first.
MOST_GIB = 2**20  # more than any machine has: a setting of GiB above it, or one that is no number at all, is a mistake
SHORT_OF_MEMORY = ("by_busy", "stop_commands", "move_model")


def keep_free_default(total_bytes: int) -> float:
    """What a machine keeps for its owner when its settings do not say: a fifth of its memory, at least 4 GiB."""
    return max(4.0, 0.2 * total_bytes / 2**30)


def on_card(device: str | None) -> bool:
    """Whether a unit's device is an NVIDIA card: ``cuda`` (the machine's one card) or ``cuda:<n>`` (one of several)."""
    return device == "cuda" or (isinstance(device, str) and device.startswith("cuda:"))


def nvidia(stock: dict) -> list[tuple[int, dict]]:
    """The machine's NVIDIA cards with the index ``nvidia-smi`` gives each (the order of their PCI buses). Other
    makers' cards (AMD's, which a ROCm PyTorch also calls ``cuda``) are in the stock but not made units: which
    process sees which of them is not yet said for them (``serve.one_card``)."""
    return list(enumerate(c for c in stock.get("cards", []) if c.get("kind") == "cuda" and c.get("maker") in (None, "nvidia")))


def card_units(stock: dict) -> list[tuple[str, str, dict]]:
    """(unit name, device, card) for each NVIDIA card: one card is ``card`` on ``cuda``; several are ``card0``,
    ``card1``... on ``cuda:0``, ``cuda:1``..., each a unit of its own that sees only its own card."""
    cards = nvidia(stock)
    if len(cards) == 1:
        return [("card", "cuda", cards[0][1])]
    return [(f"card{i}", f"cuda:{i}", card) for i, card in cards]


@dataclasses.dataclass(frozen=True)
class Planned:
    device: str  # the name the front knows it by
    unit: Unit
    args: tuple[str, ...]  # what follows ``python -m <module>``
    module: str = "fjotur.serve"  # a model's device; a program unit is fjotur.job


@dataclasses.dataclass(frozen=True)
class Plan:
    workers: tuple[Planned, ...]
    refused: tuple[tuple[str, str], ...]  # (unit, why)
    proposed: bool  # the units were proposed from the stock, not named by the owner
    front: tuple[str, ...] | None = None  # what follows ``python -m fjotur.front``, where this machine runs it
    jobs: tuple[str, ...] | None = None  # what follows ``python -m fjotur.job``, where this machine takes command jobs
    meet: tuple[str, ...] | None = None  # what follows ``python -m fjotur.meet``, where the meeting point is its own program


def pause_file_of(settings_path, settings: Settings):
    """While this file exists the units to yield are held: the host's pause, whoever asks for it."""
    return settings_path.parent / (settings.pause_file or "pause")


def entry_url(settings: Settings) -> str | None:
    """The address of this machine's LLM entry, where it runs one (the pool's driver)."""
    return f"http://127.0.0.1:{settings.front.http_port}/v1" if settings.front else None


def pool_args(pool: PoolSettings | None) -> tuple[str, ...]:
    if pool is None:
        return ()
    return ("--members", pool.folder, *(("--accept-shared-secret",) if pool.accept_shared_secret else ()))


OF_A_MODEL = ("--context-of", "--seats-of", "--compute-dtype")  # options of the front's that say MODEL=VALUE


def args_for_served(front: Front) -> tuple[str, ...]:
    """The front's own ``args`` without what they say of models it does not serve now (``OF_A_MODEL``): the settings keep what
    an owner chose for a model while another is served in its place, and the front refuses to start with it."""
    left_out = _of_others(front)
    return tuple(w for i, w in enumerate(front.args) if i not in left_out and i - 1 not in left_out)


def _of_others(front: Front) -> dict[int, str]:
    """Where in the front's ``args`` something is said of a model it does not serve now, and that model's name."""
    words = front.args
    served = {front.model, *(w.rpartition(":")[0] for i, w in enumerate(words) if i and words[i - 1] == "--also")}
    said = {i: words[i + 1].rpartition("=")[0] for i, w in enumerate(words) if w in OF_A_MODEL and i + 1 < len(words)}
    return {i: name for i, name in said.items() if name not in served}


def unknown_left_out(front: Front, known: Collection[str]) -> tuple[str, ...]:
    """What ``args_for_served`` leaves out of a model this version does not have either (``known``: those it has), a line
    each: most likely a name mistyped, which the front no longer refuses to start with."""
    return tuple(f"{front.args[i]} {front.args[i + 1]} is left out: " + (f"this version has no model {name}" if name else "it names no model (MODEL=VALUE)")
                 for i, name in _of_others(front).items() if name not in known)


def front_args(front: Front, context: int | None = None) -> tuple[str, ...]:
    return ("--model", front.model, "--layers", str(front.layers), "--meet-port", str(front.meet_port),
            "--http-port", str(front.http_port),
            *(("--idle-after", f"{front.idle_minutes * 60:g}") if front.idle_minutes is not None else ()),
            *(("--context", str(context)) if context is not None else ()), *args_for_served(front))


INPUT_ONLY = ("units", "active_seconds", "away_minutes")  # in [yield]: what has a use only when the input is watched


def watches_input(given_way: dict) -> bool:
    """Whether the owner's keyboard and mouse hold what is lent, by the settings' [yield]: as ``input`` says where it
    is written; where it is not, only if something that matters only to them is (``INPUT_ONLY``), since whoever wrote
    that wants them watched. Otherwise not, as on a machine just set up: a [yield] written for something else (the
    memory kept for the owner, full screen, the battery, or an empty one) does not hold for every touch of the mouse."""
    if "input" in given_way:
        return given_way["input"] is True
    return any(key in given_way for key in INPUT_ONLY)


def read_settings(text: str) -> Settings:
    data = tomllib.loads(text)
    front = None
    if "front" in data:
        f = data["front"]
        for key in ("model", "layers", "meet_port", "http_port"):
            if key not in f:
                raise ValueError(f"the settings' [front] needs '{key}'")
        front = Front(f["model"], int(f["layers"]), int(f["meet_port"]), int(f["http_port"]), tuple(str(a) for a in f.get("args", ())),
                      float(f["idle_minutes"]) if "idle_minutes" in f else None)
        if any(a == "--context" or a.startswith("--context=") for a in front.args):
            raise ValueError("the settings give the context once, as 'context' at the top, so the front and the units agree; "
                             "not in [front] args")
        data.setdefault("join", f"127.0.0.1:{front.meet_port}")  # this machine's units come to the front it runs
        data.setdefault("weights", [front.model])
    for key in ("machine", "join", "weights"):
        if key not in data:
            raise ValueError(f"the settings need '{key}'")
    context = data.get("context")
    if context is not None and (isinstance(context, bool) or not isinstance(context, int) or context < 1):
        raise ValueError(f"the settings' 'context' is the positions one request may fill, a whole number above 0; not {context!r}")
    commands = None
    if "commands" in data:
        c = data["commands"]
        for key in ("threads", "callers"):
            if key not in c:
                raise ValueError(f"the settings' [commands] needs '{key}'")
        commands = Commands(int(c["threads"]), float(c["memory_gib"]) if c.get("memory_gib") is not None else None, tuple(str(x) for x in c["callers"]), str(c.get("folder", "jobs")))
    units = tuple(Unit(name=u["name"], engine=u["engine"], device=u.get("device"), dtype=u.get("dtype"),
                       memory_gib=(float(u["memory_gib"]) if u.get("memory_gib") is not None
                                   else None if u["engine"] == "program" else 8.0), threads=u.get("threads"),
                       node=int(u["node"]) if u.get("node") is not None else None,
                       weights=tuple(u.get("weights", ())), one_token_a_pass=bool(u.get("one_token_a_pass", False)),
                       program=ProgramRun(str(u["folder"]), u.get("wsl"), u.get("wsl_user"), u.get("python"), u.get("code"),
                                          u.get("credential"), u.get("uv")) if u["engine"] == "program" else None,
                       hours=str(Hours(u["hours"])) if u.get("hours") is not None else None,
                       memory_worked_out=float(u["memory_gib_worked_out"]) if u.get("memory_gib_worked_out") is not None else None)
                  for u in data.get("unit", []))
    given_way = _yield_section(data)
    # What this machine lends to command jobs ([commands]) steps aside like a unit, under the name "commands": on a
    # driver the job service goes on handing jobs to other machines, and only stops running them here.
    names = [u.name for u in units] + ([COMMANDS] if commands else [])
    # [yield] units: what the owner's keyboard and mouse hold, where they are watched (``watches_input``)
    yield_units = tuple(given_way.get("units", names)) if watches_input(given_way) else ()
    for name in yield_units:
        if name not in names:
            raise ValueError(f"[yield] names a unit '{name}' the settings do not have")
    whole_models = str(pathlib.Path(data["whole_models"]).expanduser()) if data.get("whole_models") else None  # a folder given from the home folder ("~/…")
    return Settings(data["machine"], data["join"], tuple(data["weights"]), whole_models, units,
                    bool(data.get("direct", True)), front, data.get("secret_file"), data.get("key_file"),
                    yield_units, float(given_way.get("active_seconds", 60)), float(given_way.get("away_minutes", 10)) * 60,
                    given_way.get("pause_file"), commands, data.get("credential_file"),
                    PoolSettings(str(data["pool"]["folder"]), data["pool"].get("address"), bool(data["pool"].get("accept_shared_secret", True)),
                                 data["pool"].get("meeting_point", "in the front") == "its own",
                                 # A pool's settings written before it was said there were all on a tailnet.
                                 data["pool"].get("network", "tailnet") == "home network")
                    if "pool" in data else None, data.get("models_folder"),
                    bool(given_way.get("full_screen", True)), bool(given_way.get("on_battery", True)),
                    int(data.get("page_port", 47315)), context, *_memory_settings(given_way))


def memory_settings(text: str) -> dict:
    """How memory is lent (``[yield]``), as the settings' text says it now, by ``memory.Lending``'s own names."""
    return dict(zip(("keep_free_gib", "lend_at_most_gib", "short_of_memory"), _memory_settings(_yield_section(tomllib.loads(text))), strict=True))


def _yield_section(data: dict) -> dict:
    section = data.get("yield", {})
    if not isinstance(section, dict):
        raise ValueError(f"yield is a section of its own, [yield] with its settings under it; not {section!r}")
    return section


def is_gib(value) -> bool:
    """Whether ``value`` can be a setting of GiB: a number from 0 up (TOML and JSON also write ``nan`` and ``inf``, which
    no amount of memory is and which nothing can be worked out from)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= MOST_GIB


def _memory_settings(given_way: dict) -> tuple[float | None, float | None, str]:
    keep, most = given_way.get("keep_free_gib"), given_way.get("lend_at_most_gib")
    for name, value in (("keep_free_gib", keep), ("lend_at_most_gib", most)):
        if value is not None and not is_gib(value):
            raise ValueError(f"[yield] {name} is GiB, a number 0 or above; not {value!r}")
    short = given_way.get("short_of_memory", "by_busy")
    if short not in SHORT_OF_MEMORY:
        raise ValueError(f"[yield] short_of_memory is one of {', '.join(SHORT_OF_MEMORY)}; not {short!r}")
    return (float(keep) if keep is not None else None, float(most) if most is not None else None, short)


def _engine_check(stock: dict, name: str) -> dict:
    return next((e for e in stock["engines"] if e["engine"] == name), {"usable": False, "reason": f"{name} was not looked at"})


def with_uv(planned: Plan, uv: str | None) -> Plan:
    """The plan with the ``uv`` that builds command jobs' environments said by its path, where the settings name none:
    whatever keeps the host running starts it with next to nothing on its PATH. Inside WSL it is WSL's own."""
    if uv is None:
        return planned

    def said(args: tuple[str, ...]) -> tuple[str, ...]:
        return args if "--uv" in args else (*args, "--uv", uv)
    return dataclasses.replace(planned, jobs=said(planned.jobs) if planned.jobs else None, workers=tuple(
        dataclasses.replace(w, args=said(w.args)) if w.unit.program is not None and not w.unit.program.wsl else w for w in planned.workers))


def _program_args(settings: Settings, unit: Unit, device: str) -> tuple[str, ...]:
    run = unit.program
    words = ["unit", "--join", settings.join, "--name", device, "--machine", settings.machine, "--threads", str(unit.threads or 1),
             *(("--memory-gib", f"{unit.memory_gib:g}") if unit.memory_gib is not None else ()), "--folder", run.folder]
    if run.uv:
        words += ["--uv", run.uv]
    credential = run.credential or settings.credential_file
    if credential:
        words += ["--credential-file", credential]
    return tuple(words)


def _needs(unit: Unit) -> str:
    """The stock's engine check a unit stands on."""
    if unit.engine == "whole":
        return "whole-card" if on_card(unit.device) else "whole-cpu"
    if unit.engine == "torch":
        return f"torch-{unit.device or 'cpu'}"
    return unit.engine


def _args(settings: Settings, unit: Unit, device: str) -> tuple[str, ...]:
    words = ["--name", device, "--machine", settings.machine, "--engine", unit.engine, "--memory-gib", f"{unit.memory_gib:g}",
             "--join", settings.join]
    if settings.credential_file:
        words += ["--credential-file", settings.credential_file]
    if unit.engine == "whole":
        if settings.whole_models:
            words += ["--whole-models", settings.whole_models]
        if unit.device:
            words += ["--device", unit.device]
        if unit.node is not None:
            words += ["--node", str(unit.node)]
        if unit.threads:
            words += ["--threads", unit.threads]
        if unit.one_token_a_pass:
            words += ["--one-token-a-pass"]
    elif unit.engine == "torch":
        words += ["--device", unit.device or "cpu", "--dtype", unit.dtype or "float32"]
    if settings.context is not None:
        words += ["--context", str(settings.context)]
    for weights in unit.weights or settings.weights:
        words += ["--weights", weights]
    return tuple(words)


def propose(stock: dict) -> tuple[Unit, ...]:
    """Units a machine could lend, for its owner to look at: the card whole, less a GiB, where the whole-number
    engine runs on it; the processor with a quarter of the machine's memory where it runs there; on Apple silicon
    without those, MLX with a quarter. A quarter is a guess on the side of the owner, not a measurement."""
    memory = stock["processor"].get("memory_bytes") or 0
    units = []
    card = _engine_check(stock, "whole-card")
    if card["usable"]:
        units += [Unit(name, "whole", device=device, memory_gib=max(1.0, round(c["free_bytes"] / GIB - 1, 1)))
                  for name, device, c in card_units(stock) if c.get("free_bytes")]
    if _engine_check(stock, "whole-cpu")["usable"] and memory:
        nodes = stock["processor"].get("nodes") or ()
        if len(nodes) > 1:  # a unit a socket, each keeping to its own; a quarter of the machine in all, as with one
            units += [Unit(f"cpu{i}", "whole", node=i, memory_gib=round(memory / GIB / 4 / len(nodes), 1)) for i in range(len(nodes))]
        else:
            units.append(Unit("cpu", "whole", memory_gib=round(memory / GIB / 4, 1)))
    if not units and _engine_check(stock, "mlx")["usable"] and memory:
        units.append(Unit("metal", "mlx", memory_gib=round(memory / GIB / 4, 1)))
    return tuple(dataclasses.replace(u, memory_worked_out=u.memory_gib) for u in units)


def lendable(stock: dict) -> dict[str, dict]:
    """What this machine could lend, unit by unit, and the most of each: the card where the whole-number engine runs
    on it, the processor where it runs there (each named as ``propose`` names it), for the owner to choose how much."""
    found = {}
    processor = stock.get("processor", {})
    if _engine_check(stock, "whole-card")["usable"]:
        for name, device, c in card_units(stock):
            if c.get("memory_bytes"):
                found[name] = {"kind": "nvidia", "model": c.get("name"), "memory_total_bytes": c["memory_bytes"], "device": device}
    if _engine_check(stock, "whole-cpu")["usable"] and processor.get("memory_bytes"):
        mac = processor.get("system") == "Darwin" and processor.get("arch") == "arm64"
        nodes = processor.get("nodes") or ()
        if len(nodes) > 1:
            for i, count in enumerate(nodes):
                found[f"cpu{i}"] = {"kind": "cpu", "model": processor.get("model"), "node": i, "threads": count,
                                    "memory_total_bytes": processor["memory_bytes"] // len(nodes)}
        else:
            found["cpu"] = {"kind": "mac" if mac else "cpu", "model": processor.get("model"),
                            "memory_total_bytes": processor["memory_bytes"], "threads": processor.get("logical_cores")}
    return found


def unused(stock: dict) -> list[dict]:
    """The cards found on this machine that no unit is made of yet, for its owner to see that they were found: whose,
    the model (None where nothing here names it) and its memory. A processor's own graphics is not in the stock."""
    return [{"kind": c["maker"], "model": None if (c.get("name") or NAMELESS).startswith(NAMELESS) else c["name"],
             "memory_total_bytes": c.get("memory_bytes")}
            for c in stock.get("cards", []) if c.get("maker") not in (None, "nvidia")]


def plan(settings: Settings, stock: dict, ports: dict[str, int] | None = None) -> Plan:
    """One worker a unit the machine can run, and the units it cannot with why. Units on the processor and an
    Apple chip share the machine's memory, so together they may not lend more than it has; a card unit may not
    lend more than the card has.

    ``ports`` (unit name -> a free loopback port, chosen by whoever runs the workers): with two workers or more and
    ``direct`` set, each also listens on its port and is told the others', so that they hand work to each other on
    this machine instead of through the meeting point."""
    if not NAME.match(settings.machine):
        raise ValueError(f"the machine's name '{settings.machine}' may hold only letters, digits, '.', '-' and '_'")
    # A machine that runs the front and names no units lends nothing: it is the front only. Units are proposed
    # only to a machine that has neither.
    units = settings.units or (() if settings.front or settings.commands else propose(stock))
    memory = stock["processor"].get("memory_bytes")
    card_memory = {device: c.get("memory_bytes") or 0 for _, device, c in card_units(stock)}
    card_memory["cuda"] = card_memory.get("cuda") or max(card_memory.values(), default=0)  # "cuda" alone: the largest
    workers, refused, shared = [], [], 0.0
    seen = set()
    for unit in units:
        device = f"{settings.machine}.{unit.name}"
        check = {"usable": True} if unit.engine == "program" else _engine_check(stock, _needs(unit))  # a program brings its own
        if not NAME.match(unit.name):
            refused.append((unit.name, "a unit's name may hold only letters, digits, '.', '-' and '_'"))
        elif not POOL_NAME.match(device):
            refused.append((unit.name, f"'{device}' is longer than the pool takes (64 characters): this machine's name "
                                       "is too long for its units; leave the pool and join it again with a shorter one"))
        elif unit.name in seen:
            refused.append((unit.name, "another unit has this name"))
        elif check["usable"] is False:
            refused.append((unit.name, f"{_needs(unit)} cannot run here: {check['reason']}"))
        elif unit.engine == "program":
            if unit.program.wsl and not (unit.program.python and unit.program.code):
                refused.append((unit.name, "a program unit inside WSL needs 'python' and 'code', as WSL sees them"))
            elif memory and (shared + (unit.memory_gib or 0)) * GIB > memory:
                refused.append((unit.name, f"with the units before it, lends more of the machine's memory than its {memory / GIB:.1f} GiB"))
            else:
                shared += unit.memory_gib or 0
                workers.append(Planned(device, unit, _program_args(settings, unit, device), "fjotur.job"))
        elif unit.node is not None and (unit.engine != "whole" or on_card(unit.device)):
            refused.append((unit.name, "'node' is for the whole-number engine on the processor"))
        elif unit.node is not None and not 0 <= unit.node < max(len(stock["processor"].get("nodes") or ()), 1):
            refused.append((unit.name, f"there is no node {unit.node} here: this machine has {max(len(stock['processor'].get('nodes') or ()), 1)}"))
        elif unit.engine == "whole" and not settings.whole_models:
            refused.append((unit.name, "the whole-number engine needs 'whole_models', the folder of the models' files"))
        elif _needs(unit) == "whole-card" or (unit.engine == "torch" and on_card(unit.device)):
            card_total = card_memory.get(unit.device or "cuda")
            if card_total is None:
                refused.append((unit.name, f"there is no card {unit.device} here"))
            elif card_total and unit.memory_gib * GIB > card_total:
                refused.append((unit.name, f"lends {unit.memory_gib:g} GiB of a card that has {card_total / GIB:.1f}"))
            else:
                workers.append(Planned(device, unit, _args(settings, unit, device)))
        elif memory and (shared + unit.memory_gib) * GIB > memory:
            refused.append((unit.name, f"with the units before it, lends more of the machine's memory than its {memory / GIB:.1f} GiB"))
        else:
            shared += unit.memory_gib
            workers.append(Planned(device, unit, _args(settings, unit, device)))
        seen.add(unit.name)
    devices = [w for w in workers if w.module == "fjotur.serve"]  # program units hand nothing on
    if settings.direct and ports and len(devices) > 1:
        wired = []
        for worker in workers:
            if worker not in devices:
                wired.append(worker)
                continue
            extra = ["--local-port", str(ports[worker.unit.name])]
            for other in devices:
                if other is not worker:
                    extra += ["--peer", f"{other.device}=127.0.0.1:{ports[other.unit.name]}"]
            wired.append(dataclasses.replace(worker, args=worker.args + tuple(extra)))
        workers = wired
    jobs = None
    if settings.commands:
        c = settings.commands
        if memory and (shared + (c.memory_gib or 0)) * GIB > memory:
            refused.append(("commands", f"with the units, lends more of the machine's memory than its {memory / GIB:.1f} GiB"))
        else:
            jobs = ("work", "--folder", c.folder, "--machine", settings.machine, "--threads", str(c.threads),
                    *(("--memory-gib", f"{c.memory_gib:g}") if c.memory_gib is not None else ()), "--callers", ",".join(c.callers))
            if settings.front and settings.pool and settings.pool.own_meeting_point:  # the program units come in there
                jobs += ("--meet-at", f"127.0.0.1:{settings.front.meet_port}")
    meet, front = None, None
    if settings.front and settings.pool and settings.pool.own_meeting_point:
        meet = ("--port", str(settings.front.meet_port), *pool_args(settings.pool), *(("--home-network",) if settings.pool.home_network else ()))
        front = (*front_args(settings.front, settings.context), "--meet-at", f"127.0.0.1:{settings.front.meet_port}")
    elif settings.front:
        front = (*front_args(settings.front, settings.context), *pool_args(settings.pool))
    return Plan(tuple(workers), tuple(refused), proposed=not settings.units and not settings.front and not settings.commands,
                front=front, jobs=jobs, meet=meet)
