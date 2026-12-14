"""What a caller hands in: one job of the job contract (docs/job-contract.md), read and checked.

Checking is kept apart from running, so a caller is told at once what is wrong with what it handed in, before any of
it is looked at on a device. What this version cannot do is refused here with the reason, never accepted and then
left out: a caller relies on every field it gave meaning what it says.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import re

NAME = re.compile(r"^(?!\.)[A-Za-z0-9._-]{1,128}$")  # never "." or "..": names are folders' names
SHA256 = re.compile(r"^[0-9a-f]{64}$")
PLACEHOLDER = re.compile(r"\{(in|out):([^}]*)\}")
RETURN_LIMIT = 16_000_000  # what an MCP tool's result and `brunna service run`'s output can carry back


class Refused(ValueError):
    """What was handed in is not a job this version takes; ``reason`` is one of the contract's reasons."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


STOP_GRACE_MOST_S = 300.0  # the most a command may ask to be given to stop: its machine's owner is waiting meanwhile

@dataclasses.dataclass(frozen=True)
class Source:
    """Where an input comes from: a public address, a file of the caller's on this machine, or another job's output."""
    url: str | None = None
    path: str | None = None
    job: str | None = None  # the key of another job of the same caller
    output: str | None = None
    sha256: str | None = None  # given for url and path; another job's output is known by the hash it was recorded with
    unpack: bool = False  # a tar file, unpacked into a folder the command is given
    file_name: str | None = None  # kept: the file is in/<name>/<file_name>, and {in:name} is that file


@dataclasses.dataclass(frozen=True)
class Output:
    max_bytes: int
    directory: bool = False
    returned: bool = False


@dataclasses.dataclass(frozen=True)
class Command:
    key: str
    group: str | None
    after: tuple[str, ...]
    deadline: datetime.datetime | None
    command: tuple[str, ...]
    environment: dict | None  # {"python": "3.12", "pyproject": Source, "lock": Source, "project": "in/code" or None}
    inputs: dict[str, Source]
    outputs: dict[str, Output]
    threads: int
    memory_gib: float
    disk_gib: float
    max_minutes: float
    platform: str | None
    engine: str | None
    seed: int | None
    deterministic: str
    notify: str
    digest: str  # of what was handed in: the same key with other content is a different job, and is refused
    batch: str | None = None  # handed in together: looked at together; what it runs with is ``group``'s, not this
    workdir: str | None = None  # where the command runs, inside an unpacked input; None: the work folder itself
    platforms: tuple[str, ...] = ()  # any of these (``requires.platform`` given as a list): results may differ across them
    stop_grace_s: float = 60.0  # how long a command is given, once asked to stop (SIGTERM), before it is ended
    replaces: str | None = None  # a queued job of the same caller this one takes the place of (cancelled for it)
    effects: str = "local_outputs"  # "external": it may change things outside its outputs, so it is never run again unasked

    def may_run_on(self, platform: str) -> bool:
        """On a program unit of ``platform``: one named, or one of those named. A job that names none stays on the
        machine that took it in."""
        return platform in self.platforms if self.platforms else platform == self.platform

    @property
    def sources(self) -> dict[str, Source]:
        """Every input, the environment's two files among them, each by a name of its own."""
        found = dict(self.inputs)
        if self.environment:
            found["environment:pyproject"] = self.environment["pyproject"]
            found["environment:lock"] = self.environment["lock"]
        return found


def _fields(where: str, data, allowed: set[str], needed: set[str] = frozenset()) -> dict:
    if not isinstance(data, dict):
        raise Refused("refused", f"{where} must be a mapping")
    unknown = set(data) - allowed
    if unknown:
        raise Refused("refused", f"{where} has fields this version does not know: {', '.join(sorted(unknown))}")
    missing = needed - set(data)
    if missing:
        raise Refused("refused", f"{where} needs {', '.join(sorted(missing))}")
    return data


def _source(where: str, data) -> Source:
    data = _fields(where, data, {"url", "path", "from", "output", "sha256", "bytes", "unpack", "file_name"})
    file_name = data.get("file_name")
    if file_name is not None:
        text = str(file_name)
        if (not text or len(text) > 255 or text.startswith(".") or any(c in text for c in "/\\\0")
                or data.get("unpack")):
            raise Refused("refused", f"{where}: file_name is one file's own name (not hidden, no folders), "
                                     f"for an input that is not unpacked ({file_name!r})")
    ways = [w for w in ("url", "path", "from") if w in data]
    if len(ways) != 1:
        raise Refused("refused", f"{where} needs exactly one of url, path, from")
    if ways[0] == "from":
        if "output" not in data or not NAME.match(str(data["from"])):
            raise Refused("refused", f"{where}: from needs the key of another job of yours and an output name")
        return Source(job=data["from"], output=data["output"], unpack=bool(data.get("unpack", False)), file_name=file_name)
    if not SHA256.match(str(data.get("sha256", ""))):
        raise Refused("refused", f"{where} needs its sha256 (64 lowercase hex digits)")
    if ways[0] == "url" and not str(data["url"]).startswith("https://"):
        raise Refused("refused", f"{where}: only https addresses are fetched")
    if ways[0] == "path" and not str(data["path"]).startswith("/"):
        raise Refused("refused", f"{where}: a path must be absolute")
    return Source(url=data.get("url"), path=data.get("path"), sha256=data["sha256"], unpack=bool(data.get("unpack", False)),
                  file_name=file_name)


def _inside_unpacked(where: str, path, inputs: dict[str, Source]) -> str | None:
    """A folder inside an input that is a folder, as ``in/<name>/...``: the code a job carries, as a tar file unpacked or
    as a folder on this machine by its path (which is a folder is known only once it is looked at, when the job runs)."""
    if path is None:
        return None
    parts = str(path).split("/")
    if (len(parts) < 2 or parts[0] != "in" or any(p in ("", ".", "..") for p in parts) or "\\" in str(path)
            or parts[1] not in inputs or not (inputs[parts[1]].unpack or inputs[parts[1]].path)):
        raise Refused("refused", f"{where}: a folder inside an input that is a folder (unpacked, or a folder by its path), "
                                 f"as in/<name>/... ({path!r})")
    return str(path)


def read(data: dict, now: datetime.datetime) -> Command:
    """A job from what a caller handed in (already parsed from JSON or YAML)."""
    top = _fields("the job", data, {"v", "kind", "key", "group", "batch", "workdir", "after", "class", "deadline", "environment", "command", "inputs",
                                    "outputs", "resources", "requires", "seed", "deterministic", "notify", "replaces", "effects"},
                  {"v", "kind", "key", "command", "resources"})
    if top["v"] != 1:
        raise Refused("refused", f"this is version 1 of the job contract, not {top['v']!r}")
    if top["kind"] == "chat":
        raise Refused("refused", "chat jobs are not taken through job submit yet: send them to the HTTP entry")
    if top["kind"] != "command":
        raise Refused("refused", f"no kind {top['kind']!r}: command or chat")
    key = str(top["key"])
    if not NAME.match(key):
        raise Refused("refused", "key: 1 to 128 of letters, digits, '.', '_', '-', not starting with '.'")
    group = top.get("group")
    if group is not None and not NAME.match(str(group)):
        raise Refused("refused", "group: 1 to 128 of letters, digits, '.', '_', '-'")
    batch = top.get("batch")
    if batch is not None and not NAME.match(str(batch)):
        raise Refused("refused", "batch: 1 to 128 of letters, digits, '.', '_', '-'")
    after = tuple(str(k) for k in top.get("after", ()))
    if any(not NAME.match(k) for k in after) or key in after:
        raise Refused("refused", "after: keys of other jobs of yours")
    replaces = top.get("replaces")
    if replaces is not None and (not NAME.match(str(replaces)) or str(replaces) == key):
        raise Refused("refused", "replaces: the key of another job of yours, still queued")
    if top.get("class", "batch") != "batch":
        raise Refused("refused", "a command job is batch only")

    inputs = {name: _source(f"inputs.{name}", s) for name, s in (top.get("inputs") or {}).items()}
    outputs = {}
    for name, o in (top.get("outputs") or {}).items():
        o = _fields(f"outputs.{name}", o, {"max_bytes", "directory", "return"}, {"max_bytes"})
        outputs[name] = Output(int(o["max_bytes"]), bool(o.get("directory", False)), bool(o.get("return", False)))
    for name in [*inputs, *outputs]:
        if not NAME.match(name):
            raise Refused("refused", f"input and output names: letters, digits, '.', '_', '-' ({name!r})")
    if sum(o.max_bytes for o in outputs.values() if o.returned) > RETURN_LIMIT:
        raise Refused("refused", f"outputs marked return may add up to {RETURN_LIMIT} bytes at most. Leave return off for a "
                      "larger one: every output stays on the machine that ran the job, and job_result gives its path there "
                      "(outputs.<name>.path), to read it where it is")

    command = top["command"]
    if not isinstance(command, list) or not command or not all(isinstance(w, str) for w in command):
        raise Refused("refused", "command: a list of words, one argument each (no shell)")
    for word in command:
        for side, name in PLACEHOLDER.findall(word):
            if name not in (inputs if side == "in" else outputs):
                raise Refused("refused", f"the command names {{{side}:{name}}}, which the job has no {side}put called")

    environment = None
    if "environment" in top:
        e = _fields("environment", top["environment"], {"python", "pyproject", "lock", "project"}, {"python", "pyproject", "lock"})
        environment = {"python": str(e["python"]), "pyproject": _source("environment.pyproject", e["pyproject"]),
                       "lock": _source("environment.lock", e["lock"]),
                       "project": _inside_unpacked("environment.project", e.get("project"), inputs)}
    workdir = _inside_unpacked("workdir", top.get("workdir"), inputs)

    r = _fields("resources", top["resources"], {"threads", "memory_gib", "disk_gib", "gpu", "max_minutes", "stop_grace_s"},
                {"threads", "memory_gib", "max_minutes"})
    if r.get("gpu", "none") != "none":
        raise Refused("cannot_meet", "no card is lent to command jobs yet: gpu none only")
    threads = int(r["threads"])
    if threads < 1:
        raise Refused("refused", "resources.threads: 1 or more")
    grace = r.get("stop_grace_s", 60)
    if not isinstance(grace, (int, float)) or isinstance(grace, bool) or not 1 <= grace <= STOP_GRACE_MOST_S:
        raise Refused("refused", f"resources.stop_grace_s: seconds from 1 to {STOP_GRACE_MOST_S:g}")
    q = _fields("requires", top.get("requires") or {}, {"platform", "engine"})
    platforms: tuple[str, ...] = ()
    if isinstance(q.get("platform"), list):
        platforms = tuple(str(p) for p in q["platform"])
        if not platforms or not all(platforms):
            raise Refused("refused", "requires.platform: a platform, or a list of them")
        q = {**q, "platform": None}

    deadline = None
    if "deadline" in top:
        deadline = top["deadline"] if isinstance(top["deadline"], datetime.datetime) else datetime.datetime.fromisoformat(str(top["deadline"]))
        if deadline.tzinfo is None:
            raise Refused("refused", "deadline needs its time zone (e.g. +08:00)")
        if deadline < now + datetime.timedelta(minutes=float(r["max_minutes"])):
            raise Refused("cannot_meet", "the deadline is sooner than max_minutes from now")
    deterministic = top.get("deterministic", "no")
    if deterministic not in ("same-engine", "across-devices", "no"):
        raise Refused("refused", "deterministic: same-engine, across-devices or no")
    notify = top.get("notify", "info")
    if notify not in ("info", "request", "none"):
        raise Refused("refused", "notify: info, request or none")
    effects = top.get("effects", "local_outputs")
    if effects not in ("local_outputs", "external"):
        raise Refused("refused", "effects: local_outputs (it writes only its outputs) or external (it may change things outside)")

    digest = hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()
    return Command(key, None if group is None else str(group), after, deadline, tuple(command), environment, inputs, outputs, threads,
                   float(r["memory_gib"]), float(r.get("disk_gib", 0)), float(r["max_minutes"]), q.get("platform"), q.get("engine"),
                   top.get("seed"), deterministic, notify, digest, None if batch is None else str(batch), workdir, platforms,
                   float(grace), None if replaces is None else str(replaces), effects)


def format_text() -> str:
    """How a job is written: the job contract's fields, states and record (``format.md``, the part of
    docs/job-contract.md a caller needs, kept alike by a test), for a caller that cannot read this project's docs."""
    import pathlib

    return (pathlib.Path(__file__).with_name("format.md")).read_text(encoding="utf-8")


def hash_of(path: str, files: bool = False) -> dict:
    """What a caller gives as an input's sha256 for a file or folder on this machine: ``sha256``, ``bytes``, whether it is
    a folder, and with ``files`` each file's relative path and sha256 (what a folder's hash is made of)."""
    import pathlib

    from .execute import files_of, sha256_of, size_of

    where = pathlib.Path(path)
    if not where.is_absolute() or not where.exists():
        raise Refused("refused", f"no file or folder at {path!r} (an absolute path on this machine)")
    answer = {"path": str(where), "sha256": sha256_of(where), "bytes": size_of(where), "directory": where.is_dir()}
    if files and where.is_dir():
        answer["files"] = [{"path": name, "sha256": digest} for name, digest in files_of(where)]
    return answer
