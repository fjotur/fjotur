"""Carrying out one attempt of a command job in a work folder: wherever it runs (the machine that took the job in, or
a program unit on another machine), the same steps.

Put the inputs in place (checking each hash), build or reuse the environment, start the command in a process group
of its own, watch its time and memory, stop it when asked, and leave its outputs in the work folder with their
hashes. Where the inputs come from is the caller's (``InputSource``): the machine that took the job in finds them
in its own folder; a program unit is handed them over the connection.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import os
import pathlib
import shutil
import tarfile
import threading
import time
from collections.abc import Sequence
from typing import Callable, Protocol

from .spec import PLACEHOLDER, Command, Refused, Source

THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


class Failed(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


class EnvironmentFailed(Exception):
    pass


def files_of(path: pathlib.Path) -> list[tuple[str, str]]:
    """A folder's files, by relative path in order, with each one's sha256: what its hash is made of."""
    return [(p.relative_to(path).as_posix(), sha256_of(p)) for p in sorted(path.rglob("*")) if p.is_file()]


def sha256_of(path: pathlib.Path) -> str:
    """A file's, or a folder's: the sha256 of one line per file, ``<relative path>\\0<its sha256>\\n``, in path order."""
    if path.is_dir():
        return hashlib.sha256("".join(f"{name}\0{digest}\n" for name, digest in files_of(path)).encode()).hexdigest()
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def size_of(path: pathlib.Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.is_dir() else path.stat().st_size


def packed(path: pathlib.Path) -> bytes:
    """A file's bytes, or a folder as a tar (to send it whole)."""
    if not path.is_dir():
        return path.read_bytes()
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for item in sorted(path.rglob("*")):
            tar.add(item, arcname=item.relative_to(path).as_posix(), recursive=False)
    return buffer.getvalue()


def staged(path: pathlib.Path, spare: pathlib.Path) -> pathlib.Path:
    """A file to send whole: the file itself, or a folder written as a tar into ``spare``."""
    if not path.is_dir():
        return path
    with tarfile.open(spare, mode="w") as tar:
        for item in sorted(path.rglob("*")):
            tar.add(item, arcname=item.relative_to(path).as_posix(), recursive=False)
    return spare


def unstaged(received: pathlib.Path, into: pathlib.Path, directory: bool) -> None:
    """What ``staged`` sent, put where it goes: the file moved there, or the tar unpacked into a folder there."""
    if not directory:
        os.replace(received, into)
        return
    into.mkdir()
    with tarfile.open(received) as tar:
        tar.extractall(into, filter="data")
    received.unlink()


def python_named(work: pathlib.Path) -> tuple[pathlib.Path, ...]:
    """A folder in which ``python`` is this system's ``python3``, for a command not given an environment on a system
    that has only ``python3`` (macOS, many Linux systems): what a script's ``python`` means there. None where the
    system has a ``python`` of its own, or no ``python3``."""
    if any(pathlib.Path(folder, "python").exists() for folder in ("/usr/bin", "/bin")):
        return ()
    three = next((pathlib.Path(folder, "python3") for folder in ("/usr/bin", "/bin") if pathlib.Path(folder, "python3").exists()), None)
    if three is None:
        return ()
    named = work / "bin"
    named.mkdir(exist_ok=True)
    # A script, not a link: macOS's /usr/bin/python3 finds the tool to run by the name it is called by.
    (named / "python").write_text(f'#!/bin/sh\nexec {three} "$@"\n')
    (named / "python").chmod(0o755)
    return (named,)


def input_path(name: str, source: Source) -> str:
    """Where an input is put, in the work folder: in/<name>, or in/<name>/<its own file name> when that is kept."""
    return f"in/{name}/{source.file_name}" if source.file_name else f"in/{name}"


def placed(workdir: str | None, path: str) -> str:
    """What ``{in:name}`` or ``{out:name}`` becomes: the path from where the command runs, the same on every machine."""
    return os.path.relpath(path, workdir or ".")


def group_identity(engine: dict) -> dict:
    """What a group's jobs must all share: the platform, processor, threads, the caller's engine name and the environment."""
    identity = {k: engine.get(k) for k in ("platform", "processor", "threads", "named")}
    identity["environment"] = {k: (engine.get("environment") or {}).get(k) for k in ("python", "lock_sha256", "pyproject_sha256")}
    return identity


class InputSource(Protocol):
    def origin(self, name: str, source: Source) -> tuple[pathlib.Path, str]: ...  # a file holding the input, and its hash


@dataclasses.dataclass
class Outcome:
    end: str  # done | failed | stopped
    reason: str | None = None  # failed: the contract's reason; stopped: why (cancelled, runner stopped, yielded …)
    detail: str | None = None
    code: int | None = None
    engine: dict | None = None
    command: list | None = None
    inputs: dict = dataclasses.field(default_factory=dict)  # name -> sha256
    outputs: dict = dataclasses.field(default_factory=dict)  # name -> {sha256, bytes, directory, returned, deliver}, in work/out
    peak_memory_gib: float = 0.0
    # [seconds since the command started, the most it held in those 30 s] for each 30 s it ran: how it grew
    memory: list = dataclasses.field(default_factory=list)


TRACE_EVERY_S = 30.0
# How long a command is given to stop when it is stopped for these, whatever it asked: the host waits 30 s for memory
# to come back, and a service manager gives the host 20 s to stop, of which the job service has 12.
STOP_GRACE_CAPPED_S = {"memory": 20.0, "runner stopped": 8.0}


class Stopped(Exception):
    """The attempt is to stop now (raised with why), for instance while its inputs are still on their way."""


# What this machine keeps for jobs (fetched inputs, unpacked folders, environments, projects' layers) is let go once
# no attempt has used it for this long: each use marks it, and an attempt that is using it keeps it.
CACHE_KEPT_S = 7 * 24 * 3600
CACHE_KINDS = {"inputs": "input", "unpacked": "unpacked", "environments": "environment", "projects": "project"}  # folder: its lock's name
PRUNE_EVERY_S = 3600


class Execution:
    def __init__(self, tools, cache: pathlib.Path, tick: Callable[[], float] = time.monotonic, every: float = 1.0,
                 clock=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"), now: Callable[[], float] = time.time):
        self.tools, self.cache, self.tick, self.every, self.clock, self.now = tools, cache, tick, every, clock, now
        self._locks: dict[str, threading.Lock] = {}  # several attempts at once: one builds an environment, one fetches a file
        self._locks_lock = threading.Lock()
        self._using: dict[pathlib.Path, int] = {}  # what attempts going on use of the cache, and how many
        self._pruned_at: float | None = None

    def _use(self, path: pathlib.Path, held: list) -> pathlib.Path:
        """Mark a thing of the cache as used now, and kept while this attempt goes on (``held`` is the attempt's)."""
        with self._locks_lock:
            self._using[path] = self._using.get(path, 0) + 1
        held.append(path)
        try:
            os.utime(path)
        except OSError:
            pass
        return path

    def _let_go(self, held: list) -> None:
        with self._locks_lock:
            for path in held:
                self._using[path] -= 1
                if not self._using[path]:
                    del self._using[path]

    def prune(self) -> list[pathlib.Path]:
        """Remove what the cache keeps that no attempt has used for ``CACHE_KEPT_S`` and none is using now. At most once
        an hour; what was removed is said."""
        if self._pruned_at is not None and self.tick() - self._pruned_at < PRUNE_EVERY_S:
            return []
        self._pruned_at, gone = self.tick(), []
        for kind, lock in CACHE_KINDS.items():
            folder = self.cache / kind
            if not folder.is_dir():
                continue
            for entry in folder.iterdir():
                if entry.name.endswith((".part", ".unpacking")):
                    continue  # being made now, by an attempt holding its lock
                with self._only_one(f"{lock} {entry.name}"), self._locks_lock:
                    if entry in self._using:
                        continue
                    try:
                        if self.now() - entry.stat().st_mtime < CACHE_KEPT_S:
                            continue
                    except OSError:
                        continue
                    (shutil.rmtree if entry.is_dir() else os.unlink)(entry)
                    gone.append(entry)
        return gone

    def _only_one(self, what: str) -> threading.Lock:
        with self._locks_lock:
            return self._locks.setdefault(what, threading.Lock())

    def run(self, job: Command, work: pathlib.Path, inputs: InputSource, log: pathlib.Path,
            stop: Callable[[], str | None], check_engine: Callable[[dict], None] = lambda engine: None,
            started: Callable[[int, str | None], None] = lambda pid, began: None,
            measured: Callable[[float], None] = lambda gib: None, checkpoint: pathlib.Path | None = None,
            over: Callable[[float], None] = lambda gib: None) -> Outcome:
        """One attempt. ``stop`` says whether to stop now, and why; ``check_engine`` may raise ``Failed`` before the
        command starts (a group that ran with something else); ``started`` is told the process group; ``measured`` the
        memory it holds now, each time it is measured. ``checkpoint``: a folder kept from one attempt to the next, which
        the command is told of (FJOTUR_CHECKPOINT) to write what lets it carry on where the one before was stopped.
        ``over`` is told, once, that the command holds more than the job asked: it goes on (what decides whether it is
        stopped is whether the memory is needed, which is not asked here), and is said in its log."""
        outcome, process, grace, held = Outcome("failed"), None, job.stop_grace_s, []
        self.prune()
        try:
            shutil.rmtree(work, ignore_errors=True)
            for part in ("in", "out", "home", "tmp"):
                (work / part).mkdir(parents=True)
            given = {name: self._input(inputs, name, source, work / input_path(name, source), held) for name, source in job.sources.items()}
            outcome.inputs = {n: g["sha256"] for n, g in given.items()}
            if stop():
                raise Stopped(stop())
            bin_folder = self._environment(job, given, held) if job.environment else None
            bins = [bin_folder] if bin_folder else []
            if bin_folder and job.environment.get("project"):  # the project's own layer over the shared one
                bins.insert(0, self._project_environment(job, given, bin_folder, work, held))
            outcome.engine = self._engine(job, bins)
            where = work / job.workdir if job.workdir else work
            if not where.is_dir():
                raise Failed("input_mismatch", f"workdir {job.workdir} is not a folder in the inputs given")
            check_engine(outcome.engine)
            for name, out in job.outputs.items():
                if out.directory:
                    (work / "out" / name).mkdir()
            # Relative to where the command runs: what a program writes of its own inputs' and outputs' paths into
            # what it makes (a report, a config it keeps) is then the same wherever it ran.
            def path_of(m) -> str:
                side, name = m.group(1), m.group(2)
                return placed(job.workdir, input_path(name, job.inputs[name]) if side == "in" else f"out/{name}")

            argv = [PLACEHOLDER.sub(path_of, word) for word in job.command]
            outcome.command = argv
            variables = self._variables(job, work, bins, python_named(work) if not bins else ())
            if checkpoint is not None:
                checkpoint.mkdir(parents=True, exist_ok=True)
                variables["FJOTUR_CHECKPOINT"] = str(checkpoint)
            process = self.tools.start(argv, where, variables, log)
            started(process.pid, self.tools.started_at(process.pid))
            begun = self.tick()
            window, warned = 0.0, False  # the most held in the 30 s now going; whether its going over was said

            def point(final: bool = False) -> None:
                nonlocal window
                at = self.tick() - begun
                due = len(outcome.memory) + 1
                if final or at >= due * TRACE_EVERY_S:
                    outcome.memory.append([round(min(at, due * TRACE_EVERY_S)), round(window, 2)])
                    window = 0.0

            while True:
                code, most = self.tools.finished(process)
                if code is not None:
                    # What the system kept of the command's own peak: a command over before it was measured has one too.
                    outcome.peak_memory_gib = max(outcome.peak_memory_gib, most or 0.0)
                    window = max(window, most or 0.0)
                    point(final=True)
                    break
                why = stop()
                if why:
                    point(final=True)
                    # Within what whoever stops it waits: the host for memory, the service manager for a restart.
                    grace = min(grace, STOP_GRACE_CAPPED_S.get(why, grace))
                    raise Stopped(why)
                if self.tick() - begun > job.max_minutes * 60:
                    point(final=True)
                    raise Failed("timeout", f"still running after {job.max_minutes:g} minutes")
                holding = self.tools.memory_gib(process)
                measured(holding)
                outcome.peak_memory_gib = max(outcome.peak_memory_gib, holding)
                window = max(window, holding)
                if outcome.peak_memory_gib > job.memory_gib and not warned:
                    warned = True
                    with open(log, "a", encoding="utf-8") as said:
                        said.write(f"\n--- fjotur: this job holds {outcome.peak_memory_gib:.1f} GiB, more than the "
                                   f"{job.memory_gib:g} GiB it asked. It goes on while this machine has the room; if the "
                                   "memory is needed, it is the first stopped, and it ends failed: hand it in again asking more ---\n")
                    over(outcome.peak_memory_gib)
                point()
                time.sleep(min(self.every, 1.0))
            process, outcome.code = None, code
            if code != 0:
                raise Failed("exit", f"the command ended with code {code}")
            outcome.outputs = self._outputs(job, work)
            outcome.end = "done"
        except Stopped as e:
            outcome.end, outcome.reason = "stopped", str(e)
        except (Failed, Refused) as e:
            outcome.end, outcome.reason, outcome.detail = "failed", e.reason, e.detail
        except Exception as e:  # noqa: BLE001 - whatever went wrong is the attempt's failure, said in full
            reason = "environment" if isinstance(e, EnvironmentFailed) else "exit" if outcome.command else "runner"
            outcome.end, outcome.reason, outcome.detail = "failed", reason, f"{type(e).__name__}: {e}"
        finally:
            if process is not None:
                self.tools.end(process, grace)
            self._let_go(held)
        return outcome

    def _input(self, inputs: InputSource, name: str, source: Source, into: pathlib.Path, held: list | None = None) -> dict:
        origin, expected = inputs.origin(name, source)
        into.parent.mkdir(parents=True, exist_ok=True)
        if source.unpack:
            # Unpacked once on this machine by its hash, and each attempt given a copy-on-write clone of that: many
            # jobs of one batch read the same code and data, which would otherwise be unpacked again for each.
            unpacked = self.cache / "unpacked" / expected
            with self._only_one(f"unpacked {expected}"):
                if not unpacked.is_dir():
                    self._unpack_once(name, origin, expected, unpacked)
                self._use(unpacked, held if held is not None else [])
            self.tools.place(unpacked, into)
            return {"sha256": expected, "path": into}
        self.tools.place(origin, into)
        found = sha256_of(into)  # the copy is what the command reads: a caller rewriting its file cannot slip past this
        if found != expected:
            raise Failed("input_mismatch", f"{name}: sha256 is {found}, not {expected}")
        return {"sha256": found, "path": into}

    def _unpack_once(self, name: str, origin: pathlib.Path, expected: str, unpacked: pathlib.Path) -> None:
        making = unpacked.with_name(unpacked.name + ".unpacking")
        shutil.rmtree(making, ignore_errors=True)  # one left half made
        making.mkdir(parents=True)
        tar_copy = making.with_name(making.name + ".tar")
        try:
            self.tools.place(origin, tar_copy)
            found = sha256_of(tar_copy)  # what is unpacked is what was checked: a caller rewriting its file cannot slip past
            if found != expected:
                raise Failed("input_mismatch", f"{name}: sha256 is {found}, not {expected}")
            if not tarfile.is_tarfile(tar_copy):
                raise Failed("input_mismatch", f"{name}: unpack asked, but it is not a tar file")
            with tarfile.open(tar_copy) as tar:
                tar.extractall(making, filter="data")
            os.replace(making, unpacked)
        finally:
            tar_copy.unlink(missing_ok=True)
            shutil.rmtree(making, ignore_errors=True)

    def fetched(self, name: str, source: Source) -> pathlib.Path:
        """A public input, from this machine's cache, fetched once by its hash."""
        cached = self.cache / "inputs" / source.sha256
        with self._only_one(f"input {source.sha256}"):
            found = self._fetch_once(name, source, cached)
            os.utime(found)  # used now: kept a while longer (``prune``)
            return found

    def _fetch_once(self, name: str, source: Source, cached: pathlib.Path) -> pathlib.Path:
        if not cached.exists():
            part = cached.with_name(cached.name + ".part")
            part.parent.mkdir(parents=True, exist_ok=True)
            try:
                self.tools.fetch(source.url, part)
            except Exception as e:  # noqa: BLE001
                part.unlink(missing_ok=True)
                raise Failed("input_mismatch", f"{name}: could not fetch {source.url}: {e}") from e
            found = sha256_of(part)
            if found != source.sha256:
                part.unlink()
                raise Failed("input_mismatch", f"{name}: {source.url} has sha256 {found}, not {source.sha256}")
            os.replace(part, cached)
        return cached

    def _environment(self, job: Command, given: dict, held: list) -> pathlib.Path:
        e = job.environment
        identity = hashlib.sha256(f"{e['python']}\0{given['environment:pyproject']['sha256']}\0{given['environment:lock']['sha256']}".encode()).hexdigest()
        folder = self.cache / "environments" / identity
        with self._only_one(f"environment {identity}"):  # another attempt half way through building it is not half built
            self._build_once(e, given, folder)
            self._use(folder, held)
        return folder / ".venv" / "bin"

    def _build_once(self, e: dict, given: dict, folder: pathlib.Path) -> None:
        if not (folder / ".built").exists():
            shutil.rmtree(folder, ignore_errors=True)  # one left half built
            folder.mkdir(parents=True)
            shutil.copyfile(given["environment:pyproject"]["path"], folder / "pyproject.toml")
            shutil.copyfile(given["environment:lock"]["path"], folder / "uv.lock")
            try:
                self.tools.build_environment(e["python"], folder)
            except Exception as error:  # noqa: BLE001
                raise EnvironmentFailed(f"could not build from the uv.lock given: {error}") from error
            (folder / ".built").write_text(self.clock())

    def _project_environment(self, job: Command, given: dict, shared: pathlib.Path, work: pathlib.Path, held: list) -> pathlib.Path:
        """The project installed (not editable) in a thin environment that sees the shared one's packages: one for
        each shared environment, code and folder, built once on a machine. Code changed under the same lock is another
        one, so a command never imports an older copy of its own project."""
        project = job.environment["project"]
        code = given[project.split("/")[1]]["sha256"]
        identity = hashlib.sha256(f"{shared}\0{code}\0{project}".encode()).hexdigest()
        folder = self.cache / "projects" / identity
        with self._only_one(f"project {identity}"):
            if not (folder / ".built").exists():
                shutil.rmtree(folder, ignore_errors=True)
                folder.mkdir(parents=True)
                try:
                    self.tools.build_project(shared, work / project, folder)
                except Exception as error:  # noqa: BLE001
                    raise EnvironmentFailed(f"could not install the project in {project}: {error}") from error
                (folder / ".built").write_text(self.clock())
            self._use(folder, held)
        return folder / ".venv" / "bin"

    def _engine(self, job: Command, bins: list[pathlib.Path]) -> dict:
        engine = {"platform": self.tools.platform(), "processor": self.tools.processor(), "machine": self.tools.machine,
                  "threads": job.threads, "thread_variables": {v: str(job.threads) for v in THREAD_VARIABLES}, "named": job.engine}
        if job.environment:
            engine["environment"] = {"python": job.environment["python"], "lock_sha256": job.environment["lock"].sha256,
                                     "pyproject_sha256": job.environment["pyproject"].sha256, **self.tools.packages(bins[-1])}
            if len(bins) > 1:  # the project's own layer: the packages it adds (the project) beside the shared ones
                engine["environment"]["packages"] = {**engine["environment"]["packages"], **self.tools.packages(bins[0])["packages"]}
        return engine

    @staticmethod
    def _variables(job: Command, work: pathlib.Path, bins: list[pathlib.Path], also: Sequence[pathlib.Path] = ()) -> dict:
        """``bins``: the environments' program folders, the one the command is in first; ``also``: folders before the
        system's that are not an environment (``python_named``)."""
        path = ":".join([*map(str, bins), *map(str, also), "/usr/bin:/bin:/usr/sbin:/sbin"])
        env = {"PATH": path, "HOME": str(work / "home"), "TMPDIR": str(work / "tmp"),
               "LANG": "en_US.UTF-8", **{v: str(job.threads) for v in THREAD_VARIABLES}}
        if bins:
            env["VIRTUAL_ENV"] = str(bins[0].parent)
        return env

    @staticmethod
    def _outputs(job: Command, work: pathlib.Path) -> dict:
        found = {}
        for name, out in job.outputs.items():
            made = work / "out" / name
            if not made.exists():
                raise Failed("exit", f"the command made no output {name}")
            size = size_of(made)
            if size > out.max_bytes:
                raise Failed("output_too_large", f"{name} is {size} bytes, {out.max_bytes} allowed")
            found[name] = {"sha256": sha256_of(made), "bytes": size, "directory": made.is_dir(), "returned": out.returned}
        return found


def tail(log: pathlib.Path, most: int = 8000) -> str:
    try:
        with open(log, "rb") as f:
            f.seek(max(0, log.stat().st_size - most))
            return f.read().decode("utf-8", "replace")
    except FileNotFoundError:
        return ""
