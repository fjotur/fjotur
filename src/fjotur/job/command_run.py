"""`fjotur run`: a working folder and a command, with ``--each`` a glob, made into a batch of command jobs.

    fjotur run [options] [--each 'data/*.h5ad'] [--in name=path]... -- python -m pkg.score {each} {out:scores/}
    fjotur run [options] --each-number 0..23 -- python -m pkg.part {each}/24 {out:result/}
    fjotur wait <batch>        follow a batch again
    fjotur get <batch>         what is done, into ./fjotur-out/<batch>/<item>/, each with a record beside it
    fjotur cancel <batch>

What is handed in is a plan, shown first: the code (the folder as it is on disk, ``pack``), the environment, the items,
what comes back and where. Small ones go in once shown; larger ones wait for Enter; a terminal no one types at needs
``--yes``. The batch is named by the plan's hash, so handing the same plan in again finds the same jobs and does
nothing twice (``--again`` makes it another plan). The jobs go to the job service on this machine, as the owner.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import secrets
import shutil
import subprocess
import sys
import time
import tomllib
from collections.abc import Sequence
from typing import Callable

from .execute import sha256_of
from .pack import GitListing, Listing, NamedListing, Refused as PackRefused, Undecided, snapshot
from .spec import NAME, Refused
from .store import Desk, Folder

OUT = re.compile(r"\{out:([^}]*)\}")
SMALL_ITEMS, SMALL_BYTES = 3, 100 * 2**20  # shown, then handed in without Enter
LOUD_ITEMS, LOUD_BYTES = 20, 2**30  # a line of its own in the plan
MAX_ITEMS = 1000
FOLDER_MOST = 64 * 2**30  # a folder given with --in: data, not code, so no code-sized limit
PLATFORMS = ("macos-arm64", "linux-x86_64", "linux-arm64", "macos-x86_64")  # where program units run
ENDED = ("done", "failed", "cancelled")
UNSAFE = re.compile(r'[:*?"<>|\\]')
PYTHON_WORD = re.compile(r"(python|pip)(3(\.\d+)?)?")  # a command that would want a project's own Python


class Stop(Exception):
    """Nothing is handed in; the reason is said and the command ends with 2."""


@dataclasses.dataclass
class Plan:
    batch: str
    digest: str
    jobs: list[dict]
    items: list[str]  # each item's name: its path from here, or "1" for a single job
    code: dict  # root, workdir, files, bytes, sha256, untracked, untracked_went, skipped, left, tar
    environment: dict | None
    inputs_bytes: int  # what the items and shared inputs add up to
    unique_bytes: int  # the same file counted once
    outputs: dict  # name -> directory?
    warnings: list[str]


def _sha_file(path: pathlib.Path, hashes: Hashes | None = None) -> tuple[str, int]:
    if hashes is not None:
        known = hashes.get(path)
        if known:
            return known
    hashed, size = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            hashed.update(chunk)
            size += len(chunk)
    if hashes is not None:
        hashes.put(path, hashed.hexdigest(), size)
    return hashed.hexdigest(), size


class Hashes:
    """Files hashed before, by where they are, their size, when they last changed and their inode: a large input is not
    read again at each hand-in. A file changed in a way none of these shows (rare) would be handed in with its old
    hash; the job service reads the file against that hash before running, so the job then fails (input_mismatch)
    rather than running on what was not handed in."""

    MOST = 20_000

    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        try:
            self._known = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._known = {}

    @staticmethod
    def _mark(stat: os.stat_result) -> list:
        return [stat.st_size, stat.st_mtime_ns, stat.st_ino]

    def get(self, path: pathlib.Path) -> tuple[str, int] | None:
        found = self._known.get(str(path.resolve()))
        if not found:
            return None
        try:
            mark = self._mark(path.stat())
        except OSError:
            return None
        return (found["sha256"], mark[0]) if found["mark"] == mark else None

    def put(self, path: pathlib.Path, sha: str, size: int) -> None:
        try:
            self._known[str(path.resolve())] = {"sha256": sha, "mark": self._mark(path.stat())}
        except OSError:
            return
        if len(self._known) > self.MOST:  # the oldest first: dicts keep the order things were put in
            self._known = dict(list(self._known.items())[-self.MOST:])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_name(self.path.name + f".{secrets.token_hex(4)}")
        part.write_text(json.dumps(self._known), encoding="utf-8")
        os.replace(part, self.path)


def _git_root(cwd: pathlib.Path, run) -> pathlib.Path | None:
    try:
        done = run(["git", "-C", str(cwd), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    except FileNotFoundError:  # not installed: a folder outside any repository needs none
        if any((at / ".git").exists() for at in (cwd, *cwd.parents)):
            raise Stop("this folder is in a git repository, and git is not installed here, so which files are its own cannot be "
                       "told: install git, or run this from a copy of the folder outside it") from None
        return None
    return pathlib.Path(done.stdout.strip()) if done.returncode == 0 and done.stdout.strip() else None


def _environment_root(cwd: pathlib.Path, root: pathlib.Path) -> pathlib.Path | None:
    here = cwd
    while True:
        if (here / "pyproject.toml").exists():
            return here
        if here == root or here.parent == here:
            return None
        here = here.parent


def _python_of(env_root: pathlib.Path, root: pathlib.Path, pyproject: dict, given: str | None) -> str:
    if given:
        return given
    for folder in (env_root, root):
        if (folder / ".python-version").exists():
            return (folder / ".python-version").read_text(encoding="utf-8").split()[0]
    found = re.search(r">=\s*(\d+\.\d+)", str(pyproject.get("project", {}).get("requires-python", "")))
    if found:
        return found.group(1)
    raise Stop("which Python the environment is built with is not said: give --python 3.12 (or a .python-version file)")


def environment_of(cwd: pathlib.Path, root: pathlib.Path, python: str | None, run) -> tuple[dict | None, list[str]]:
    """The environment block from the nearest pyproject.toml up to the root, or None with none; what to warn of."""
    env_root = _environment_root(cwd, root)
    if env_root is None:
        return None, ["no pyproject.toml here or above: the command runs with the machine's own programs only"]
    text = (env_root / "pyproject.toml").read_text(encoding="utf-8")
    pyproject = tomllib.loads(text)
    if not (env_root / "uv.lock").exists():
        raise Stop(f"{env_root / 'pyproject.toml'} has no uv.lock beside it: run `uv lock` there first")
    if "workspace" in pyproject.get("tool", {}).get("uv", {}):
        raise Stop("a uv workspace is not taken yet: run from a project that is not one")
    if re.search(r"setuptools[-_]scm|hatch-vcs|vcs-versioning", text):
        raise Stop("the project takes its version from git (setuptools-scm or hatch-vcs), and the code goes without .git: "
                   "give it a fixed version")
    checked = run(["uv", "lock", "--check"], cwd=str(env_root), capture_output=True, text=True)
    if checked.returncode != 0:
        raise Stop(f"uv.lock does not match pyproject.toml in {env_root}: run `uv lock` there ({checked.stderr.strip()[-300:]})")
    rel = env_root.relative_to(root).as_posix()
    pyproject_sha, _ = _sha_file(env_root / "pyproject.toml")
    lock_sha, _ = _sha_file(env_root / "uv.lock")
    environment = {"python": _python_of(env_root, root, pyproject, python),
                   "pyproject": {"path": str(env_root / "pyproject.toml"), "sha256": pyproject_sha},
                   "lock": {"path": str(env_root / "uv.lock"), "sha256": lock_sha}}
    warnings = []
    if "build-system" in pyproject:
        environment["project"] = "in/code" if rel == "." else f"in/code/{rel}"
        backend = str(pyproject["build-system"].get("build-backend", ""))
        if any(word in backend for word in ("maturin", "scikit_build", "mesonpy", "setuptools_rust")):
            warnings.append(f"the project is built with {backend}: each machine needs a compiler for it")
    elif pyproject.get("project", {}).get("scripts"):
        warnings.append("[project.scripts] are not installed without a [build-system]: use `python -m module`")
    return environment, warnings


def _numbers(given: str) -> list[int]:
    """``A..B``: every whole number from A to B, both in."""
    found = re.fullmatch(r"(\d+)\.\.(\d+)", given.strip())
    if not found or int(found.group(1)) > int(found.group(2)):
        raise Stop(f"--each-number {given!r}: A..B, whole numbers, A not above B (0..23 is 24 items)")
    first, last = int(found.group(1)), int(found.group(2))
    if last - first + 1 > MAX_ITEMS:
        raise Stop(f"--each-number {given!r} is {last - first + 1} items; {MAX_ITEMS} at most in one batch")
    return list(range(first, last + 1))


def expand_each(cwd: pathlib.Path, pattern: str) -> list[pathlib.Path]:
    found = sorted(p for p in cwd.glob(pattern)
                   if p.is_file() and not p.is_symlink() and not any(part.startswith(".") for part in p.relative_to(cwd).parts))
    if not found:
        raise Stop(f"--each {pattern!r} matches no file here")
    if len(found) > MAX_ITEMS:
        raise Stop(f"--each {pattern!r} matches {len(found)} files; {MAX_ITEMS} at most in one batch")
    return found


def _folder_input(folder: pathlib.Path, name: str, blobs: pathlib.Path) -> dict:
    """A folder every item gets, packed as the code is (the same files, the same bytes: one copy a machine), and
    unpacked at in/<name>: what a program reads under it keeps the folder's own paths."""
    from .pack import choose, pack

    blobs.mkdir(parents=True, exist_ok=True)
    listed = NamedListing().list(folder)
    going, _ = choose(folder, listed, untracked=None)
    spare = blobs / f".packing-{secrets.token_hex(4)}.tgz"
    try:
        sha, files, total = pack(folder, going, spare, max_total=FOLDER_MOST, max_file=FOLDER_MOST, level=1)  # data: quick
    except BaseException:
        spare.unlink(missing_ok=True)
        raise
    tar = blobs / f"{sha}.tgz"
    os.replace(spare, tar)
    return {"source": {"path": str(tar), "sha256": sha, "unpack": True}, "sha256": sha, "bytes": total,
            "files": [f[0] for f in files], "folder": True}


def make_plan(cwd: pathlib.Path, argv: list[str], a, listing: Listing, root: pathlib.Path, blobs: pathlib.Path,
              untracked: bool | None, run, here_platform: str, hashes: Hashes | None = None) -> Plan:
    if not argv:
        raise Stop("no command: put it after --, e.g. fjotur run --each 'data/*.csv' -- python score.py {each} {out:result.csv}")
    command = list(argv)
    outputs: dict[str, bool] = {}
    for n, word in enumerate(command):
        for name in OUT.findall(word):
            plain = name.rstrip("/")
            if not NAME.match(plain):
                raise Stop(f"{{out:{name}}}: an output's name is letters, digits, '.', '_', '-'")
            outputs[plain] = outputs.get(plain, False) or name.endswith("/")
        command[n] = OUT.sub(lambda m: "{out:" + m.group(1).rstrip("/") + "}", word)
    each_used = any("{each}" in w for w in command)
    numbers = _numbers(a.each_number) if a.each_number else None
    if a.each and numbers is not None:
        raise Stop("--each (a file an item) or --each-number (a number an item), not both")
    if (a.each or numbers is not None) and not each_used:
        raise Stop("--each is given but the command has no {each}")
    if each_used and not a.each and numbers is None:
        raise Stop("the command has {each} but no --each 'pattern' (or --each-number A..B) is given")
    if a.each:
        command = [w.replace("{each}", "{in:each}") for w in command]

    shared: dict[str, dict] = {}
    apart: set[str] = set()
    for given in a.inputs:
        name, _, path = given.partition("=")
        if not NAME.match(name) or name in ("each", "code") or not path:
            raise Stop(f"--in {given!r}: name=path, the name letters, digits, '.', '_', '-' (not each or code)")
        file = (cwd / path).resolve()
        if file.is_dir():
            shared[name] = _folder_input(file, name, blobs)
            if file.is_relative_to(root):
                apart |= {(file / p).relative_to(root).as_posix() for p in shared[name]["files"]}
            continue
        if not file.is_file():
            raise Stop(f"--in {name}: {path} is neither a file nor a folder")
        sha, size = _sha_file(file, hashes)
        shared[name] = {"source": {"path": str(file), "sha256": sha, "file_name": file.name}, "sha256": sha, "bytes": size}
        if file.is_relative_to(root):
            apart.add(file.relative_to(root).as_posix())
    for word in command:
        for side, name in re.findall(r"\{(in|out):([^}]*)\}", word):
            if side == "in" and name not in shared and name != "each":
                raise Stop(f"the command names {{in:{name}}}, but no --in {name}=path is given")

    each = expand_each(cwd, a.each) if a.each else []
    apart |= {p.resolve().relative_to(root).as_posix() for p in each if p.resolve().is_relative_to(root)}
    blobs.mkdir(parents=True, exist_ok=True)
    spare = blobs / f".packing-{secrets.token_hex(4)}.tgz"
    try:
        packed = snapshot(root, listing, spare, untracked=untracked, allowed=set(a.allow_file), apart=apart)
    except BaseException:
        spare.unlink(missing_ok=True)
        raise
    tar = blobs / f"{packed.sha256}.tgz"
    os.replace(spare, tar)
    environment, warnings = environment_of(cwd, root, a.python, run)
    if environment is None and PYTHON_WORD.fullmatch(pathlib.PurePath(command[0]).name):
        warnings.append(f"{command[0]} with no project is the machine's own: macOS has no `python` (its `python3` is the "
                        "system's old one), so a Python script wants a pyproject.toml and uv.lock beside it")
    rel = cwd.relative_to(root).as_posix()
    workdir = "in/code" if rel == "." else f"in/code/{rel}"

    items, sized = [], {}
    for path in each:
        sha, size = _sha_file(path, hashes)
        sized[sha] = size
        items.append((UNSAFE.sub("_", path.relative_to(cwd).as_posix()), {"path": str(path.resolve()), "sha256": sha,
                                                                          "file_name": path.name}))
    if numbers is not None:
        items = [(str(number), None) for number in numbers]
    if not items:
        items = [("1", None)]
    for s in shared.values():
        sized[s["sha256"]] = s["bytes"]
    platforms = [here_platform] if a.same_conditions else (a.platform or list(PLATFORMS))
    manifest = {"v": 1, "command": command, "workdir": workdir, "code": packed.sha256, "environment": environment and {
        k: (v["sha256"] if isinstance(v, dict) else v) for k, v in environment.items()},
        "items": [[n, i and i["sha256"]] for n, i in items], "shared": {k: v["sha256"] for k, v in sorted(shared.items())},
        "outputs": outputs, "threads": a.threads, "memory_gib": a.memory, "max_minutes": a.max_minutes, "platforms": platforms,
        "same_conditions": a.same_conditions, "again": secrets.token_hex(8) if a.again else None,
        **({"effects": "external"} if a.effects == "external" else {})}
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    batch = f"run-{digest[:12]}"
    jobs = []
    for n, (name, item) in enumerate(items, 1):
        inputs = {"code": {"path": str(tar), "sha256": packed.sha256, "unpack": True},
                  **{k: v["source"] for k, v in shared.items()}}
        if item:
            inputs["each"] = item
        argv = [w.replace("{each}", name) for w in command] if numbers is not None else command  # the item's own number
        job = {"v": 1, "kind": "command", "key": f"{batch}-{n:04d}", "batch": batch, "command": argv, "workdir": workdir,
               "inputs": inputs, "outputs": {o: {"max_bytes": a.max_output_mib * 2**20, "directory": d} for o, d in outputs.items()},
               "resources": {"threads": a.threads, "memory_gib": a.memory, "max_minutes": a.max_minutes},
               "requires": {"platform": platforms[0] if len(platforms) == 1 else platforms}}
        if environment:
            job["environment"] = environment
        if a.same_conditions:
            job["group"] = batch
        if a.effects == "external":
            job["effects"] = "external"
        jobs.append(job)
    each_bytes = sum(sized.get(i["sha256"], 0) for _, i in items if i)
    total = each_bytes + sum(s["bytes"] for s in shared.values()) * len(items)
    code = {"root": str(root), "workdir": workdir, "files": len(packed.files), "bytes": packed.total, "sha256": packed.sha256,
            "untracked": list(packed.untracked), "untracked_went": packed.untracked_went, "skipped": packed.skipped,
            "left": list(packed.left), "tar": str(tar),
            "largest": [[p, b] for p, b, _, _ in sorted(packed.files, key=lambda f: -f[1])[:5]]}
    return Plan(batch, digest, jobs, [n for n, _ in items], code, environment, total, sum(sized.values()) + packed.total,
                outputs, warnings)


def small(plan: Plan, a) -> bool:
    return (len(plan.jobs) <= SMALL_ITEMS and plan.unique_bytes <= SMALL_BYTES and not plan.code["untracked_went"]
            and not a.allow_file and not a.confirm and a.effects != "external")


def machine_lines(said: dict | None, plan: Plan, a, now: float) -> list[str]:
    """A line a machine the job service has: whether it can take these items, and why not."""
    if not said or now - float(said.get("at", 0)) > 60:
        return ["machines  the job service has not said which it has (is it running on this machine?)"]
    platform = plan.jobs[0]["requires"]["platform"]
    platforms = platform if isinstance(platform, list) else [platform]
    lines = []
    for m in said.get("machines") or []:
        name = f"{m['machine']}" + ("" if m.get("here") else f" ({m['name']})")
        why = (f"its platform is {m['platform']}" if m["platform"] not in platforms
               else f"lends {m['threads']} threads, an item asks {a.threads}" if a.threads > m["threads"]
               else f"lends {m['memory_gib']:g} GiB, an item asks {a.memory:g}" if m.get("memory_gib") is not None and a.memory > m["memory_gib"]
               else m["held"] if m.get("held") else None)
        at_once = min(m.get("seats") or 1, m["threads"] // a.threads,
                      int(m["memory_gib"] // a.memory) if a.memory and m.get("memory_gib") is not None else m["threads"])
        lines.append(f"          {name}: " + (f"no: {why}" if why else f"yes, up to {at_once} at once ({m['platform']})"))
    lines.append("          cards: not lent to command jobs yet")
    return ["machines" + lines[0][8:]] + lines[1:] if lines else lines


def shown(plan: Plan, a, said_machines: dict | None = None, now: float | None = None) -> list[str]:
    mib = lambda b: f"{b / 2**20:.1f} MiB"  # noqa: E731
    c = plan.code
    platform = plan.jobs[0]["requires"]["platform"]
    lines = [f"This runs as you, on your machines ({', '.join(platform if isinstance(platform, list) else [platform])}), "
             "with no sandbox: it can read and write whatever your account can. Building the environment runs the "
             "packages' own install steps too.",
             f"batch     {plan.batch}: "
             + ("a comparison: every item with what the first ran with (platform, processor, threads, environment)"
                if a.same_conditions else "a batch: its items may go to different machines"),
             f"code      {c['files']} files, {mib(c['bytes'])}, from {c['root']}; runs in {c['workdir']}",
             f"          new files not in git: {len(c['untracked'])}" + (" (they go)" if c["untracked_went"] else " (they stay)")
             + f"; ignored: {c['skipped']}" + (f"; sent apart or left out: {len(c['left'])}" if c["left"] else "")]
    if plan.environment:
        e = plan.environment
        lines.append(f"python    {e['python']}, from {pathlib.Path(e['pyproject']['path']).parent}"
                     + (f"; the project installed from {e['project']}" if e.get("project") else ""))
    n = len(plan.items)
    if n == 1 and plan.items[0] == "1":
        lines.append("items     1")
    else:
        names = plan.items if (a.verbose or n <= 20) else plan.items[:1] + ["…"] + plan.items[-1:]
        lines.append(f"items     {n}: " + ", ".join(names))
    lines.append(f"moving    {mib(plan.inputs_bytes)} of inputs ({mib(plan.unique_bytes)} once each, code included)")
    lines.append(f"each      {a.threads} threads, {a.memory:g} GiB, at most {a.max_minutes:g} minutes")
    back = ", ".join(f"{o}/" if d else o for o, d in plan.outputs.items()) or "nothing (no {out:…})"
    lines.append(f"back      {back}, into ./fjotur-out/{plan.batch}/<item>/ with `fjotur get {plan.batch}`")
    if n >= LOUD_ITEMS or plan.unique_bytes >= LOUD_BYTES:
        lines.append(f"!         {n} items, {mib(plan.unique_bytes)}: look the list over before Enter")
    lines += machine_lines(said_machines, plan, a, time.time() if now is None else now)
    lines += [f"note      {w}" for w in plan.warnings]
    return lines


def follow(desk: Desk, caller: str, batch: str, say, sleep=time.sleep, every: float = 2.0, output: bool = False,
           keys: Sequence[str] | None = None) -> int:
    """Say how the batch stands each time that changes, until every job has ended. ``output``: also each new line the
    running jobs write, after their key. ``keys``: only these of the batch."""
    said, read_to = None, {}
    try:
        while True:
            states = [s for s in desk.status(caller, batch) if keys is None or s["key"] in keys]
            if output:
                for s in states:
                    _say_new_lines(desk, caller, s["key"], read_to, say)
            counts: dict[str, int] = {}
            where: dict[str, int] = {}
            for s in states:
                counts[s.get("state", "?")] = counts.get(s.get("state", "?"), 0) + 1
                if s.get("state") == "running" and s.get("attempts"):
                    device = s["attempts"][-1].get("device", "?")
                    where[device] = where.get(device, 0) + 1
            line = "  ".join(f"{k} {v}" for k, v in sorted(counts.items())) + (
                "   running on " + ", ".join(f"{d} {n}" for d, n in sorted(where.items())) if where else "")
            if line != said:
                say(f"{time.strftime('%H:%M:%S')}  {line}")
                said = line
            if all(s.get("state") in ENDED for s in states):
                failed = [s for s in states if s.get("state") == "failed"]
                for s in failed[:5]:
                    say(f"  {s['key']} failed: {s.get('reason')}: {(s.get('detail') or '')[:200]}")
                say(f"get the results: fjotur get {batch}")
                return 1 if failed else 0
            sleep(every)
    except KeyboardInterrupt:
        say(f"stopped watching; the jobs go on. Again: fjotur wait {batch}   cancel: fjotur cancel {batch}")
        return 0


def _say_new_lines(desk: Desk, caller: str, key: str, read_to: dict, say) -> None:
    """What the job's log has grown by since last read, each whole line after the job's key."""
    log = desk.folder.job(caller, key) / "log.txt"
    try:
        with open(log, "rb") as f:
            f.seek(read_to.get(key, 0))
            grown = f.read()
    except OSError:
        return
    whole = grown[: grown.rfind(b"\n") + 1]
    read_to[key] = read_to.get(key, 0) + len(whole)
    for line in whole.decode("utf-8", "replace").splitlines():
        say(f"{key}  {line}")


def canary_sized(state: dict, a, job: dict) -> dict:
    """``job`` reserving what the canary was seen to need (its memory at its peak, with a quarter more, and no more than
    --memory) and, unless --max-minutes was given, twice the time it took (at least a minute)."""
    resources = dict(job["resources"])
    peak = state.get("peak_memory_gib") or 0.0
    if peak > 0:
        resources["memory_gib"] = min(a.memory, max(0.1, round(peak * 1.25 + 0.05, 1)))
    attempt = (state.get("attempts") or [{}])[-1]
    if a.max_minutes_given is None and attempt.get("started") and attempt.get("ended"):
        import datetime

        took = (datetime.datetime.fromisoformat(attempt["ended"]) - datetime.datetime.fromisoformat(attempt["started"])).total_seconds()
        resources["max_minutes"] = max(1.0, round(took * 2 / 60 + 0.5))
    return {**job, "resources": resources}


def get(desk: Desk, caller: str, batch: str, dest: pathlib.Path, runs: pathlib.Path, say) -> int:
    names = (json.loads((runs / f"{batch}.json").read_text(encoding="utf-8")).get("items")
             if (runs / f"{batch}.json").exists() else None)
    took = waiting = 0
    for s in sorted(desk.status(caller, batch), key=lambda s: s["key"]):
        if s.get("state") != "done":
            waiting += s.get("state") not in ENDED
            continue
        n = int(s["key"].rsplit("-", 1)[1])
        item = names[n - 1] if names and n <= len(names) else s["key"]
        into = dest / batch / item
        record = dest / batch / f"{item}.json"
        if record.exists():
            continue  # taken before
        into.mkdir(parents=True, exist_ok=True)
        for name, out in (s.get("outputs") or {}).items():
            source = pathlib.Path(out["path"])
            part = into / f".{name}.part-{secrets.token_hex(4)}"
            if source.is_dir():
                shutil.copytree(source, part)
            else:
                shutil.copyfile(source, part)
            if sha256_of(part) != out["sha256"]:
                shutil.rmtree(part, ignore_errors=True) if part.is_dir() else part.unlink()
                raise Stop(f"{item}: {name} is not what was recorded (sha256): not taken")
            target = into / name
            if target.exists():
                shutil.rmtree(target) if target.is_dir() else target.unlink()
            os.replace(part, target)
        last = (s.get("attempts") or [{}])[-1]
        engine = s.get("engine") or {}
        record.write_text(json.dumps({"job": s["key"], "machine": last.get("device"), "attempt": len(s.get("attempts") or []),
                                      "platform": engine.get("platform"), "processor": engine.get("processor"),
                                      "thread_variables": engine.get("thread_variables"),
                                      "packages": (engine.get("environment") or {}).get("packages"),
                                      "peak_memory_gib": s.get("peak_memory_gib"), "command": s.get("command"),
                                      "outputs": {k: v.get("sha256") for k, v in (s.get("outputs") or {}).items()},
                                      "started": last.get("started"), "ended": s.get("ended")},
                                     ensure_ascii=False, indent=1), encoding="utf-8")
        took += 1
    say(f"took {took} into {dest / batch}" + (f"; {waiting} not done yet" if waiting else ""))
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fjotur run", description="Run a command on your machines, once or for each file.")
    p.add_argument("--each", default=None, help="a glob from here, quoted: one item for each file ({each} in the command)")
    p.add_argument("--each-number", default=None, metavar="A..B",
                   help="one item for each whole number from A to B ({each} in the command is the number)")
    p.add_argument("--in", dest="inputs", action="append", default=[], metavar="NAME=PATH", help="a file every item gets ({in:NAME})")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--memory", type=float, default=None, metavar="GIB", help="what one item needs at most (required)")
    p.add_argument("--max-minutes", dest="max_minutes_given", type=float, default=None, metavar="MINUTES", help="default 60")
    p.add_argument("--canary", action="store_true",
                   help="run the first item alone; hand the rest in only if it worked, reserving what it was seen to need")
    p.add_argument("--effects", choices=("local_outputs", "external"), default="local_outputs",
                   help="external: it may change things outside its outputs, so it is never run again unasked")
    p.add_argument("--follow", action="store_true", help="also show what the running jobs write, as they write it")
    p.add_argument("--max-output-mib", type=int, default=1024, help="what one output may be at most")
    p.add_argument("--python", default=None, help="the environment's Python (else .python-version or requires-python)")
    p.add_argument("--platform", action="append", default=[], help="only these (macos-arm64, linux-x86_64, …); default: any")
    p.add_argument("--same-conditions", action="store_true", help="every item on this machine's platform, with what the first ran with")
    p.add_argument("--include-untracked", action="store_true")
    p.add_argument("--exclude-untracked", action="store_true")
    p.add_argument("--include", action="append", default=[], metavar="PATH", help="outside git: what goes as code")
    p.add_argument("--allow-file", action="append", default=[], metavar="PATH", help="a secret-looking file that must go anyway")
    p.add_argument("--dry-run", action="store_true", help="show the plan; hand nothing in")
    p.add_argument("--yes", action="store_true", help="hand it in without asking (needed where no one types)")
    p.add_argument("--confirm", action="store_true", help="ask before a small one too")
    p.add_argument("--again", action="store_true", help="hand in the same plan once more, as a new batch")
    p.add_argument("--detach", action="store_true", help="hand it in and come back; follow later with fjotur wait")
    p.add_argument("--json", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--folder", default=None, help="the job service's folder (default: as `fjotur jobs` finds it)")
    return p


def main(argv: list[str], cwd: pathlib.Path | None = None, out=sys.stdout, ask: Callable[[str], str] = input,
         interactive: bool | None = None, run=subprocess.run, here_platform: str | None = None, sleep=time.sleep,
         caller: str = "owner", host: pathlib.Path | None = None) -> int:
    """``what``: run, wait, get, cancel (the first word). ``host``: this machine's host's settings, whose job service the
    jobs go to where neither --folder nor a jobs.toml says another."""
    from .__main__ import folder_from
    from .where import no_one_takes, service_runs

    say = lambda line="": print(line, file=out, flush=True)  # noqa: E731
    what, argv = argv[0], argv[1:]
    cwd = (cwd or pathlib.Path.cwd()).resolve()
    interactive = sys.stdin.isatty() if interactive is None else interactive
    if what in ("wait", "get", "cancel"):
        p = argparse.ArgumentParser(prog=f"fjotur {what}")
        p.add_argument("batch")
        p.add_argument("--dest", default="fjotur-out")
        p.add_argument("--folder", default=None)
        a = p.parse_args(argv)
        folder = Folder(folder_from(a.folder, cwd, host))
        desk = Desk(folder)
        try:
            if what == "wait":
                return follow(desk, caller, a.batch, say, sleep)
            if what == "get":
                return get(desk, caller, a.batch, cwd / a.dest, folder.root / "runs", say)
            asked = [desk.cancel(caller, s["key"]) for s in desk.status(caller, a.batch) if s.get("state") not in ENDED]
            say(f"cancel asked for {len(asked)} of {a.batch}")
            return 0
        except (Refused, Stop) as e:
            say(f"fjotur {what}: {getattr(e, 'detail', None) or e}")
            return 2
    before, command = _split(argv)
    a, extra = parser().parse_known_args(before)
    a.max_minutes = 60.0 if a.max_minutes_given is None else a.max_minutes_given
    try:
        if a.memory is None:
            raise Stop("--memory GIB: what one item needs at most, so that machines are not given more than they hold")
        if a.include_untracked and a.exclude_untracked:
            raise Stop("--include-untracked or --exclude-untracked, not both")
        if extra:
            raise Stop(f"{len(extra)} words before -- that are not options ({' '.join(extra[:3])} …): "
                       "a glob the shell expanded? put it in quotes: --each 'data/*.h5ad'")
        if host is not None and a.folder is None and not (cwd / "jobs.toml").exists() and (why := no_one_takes(host)) \
                and (host.exists() or not service_runs(folder_from(None, cwd))):  # one may run by settings no one noted
            raise Stop(f"not handed in: {why}")  # before anything is packed: it would only wait
        root = _git_root(cwd, run)
        listing: Listing = GitListing(run) if root else NamedListing(tuple(a.include))
        root = root or cwd
        folder = Folder(folder_from(a.folder, cwd, host))
        untracked = True if a.include_untracked else False if a.exclude_untracked else None
        if here_platform is None:
            from .here import tools_here
            here_platform = tools_here("here").platform()
        try:
            hashes = Hashes(folder.root / "runs" / "hashes.json")
            plan = make_plan(cwd, command, a, listing, root, folder.blobs, untracked, run, here_platform, hashes)
        except Undecided as e:
            if not interactive or a.json:
                raise Stop(f"{len(e.untracked)} new files not in git ({', '.join(e.untracked[:5])}"
                           f"{' …' if len(e.untracked) > 5 else ''}): say --include-untracked or --exclude-untracked") from None
            say(f"{len(e.untracked)} new files are not in git: " + ", ".join(e.untracked[:10]) + (" …" if len(e.untracked) > 10 else ""))
            take = ask("take them too? [y/N] ").strip().lower() in ("y", "yes")
            plan = make_plan(cwd, command, a, listing, root, folder.blobs, take, run, here_platform, hashes)
        hashes.save()
        if a.json:
            say(json.dumps({"batch": plan.batch, "digest": plan.digest, "items": plan.items, "code": plan.code,
                            "environment": plan.environment, "outputs": plan.outputs, "warnings": plan.warnings,
                            "jobs": len(plan.jobs)}, ensure_ascii=False))
        else:
            from .run import MACHINES_FILE
            from .store import read_json

            for line in shown(plan, a, read_json(folder.root / MACHINES_FILE)):
                say(line)
        if a.dry_run:
            return 0
        if not a.yes:
            if not interactive:
                raise Stop("nothing handed in: no one is here to say yes; add --yes")
            if not small(plan, a) and ask("hand it in? [Enter / Ctrl-C] ") not in ("",):
                raise Stop("nothing handed in")
        desk = Desk(folder)
        runs = folder.root / "runs"
        runs.mkdir(parents=True, exist_ok=True)
        (runs / f"{plan.batch}.json").write_text(json.dumps({"items": plan.items, "digest": plan.digest, "cwd": str(cwd)},
                                                            ensure_ascii=False), encoding="utf-8")
        say("handing in; Ctrl-C now leaves what is in so far in, and `fjotur cancel` takes it back")
        rest = plan.jobs
        if a.canary and len(plan.jobs) > 1:
            first, rest = plan.jobs[0], plan.jobs[1:]
            desk.submit(caller, first)
            say(f"the first item alone first: {first['key']}")
            if follow(desk, caller, plan.batch, say, sleep, output=a.follow, keys=[first["key"]]) != 0:
                say(f"the first item did not work: the other {len(rest)} are not handed in")
                return 1
            seen = desk.status(caller, first["key"])[0]
            rest = [canary_sized(seen, a, job) for job in rest]
            r = rest[0]["resources"]
            say(f"it worked: the other {len(rest)} reserve {r['memory_gib']:g} GiB and {r['max_minutes']:g} minutes each")
        for job in rest:
            desk.submit(caller, job)
        say(f"handed in: {plan.batch} ({len(plan.jobs)} jobs)")
        say("closing this only stops watching; the jobs go on")
        say(f"cancel: fjotur cancel {plan.batch}")
        if a.detach or a.json:
            return 0
        return follow(desk, caller, plan.batch, say, sleep, output=a.follow)
    except (Stop, PackRefused) as e:
        say(f"fjotur run: {e}")
        return 2
    except Refused as e:
        say(f"fjotur run: {e.detail}")
        return 2
    except KeyboardInterrupt:
        say("nothing more handed in")
        return 130


def _split(argv: list[str]) -> tuple[list[str], list[str]]:
    """The options before ``--``, and the command after it."""
    if "--" not in argv:
        return argv, []
    i = argv.index("--")
    return argv[:i], argv[i + 1:]
