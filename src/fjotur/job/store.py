"""The folder jobs live in, and the caller's side of it.

One folder holds everything, and only the resident runner writes a job's state:

    requests/                        what callers drop in (written whole, then renamed): a submission or a cancel
    jobs/<caller>/<key>/job.json     the job as it was handed in
    jobs/<caller>/<key>/state.json   where it stands and its record (the runner's only)
    jobs/<caller>/<key>/out/<name>   its outputs, kept for the caller and for later jobs
    jobs/<caller>/<key>/log.txt      the command's whole output
    cache/                           inputs fetched by hash, environments built by lock

The caller's side (``Desk``) checks what it is handed and answers at once from what is there; it writes nothing but
request files, so two writers never touch one job's state.
"""

from __future__ import annotations

import datetime
import json
import os
import pathlib
import secrets
from collections.abc import Collection
from typing import Callable

from ..only_the_owners import opened, own_folders
from .spec import NAME, Refused, read

Clock = Callable[[], datetime.datetime]
ENDED = ("done", "failed", "cancelled")  # a job in one of these is not looked at again


def now_utc() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def write_whole(path: pathlib.Path, data) -> None:
    """Write a file so that no reader ever sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{secrets.token_hex(4)}.part")
    with open(part, "x", encoding="utf-8", opener=opened) as f:  # what a job runs, and what became of it, is its owner's to read
        f.write(json.dumps(data, indent=1, default=str))
    os.replace(part, path)


def read_json(path: pathlib.Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def summary(state: dict) -> dict:
    """A job's state without its record nor its environment's package list (how many packages there are is said)."""
    state = {k: v for k, v in state.items() if k not in ("record",)}
    environment = (state.get("engine") or {}).get("environment")
    if isinstance(environment, dict) and isinstance(environment.get("packages"), dict):
        left = {k: v for k, v in environment.items() if k != "packages"}
        left["packages_left_out"] = f"{len(environment['packages'])} packages: ask with full for the list"
        state["engine"] = {**state["engine"], "environment": left}
    return state


def ended_before(folder: Folder, before: datetime.datetime, callers: Collection[str] | None = None) -> list[tuple[str, str]]:
    """The jobs (caller, key) that ended before ``before``, of these callers (None: everyone's): what may be let go of. Not
    one that a job that has not ended reads from or comes after, nor one that says not when it ended."""

    def needs(caller, job) -> set:
        job = job if isinstance(job, dict) else {}
        inputs = job.get("inputs") if isinstance(job.get("inputs"), dict) else {}
        return {(caller, key) for key in (*(s.get("from") for s in inputs.values() if isinstance(s, dict)), *(job.get("after") or ()))}

    jobs = [(who.name, path) for who in (sorted(folder.jobs.iterdir()) if folder.jobs.exists() else []) if who.is_dir()
            for path in sorted(who.iterdir()) if path.is_dir()]
    wanted, found = set(), []
    for caller, path in jobs:
        state = read_json(path / "state.json") or {}
        if state.get("state") not in ENDED:
            wanted |= needs(caller, (read_json(path / "job.json") or {}).get("handed"))
            continue
        try:
            ended = datetime.datetime.fromisoformat(str(state.get("ended")))
        except ValueError:
            continue
        if (callers is None or caller in callers) and ended < before:
            found.append((caller, path.name))
    for request in folder.pending():  # handed in, and not taken in yet
        asked = read_json(request) or {}
        wanted |= needs(asked.get("caller"), asked.get("job"))
    return [one for one in found if one not in wanted]


def bytes_in(folder: pathlib.Path) -> int:
    """What the files in a folder come to; one that goes meanwhile counts for nothing."""
    total = 0
    for at, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.lstat(os.path.join(at, name)).st_size
            except OSError:
                pass
    return total


def running_log(log: pathlib.Path, most: int = 8000) -> str:
    """The end of the log from the running attempt's own first line on (``--- attempt N …``)."""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, log.stat().st_size - 4 * 2**20))
            text = f.read().decode("utf-8", "replace")
    except FileNotFoundError:
        return ""
    begun = text.rfind("--- attempt ")
    return (text[begun:] if begun >= 0 else text)[-most:]


class Folder:
    def __init__(self, root: pathlib.Path):
        self.root = root
        self.requests = root / "requests"
        self.jobs = root / "jobs"
        self.cache = root / "cache"
        self.blobs = root / "blobs"  # what `fjotur run` packs at hand-in, named by its hash; kept while an open job names it

    def close(self, say: Callable[[str], None]) -> None:
        """What was handed in, what it printed and what it made: for this account alone, wherever the folder is."""
        own_folders(self.root, ("requests", "jobs", "blobs", "runs"), say)

    def job(self, caller: str, key: str) -> pathlib.Path:
        return self.jobs / caller / key

    def state(self, caller: str, key: str):
        return read_json(self.job(caller, key) / "state.json")

    def pending(self) -> list[pathlib.Path]:
        return sorted(p for p in self.requests.glob("*.json")) if self.requests.exists() else []


class Desk:
    """What every way in (the CLI, later an MCP tool) calls: submit, status, result, cancel. Each answers at once."""

    def __init__(self, folder: Folder, callers: tuple[str, ...] | None = None, clock: Clock = now_utc):
        self.folder, self.callers, self.clock = folder, callers, clock

    def _caller(self, caller: str) -> None:
        if not NAME.match(caller):
            raise Refused("refused", f"no caller {caller!r}")
        if self.callers is not None and caller not in self.callers:
            raise Refused("refused", f"{caller} may not hand in command jobs here (they run its program on this machine)")

    @staticmethod
    def _key(key: str) -> None:
        if not NAME.match(key):
            raise Refused("refused", f"no job {key!r}: a key is letters, digits, '.', '_', '-', not starting with '.'")

    def _pending(self, caller: str, key: str):
        """What is handed in under this key and not taken in yet."""
        for request in self.folder.pending():
            r = read_json(request) or {}
            if r.get("what") == "submit" and r.get("caller") == caller and (r.get("job") or {}).get("key") == key:
                yield r["job"]

    def _drop(self, request: dict) -> None:
        stamp = self.clock().strftime("%Y%m%dT%H%M%S%f")
        write_whole(self.folder.requests / f"{stamp}-{secrets.token_hex(4)}.json", request)

    def submit(self, caller: str, data: dict) -> dict:
        self._caller(caller)
        job = read(data, self.clock())
        handed = read_json(self.folder.job(caller, job.key) / "job.json")
        if job.replaces and handed is None:  # said at once where it is plain; the runner looks again as it takes it in
            old = self.folder.state(caller, job.replaces)
            if old is None and not any(self._pending(caller, job.replaces)):
                raise Refused("refused", f"replaces: no job {job.replaces} of {caller}")
            if old is not None and old.get("state") == "running":
                raise Refused("refused", f"replaces: {job.replaces} is running; cancel it (cancel {job.replaces}) or let it end")
            if old is not None and old.get("state") in ("done", "failed", "cancelled"):
                raise Refused("refused", f"replaces: {job.replaces} has ended ({old['state']}): nothing to replace; hand this in without replaces")
        if handed is not None:
            if handed.get("digest") != job.digest:
                raise Refused("refused", f"{job.key} was handed in before with other content: a new job needs a new key")
            return self.status(caller, job.key)[0]
        for waiting in self._pending(caller, job.key):  # handed in a moment ago, perhaps in the same batch
            if read(waiting, self.clock()).digest != job.digest:
                raise Refused("refused", f"{job.key} was handed in before with other content: a new job needs a new key")
            return {"job": f"{caller}/{job.key}", "key": job.key, "state": "received"}
        self._drop({"what": "submit", "caller": caller, "job": data, "at": self.clock().isoformat()})
        return {"job": f"{caller}/{job.key}", "key": job.key, "state": "received"}

    def status(self, caller: str, which: str, full: bool = False) -> list[dict]:
        """One job by its key, or every job of a group or of a batch. Without ``full``, the environment's package list
        is left out (hundreds of lines, the same for every job of a group) and only how many there are is said."""
        self._caller(caller)
        self._key(which)
        mine = self.folder.jobs / caller
        found = []
        if (mine / which / "state.json").exists():
            found.append(self.folder.state(caller, which))
        elif mine.exists():
            found = [s for s in (read_json(p / "state.json") for p in sorted(mine.iterdir())) if s and which in (s.get("group"), s.get("batch"))]
        for request in self.folder.pending():
            r = read_json(request) or {}
            key = (r.get("job") or {}).get("key")
            handed = r.get("job") or {}
            if r.get("what") == "submit" and r.get("caller") == caller and which in (key, handed.get("group"), handed.get("batch")):
                if not any(s["key"] == key for s in found):
                    found.append({"job": f"{caller}/{key}", "key": key, "state": "received"})
        if not found:
            raise Refused("refused", f"no job, group or batch {which!r} of {caller}")
        for s in found:
            if s.get("state") == "running":  # what the attempt running now has said so far, its own line at the top
                s["log"] = running_log(self.folder.job(caller, s["key"]) / "log.txt")
        return [summary(s) if not full else {k: v for k, v in s.items() if k not in ("record",)} for s in found]

    def open_jobs(self, caller: str) -> list[dict]:
        """The jobs running or queued here, the running first, then the queued in the order they start in: every
        caller's for this machine's owner (to see what a large run of its own would crowd out), else the caller's own.
        Each: job, caller, key, state, memory_gib and threads asked, held_gib (what a running one held at its last 30 s
        point), started (a running one's attempt), waiting (why a queued one waits), place (1 for the next to start,
        among every caller's) and start_by: when it starts at the latest if nothing but the jobs here keep it waiting,
        as though they ran one at a time each for its whole max_minutes (a bound, not a forecast: they often end sooner,
        and memory other programs hold may keep it waiting longer)."""
        self._caller(caller)
        found = []
        callers = sorted(p.name for p in self.folder.jobs.iterdir()) if self.folder.jobs.exists() else []
        for who in callers:
            mine = self.folder.jobs / who
            for path in sorted(mine.iterdir()) if mine.exists() else []:
                state = read_json(path / "state.json") or {}
                if state.get("state") not in ("running", "queued"):
                    continue
                resources = ((read_json(path / "job.json") or {}).get("handed") or {}).get("resources") or {}
                last = (state.get("attempts") or [{}])[-1] if state["state"] == "running" else {}
                trace = last.get("memory") or []
                found.append({"job": state.get("job") or f"{who}/{path.name}", "caller": who, "key": path.name, "state": state["state"],
                              "memory_gib": resources.get("memory_gib"), "threads": resources.get("threads"),
                              "max_minutes": resources.get("max_minutes"), "held_gib": trace[-1][1] if trace else None,
                              "started": last.get("started"), "waiting": state.get("waiting"), "received": state.get("received") or ""})
        found.sort(key=lambda j: (j["state"] != "running", j["received"]))
        now = self.clock()
        ahead = 0.0  # seconds the jobs before this one may still take, one at a time
        for job in found:
            whole = float(job["max_minutes"] or 0) * 60
            if job["state"] == "running":
                try:
                    ran = (now - datetime.datetime.fromisoformat(job["started"])).total_seconds() if job["started"] else 0.0
                except ValueError:
                    ran = 0.0
                ahead += max(0.0, whole - ran)
        place = 0
        for job in found:
            if job["state"] == "queued":
                place += 1
                job["place"], job["start_by"] = place, (now + datetime.timedelta(seconds=ahead)).isoformat()
                ahead += float(job["max_minutes"] or 0) * 60
        return [{k: v for k, v in j.items() if k not in ("received", "max_minutes")} for j in found
                if caller == "owner" or j["caller"] == caller]

    def listed(self, caller: str) -> list[dict]:
        """This caller's jobs, small: key (as job_id), state, group, batch, when it was received."""
        self._caller(caller)
        mine, found = self.folder.jobs / caller, []
        for path in sorted(mine.iterdir()) if mine.exists() else []:
            state = read_json(path / "state.json")
            if state:
                received = state.get("received")
                try:
                    import datetime

                    at = datetime.datetime.fromisoformat(received).timestamp() if received else None
                except ValueError:
                    at = None
                found.append({"job_id": state["key"], "state": state.get("state"), "group": state.get("group"), "batch": state.get("batch"),
                              "created_at": at})
        return found

    def result(self, caller: str, key: str) -> dict:
        self._caller(caller)
        self._key(key)
        state = self.folder.state(caller, key)
        if state is None:
            return self.status(caller, key)[0]
        return state

    def output(self, caller: str, key: str, name: str) -> pathlib.Path:
        """Where an output to return is, for a way in to send back (up to the return limit, which submit checked)."""
        state = self.result(caller, key)
        out = (state.get("outputs") or {}).get(name)
        if state.get("state") != "done" or out is None:
            raise Refused("refused", f"{key} has no output {name!r} yet")
        if not out.get("returned"):
            raise Refused("refused", f"{name} is not an output to return; it stays here at {out['path']}")
        return pathlib.Path(out["path"])

    def room(self, memory_gib: float | None = None) -> dict:
        """What command jobs may have on this machine, as the job service said it last (``Runner.memory_said``): now,
        usually and at most; with ``memory_gib``, how many jobs asking that many fit at once in each."""
        said = read_json(self.folder.root / "machines.json") or {}
        here = next((m for m in said.get("machines") or [] if m.get("here")), None)
        memory = (here or {}).get("memory")
        if memory is None:
            raise Refused("refused", "the job service here has not said how much memory jobs may have (it is not running, "
                                     "or its host does not say)")
        age = self.clock().timestamp() - float(said.get("at") or 0)
        answer = {**memory, "said_s_ago": round(age), "machine": here.get("machine"),
                  "what": {"now_gib": "what a job starting now could have, beside the jobs running here",
                           "usual_gib": "what jobs could have with none of them running, as it usually is (the median since usual_since)",
                           "most_gib": "what jobs could have with nothing else running on this machine"}}
        if memory_gib is not None:
            if memory_gib <= 0:
                raise Refused("refused", "memory_gib: more than 0")
            answer["asking"] = memory_gib
            answer["fit"] = {k.removesuffix("_gib"): int(memory[k] // memory_gib) if memory.get(k) is not None else None
                             for k in ("now_gib", "usual_gib", "most_gib")}
        return answer

    def clear(self, caller: str, days: float, everyones: bool = False, sure: bool = False) -> dict:
        """The jobs that ended more than ``days`` ago, with their records, what they printed and what they made: how many
        there are of whom and how much they take, and, with ``sure``, the job service asked to let them go. A caller's own;
        ``everyones`` is for this machine's owner."""
        self._caller(caller)
        if everyones and caller != "owner":
            raise Refused("refused", "only this machine's owner lets go of others' jobs")
        if not days >= 0:
            raise Refused("refused", "--older-than: days, 0 or more")
        before = self.clock() - datetime.timedelta(days=days)
        found = ended_before(self.folder, before, None if everyones else (caller,))
        by = {who: [self.folder.job(who, key) for one, key in found if one == who] for who in sorted({who for who, _ in found})}
        said = {"ended_before": before.isoformat(), "jobs": len(found),
                "callers": {who: {"jobs": len(paths), "bytes": sum(map(bytes_in, paths))} for who, paths in by.items()}}
        if sure and found:
            self._drop({"what": "clear", "caller": caller, "everyones": everyones, "before": before.isoformat()})
        return {**said, "clear": "asked" if sure and found else "nothing to let go of" if not found else
                "not asked: their records, logs and outputs would be gone for good; say --yes to do it"}

    def cancel(self, caller: str, key: str) -> dict:
        state = self.result(caller, key)
        if state.get("state") in ("done", "failed", "cancelled"):
            return state
        self._drop({"what": "cancel", "caller": caller, "key": key, "at": self.clock().isoformat()})
        return {**{k: v for k, v in state.items() if k != "record"}, "cancel": "asked"}
