"""The command line for jobs: what other projects call (through `brunna service run fjotur -- job …`), and
the resident runner the host starts (`work`).

    python -m fjotur.job submit <file.json|file.yaml|->      one job, or a list of them
    python -m fjotur.job status <key, group or batch>
    python -m fjotur.job result <key> [--output <name>]      --output: that output's bytes (a folder as a tar)
    python -m fjotur.job cancel <key>
    python -m fjotur.job work --machine <name> --threads N --memory-gib G --callers a,b [--meet-at HOST:PORT]
    python -m fjotur.job unit --join HOST:PORT --name <machine.unit> --machine <name> --threads N --memory-gib G --folder DIR
                                      [--credential-file FILE]

Every answer is JSON on standard output; what is refused exits 2 with the reason. The caller is the project brunna
says is calling (``--caller-from brunna``: BRUNNA_CALLER, and nothing is taken without it), or ``owner`` when run by
hand on this machine (``--caller-from local``, the default).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import sys
import tarfile
import threading
import tomllib

from .spec import Refused
from .callers import BRUNNA_PROJECT, WAYS
from .store import Desk, Folder
from .where import folder_by, settings_here

DEFAULT_FOLDER = f"~/services/{BRUNNA_PROJECT}/jobs"


def folder_from(given: str | None, cwd: pathlib.Path, host: pathlib.Path | None = None) -> pathlib.Path:
    """--folder, else `folder` in jobs.toml where this runs (kept out of version control), else the one this machine's
    job service has by its host's settings (``host``), else the runtime's."""
    if given:
        return pathlib.Path(given).expanduser()
    settings = cwd / "jobs.toml"
    if settings.exists():
        return pathlib.Path(tomllib.loads(settings.read_text(encoding="utf-8-sig"))["folder"]).expanduser()
    if host is not None and host.exists():
        return folder_by(host)
    return pathlib.Path(DEFAULT_FOLDER).expanduser()


def handed_in(text: str):
    text = text.strip()
    if text.startswith(("{", "[")):
        return json.loads(text)
    try:
        import yaml  # a job written by hand reads better in YAML; JSON needs nothing more
    except ImportError:
        raise Refused("refused", "YAML is not read where this runs (no pyyaml): hand the job in as JSON") from None
    return yaml.safe_load(text)


def main(argv=None, environ=os.environ, out=sys.stdout, cwd: pathlib.Path | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv[argv.index("--") + 1:] if "--" in argv else []  # run: the command, every word after --
    argv = argv[:argv.index("--")] if "--" in argv else argv
    parser = argparse.ArgumentParser(description="Jobs handed in to fjotur.")
    parser.add_argument("what", choices=["submit", "run", "status", "result", "cancel", "clear", "room", "format", "hash", "work", "unit"])
    parser.add_argument("which", nargs="?", help="submit: a file (- for standard input); status: a key, group or batch (none: every job running or queued here); result, cancel: a key")
    parser.add_argument("--folder", default=None, help="where jobs are kept (default: jobs.toml here, else where this machine's job service keeps them, by its settings)")
    parser.add_argument("--files", action="store_true", help="hash: a folder's files too, each with its sha256")
    parser.add_argument("--full", action="store_true", help="status: the environment's whole package list too (left out by default)")
    parser.add_argument("--memory", type=float, help="run: GiB the command asks; room: how many jobs asking this many fit")
    parser.add_argument("--minutes", type=int, default=60, help="run: minutes it may run at most (default 60)")
    parser.add_argument("--key", default=None, help="run: the job's key (default: run- and the time)")
    parser.add_argument("--out", action="append", default=[], metavar="NAME",
                        help="run: a folder the command writes into, named {out:NAME} in the command; kept with the job")
    parser.add_argument("--output", default=None, help="result: send back this output's bytes instead of the record")
    parser.add_argument("--older-than", type=float, metavar="DAYS", help="clear: jobs that ended more than so many days ago, with their records, logs and outputs")
    parser.add_argument("--everyones", action="store_true", help="clear: every caller's, not yours alone (this machine's owner)")
    parser.add_argument("--yes", action="store_true", help="clear: do it; without it, only how many there are and how much they take is said")
    parser.add_argument("--machine", help="work: what the record calls this machine")
    parser.add_argument("--threads", type=int, help="work: threads lent to command jobs; run: threads the command uses (default 1)")
    parser.add_argument("--memory-gib", type=float, help="work: memory lent to command jobs")
    parser.add_argument("--callers", default="owner", help="work: projects whose command jobs are taken, comma separated")
    parser.add_argument("--uv", default="uv", help="work, unit: the uv that builds environments")
    parser.add_argument("--seats", type=int, default=0,
                        help="work, unit: jobs at once at most (0: as many as the threads and memory lent have room for)")
    parser.add_argument("--caller-from", choices=sorted(WAYS), default="local",
                        help="who is calling: as brunna says (BRUNNA_CALLER), or this machine's owner (run by hand)")
    parser.add_argument("--meet-at", default=None, metavar="HOST:PORT",
                        help="work: also hand jobs to the program units at the pool's meeting point there (its own program)")
    parser.add_argument("--secret-file", default=None, help="unit: the pool's shared secret (else FJOTUR_SECRET), without a credential")
    parser.add_argument("--credential-file", default=None, help="unit: this machine's credential in the pool (from `fjotur join`)")
    parser.add_argument("--join", default=None, help="unit: HOST:PORT of the pool's meeting point")
    parser.add_argument("--name", default=None, help="unit: what this unit is called (machine.unit)")
    args = parser.parse_args(argv)
    folder = Folder(folder_from(args.folder, cwd or pathlib.Path.cwd(), settings_here(environ)))
    if args.what == "work":
        return work(folder, args, environ)
    if args.what == "unit":
        return unit(args, environ)
    if args.what == "hash":  # what to give as an input's sha256: a file's, or a folder's (with --files, each file's too)
        from .spec import hash_of

        try:
            answer = hash_of(args.which or "", files=args.files)
        except Refused as e:
            print(json.dumps({"refused": e.reason, "detail": e.detail}, ensure_ascii=False), file=out)
            return 2
        print(json.dumps(answer, ensure_ascii=False, indent=1), file=out)
        return 0
    if args.what == "format":  # how a job is written: no caller or folder needed to read it
        from .spec import format_text

        out.write(format_text())
        return 0
    caller = WAYS[args.caller_from](environ)
    desk = Desk(folder)
    try:
        if caller is None:
            raise Refused("refused", "the caller is not known (brunna named none): nothing is taken in no one's name")
        if args.what == "room":  # what jobs may have here: now, usually, at most (and how many of a size fit)
            print(json.dumps(desk.room(args.memory), ensure_ascii=False, indent=1), file=out)
            return 0
        if args.what == "run":  # this folder and a command, as a job: no file to write, no tar to make
            answer = desk.submit(caller, run_job(args, command, cwd or pathlib.Path.cwd(), environ))
            print(json.dumps(answer, ensure_ascii=False, indent=1, default=str), file=out)
            print(f"its state: python -m fjotur.job status {answer['key']}", file=out)
            return 0
        if args.what == "clear":
            if args.older_than is None:
                raise Refused("refused", "clear: --older-than DAYS says which")
            print(json.dumps(desk.clear(caller, args.older_than, args.everyones, args.yes), ensure_ascii=False, indent=1), file=out)
            return 0
        if args.which is None and args.what == "status":  # no key: what runs and waits here now, one line each
            for line in open_lines(desk.open_jobs(caller)):
                print(line, file=out)
            return 0
        if args.which is None:
            raise Refused("refused", f"{args.what} needs {'a file' if args.what == 'submit' else 'a key'}")
        if args.what == "submit":
            try:
                data = handed_in(sys.stdin.read() if args.which == "-" else pathlib.Path(args.which).read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                raise Refused("refused", f"cannot read the job from {args.which}: {e}") from None
            answer = [desk.submit(caller, d) for d in data] if isinstance(data, list) else desk.submit(caller, data)
        elif args.what == "status":
            answer = desk.status(caller, args.which, args.full)
        elif args.what == "cancel":
            answer = desk.cancel(caller, args.which)
        elif args.output:
            path = desk.output(caller, args.which, args.output)
            sink = out.buffer if hasattr(out, "buffer") else out
            if path.is_dir():
                with tarfile.open(fileobj=sink, mode="w|") as tar:
                    tar.add(path, arcname=path.name)
            else:
                with open(path, "rb") as f:
                    sink.write(f.read())
            return 0
        else:
            answer = desk.result(caller, args.which)
    except Refused as e:
        print(json.dumps({"refused": e.reason, "detail": e.detail}, ensure_ascii=False), file=out)
        return 2
    print(json.dumps(answer, ensure_ascii=False, indent=1, default=str), file=out)
    return 0


def run_job(args, command: list[str], here: pathlib.Path, environ) -> dict:
    """A job of the folder the command is run from: given as a folder input (cloned for the command, which runs in it
    and changes only its own copy), with each --out a folder the job keeps."""
    import datetime
    import secrets as _secrets

    from .execute import sha256_of

    if not command:
        raise Refused("refused", "run: the command goes after --, one argument each (python -m fjotur.job run --memory 8 -- python x.py)")
    if args.memory is None:
        raise Refused("refused", "run: --memory, the GiB it may hold at most (it is stopped past that)")
    here = here.resolve()
    if here == pathlib.Path.home().resolve() or here == pathlib.Path("/"):
        raise Refused("refused", f"run: {here} would all be copied for the command: run it from the project's own folder")
    key = args.key or "run-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + _secrets.token_hex(2)
    return {"v": 1, "kind": "command", "key": key, "command": command, "workdir": "in/here",
            "inputs": {"here": {"path": str(here), "sha256": sha256_of(here)}},
            "outputs": {name: {"max_bytes": 100 * 2**30, "directory": True} for name in args.out},
            "resources": {"threads": args.threads or 1, "memory_gib": args.memory, "max_minutes": args.minutes}}


def secret_from(args, environ) -> bytes:
    if args.secret_file:
        return pathlib.Path(args.secret_file).expanduser().read_text(encoding="utf-8").strip().encode()
    secret = environ.get("FJOTUR_SECRET", "")
    if not secret:
        raise SystemExit("no secret: give --secret-file or set FJOTUR_SECRET")
    return secret.encode()


def open_lines(jobs: list[dict]) -> list[str]:
    """The jobs running or queued here, one line each: for whoever is about to start something large of their own."""
    if not jobs:
        return ["no command job is running or queued here"]
    lines = []
    for j in jobs:
        asked = f"{j['memory_gib']:g} GiB asked" if j.get("memory_gib") is not None else "memory not said"
        if j["state"] == "running":
            held = f", {j['held_gib']:g} GiB held at the last 30 s point" if j.get("held_gib") is not None else ""
            lines.append(f"{j['job']}  running  {asked}{held}")
        else:
            by = ""
            if j.get("start_by"):
                import datetime

                at = datetime.datetime.fromisoformat(j["start_by"]).astimezone().strftime("%H:%M")
                by = f" (next but {j['place'] - 1}; by {at} at the latest if only the jobs here keep it waiting)" if j["place"] > 1 \
                    else f" (next; by {at} at the latest if only the jobs here keep it waiting)"
            lines.append(f"{j['job']}  queued  {asked}{by}: {j.get('waiting') or 'in line'}")
    return lines


def ending_on_input_or_signal(memory=None) -> threading.Event:
    """Set when standard input ends (the host closing it) or the process is told to stop. Each line before that is
    what the host says of this machine's memory, for ``memory`` (``host_memory.HostMemory``)."""
    ended = threading.Event()
    ended.why = None  # how it was told: for the record of the attempts it stops

    def told(number, _frame) -> None:
        ended.why = ended.why or f"the runner was told to stop ({signal.Signals(number).name})"
        ended.set()

    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, told)

    def watch_input():
        for line in sys.stdin:
            if memory is not None:
                memory.take(line)
        ended.why = ended.why or "its host stopped it (the host was restarted or stopped)"
        ended.set()

    threading.Thread(target=watch_input, daemon=True).start()
    return ended


def work(folder: Folder, args, environ) -> int:
    """The resident runner: until standard input ends (the host closing it) or it is told to stop."""
    from .here import tools_here
    from .run import Lend, Runner

    for needed in ("machine", "threads"):
        if getattr(args, needed) is None:
            raise SystemExit(f"work needs --{needed.replace('_', '-')}")
    from .host_memory import FIRST_WORD, HostMemory

    say = lambda line: print(line, flush=True)  # noqa: E731
    folder.close(say)
    memory = HostMemory(first_word=os.environ.get(FIRST_WORD) == "1")
    ended = ending_on_input_or_signal(memory)
    units = None
    if args.meet_at:  # as the job service, a coordinator of the pool, with this run's secret from the host
        from ..transport import MeetingPointClient
        from .units import UnitServer

        coordinator = environ.get("FJOTUR_COORDINATOR", "").encode()
        if not coordinator:
            raise SystemExit("--meet-at needs FJOTUR_COORDINATOR (the host gives it)")
        host, _, port = args.meet_at.rpartition(":")
        units = UnitServer(MeetingPointClient((host, int(port)), coordinator, "c:jobs"), say=say)
        say(f"TAKING UNITS through the meeting point at {args.meet_at}")
    lend = Lend(args.threads, args.memory_gib, tuple(c for c in args.callers.split(",") if c), args.seats)
    from .run import HELD_FILE

    def held() -> str | None:  # written by the host while this machine's owner is using it
        try:
            return (folder.root / HELD_FILE).read_text(encoding="utf-8").strip() or "held"
        except FileNotFoundError:
            return None

    runner = Runner(folder, lend, tools_here(args.machine, uv=args.uv), say=say, units=units, held=held, memory=memory,
                    why_stopped=lambda: ended.why or "the runner was stopped")
    say(f"TAKING JOBS from {', '.join(lend.callers)} in {folder.root}: {lend.threads} threads, "
        + (f"{lend.memory_gib:g} GiB" if lend.memory_gib is not None else "the memory its host says is free")
        + f"; environments are built with {args.uv}")
    try:
        runner.run(until=ended.is_set, sleep=lambda s: ended.wait(s))
    finally:
        if units:
            units.close()
    say("STOPPED taking jobs")
    return 0


def unit(args, environ) -> int:
    """A program unit: lends this machine to the jobs another machine takes in, until standard input ends."""
    from .here import tools_here
    from .unit import ProgramUnit

    for needed in ("join", "name", "machine", "threads", "folder"):
        if getattr(args, needed) is None:
            raise SystemExit(f"unit needs --{needed.replace('_', '-')}")
    host, _, port = args.join.rpartition(":")
    say = lambda line: print(line, flush=True)  # noqa: E731
    folder = pathlib.Path(args.folder).expanduser()
    program = ProgramUnit(args.name, args.machine, args.threads, args.memory_gib, folder, tools_here(args.machine, uv=args.uv), say=say,
                          seats=args.seats or None)
    program.ending = ending_on_input_or_signal(program.memory)
    memory = f"{args.memory_gib:g} GiB" if args.memory_gib is not None else "the memory its host says is free"
    say(f"LENDING {args.threads} threads and {memory} of {args.machine} to command jobs, as {args.name}")
    if args.credential_file:
        import json

        from ..members import Credential

        credential = Credential.from_json(json.loads(pathlib.Path(args.credential_file).expanduser().read_text(encoding="utf-8")))
        if credential.machine != args.machine:
            raise SystemExit(f"the credential is {credential.machine}'s, not {args.machine}'s")
        program.serve((host, int(port)), credential.secret.encode(), credential.identity())
    else:
        program.serve((host, int(port)), secret_from(args, environ))
    say("STOPPED lending")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
