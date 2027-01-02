"""The host's command line.

    python -m fjotur.host plan --settings host.toml [--build]
    FJOTUR_SECRET=... python -m fjotur.host run --settings host.toml [--build]

``plan`` takes stock of the machine and prints the workers the settings make of it (or proposes units, where the
settings name none), the front where this machine runs it, and the units it cannot run, with why. ``run`` starts
them and keeps them running until its standard input ends, or, with ``--forever`` (under a service manager), until
it is told to stop. The secret and the front's key come from files the settings name, else from the environment. The stock is taken in a process of its own: asking a card what it offers opens it,
and a resident host should not hold a card for that.
"""

from __future__ import annotations

import argparse
import atexit
import dataclasses
import json
import os
import pathlib
import platform
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Callable, Mapping

from ..job.run import HELD_FILE
from .owner import Holding, Yielding, conditions_for, driver_needed, idle_clock_for
from .watchdog import FrontWatch
from .follow import Followed
from .no_pool import least_given_gib, waits_for
from .plan import COMMANDS, lendable, memory_settings, on_card, pause_file_of, plan, propose, read_settings, unknown_left_out, unused, with_uv
from .. import outside, snapshot
from ..app import versions
from .service import HOST_PROCESS, Job, StillRuns, manager_for
from .started import Started
from .supervise import Supervisor
from . import again, creating
from .keep import Keeper, cache_folder, with_weights
from ..models import catalog

SECRET_VARIABLE = "FJOTUR_SECRET"
KEY_VARIABLE = "FJOTUR_KEY"


# On Windows a process started from one without a console would open a window of its own; none is wanted.
NO_WINDOW = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
# What this host's own Python children print reaches it in UTF-8, as it reads them: on Windows a pipe otherwise takes the
# system's code page (cp950 on a Taiwanese one), which fails on a character outside it on either side.
PYTHON_UTF8 = {"PYTHONIOENCODING": "utf-8"}


def _printed(words: list[str]) -> str:
    """What a short system command printed; OSError when it could not be run or did not end in time."""
    from ..install_release import whole_path

    try:
        return subprocess.run(whole_path(words), capture_output=True, text=True, errors="replace", timeout=20, **NO_WINDOW).stdout
    except subprocess.TimeoutExpired as e:
        raise OSError(f"{words[0]} did not end within 20 s") from e


def links_here():
    """How this system tells which link the pool is reached by (``network``); None where it is not known how."""
    from . import network

    system = platform.system()
    if system == "Darwin":
        return network.MacLinks(_printed)
    if system == "Windows":
        return network.WindowsLinks(_printed)
    if system == "Linux":
        return network.LinuxLinks(_printed, os.path.exists)
    return None


LINK_EVERY_S = 300.0  # a laptop is plugged in or taken off its cable now and then, not from one minute to the next


STOCK_TIMEOUT_S = 600.0


def kept_stock_file(folder: pathlib.Path, build: bool) -> pathlib.Path:
    """Where a host keeps the last whole stock it took (beside its settings), one for each way of taking it."""
    return folder / ("stock-built.json" if build else "stock.json")


def take_stock(build: bool, kept: pathlib.Path | None = None, say=lambda line: print(line, flush=True),
               run=subprocess.run, computing: Mapping[str, str] = {}) -> dict:
    """What this machine has, asked in a process of its own (``computing``: what one that computes has in its environment
    besides, ``only_the_owners.for_temporary``). A whole stock is kept in ``kept``; when asking fails, does
    not end in time, or leaves a part out (a busy machine: system_profiler under launchd once took minutes), the
    host starts from the one kept before rather than not at all. With none kept, a partial stock is used as it is,
    and only a stock not taken at all stops the host."""
    words = [sys.executable, "-m", "fjotur.host.inventory"] + (["--build"] if build else [])
    stock, why = None, None
    try:
        done = run(words, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=STOCK_TIMEOUT_S,
                   env={**os.environ, **PYTHON_UTF8, **computing}, **NO_WINDOW)
        if done.returncode:
            why = done.stderr.strip()[-2000:]
        else:
            stock = json.loads(done.stdout)
    except subprocess.TimeoutExpired:
        why = f"it did not end in {STOCK_TIMEOUT_S:.0f} s"
    except ValueError as error:
        why = f"what it printed is not a stock: {error}"
    if stock is not None and not stock.get("incomplete"):
        if kept is not None:
            try:
                snapshot.write(kept, stock)
            except OSError as error:
                say(f"STOCK: could not keep it in {kept}: {error}")
        return stock
    if stock is not None:
        why = "these parts could not be asked: " + ", ".join(stock["incomplete"]) + " (" + "; ".join(stock.get("problems") or ()) + ")"
    before, age = snapshot.read(kept) if kept is not None else (None, None)
    if before is not None:
        say(f"STOCK: taking stock failed ({why}); starting from the stock kept in {kept}, taken {age / 3600:.1f} h ago")
        return {k: v for k, v in before.items() if k not in ("at", "pid")}
    if stock is not None:
        say(f"STOCK: {why}; no whole stock was kept before, so the host starts from this one")
        return stock
    raise SystemExit(f"taking stock failed: {why}")


def free_port() -> int:
    """A loopback port nothing listens on now (another process could take it before a worker does: the worker
    then fails to start, is started again, and says why)."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def launch(worker, python: str) -> list[str]:
    """How a unit's process is started: with this Python on this machine, or inside the Linux of this machine the
    settings name (WSL on Windows), as its own user; its standard input passes through, so it stops with the host."""
    run = getattr(worker.unit, "program", None)
    if run is not None and run.wsl:
        from ..install_release import whole_path

        return whole_path(["wsl.exe", "-d", run.wsl, *(["-u", run.wsl_user] if run.wsl_user else []), "--",
                           "env", f"PYTHONPATH={run.code}", run.python, "-m", worker.module, *worker.args])
    return [python, "-m", worker.module, *worker.args]


def with_memory(args: tuple[str, ...], given_bytes: int) -> tuple[str, ...]:
    """A unit's words with the memory it is given now, where that is not all it is lent."""
    at = args.index("--memory-gib") + 1
    return args if int(float(args[at]) * 2**30) == given_bytes else (*args[:at], f"{given_bytes / 2**30:g}", *args[at + 1:])


def with_paths_from(settings, folder: pathlib.Path):
    """The settings' own files (the credential, the entry's key, the shared secret, the pool's members) as full paths,
    from the settings file's folder."""
    import dataclasses

    changes = {}
    for field in ("credential_file", "key_file", "secret_file"):  # each relative to the settings, wherever the host starts
        if getattr(settings, field):
            changes[field] = str((folder / pathlib.Path(getattr(settings, field)).expanduser()).resolve())
    if settings.pool:
        changes["pool"] = dataclasses.replace(settings.pool, folder=str((folder / pathlib.Path(settings.pool.folder).expanduser()).resolve()))
    return dataclasses.replace(settings, **changes) if changes else settings


def secrets_for(settings, environ, read=lambda path: pathlib.Path(path).read_text(encoding="utf-8")) -> dict:
    """The secret the devices share and the key of the front's HTTP entry, from the files the settings name or else
    from this process's environment. Missing ones are said, never made up."""
    found = {}
    for variable, path in ((SECRET_VARIABLE, settings.secret_file), (KEY_VARIABLE, settings.key_file)):
        value = read(path).strip() if path else environ.get(variable, "")
        if value:
            found[variable] = value
    shared_needed = not settings.credential_file and (settings.pool is None or settings.pool.accept_shared_secret)
    if SECRET_VARIABLE not in found and shared_needed:
        raise SystemExit(f"no secret: name its file as 'secret_file' in the settings, or set {SECRET_VARIABLE} (or join with `fjotur join`)")
    if settings.front and KEY_VARIABLE not in found:
        raise SystemExit(f"the front needs the key of its HTTP entry: name its file as 'key_file', or set {KEY_VARIABLE}")
    return found


def entry_key(settings, environ, read=lambda path: pathlib.Path(path).read_text(encoding="utf-8")) -> Callable[[], str]:
    """How the key of the front's HTTP entry is read by what calls the entry from this host (its questions, its
    batches, its page), each time it is wanted: from the file the settings name, read anew since a new key is
    written there while the host runs; or else from this process's environment, as ``secrets_for`` gives it to
    the front. Where there is neither it is said now, as ``secrets_for`` says it, and not when the key is first
    wanted."""
    if settings.key_file:
        return lambda: read(settings.key_file).strip()
    key = environ.get(KEY_VARIABLE, "")
    if not key:
        raise SystemExit(f"the front needs the key of its HTTP entry: name its file as 'key_file', or set {KEY_VARIABLE}")
    return lambda: key


def spawner(env: dict, computing: Mapping[str, str] = {}):
    """``computing``: what a unit that computes has in its environment besides; and the front, which builds a small
    program and runs it as it starts. What such a process makes is its owner's alone, also what a library in it makes
    without saying for whom."""
    def spawn(command: list[str]):
        computes = bool({"fjotur.serve", "fjotur.front"} & set(command))
        return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", env={**env, **computing} if computes else env,
                                **({"umask": 0o077} if computes and os.name == "posix" else {}), **NO_WINDOW)
    return spawn


FRONT_ALIVE = "front-alive.json"  # beside the settings: what the front says of itself, for the watchdog


def front_probe(port: int, key: str) -> Callable[[], bool]:
    """Whether the front's HTTP entry answers a request now: the list of models, which needs no device."""
    import urllib.error
    import urllib.request

    def answers() -> bool:
        request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models", headers={"Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(request, timeout=5) as reply:
                return reply.status == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    return answers


def front_words(model: catalog.Model, text_files) -> list[str]:
    """What the front is told of a model the catalog pins: where its text files are on this machine, and how its
    conversations are written where those files' template does not say."""
    return ["--text-files", f"{model.name}={text_files}",
            *(["--chat-format", f"{model.name}={model.chat_format}"] if model.chat_format else [])]


def _local_network_blocked():
    """How this system says whether it keeps this program off the local network: only macOS asks its owner first."""
    if sys.platform != "darwin":
        return lambda: False
    import socket

    from . import macos_app

    def output(words):
        return subprocess.run(words, capture_output=True, text=True, errors="replace").stdout

    return lambda: macos_app.local_network_blocked(output, socket.create_connection)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="The host: one resident process a machine.")
    parser.add_argument("what", choices=["plan", "run", "pause", "resume", "install-service", "uninstall-service"])
    parser.add_argument("--settings", required=True, help="the owner's settings (TOML)")
    parser.add_argument("--build", action="store_true", help="build the whole-number engine's C side while taking stock")
    parser.add_argument("--forever", action="store_true",
                        help="run until told to stop (SIGTERM, SIGINT), not until standard input ends: for a service manager, "
                             "which gives a process no input")
    parser.add_argument("--log", default=None, help="append what the host says to this file (for a run with no console)")
    parser.add_argument("--name", default="fjotur host", help="install-service: what the service manager calls it")
    args = parser.parse_args(argv)
    if args.what == "run" and sys.platform == "win32" and not os.environ.get(again.UNDER_PARENT):
        return _parent_of_the_host(argv if argv is not None else sys.argv[1:])
    if args.log:  # (with the local time before every line: a log is read to find out when)
        import datetime

        from .kept_log import KeptLog
        from .stamped import Stamped

        sys.stdout = sys.stderr = Stamped(KeptLog(pathlib.Path(args.log), datetime.date.today), datetime.datetime.now)
    settings_path = pathlib.Path(args.settings).resolve()
    if args.what == "run" and settings_path.parent.exists():
        from ..app import settings_folder
        from ..only_the_owners import SEEN_BY_OTHERS, keep_private, others_come_in

        keep_private(settings_path, settings_folder(platform.system(), os.environ, pathlib.Path.home()), lambda line: print(line, flush=True))
        if others_come_in(settings_path.parent):
            print("PRIVATE: " + SEEN_BY_OTHERS.format(folder=settings_path.parent), flush=True)
    if args.what == "run":  # an invite `fjotur join` kept is traded first, by the host (``joining``): it may rewrite the settings
        from .. import joining

        joining.until_joined(settings_path, lambda line: print(line, flush=True), blocked=_local_network_blocked(),
                             turn=Started(settings_path.parent).turn)  # (a host waiting for its pool is up)
    if args.what in ("install-service", "uninstall-service"):  # a host is kept running before there are settings too
        return service(args, settings_path)
    if args.what == "run" and not settings_path.exists():
        return _without_pool(args, argv, settings_path)
    settings = with_paths_from(read_settings(settings_path.read_text(encoding="utf-8-sig")), settings_path.parent)
    # Models are kept by the app: in the folder the settings name, else this system's cache folder; the whole-number
    # models where the settings already keep them (a machine set up before the app kept them), else beside the rest.
    shelf = catalog.Shelf(pathlib.Path(settings.models_folder).expanduser() if settings.models_folder
                          else cache_folder(platform.system(), os.environ, pathlib.Path.home()) / "models",
                          pathlib.Path(settings.whole_models).expanduser() if settings.whole_models else None)
    models_of_its_own = None if settings.models_folder or settings.whole_models else shelf.root  # (None: its owner named the folder)
    if not settings.whole_models:
        settings = dataclasses.replace(settings, whole_models=str(shelf.whole_folder()))
    pause_file = pause_file_of(settings_path, settings)
    if args.what in ("pause", "resume"):
        if args.what == "pause":
            pause_file.touch()
        else:
            pause_file.unlink(missing_ok=True)
        print(f"{'PAUSED' if args.what == 'pause' else 'RESUMED'}: the running host sees it within seconds ({pause_file})")
        return
    # Each unit keeps the port chosen here for as long as this host runs, so a worker started again is where its
    # peers were told it is.
    from ..only_the_owners import for_compiled, for_temporary

    # Only of what computes: a job's program may outlive this start, and is given its own.
    said = lambda line: print(line, flush=True)  # noqa: E731
    computing = {**for_temporary(settings_path.parent, said, at_the_end=atexit.register), **for_compiled(settings_path.parent, said)} if args.what == "run" else {}
    stock = take_stock(args.build, kept_stock_file(settings_path.parent, args.build), computing=computing)
    from ..upgrade import uv_here

    planned = with_uv(plan(settings, stock, {unit.name: free_port() for unit in settings.units}), uv_here(pathlib.Path(sys.prefix), sys.platform == "win32"))
    lendable_here, unused_here = lendable(stock), unused(stock)
    if planned.proposed:
        print("PROPOSED (the settings name no units; lend them by writing them into the settings):")
    if planned.meet:
        print(f"MEETING POINT: python -m fjotur.meet {' '.join(planned.meet)}")
    if planned.front:
        print(f"FRONT: python -m fjotur.front {' '.join(planned.front)}")
    if planned.jobs:
        print(f"JOBS: python -m fjotur.job {' '.join(planned.jobs)}")
    for worker in planned.workers:
        print(f"WORKER {worker.device}: {' '.join(launch(worker, 'python'))}")
    for unit, why in planned.refused:
        print(f"CANNOT RUN {settings.machine}.{unit}: {why}")
    sys.stdout.flush()
    if args.what == "plan":
        return
    if planned.proposed:
        raise SystemExit("not running units only proposed: write the ones to lend into the settings first")
    if not planned.workers and not planned.front and not planned.jobs:
        raise SystemExit("nothing to run: no front, no worker and no command jobs")
    env = {**os.environ, **secrets_for(settings, os.environ), **PYTHON_UTF8}
    env["FJOTUR_MEMORY_FROM_HOST"] = "1"  # its job services wait for its first word on memory (``job.host_memory``)
    ended = threading.Event()
    for signal_number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signal_number, lambda *_: ended.set())
    if not args.forever:
        def watch_input():
            sys.stdin.read()
            ended.set()

        threading.Thread(target=watch_input, daemon=True).start()
    children = {}
    if planned.meet:  # first of all: everything else here comes to it
        children["meet"] = [sys.executable, "-m", "fjotur.meet", *planned.meet,
                            "--page-token", str(settings_path.parent / "secrets" / "page-token.json"),  # members' asks, to this host
                            *(["--entry-port", str(settings.front.http_port)] if settings.front else [])]  # and their API requests, to the front
        env["FJOTUR_COORDINATOR"] = secrets.token_urlsafe(32)  # this run's: the front and the job service come in by it
    if planned.front:  # first, so that this machine's workers find its meeting point open
        children["front"] = [sys.executable, "-m", "fjotur.front", *planned.front, "--machine", settings.machine,
                             "--status-file", str(settings_path.parent / "pool.json"),
                             "--capabilities-file", str(settings_path.parent / "measured.json"),  # what was measured, kept across starts
                             "--alive-file", str(settings_path.parent / FRONT_ALIVE),
                             "--request-log", str(settings_path.parent / "requests"),  # one line a request: no content
                             "--batches-port", str(settings.page_port)]  # the entry's batch API, kept by this host
        # The view the last front left is not this one's: shown while this one measures the machines (minutes, the
        # first time a model is laid on them), it would say what was true before, such as a lend since changed.
        # This front writes its own once it is ready.
        try:
            (settings_path.parent / "pool.json").unlink(missing_ok=True)
        except OSError:  # (Windows: the page reading it this moment) it stays, and its age says how old it is
            pass
    if planned.jobs:  # its folder is the settings file's, wherever the host is started from
        words = list(planned.jobs)
        words[words.index("--folder") + 1] = str((settings_path.parent / pathlib.Path(words[words.index("--folder") + 1]).expanduser()).resolve())
        children["jobs"] = [sys.executable, "-m", "fjotur.job", *words]
    children.update({w.device: launch(w, sys.executable) for w in planned.workers})
    for line in unknown_left_out(settings.front, catalog.shipped()) if settings.front is not None else ():
        print(f"FRONT: {line}", flush=True)
    supervisor = Supervisor(children, spawner(env, computing), say=lambda line: print(line, flush=True))
    front_watch = None
    if planned.front:
        front_watch = FrontWatch(front_probe(int(planned.front[planned.front.index("--http-port") + 1]), env.get("FJOTUR_KEY", "")),
                                 lambda: snapshot.read(settings_path.parent / FRONT_ALIVE), time.monotonic,
                                 say=lambda line: print(line, flush=True))
    # What the owner's input holds: the [yield] units. The pause file holds everything this machine lends (``to_hold``).
    watch_input = bool(settings.yield_units)
    lent = tuple([u.name for u in settings.units] + ([COMMANDS] if settings.commands else []))
    # The job service is not stopped (on a driver it hands jobs to other machines): it is told, by a file in its
    # folder, that what this machine lends to command jobs is held, and runs none here until the file is gone.
    commands_held = None
    if COMMANDS in lent and planned.jobs:
        jobs_words = list(planned.jobs)
        commands_held = (settings_path.parent / pathlib.Path(jobs_words[jobs_words.index("--folder") + 1]).expanduser()).resolve() / HELD_FILE
        commands_held.unlink(missing_ok=True)  # from a host before this one
    conditions, cannot = conditions_for(platform.system(), settings.yield_full_screen, settings.yield_on_battery)
    for why in cannot:
        print(f"YIELD: {why}; only the pause file holds the units for it", flush=True)
    # On the pool's driver the owner asks the pool from this machine: input does not step aside from a model that no
    # other machine here would serve (``owner.driver_needed``), or the owner's own question would go unanswered.
    needed = driver_needed(lambda: snapshot.read(settings_path.parent / "pool.json")) if settings.front is not None else None
    yielding = (Yielding(idle_clock_for(platform.system()) if watch_input else None, settings.yield_active_s, settings.yield_away_s, pause_file,
                         conditions=conditions, needed=needed)
                if lent else None)
    if watch_input and yielding.idle is None:
        print(f"YIELD: the owner's input cannot be told on {platform.system()}; only the pause file ({pause_file}) holds the units", flush=True)
    # What is lent follows what is free (``memory``): the model units this machine's processor computes keep their
    # shares set aside; command jobs, here and through its program units, take what room is left.
    from .memory import Lending
    from .memory_now import memory_here

    job_workers = tuple((["jobs"] if planned.jobs and settings.commands else []) + [w.device for w in planned.workers if w.unit.engine == "program"])
    reader = memory_here() if lent else None
    lending_memory = None
    if reader is not None:
        lending_memory = Lending(
            reader, {w.device: int(w.unit.memory_gib * 2**30) for w in planned.workers
                     if w.module == "fjotur.serve" and not on_card(w.unit.device)},
            job_workers, supervisor.tell, supervisor.pid_of, keep_free_gib=settings.keep_free_gib, lend_at_most_gib=settings.lend_at_most_gib,
            short_of_memory=settings.short_of_memory, say=lambda line: print(line, flush=True), wall_clock=time.time,
            advise=lambda reading, takes, keep: (found := waits_for(reading, takes, keep)) and dataclasses.asdict(found))
    # Units that give hours are held outside them, once what they answer is done (``hours``); their memory is not set
    # aside then, for command jobs to take.
    import datetime as _dt

    from .hours import Hours, Schedule, Working

    working = Working(time.monotonic)
    schedule = Schedule({w.device: Hours(w.unit.hours) for w in planned.workers if w.unit.hours},
                        lambda: _dt.datetime.now().astimezone(), working.busy, say=lambda line: print(line, flush=True))
    if lending_memory is not None:
        lending_memory.part_time = frozenset(schedule.hours)
    # Switching the model served (``PUT /api/serve``), followed across this host's starts: on the driver only.
    from .serving import ServeChange

    serve_change = ServeChange(settings_path.parent / "serve_change.json", time.time) if planned.front else None
    supervisor.heard = (lambda worker, line: (working.heard(worker, line), lending_memory.heard(worker, line))) \
        if lending_memory is not None else working.heard
    if serve_change is not None:
        heard_before = supervisor.heard
        supervisor.heard = lambda worker, line: (heard_before(worker, line), serve_change.heard(worker, line))

    def held_for_hours() -> tuple[frozenset[str], str]:
        held = schedule.look()
        if lending_memory is not None:
            lending_memory.set_away(held)
        return held, schedule.why() if held else "its hours have begun"

    sources = ([held_for_hours] if schedule.hours else []) + (
        [lambda: (lending_memory.held(), lending_memory.why_held())] if lending_memory else [])
    holding = (Holding(yielding, supervisor, settings.machine, lent, settings.yield_units, commands_held,
                       say=lambda line: print(line, flush=True), also=sources)
               if yielding is not None else None)

    import shutil
    from ..models.huggingface import HuggingFace

    keeper = Keeper(catalog.shipped(), shelf, lambda origin: [HuggingFace(origin.repo, origin.revision, opener=outside.opener())],
                    lambda folder: shutil.disk_usage(folder).free, say=lambda line: print(line, flush=True))
    whole_workers = [w for w in planned.workers if w.module == "fjotur.serve" and w.unit.engine == "whole"]
    from .. import members

    role = ["owner" if planned.front else _credential_role(settings)]  # this machine's role in the pool (the driver: its owner's)
    for worker in whole_workers if members.sees_content(role[0]) else ():  # a machine given none of it keeps no model
        for name in worker.unit.weights or settings.weights:
            keeper.want_whole(name)  # the pool's models are added below
    front_models = []
    if planned.front:
        words = list(planned.front)
        front_models = [settings.front.model] + [words[i + 1].rpartition(":")[0] for i, w in enumerate(words) if w == "--also"]
        for name in front_models:
            keeper.want(name, catalog.FRONT)
    pinned = catalog.shipped()
    from .downloads import FILE, Downloads
    from .downloads import known as known_here

    downloads = Downloads(settings_path.parent / FILE, pinned) if planned.front else None

    def fetch_for_later(name: str) -> None:
        """A model its owner downloaded without serving it: the files this machine would run it by."""
        if members.sees_content(role[0]) and any(not worker.unit.weights for worker in whole_workers):
            keeper.want_whole(name)  # (first: with the small files here already, the model would look to be all here)
        if downloads is not None:
            keeper.want(name, catalog.FRONT)

    # Units that name no models of their own offer what the pool serves: on the driver, what its front serves; on
    # another machine, what the meeting point says the front serves (asked now and then with this machine's credential).
    from_pool: list[str] = list(front_models)
    differs: dict[str, str] = {}
    for worker in whole_workers:
        if not worker.unit.weights:
            for name in from_pool:
                keeper.want_whole(name)
    from .delete_files import FILE as REMOVALS
    from .delete_files import Removals, asks_said

    removals = Removals(settings_path.parent / REMOVALS, pinned, models_of_its_own, time.time, say=lambda line: print(line, flush=True))

    def in_use_here(name: str) -> str | None:
        """Why this machine is to go on having a model, if it is: what its own settings name, and what the pool serves."""
        if name in {*settings.weights, *(name for worker in whole_workers for name in worker.unit.weights)}:
            return "this machine's own settings name it"
        return "the pool serves it" if name in {*front_models, *from_pool} else None

    def dropped_here(name: str) -> bool:
        """End a download of it here, waited for: a file is not deleted under whoever writes it."""
        keeper.drop(name)
        for _ in range(100):
            if name not in keeper.snapshot():
                return True
            time.sleep(0.1)
        return False

    def delete_here(ask: dict, by: str, own: bool) -> None:
        removals.do(ask, by, in_use=in_use_here, drop=dropped_here, own=own)

    files_said: list = [0.0, {}]  # when the files here were last looked at, and what was found

    def files_now() -> dict:
        """What models' files take here, looked at every few seconds and not at every look."""
        if time.monotonic() - files_said[0] >= 5.0 or not files_said[0]:
            files_said[:] = [time.monotonic(), removals.files()]
        return files_said[1]

    for name in downloads.names(settings.machine or "") if downloads is not None else ():  # (after what is served: that is waited for)
        fetch_for_later(name)

    def names_of(worker) -> list[str]:
        return list(dict.fromkeys([*(worker.unit.weights or settings.weights), *([] if worker.unit.weights else from_pool)]))

    from .catalog_report import hardware_of, this_os

    os_here = this_os()
    # What this machine lends to command jobs itself ([commands], run by its job service) is a unit like any other to
    # the pool's page, beside the program units other machines lend: the same use, shown the same way.
    commands_unit = (f"{settings.machine}.commands" if settings.machine and settings.commands and planned.jobs
                     and "commands" not in dict(planned.refused) else None)
    process_of = {w.device: w.device for w in planned.workers} | ({commands_unit: "jobs"} if commands_unit else {})
    hardware = hardware_of({w.device: w.unit.device for w in planned.workers} | ({commands_unit: None} if commands_unit else {}),
                           lendable_here)  # what each lent unit runs on

    from .network import host_of

    links, link = links_here(), [None]  # whether the pool is reached by wire or by Wi-Fi, as last looked at

    def watch_link() -> None:
        said = None
        while True:
            try:
                link[0], why = links.kind_toward(host_of(settings.join) or "1.1.1.1"), None
            except Exception as e:  # noqa: BLE001 - what the page shows goes without it; the host goes on
                link[0], why = None, str(e) or type(e).__name__
            if why != said and why:  # once, not every few minutes
                print(f"NETWORK not told: {why}", flush=True)
            said = why
            if ended.wait(LINK_EVERY_S):
                return

    def report() -> dict:
        """This machine as the pool's page shows it: its models, its disk, each unit's state and what it waits for, and
        (for the device catalog) its system and what each unit runs on, and whether it reaches the pool by wire."""
        processes = supervisor.snapshot()
        return {"models": {**keeper.on_disk(), **keeper.snapshot()}, "model_files": files_now(), "disk_free_bytes": _free_of(shelf.root), "paused": pause_file.exists(),
                **versions(),
                "os": os_here, "hardware": hardware, **({"network": {"kind": link[0]}} if link[0] else {}),
                "held": yielding.why if yielding is not None and yielding.held else None,
                "held_for": yielding.held_for if yielding is not None else None,
                # model units out for memory, by themselves: why, when they are looked at again, and how much is lacking
                "aside": lending_memory.aside() if lending_memory is not None else None,
                # Only what it lends: not the front, the meeting point or the job service it runs as the driver
                "units": {name: {"state": p["state"], "waiting_for": p.get("waiting_for"),
                                 "memory_bytes": lent_bytes(lent), "does": lent["does"],
                                 # lent only in its hours: whether it is open, and when it next closes and opens
                                 **schedule.said(name),
                                 # the unit lent to command jobs: what runs and waits there, so the page shows it working
                                 **({"jobs": p["jobs_now"]} if lent["does"] == "commands" and p.get("jobs_now") else {}),
                                 # what it runs on (nvidia, mac, cpu) and its model as the system says it: each card its own
                                 **{k: hardware[name][k] for k in ("kind", "model") if hardware.get(name, {}).get(k)}}
                          for name, lent in lending.items() if (p := processes.get(process_of[name]))}}

    pool_soon = threading.Event()  # set when the pool is to be asked before the next round: a machine was renamed here

    entry_here = None
    if members.API_ELSEWHERE and not planned.front and settings.credential_file and settings.join:  # the pool's API at this machine's own address too
        from ..member_entry import PoolChannel
        from ..setup import HTTP_PORT
        from .entry_here import EntryHere

        def pool_at():
            kept = members.Credential.from_json(json.loads(pathlib.Path(settings.credential_file).read_text(encoding="utf-8")))
            host, _, port = settings.join.rpartition(":")
            return (host, int(port)), kept.identity(), kept.secret

        entry_here = EntryHere(PoolChannel(pool_at), settings_path.parent / "secrets" / "entry-key.json", HTTP_PORT,
                               lambda line: print(line, flush=True))
    from .. import joining

    known = joining.Known()  # whether the pool still knows this machine

    for_later: list[str] = []  # on another machine than the driver: what the driver last said its owner had downloaded

    def ask_pool() -> None:
        told = None
        while True:
            try:
                credential = members.Credential.from_json(json.loads(pathlib.Path(settings.credential_file).read_text(encoding="utf-8")))
                answer = members.ask_pool(settings.join, credential, report=report())
                said, why = answer["models"], None
                known.answered()
                role[0] = answer.get("role") or role[0]
                if entry_here is not None:
                    entry_here.told(answer)
                if planned.front:
                    pass  # the driver's own front writes its pool.json; this asking only says what the machine is
                elif "pool" in answer:  # the pool as the driver sees it, kept here for this machine's own page
                    snapshot.write(settings_path.parent / "pool.json", {**answer["pool"], "via": answer.get("driver")})
                elif role[0] and "sees_pool" not in members.ROLES.get(role[0], ()):
                    (settings_path.parent / "pool.json").unlink(missing_ok=True)  # a role that may not see it keeps none
            except (OSError, ValueError, KeyError, TypeError) as e:
                known.failed(e)
                said, why = None, joining.TAKEN_OUT if known.taken_out else f"cannot ask the meeting point which models the pool serves: {e}"
            if why != told and why:
                print(f"MODELS {why}", flush=True)
            told = why
            if said is not None:
                names = []
                for model in said:
                    name = str(model.get("name"))
                    if name in pinned and model.get("fingerprint") not in (None, pinned[name].fingerprint):
                        if name not in differs:
                            print(f"MODELS {name}: this machine's app pins it differently from the pool's; upgrade the app here", flush=True)
                        differs[name] = "this machine's app pins it differently from the pool's: upgrade the app here"
                        continue
                    differs.pop(name, None)
                    names.append(name)
                for name in [name for name in differs if name not in {str(model.get("name")) for model in said}]:
                    del differs[name]
                if names != from_pool:
                    print(f"MODELS the pool serves: {', '.join(names) or 'none yet'}", flush=True)
                    from_pool[:] = names
                    for worker in whole_workers if members.sees_content(role[0]) else ():
                        if not worker.unit.weights:
                            for name in names:
                                keeper.want_whole(name)
                    keeper.forget_unknown([*names, *front_models, *settings.weights, *(name for worker in whole_workers for name in worker.unit.weights)])
                if downloads is None:
                    coming = known_here(answer.get("coming"), pinned, settings.machine or "")
                    for name in set(for_later) - {*coming, *names}:
                        keeper.drop(name)
                    for name in coming:
                        fetch_for_later(name)
                    for_later[:] = coming
                    for ask in asks_said(answer.get("delete")):
                        delete_here(ask, str(answer.get("driver") or ""), own=False)
                        files_said[0] = 0.0
            pool_soon.wait(15.0)  # often enough for the pool's page to be current, and at once after a rename
            pool_soon.clear()
            if ended.is_set():
                return

    def place_models() -> None:
        """Each unit offers the models whole on this disk, and waits while it has none; the front starts once the text
        files of the models it serves are here (a model this version has not pinned is read by its name, as before).
        On a machine whose role is given no work that holds what is asked, every unit it lends waits, and says why: the
        meeting point would turn it away anyway."""
        if not members.sees_content(role[0]):
            for worker in planned.workers:
                supervisor.set_command(worker.device, None, members.SUPPLIER_WHY)
            return
        for worker in planned.workers:
            if worker not in whole_workers:  # back to what it runs, should this machine's role have changed
                supervisor.set_command(worker.device, launch(worker, sys.executable), "this machine's role runs it")
        switching = set()
        for name in sorted({name for worker in whole_workers for name in names_of(worker) if keeper.staged(name)}):
            # Its new version has come: the units reading the earlier one stop, it takes its place, and they start again
            # (below, in this same look when it could be switched). Only that moment is lost, not the whole download.
            readers = [worker for worker in whole_workers if name in names_of(worker)]
            for worker in readers:
                supervisor.set_command(worker.device, None, f"switching {name} to its new version")
            try:
                if any(supervisor.pid_of(worker.device) is not None for worker in readers):
                    raise OSError("a unit reading it has not stopped yet")
                keeper.switch(name)
            except OSError as error:  # tried again at the next look
                print(f"NOT SWITCHED {name} yet: {error}", flush=True)
                switching.update(worker.device for worker in readers)
        for worker in whole_workers:
            if worker.device in switching:
                continue
            names = names_of(worker)
            ready = [name for name in names if keeper.ready(name, catalog.WHOLE)]
            missing = [name for name in names if name not in ready]
            words = worker.args
            if lending_memory is not None and worker in processor_workers:
                files = sum(pathlib.Path(keeper.where(name, catalog.WHOLE)).stat().st_size for name in ready) if ready else None
                least = None
                # The machine that made the pool chose the model and what it lends to it together; what an owner set stays.
                if not planned.front and not worker.unit.owner_set and len(names) == 1 and ready and names[0] in pinned:
                    least = least_given_gib(pinned[names[0]], worker.unit, shelf)
                words = with_memory(words, lending_memory.given(worker.device, files, None if least is None else int(least * 2**30)))
            command = launch(dataclasses.replace(worker, args=with_weights(words, ready)), sys.executable) if ready else None
            if worker in processor_workers and (supervisor.pid_of(worker.device) is None or command != supervisor.workers[worker.device].command):
                # About to start, or to start again with another model: after the model is laid out, not before and then again.
                if laying := images.coming(pathlib.Path(keeper.where(name, catalog.WHOLE)) for name in ready):
                    lay_now.set()
                    if supervisor.pid_of(worker.device) is None:
                        supervisor.set_command(worker.device, None, f"{laying.name} is being laid out to load fast")
                    continue
            if command is not None and lending_memory is not None and supervisor.pid_of(worker.device) is None:
                lending_memory.about_to_start(worker.device)  # looked at below, before it is started
            supervisor.set_command(worker.device, command,
                                   f"offers {', '.join(ready)}" if ready else f"no model to offer until {', '.join(missing)} is downloaded"
                                   if missing else "no model to offer: the pool has not said which models it serves yet")
        if planned.front:
            waiting = [name for name in front_models if name in pinned and not keeper.ready(name, catalog.FRONT)]
            command = children["front"] + [word for name in front_models if name in pinned and keeper.ready(name, catalog.FRONT)
                                           for word in front_words(pinned[name], keeper.where(name, catalog.FRONT))]
            supervisor.set_command("front", None if waiting else command,
                                   f"the text files of {', '.join(waiting)} are downloading" if waiting else "its models' text files are here")

    # A unit lent to command jobs with no fixed amount lends the room there is now (``memory``): null here, filled in
    # where it is reported (``lent_bytes``).
    lending = {w.device: {"engine": w.unit.engine, "does": w.unit.does, "device": w.unit.device or "processor", "memory_gib": w.unit.memory_gib,
                          "memory_bytes": int(w.unit.memory_gib * 2**30) if w.unit.memory_gib is not None else None,
                          "threads": w.unit.threads} for w in planned.workers}  # by device; ``lent`` is by unit name
    if commands_unit:
        lending[commands_unit] = {"engine": "commands", "does": "commands", "device": "processor",
                                  "memory_gib": settings.commands.memory_gib,
                                  "memory_bytes": int(settings.commands.memory_gib * 2**30) if settings.commands.memory_gib is not None else None,
                                  "threads": str(settings.commands.threads)}

    def yielding_now() -> dict | None:
        """Why this machine holds what it lends: its owner first (``Yielding``), else model units stepped aside for
        memory, said as held "for": "memory" as the page and the icon read it."""
        if yielding is None:
            return None
        if not yielding.held and lending_memory is not None and lending_memory.held():
            return {"held": True, "why": lending_memory.why_held(), "for": "memory"}
        return {"held": yielding.held, "why": yielding.why, "for": yielding.held_for}

    def lent_bytes(lent: dict) -> int | None:
        if lent["memory_bytes"] is not None or lending_memory is None or lending_memory.room_gib is None:
            return lent["memory_bytes"]
        return int(lending_memory.room_gib) * 2**30  # in whole GiB: it moves with every look

    def steady_memory(memory: dict | None) -> dict | None:  # what changes at every look, left out when telling a change
        return memory and {**memory, "available_gib": None, "room_gib": None, "last": None,
                           "stepped_aside": sorted(memory["stepped_aside"])}

    status_file = snapshot.WhenChanged(settings_path.parent / "status.json", stable=lambda data: {
        **data, "disk_free_bytes": None, "processes": {name: {**p, "running_s": None} for name, p in data["processes"].items()},
        "yield": {**data["yield"], "memory": steady_memory(data["yield"]["memory"])},
        **({"report": {**data["report"], "disk_free_bytes": None}} if "report" in data else {})})

    from .usage_state import UsageState

    usage_state = UsageState(settings_path.parent / "usage.json", time.time)  # the owner's choice, this week's tallies

    def tally_usage() -> None:
        """On the driver: what the front counted since the last look, added to this week's usage tally (``usage``), so
        that it is whole whether or not anyone opens the page."""
        found, _ = snapshot.read(settings_path.parent / "pool.json", time.time)
        served = {m: v["served"] for m, v in ((found or {}).get("models") or {}).items() if isinstance(v.get("served"), dict)}
        if served:
            usage_state.observe(served)

    from .record_state import RecordState

    def members_now() -> set[str] | None:
        """The machines that belong to the pool, here or not; None where the list cannot be read now, or none is kept."""
        if settings.pool is None:
            return None
        from .. import members

        kept = members.Members(settings_path.parent / settings.pool.folder)
        try:
            return kept.machines() if kept.known() else None
        except (OSError, ValueError):
            return None

    # The pool's record, kept on the driver: begun, the first time, as of when this install's state folder was made.
    record_state = (RecordState(settings_path.parent / "record.json", time.time, lambda: _born(settings_path.parent), members=members_now)
                    if planned.front else None)

    record_said: list[str] = []

    def keep_record() -> None:
        """On the driver: what the pool's view says now, added to its record, whether or not anyone opens the page."""
        found, _ = snapshot.read(settings_path.parent / "pool.json", time.time)
        if found:
            record_state.observe(found, {"machine": settings.machine, "hardware": hardware, "lent": lending, "lendable": lendable_here})

    def network_now() -> dict:
        """``network`` for this machine's status: its link, and the round trip to the driver as the driver measured it
        (in the pool's view this machine keeps; the driver has none to itself)."""
        if not link[0]:
            return {}
        found, _ = snapshot.read(settings_path.parent / "pool.json", time.time)
        said = (((found or {}).get("machines") or {}).get(settings.machine) or {}).get("network") or {}
        trip = said.get("round_trip_ms") if isinstance(said, dict) else None
        return {"network": {"kind": link[0], **({"round_trip_ms": trip} if trip is not None else {})}}

    held_jobs: list[str | None] = [None]  # why no new command job starts, as last looked at (``update_here.HoldNewJobs``)

    def write_status(now: bool = False) -> None:
        """This machine as it stands now, for ``fjotur status`` on this machine only (why units are held stays here):
        written when it changes and at least every 10 s, not on every look; ``now``: whatever it says (the last one)."""
        if planned.front:
            try:
                tally_usage()
            except OSError as e:
                print(f"USAGE not tallied: {e}", flush=True)
            try:
                keep_record()
            except Exception as e:  # noqa: BLE001 - whatever is wrong with the record, the host goes on
                if record_said[:1] != [str(e)]:  # once, not at every look
                    record_said[:] = [str(e)]
                    print(f"RECORD not kept: {e}", flush=True)
        try:
            data = {
                "machine": settings.machine, "settings": str(settings_path), "join": settings.join,
                "driver": bool(planned.front), "takes_jobs": bool(planned.jobs), "paused": pause_file.exists(),
                "yielding": yielding_now(), **({"no_new_jobs": held_jobs[0]} if held_jobs[0] else {}),
                "lendable": lendable_here, **({"unused": unused_here} if unused_here else {}), "os": os_here, "hardware": hardware, **network_now(),
                "images_not_laid": {pathlib.Path(k).name: why for k, why in images.why_not.items()},
                # What is lent stays what may be asked of this machine, by a larger model too; what a unit is given now is said beside it.
                "lent": {name: {**lent, "given_gib": round(less / 2**30, 2)} if lending_memory is not None and (less := lending_memory.given_less(name)) else lent
                         for name, lent in lending.items()}, "refused": dict(planned.refused), "processes": supervisor.snapshot(),
                "role": role[0], "taken_out": known.taken_out,
                "yield": {"input": watch_input, "full_screen": settings.yield_full_screen, "on_battery": settings.yield_on_battery,
                          "active_seconds": settings.yield_active_s, "away_minutes": settings.yield_away_s / 60,
                          "memory": lending_memory.status() if lending_memory is not None else None},
                "page": page.server.url if page is not None and page.server is not None else None,
                # (the models that differ, as a copy: the thread that asks the pool puts names in and takes them out)
                "models": {**keeper.on_disk(), **keeper.snapshot(), **{name: {"pool": {"state": "different", "error": why}} for name, why in differs.copy().items()}},
                "model_files": files_now(), "files_gone": removals.gone(),
                "models_folder": str(shelf.root), "whole_folder": str(shelf.whole_folder()),
                "disk_free_bytes": _free_of(shelf.root), **({"downloads": downloads.names()} if downloads is not None else {}),
                # The driver says of itself what the other machines say over the meeting point, which it has no
                # credential to ask: its front hands this on, and the pool's page lists it like any machine.
                **({"report": report()} if planned.front else {})}
            if now:
                snapshot.write(settings_path.parent / "status.json", data)
            else:
                status_file(data)
        except OSError as e:  # the host goes on; its owner's view is what is missing, and it says so once
            print(f"STATUS not written: {e}", flush=True)

    def note_creating() -> None:
        try:
            creating.note(settings_path.parent)
        except OSError as e:  # the page then says the step, and not for how long
            print(f"CREATING not noted: {e}", flush=True)

    watched: dict = {}

    restart_for: list[str] = []  # why the host is to start again (a change made from the page), when it is

    def restart(why: str) -> None:
        if not restart_for:
            print(f"STARTING AGAIN: {why}", flush=True)
            restart_for.append(why)
            threading.Timer(0.5, ended.set).start()  # after the page has had its answer

    actions = None  # what the page may do here (``HostActions``), once made
    page = None  # an OpenWhenFree: the page's server once its port is free
    try:
        from .actions import HostActions
        from .page import OpenWhenFree, PageError, PageServer  # noqa: F401
        from ..models import catalog as model_catalog
        from importlib import resources

        invite_with = None
        if settings.pool is not None:
            from .. import members
            from ..reach import behind_name

            invite_with = lambda name, role="owner": members.invite(pathlib.Path(settings.pool.folder), name, settings.pool.address, role=role,  # noqa: E731
                                                                    ip=behind_name(settings.pool.address))
        read_key = entry_key(settings, os.environ) if settings.front else None
        actions = HostActions(settings_path, settings, pause_file=pause_file, yielding=yielding, restart=restart, invite=invite_with,
                              entry_key=read_key,
                              tell_front=lambda line: supervisor.tell("front", line),
                              role=lambda: role[0], usage_state=usage_state, record_state=record_state, renamed=pool_soon.set,
                              lendable={u.name: u for u in propose(stock)},
                              catalog_text=lambda: resources.files(model_catalog.__package__).joinpath("catalog.json").read_text(encoding="utf-8"))
        actions.memory = lending_memory
        actions.entry_here = entry_here
        actions.serve_change = serve_change
        actions.removals = removals
        actions.delete_here = lambda ask: threading.Thread(target=lambda: (delete_here({**ask, "left_s": ask["until"] - time.time()}, ask["by"], own=True), files_said.__setitem__(0, 0.0)),
                                                           name="delete-files", daemon=True).start()
        if downloads is not None:
            actions.downloads, actions.fetch, actions.drop = downloads, fetch_for_later, keeper.drop
        if serve_change is not None and (why := serve_change.started()):
            actions.go_back(why)
        if planned.jobs:  # command jobs handed in together, as the page sees them, read from the job service's folder
            from ..job.batches import CommandBatches
            from ..job.store import Folder as JobFolder

            jobs_words = list(planned.jobs)
            jobs_folder = JobFolder((settings_path.parent / pathlib.Path(jobs_words[jobs_words.index("--folder") + 1]).expanduser()).resolve())
            actions.command_batches = CommandBatches(jobs_folder, settings.machine)
            from ..job.store import Desk as JobDesk

            actions.job_desk = JobDesk(jobs_folder)
        if planned.front:  # questions to the pool's models, run and kept here (the driver's front answers them)
            from .asks import Asks, entry_stream

            whole = {name: (m.whole.sha256[:12] if m.whole else None) for name, m in pinned.items()}
            actions.asks = Asks(settings_path.parent / "asks", entry_stream(settings.front.http_port, read_key, vouches=env.get("FJOTUR_COORDINATOR", "").encode()),
                                revision_of=whole.get)
            for job_id in actions.asks.recover():
                print(f"ASK {job_id} was lost: the host started again while it ran", flush=True)
            # Batches: kept in a ledger here, run by one scheduler against the same entry (docs/batch.md).
            from ..batch.desk import Desk
            from ..batch.front import entry_count, entry_send, seats_from
            from ..batch.ledger import Ledger
            from ..batch.schedule import Scheduler

            pool_now = lambda: snapshot.read(settings_path.parent / "pool.json", time.time)[0]  # noqa: E731
            # a plan names the weights it runs, as this version pins them (catalog.Model.weights_digest)
            ledger = Ledger(str(settings_path.parent / "batches.db"), time.time,
                            weights_of=lambda model: pinned[model].weights_digest() if model in pinned else None)
            scheduler = Scheduler(ledger, entry_send(settings.front.http_port, read_key), seats_from(pool_now))
            def machines_now():  # the pool's machines as its front last said them (with the driver's own); None until it has
                pool = pool_now()
                return None if pool is None else sorted({*(pool.get("machines") or {}), *([pool["driver"]] if pool.get("driver") else [])})

            actions.batches = Desk(ledger, scheduler, entry_count(settings.front.http_port, read_key),
                                   lambda model: (((pool_now() or {}).get("models") or {}).get(model) or {}).get("thinking"), machines_now)
            from ..batch.openai import OpenAIBatches

            actions.openai_batches = OpenAIBatches(
                ledger, scheduler, lambda: [m for m, said in ((pool_now() or {}).get("models") or {}).items() if "layers" in said], time.time,
                machines_now)
            scheduler.start()
        elif settings.credential_file:  # not the driver: asks are handed to it over the meeting point
            from .. import members as _member_ask
            from .asks import RemoteAsks

            credential_now = lambda: _member_ask.Credential.from_json(json.loads(pathlib.Path(settings.credential_file).read_text(encoding="utf-8")))  # noqa: E731
            actions.asks = RemoteAsks(lambda caller, method, path, body: _member_ask.relay_asks(settings.join, credential_now(), caller, method, path, body))
        files = pathlib.Path(__file__).resolve().parent.parent / "web"
        from .. import members as _members
        from .way_in import PageToken

        # for the owner's browser, and the programs of theirs that speak to the page's interface (the MCP server)
        page_token = PageToken(settings_path, settings.page_port)
        # for a program of this machine's owner that hands in batches for several people (a team's own service): it opens
        # the batches only, under the names that program gives (``page.BATCH_PATHS``); none off the driver, which has none
        batches_token = secrets.token_urlsafe(24) if planned.front else None
        batches_file = settings_path.parent / "secrets" / "batches-token.json"
        if batches_token is not None:
            _members.write_private(batches_file, {"token": batches_token, "port": settings.page_port})
        else:
            batches_file.unlink(missing_ok=True)  # a token of an earlier run, when this machine drove the pool, opens nothing now
        if not files.is_dir():
            print("PAGE: its files are not in this version: only the interface answers", flush=True)
        page = OpenWhenFree(lambda: page_token.open(lambda token: PageServer(
                                actions, files, token, port=settings.page_port, say=lambda line: print(line, flush=True),
                                batches_token=batches_token, icon=tray_here(platform.system()),
                                vouches=env.get("FJOTUR_COORDINATOR", "").encode() or None)),
                            time.monotonic, say=lambda line: print(line, flush=True), port=settings.page_port)
        page.look()
    except OSError as e:  # what the page needs could not be read: the host goes on without its page
        print(f"PAGE not opened: {e}", flush=True)

    memory_said: list[str] = []
    # Edited by hand while this host runs, how memory is lent changes as it does from the page: at once.
    memory_settings_now = Followed(settings_path, memory_settings, lambda found: lending_memory.change(**found),
                                   {"keep_free_gib": settings.keep_free_gib, "lend_at_most_gib": settings.lend_at_most_gib,
                                    "short_of_memory": settings.short_of_memory},
                                   say=lambda line: print(line, flush=True))

    came_up = Started(settings_path.parent)

    from .update_here import HoldNewJobs

    new_jobs = HoldNewJobs(lambda: actions.updating.no_new_jobs() if actions is not None and actions.updating is not None else None,
                           ["jobs", *(w for w in job_workers if w != "jobs")] if planned.jobs else job_workers, supervisor.tell)

    taken_out = None
    if planned.front and settings.pool is not None:  # what the front keeps of a machine's conversations goes with it
        from .taken_out import TakenOut

        def no_longer(gone: list[str]) -> None:
            for member in gone if actions is not None and actions.asks is not None else ():
                actions.asks.member_gone(member)
            supervisor.tell("front", json.dumps({"forget": gone}))  # (one that is not running keeps nothing)

        taken_out = TakenOut(members.Members(pathlib.Path(settings.pool.folder)).identities, no_longer)

    def give_way() -> None:
        if page is not None:
            page.look()  # its port taken when the host started: tried again
        place_models()
        write_status()
        if taken_out is not None:
            taken_out.look()
        if planned.front:
            note_creating()
            if actions is not None and actions.asks is not None and (gone := actions.asks.forget_old()):
                print(f"ASKS let go: {gone}, a week old", flush=True)
        if serve_change is not None and actions is not None and (why := serve_change.overdue(
                aside=lending_memory is not None and lending_memory.aside() is not None)):
            actions.go_back(why)
        if front_watch is not None:
            front = supervisor.workers["front"]
            if front.process is None or front.started_at != watched.get("started_at"):  # started (again) since it was last looked at
                watched["started_at"] = front.started_at
                front_watch.started()
            elif why := front_watch.look():
                # (it is asked where each of its threads stands before it is stopped: what it waited on is gone with it)
                supervisor.restart("front", why, first=json.dumps({"threads": True}))
        if lending_memory is not None:
            memory_settings_now.look()
            try:
                lending_memory.look()
            except Exception as e:  # noqa: BLE001 - memory could not be read this time: nothing changes, said once
                if memory_said[:1] != [str(e)]:
                    memory_said[:] = [str(e)]
                    print(f"MEMORY not looked at: {e}", flush=True)
        if holding is not None:
            # Held or let go by what holds them now: the owner pausing while the input holds the [yield] units holds
            # the rest too, and resuming while the input still holds lets go only of what the pause added.
            holding.look()
        held_jobs[0] = new_jobs.look()
        if downloads is not None and downloads.names():
            machines = ((snapshot.read(settings_path.parent / "pool.json", time.time)[0] or {}).get("machines") or {})
            downloads.settle({**{name: said.get("models") for name, said in machines.items()}, settings.machine or "": keeper.snapshot()})
        came_up.turn()  # (last: a look that fails is no turn)

    # Each model this machine's processor computes, laid out once so that it is mapped, not loaded (``images``).
    from .images import Images, Laying, end_one, end_tree

    processor_workers = [w for w in whole_workers if not on_card(w.unit.device)]

    if sys.platform == "win32":
        lay_out = Laying(lambda numbers: [sys.executable, "-m", "fjotur.engines.whole.image", str(numbers)], end_tree, env={**env, **computing},
                         creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    else:
        lay_out = Laying(lambda numbers: [sys.executable, "-m", "fjotur.engines.whole.image", str(numbers)], end_one, env={**env, **computing},
                         preexec_fn=lambda: os.nice(10))

    images = Images(lay_out, lambda folder: shutil.disk_usage(folder).free, int((stock.get("processor") or {}).get("memory_bytes") or 0),
                    lambda: bool(yielding is not None and yielding.held), say=lambda line: print(line, flush=True))

    lay_now = threading.Event()  # a unit waits for its model to be laid out

    def lay_images() -> None:
        while not ended.is_set():
            lay_now.wait(30.0)
            lay_now.clear()
            if ended.is_set():
                return
            numbers = {w.device: [pathlib.Path(keeper.where(n, catalog.WHOLE)) for n in names_of(w) if keeper.ready(n, catalog.WHOLE)]
                       for w in processor_workers}
            before = {device: supervisor.pid_of(device) for device in numbers}
            for laid in images.step(dict.fromkeys(path for paths in numbers.values() for path in paths)):
                for device, paths in numbers.items():
                    # It maps the model from here on: started again, it loads in a fraction of the time. (One that waited
                    # for this, or was started meanwhile, found it laid out.)
                    if laid in paths and before[device] is not None and supervisor.pid_of(device) == before[device]:
                        supervisor.restart_when_idle(device, f"{laid.name} is laid out to be mapped")

    place_models()  # before anything starts: a unit with no model whole here waits
    threading.Thread(target=keeper.run, name="models", daemon=True).start()
    if links is not None:
        threading.Thread(target=watch_link, name="network", daemon=True).start()
    if processor_workers:
        threading.Thread(target=lay_images, name="images", daemon=True).start()
    # The driver asks too, with its own credential: its machine is in the pool like any other, with the hardware of
    # its units and the name it is given.
    if settings.credential_file and (whole_workers or entry_here is not None):
        threading.Thread(target=ask_pool, name="pool-models", daemon=True).start()
    supervisor.run(until=ended.is_set, before_each=give_way)
    lay_out.stop()  # not left laying a model out beside the next host
    keeper.stop()
    if entry_here is not None:
        entry_here.close()
    if page is not None and page.server is not None:
        page.server.close()
    write_status(now=True)  # the last: every process stopped
    if restart_for:  # the same host again, with the settings as they are now
        _start_again(args, argv, restart_for[0])
    print("STOPPING: " + ("told to stop" if args.forever else "standard input has ended or told to stop"), flush=True)


def _start_again(args, argv, why: str) -> None:
    """The same host again, with the settings as they are now: in place of this process, or, on Windows, by the parent
    that watches it (``again``)."""
    print(f"STARTING AGAIN now: {why}", flush=True)
    sys.stdout.flush()
    if os.environ.get(again.UNDER_PARENT):
        raise SystemExit(again.AGAIN)
    os.execv(sys.executable, [sys.executable, "-m", "fjotur.host", *(argv if argv is not None else sys.argv[1:])])


def _port_free(port: int, system: str | None = None, addresses: Callable[[], list[str]] | None = None) -> bool:
    """Whether the pool's meeting point can listen on ``port``, on every address of this machine. A port whose program has
    just ended is still held by the system for a while (30 s on macOS, 60 on Linux) against a program that takes it
    plainly, and not against one that takes it as the meeting point does (``SO_REUSEADDR``): a pool taken off this
    machine a moment ago is no other program. On macOS a port taken so is also given beside a program that listens on
    one address of the machine alone, whose callers would go on reaching that one: so each address is tried as well.
    On Windows a port let go of is not held, and taken so it would be given beside anyone's: only the plain way counts."""
    def taken(address: str, again: bool) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if again:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((address, port))
            except OSError:
                return True
        return False

    if not taken("0.0.0.0", again=False):
        return True
    if (system or platform.system()) == "Windows":
        return False
    return not any(taken(address, again=True) for address in ["0.0.0.0", *(addresses or _own_addresses)()])


def _own_addresses() -> list[str]:
    """This machine's addresses a pool is reached at: its own, the home network's, and the tailnet's, where it has them."""
    from ..reach import local_address

    return list(dict.fromkeys(a for a in ("127.0.0.1", local_address(), local_address("100.100.100.100")) if a))


def _without_pool(args, argv, settings_path: pathlib.Path) -> None:
    """A machine with no settings yet: only its page runs, where a pool is made (``no_pool``). The host starts again as
    soon as there are settings (a pool made from the page or with `fjotur pool create`) or an invite to trade (`fjotur
    join`), and is then the host of a machine in a pool."""
    from .. import joining
    from ..reach import local_name, reach_for
    from ..setup import MEET_PORT, default_model, machine_name
    from ..new_pool import make_pool
    from .memory_now import memory_here
    from .no_pool import NoPool
    from . import page as page_module
    from .page import OpenWhenFree, PageServer
    from .way_in import PageToken

    say = lambda line: print(line, flush=True)  # noqa: E731
    system = platform.system()
    settings_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)  # where the stock is kept, and the settings will be
    ended, why = threading.Event(), []
    for signal_number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signal_number, lambda *_: ended.set())
    if not args.forever:
        threading.Thread(target=lambda: (sys.stdin.read(), ended.set()), daemon=True).start()
    stock: list = []
    stocked = threading.Event()

    def take():  # at once, so that the pool is not kept waiting for it; kept, so that the host after this one has it
        try:
            stock.append(take_stock(True, kept_stock_file(settings_path.parent, True)))  # as `fjotur pool create`: built
        finally:
            stocked.set()
    threading.Thread(target=take, daemon=True).start()

    def stock_now() -> dict:
        stocked.wait()
        if not stock:
            raise RuntimeError("what this machine could lend could not be found out (the host's log says why)")
        return stock[0]

    def restart(reason: str) -> None:
        why.append(reason)
        ended.set()

    reader = memory_here()
    name = machine_name(local_name(system) or platform.node())
    actions = NoPool(settings_path, machine=lambda: name, system=system, reach=reach_for("home network", system), meet_port=MEET_PORT,
                     models=catalog.shipped(), shelf=catalog.Shelf(cache_folder(system, os.environ, pathlib.Path.home()) / "models"),
                     default_for=default_model, memory_now=reader.now if reader is not None else lambda: None,
                     stock=stock_now, stocked=lambda: stock[0] if stock else None, make_pool=make_pool, port_free=_port_free,
                     restart=restart, clock=time.time)
    files = pathlib.Path(__file__).resolve().parent.parent / "web"
    port = page_module.PAGE_PORT
    page_token = PageToken(settings_path, port)
    page = OpenWhenFree(lambda: page_token.open(lambda token: PageServer(actions, files, token, port=port, say=say, icon=tray_here(system))), time.monotonic, say=say, port=port)
    say(f"NO POOL YET: only the page runs, where a pool is made ({settings_path} is not there)")
    came_up = Started(settings_path.parent)
    while not ended.wait(1.0):
        page.look()
        came_up.turn()
        if settings_path.exists() or joining.pending(settings_path.parent) is not None:
            why.append("this machine has settings now" if settings_path.exists() else "an invite to trade")
            break
    if page.server is not None:
        page.server.close()
    if why:
        _start_again(args, argv, why[0])
    say("STOPPING: told to stop")


def _parent_of_the_host(words: list[str]) -> None:
    """Windows: the process the service manager watches, starting the host until it ends but to be started again."""
    job = again.tie_to_this_process()  # noqa: F841 - held for as long as this process runs
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C reaches the host too, which stops in order; this waits for it
    python, no_window = again.behind_no_window(sys.executable)
    command = [python, "-m", "fjotur.host", *words]
    raise SystemExit(again.again_and_again(lambda: subprocess.call(
        command, env={**os.environ, again.UNDER_PARENT: "1"}, stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr, **no_window)))


def _credential_role(settings) -> str | None:
    """The role this machine's credential says the driver gave it (for its page to show; the driver decides by its own list)."""
    if not settings.credential_file:
        return None
    try:
        from ..members import Credential

        return Credential.from_json(json.loads(pathlib.Path(settings.credential_file).read_text(encoding="utf-8"))).role
    except (OSError, ValueError, KeyError):
        return None


def _born(folder: pathlib.Path) -> float:
    """When a folder was made, where the system keeps that (macOS, Windows), else the earliest time it does keep."""
    found = folder.stat()
    return float(getattr(found, "st_birthtime", None) or min(found.st_ctime, found.st_mtime))


def _free_of(folder: pathlib.Path) -> int | None:
    import shutil

    for at in (folder, *folder.parents):
        if at.exists():
            return shutil.disk_usage(at).free
    return None


def service(args, settings_path: pathlib.Path) -> None:
    """Install or remove the service that keeps this host running, with this Python and this code."""
    from ..install_release import STARTS_AT_LOGIN, whole_path

    def run(words):
        done = subprocess.run(whole_path(words), capture_output=True, text=True, errors="replace")
        if done.returncode:  # what the tool said is the reason; it must reach whoever installs
            raise SystemExit(f"{' '.join(words[:2])} failed ({done.returncode}): {(done.stderr or done.stdout).strip()}")
        return done.stdout

    from ..app import VERSION

    manager = manager_for(platform.system(), run, VERSION)
    if args.what == "uninstall-service":
        print(manager.uninstall(args.name))
        try:
            print(manager.uninstall(TRAY))
        except SystemExit:  # installed before the icon was, or on a machine with no screen: there is none to remove
            pass
        return
    python = pathlib.Path(sys.executable)
    windowless = python.with_name("pythonw.exe")
    program = windowless if sys.platform == "win32" and windowless.exists() else python
    code = pathlib.Path(__file__).resolve().parents[2]  # the folder holding fjotur: run from it, so -m finds this code
    log = pathlib.Path(args.log).resolve() if args.log else settings_path.parent / "host.log"
    log.parent.mkdir(parents=True, exist_ok=True)  # installed before there are settings, the host still writes its log
    job = Job(args.name, str(program), ("-m", "fjotur.host", "run", "--forever", "--settings", str(settings_path),
                                        "--log", str(log)), str(code), alone=HOST_PROCESS)
    print(f"INSTALLING {job.name}: {job.program} {' '.join(job.arguments)} (in {job.workdir})")
    still = None
    try:
        print(manager.install(job))
    except StillRuns as said:
        still = said
    if tray_here(platform.system()):  # the icon beside it, from the next login and now
        icon = Job(TRAY, str(program), ("-m", "fjotur.tray", "--settings", str(settings_path)), str(code), stays=False,
                   what="fjotur's icon: how this machine stands, and a way to its page")
        print(f"INSTALLING {icon.name}: {icon.program} {' '.join(icon.arguments)}")
        try:
            print(manager.install(icon))
        except StillRuns as said:
            still = still or said
    if still is not None:
        print(still, file=sys.stderr)
        raise SystemExit(STARTS_AT_LOGIN)  # told apart from a host that could not be installed, by whoever upgrades


TRAY = "fjotur tray"


def tray_here(system: str) -> bool:
    """Whether this machine shows the icon: a system it is written for, with what it draws with installed (macOS
    draws with PyObjC, the ``tray`` extra; Windows needs nothing)."""
    import importlib.util

    return system == "Windows" or (system == "Darwin" and importlib.util.find_spec("AppKit") is not None)


if __name__ == "__main__":
    main()
