"""The one command its owner uses: ``fjotur`` (or ``fjotur``).

    fjotur open                this machine's page in the browser (127.0.0.1 only)
    fjotur setup [--no-browser]                   keep Fjotur running here and open its page (what the installer does last)
    fjotur setup --check [--wait] [--network tailnet]   what this machine needs before it is in a pool (the network, the engine)
    fjotur status              this machine now: its role in the pool, each unit and what it is doing
    fjotur pool                the pool as the driver sees it (on the driver)
    fjotur pool create [--model M] [--keep-free-gib N]   make this machine (it runs the front) the driver of a new pool
    fjotur pool create --model M [--lend-gib N]   serve M in the pool made here; N: lend that much of this machine's memory from now on
    fjotur pool create --keep-free-gib N   keep N GiB of this machine's memory free for yourself from now on, in the pool made here
    fjotur invite <machine>    an invite for one machine, by the name it will have (on the driver)
    fjotur join                take this machine into the pool (it asks for the invite): its own credential, then keep
                               its host running
    fjotur leave [--purge]     take this machine out of the pool, and stop keeping its host running
    fjotur pool remove <machine>  take a machine out (on the driver): it is dropped at once and kept out
    fjotur pool api [<machine> on|off]   whether that machine's own programs may use the pool's API (on the driver)
    fjotur logs [unit] [-n N]  this machine's recent log, or one unit's lines
    fjotur endpoint            where the LLM entry is, which models it serves, where its key is
    fjotur connect <tool> [--model M] [--write] [--check]   set a coding tool (claude-code, opencode, codex) to use the pool
    fjotur lend                what this machine lends, and what of it cannot run here and why
    fjotur pause | resume      stop lending / lend again
    fjotur jobs …              submit, status, result, cancel (the same as the MCP tools)
    fjotur install | uninstall keep this machine's host running, with this system's own way / stop doing so
    fjotur uninstall --purge   also take Fjotur off this machine whole: its settings, models and program (asks first)
    fjotur catalog             run the device catalog's standard test on the pool and print the report it would share
    fjotur record save [FILE]  the pool's record (its rings, badges and name) in a file, to take to a new first machine
    fjotur record restore FILE [--yes]   put such a file back here: it says what is in it, and asks, first
    fjotur version
    fjotur upgrade             the newest release, checked against its owner's signature, installed beside this one

Every command finds this machine's settings the same way (``--settings``, else FJOTUR_SETTINGS, else where ``fjotur install``
noted them, else the usual folder of this system), and reads the state the resident processes keep: a state too old
to be the current one is said to be the last known, never shown as now. Nothing here changes how anything runs; the
commands that do (pause, resume, install) are the host's own, called as they are.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import pathlib
import sys
import tempfile
import time
from typing import Callable

from . import install_release, outside, snapshot
from .only_the_owners import SEEN_BY_OTHERS, others_come_in, write_text

def _version() -> str:
    """The version of the code that runs: the source's own when it runs from a checkout (a deployed copy may sit beside
    an older install, whose metadata would be another version's), else the package's metadata."""
    import tomllib

    beside = pathlib.Path(__file__).resolve().parents[2] / "pyproject.toml"
    try:
        project = tomllib.loads(beside.read_text(encoding="utf-8"))["project"]
        if project.get("name") == "fjotur":
            return project["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        pass
    from importlib.metadata import version

    return version("fjotur")


VERSION = _version()


def versions() -> dict:
    """What a machine says of the version it runs: the release, and the protocol versions it speaks, oldest to newest.
    The driver says its own beside each machine's, so that a machine on another version can be pointed out. (A
    machine's ``wire`` in the pool's view is another thing: the one version its host and the driver agreed on.)"""
    from .wire import NEWEST, OLDEST

    return {"version": VERSION, "wire_versions": [OLDEST, NEWEST]}
FRESH = 15.0  # seconds: a state older than this is the last known, not the current one


NAME = "fjotur"  # the folders' name


def config_folder(system: str, environ, home: pathlib.Path, name: str = NAME) -> pathlib.Path:
    """Where this system keeps an app's settings."""
    if system == "Darwin":
        return home / "Library" / "Application Support" / name
    if system == "Windows":
        return pathlib.Path(environ.get("APPDATA", home / "AppData" / "Roaming")) / name
    return pathlib.Path(environ.get("XDG_CONFIG_HOME", home / ".config")) / name


def settings_folder(system: str, environ, home: pathlib.Path) -> pathlib.Path:
    """This app's settings folder."""
    return config_folder(system, environ, home)


def settings_path(given: str | None, environ, folder: pathlib.Path) -> pathlib.Path:
    if given:
        return pathlib.Path(given).expanduser().resolve()
    if environ.get("FJOTUR_SETTINGS"):
        return pathlib.Path(environ["FJOTUR_SETTINGS"]).expanduser().resolve()
    noted = folder / "settings-path"
    if noted.exists():
        return pathlib.Path(noted.read_text(encoding="utf-8").strip())
    return folder / "host.toml"


def device_catalog(settings: pathlib.Path, say, host=None) -> int:
    """Run the device catalog's standard test on the pool, by this machine's host, and print the report it would share
    (the same as the page's "share to the device catalog"): nothing is sent anywhere."""
    from .mcp import Host, ToolFailed

    host = host or Host(settings, "owner", lambda: "fjotur-catalog")
    say("running the standard test on the pool (about a minute; its devices step aside for their owners as usual)...")
    try:
        report = host.call("POST", "/api/catalog/report", {}, timeout=960.0)
    except ToolFailed as e:
        say(f"no report: {e}" + (f"\n{e.next_step}" if e.next_step else ""))
        return 1
    say(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def record(settings: pathlib.Path, rest: list[str], say, ask: Callable[[str], str], clock=time.time, host=None) -> int:
    """The pool's record into a file, or one put back: by this machine's host, which keeps it (docs/web-api.md)."""
    from .mcp import Host, ToolFailed
    from .only_the_owners import opened
    from .record_moved import MOST_BYTES

    names = [word for word in rest if not word.startswith("--")]
    if names[:1] not in (["save"], ["restore"]) or len(names) > 2 or (names[0] == "restore" and len(names) < 2) or set(rest) - set(names) - {"--yes"}:
        say("fjotur record save [FILE]: the pool's record in a file\nfjotur record restore FILE [--yes]: put such a file back on this machine")
        return 2
    host = host or Host(settings, "owner", lambda: "fjotur-record")
    path = pathlib.Path(names[1] if len(names) > 1 else time.strftime("fjotur-record-%Y-%m-%d.json", time.localtime(clock())))
    try:
        if names[0] == "save":
            found = host.call("GET", "/api/record/backup")
            with open(path, "x", encoding="utf-8", opener=opened) as out:  # never over another file
                out.write(json.dumps(found, ensure_ascii=False))
            say(f"saved: {path.resolve()}")
            say("It holds the pool's rings, badges, level and name: no key, and nothing anyone asked. It does show in which months the pool was "
                "used, and whoever can guess a machine's name can tell from it whether that machine was in the pool. Only you can read it here: "
                "keep it so. On the new first machine: fjotur record restore <the file>")
            return 0
        if path.stat().st_size > MOST_BYTES:
            say(f"not restored: {path} is too large to be a backup of a record")
            return 1
        given = json.loads(path.read_bytes())
        if not isinstance(given, dict):
            raise ValueError("it is not a backup of a record")
        looked = host.call("POST", "/api/record/backup/look", given)
        for line in _backup_lines(looked):
            say(line)
        if not looked["adds"]:
            say("nothing to add: all of it is in this pool's record already")
            return 0
        if "--yes" not in rest and ask("Put it back here? [y/N] ").strip().lower() not in ("y", "yes"):
            say("nothing was changed")
            return 1
        host.call("PUT", "/api/record/backup", given)
        say("put back. The record as it was stays beside it (record-before-restore.json)")
        return 0
    except FileExistsError:
        say(f"not saved: {path} is there already; name another file")
    except (OSError, ValueError, RecursionError) as error:  # (a file that is not JSON is a ValueError)
        say(f"not {'saved' if names[0] == 'save' else 'restored'}: {error}")
    except ToolFailed as error:
        say(f"not {'saved' if names[0] == 'save' else 'restored'}: {error}" + (f"\n{error.next_step}" if error.next_step else ""))
    return 1


def _backup_lines(looked: dict) -> list[str]:
    def said(one: dict) -> str:
        card = one["card"]
        months, machines = len(card["months"]), len(card["computers"])
        return f"{months} month{'' if months == 1 else 's'} of rings, {machines} machine{'' if machines == 1 else 's'}, level {one['level']['level']}"

    found = looked["found"]
    name = f"{found['card']['name']}: " if found["card"].get("name") else ""
    return [f"in the file: {name}{said(found)}, since {found['card']['since_month']}", f"with it, this pool has {said(looked['after'])}"]


def _ago(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 90:
        return f"{seconds} s"
    if seconds < 5400:
        return f"{seconds // 60} min"
    return f"{seconds // 3600} h {seconds % 3600 // 60} min"


LEFT, STOPPED = install_release.LEFT, install_release.STOPPED


def _just_written(settings: pathlib.Path, within: float = 120.0, clock=time.time) -> bool:
    """Whether the settings are of the last minutes: a host started with them may not have said how it stands yet. On
    Windows that takes some seconds, and whoever asked at once was told to install what was starting."""
    try:
        return 0 <= clock() - settings.stat().st_mtime < within
    except (OSError, AttributeError):
        return False


def status_lines(state: dict | None, age: float | None, settings: pathlib.Path) -> list[str]:
    if settings is not None and (settings.parent / LEFT).exists():
        return ["this machine left its pool and lends nothing: `fjotur join` takes it into one again"]
    if state is None and _just_written(settings):
        return ["it has just been set up, and its host is starting: ask again in a minute (`fjotur status`). Nothing more has to be installed"]
    if state is None:
        return [f"no host has run with {settings} (nothing it keeps is there): start it with `fjotur install`"]
    lines = []
    when = f"as of {_ago(age)} ago" if age is not None and age <= FRESH else f"LAST KNOWN, {_ago(age)} ago: the host is not running"
    role = []
    if state.get("driver"):
        role.append("the pool's driver (meeting point and front)")
    if state.get("takes_jobs"):
        role.append("takes command jobs")
    units = [process.get("state") for process in (state.get("processes") or {}).values()]
    held = bool(state.get("paused")) or (bool(units) and all(unit == "held" for unit in units))  # why is said below
    lends = "in the pool, and lends nothing right now" if held else "lends to the pool"
    lines.append(f"{state['machine']}: " + (", ".join(role) if role else lends) + f"; joins {state['join']} ({when})")
    if state.get("taken_out"):
        from .joining import TAKEN_OUT

        lines.append(f"  {TAKEN_OUT}")
    if state.get("paused"):
        lines.append("  PAUSED: nothing of this machine is lent until `fjotur resume`")
    elif (state.get("yielding") or {}).get("held"):
        out = ((state.get("yield") or {}).get("memory") or {}).get("stepped_aside") if state["yielding"].get("for") == "memory" else None
        if out:  # why it went is of that moment; what it waits for is of now, the same for each unit out
            waits = next(iter(out.values()))
            if waits.get("not_started"):
                lines.append(f"  {memory_waits(waits)}")
            else:
                lines.append(f"  stepped aside for memory: it was {state['yielding']['why']}")
                lines.append(f"    now {memory_waits(waits)}")
        else:
            lines.append(f"  stepping aside: {state['yielding']['why']}")
    if state.get("no_new_jobs"):
        lines.append(f"  {_no_new_jobs(state)}")
    for name, process in state.get("processes", {}).items():
        lent = state.get("lent", {}).get(name)
        what = f" ({lent['engine']} on the {lent['device']}, {lent['memory_gib']:g} GiB" + (
            f", {lent['given_gib']:g} of it given now" if lent.get("given_gib") else "") + ")" if lent else ""
        line = f"  {name}{what}: {process['state']}"
        if process.get("running_s") is not None:
            line += f" for {_ago(process['running_s'])}"
        if process.get("recent_ends"):
            line += f", ended {process['recent_ends']} times in the last 10 min"
        lines.append(line)
        if process.get("gave_up"):
            lines.append(f"    {process['gave_up']}")
        if process["state"] == "waiting" and process.get("waiting_for"):
            lines.append(f"    {process['waiting_for']}")
        if process["state"] == "running" and process.get("cannot_join"):  # running, but kept out of the pool
            lines.append(f"    cannot join the pool: {process['cannot_join']}")
        # A held unit's last words are its stopping when it was held ("standard input has ended"), which reads as a
        # failure: why it is held is said above (stepping aside), and that is the reason.
        if process["state"] not in ("running", "held") and process.get("last"):
            lines.append(f"    last said: {process['last'][-1]}")
    for unit, why in (state.get("refused") or {}).items():
        lines.append(f"  {state['machine']}.{unit}: cannot run here: {why}")
    lines += [f"  {line}" for line in _not_had(state)]
    return lines


def served_lines(pool: dict | None) -> list[str]:
    """What the owner set of a model and does not have now, by the front's view: requests shorter than was set, and why; and
    conversations read whole again at every turn, with what to change where the front found something."""
    lines = []
    for weights, model in ((pool or {}).get("models") or {}).items():
        now, asked = model.get("context"), model.get("context_asked")
        if not model.get("layout") or not now:
            continue
        seats, wanted = model.get("seats"), model.get("seats_asked")
        fewer_now = bool(seats and wanted and seats < wanted)
        if asked and now < asked or fewer_now:
            away = [name + (f", lent {unit['hours']}" if unit.get("hours") and unit.get("open") is False else "")
                    for report in (pool.get("machines") or {}).values() for name, unit in sorted(((report or {}).get("units") or {}).items())
                    if unit.get("state") == "held" and unit.get("does", "model") == "model"]
            back = model.get("context_back_at")
            less = [f"up to {now:,} tokens (set to {asked:,})"] if asked and now < asked else []
            less += [f"{seats} request{'' if seats == 1 else 's'} at once (set to {wanted})"] if fewer_now else []
            lines.append(f"  {weights}: now {' and '.join(less)}: "
                         + ("the conversations it is told to remember (`--keep`) take the rest. " if model.get("context_for_kept") else "not enough memory is lent right now. ")
                         + (f"It goes back at {time.strftime('%H:%M', time.localtime(back))}." if back else "It goes back by itself." if away else
                            "To have it: let it remember fewer, or lend more memory." if model.get("context_for_kept") else "To have it: lend more memory."))
            lines += [f"    not lent now: {'; '.join(away)}"] if away else []
        if model.get("kept") == 0 and model.get("seats"):
            shorter = max((int(tokens) for tokens, said in (model.get("contexts") or {}).items() if int(tokens) < now and said.get("fits") and said.get("kept")), default=None)
            fewer = (model.get("kept_if") or {}).get("seats")
            ways = [f"{fewer} request{'' if fewer == 1 else 's'} at once instead of {model['seats']} (`--seats {fewer}` in the settings' [front] args)"] if fewer else []
            ways += [f"requests of up to {shorter:,} tokens"] if shorter else []
            lines.append(f"  {weights}: remembers no conversation, so every turn is read from the start. To change that: "
                         + (" or ".join(ways) if ways else "lend more memory") + ".")
    return lines


def _no_new_jobs(state: dict) -> str:
    """So that jobs waiting for an update are not taken for stuck ones: where its job service runs, all of the pool's wait."""
    where = "on any machine of the pool" if state.get("takes_jobs") else "here"
    return f"no new command job starts {where} for now: {state['no_new_jobs']}; those waiting start by themselves after"


def _not_had(status: dict | None) -> list[str]:
    """Each model that cannot be downloaded here, and why, once however many of this machine's programs need it."""
    said = [f"{name} cannot be had here: {role.get('error')}" + ("; tried again every few minutes" if role["state"] == "failed" else "")
            for name, roles in ((status or {}).get("models") or {}).items()
            for role in roles.values() if role.get("state") in ("failed", "unknown", "different")]
    return list(dict.fromkeys(said))


def pool_lines(pool: dict | None, age: float | None, jobs: dict | None, status: dict | None) -> list[str]:
    if pool is None:
        if status and not status.get("driver"):
            return [f"the pool's view is kept on its driver, which this machine is not (it joins {status['join']}): run `fjotur pool` there"]
        return ["no view of the pool here yet: the driver's front keeps it once it runs (`fjotur status` says whether it does)"]
    when = f"as of {_ago(age)} ago" if age is not None and age <= FRESH else f"LAST KNOWN, {_ago(age)} ago: the front is not running"
    lines = [f"pool ({when}): {len(pool.get('devices', {}))} units here"]
    for name, device in sorted(pool.get("devices", {}).items()):
        lines.append(f"  {name}" + (f" (machine {device['machine']})" if device.get("machine") else ""))
    for weights, model in pool.get("models", {}).items():
        lines.append(f"  {weights}: " + (model["layout"].splitlines()[0] if model.get("layout") else _why_not("not served", model)))
    lines += served_lines(pool)
    if jobs is not None:
        lines.append("  command jobs: " + ", ".join(f"{n} {state}" for state, n in sorted(jobs.items())) if jobs else "  command jobs: none")
        if status and status.get("no_new_jobs"):
            lines.append(f"    {_no_new_jobs(status)}")
    return lines


def job_counts(folder: pathlib.Path) -> dict | None:
    root = folder / "jobs"
    if not root.exists():
        return None
    counts: dict[str, int] = {}
    for state_file in root.glob("*/*/state.json"):
        try:
            state = json.loads(state_file.read_text(encoding="utf-8")).get("state", "?")
        except (OSError, ValueError):
            continue
        counts[state] = counts.get(state, 0) + 1
    return counts


def log_lines(log: pathlib.Path, unit: str | None, count: int) -> list[str]:
    """The last ``count`` lines of the host's log, over the days it is kept for; with ``unit``, of that part's lines."""
    from .host.kept_log import parts

    kept, found = parts(log), []
    if not kept:
        return [f"no log at {log}"]
    for part in reversed(kept):  # the newest first, and no older one than is asked for
        try:
            lines = part.read_text(encoding="utf-8", errors="replace").splitlines()
        except FileNotFoundError:  # let go, or put aside, just now
            continue
        found = _of_unit(lines, unit) + found
        if len(found) >= count:
            break
    return found[-count:]


def _of_unit(lines: list[str], unit: str | None) -> list[str]:
    if unit:  # (a unit's own lines begin with its name; the host's about it name it after a word. The time before a line is not of what it says.)
        from .host.stamped import unstamped

        lines = [line for line in lines if unstamped(line).startswith(f"[{unit}]") or f" {unit}" in unstamped(line)]
    return lines


def _by_the_host(run_host, words: list[str], say) -> int:
    """One of the host's own commands that reads the settings whole: what is wrong with them is said."""
    try:
        run_host(words)
    except ValueError as e:
        if type(e) is not ValueError:  # (not whole at all: said by ``main``)
            raise
        say(f"this machine's settings, host.toml, cannot be used as they are: {e}")
        return 2
    return 0


def _port_free(port: int) -> bool:
    from .host.__main__ import _port_free as free

    return free(port)


def main(argv=None, environ=os.environ, out=sys.stdout, **given) -> int:
    """``fjotur``: stopped by hand (Ctrl-C), or on settings that cannot be read, it ends in a sentence."""
    import tomllib

    if hasattr(out, "reconfigure"):  # written to a file on Windows, in a code page that lacks some of what is said
        out.reconfigure(errors="replace")
    try:
        return _command(argv, environ, out, **given)
    except StoppedWaiting:
        print("\nstopped waiting; Fjotur goes on in the background: `fjotur status` says where it stands", file=out, flush=True)
    except KeyboardInterrupt:
        print("\nstopped", file=out, flush=True)
    except tomllib.TOMLDecodeError as e:  # the one TOML file a command reads without looking for this itself
        print(f"this machine's settings, host.toml, are not whole or have a mistake in them: {e}. Put that line right, or put back "
              "the file as it was; `fjotur logs` and `fjotur status` still work", file=out, flush=True)
        return 2
    except PermissionError as e:
        print(f"this account may not read or write {e.filename or 'a file it needs'}: give it that right, or run fjotur as the account that "
              "installed it", file=out, flush=True)
        return 2
    return 130


def _command(argv=None, environ=os.environ, out=sys.stdout, system: str | None = None, home: pathlib.Path | None = None,
         run_host: Callable[[list[str]], object] | None = None, run_jobs: Callable[[list[str]], int] | None = None,
         clock=time.time, reach=None, stock: Callable[[], dict] | None = None, ask: Callable[[str], str] = input,
         node: str | None = None, sleep: Callable[[float], None] = time.sleep, host=None, post=None,
         languages: Callable[[], list[str]] | None = None, rmtree: Callable[[pathlib.Path], None] | None = None,
         page_answers: Callable[[int], bool] | None = None, open_page: Callable[[str], bool] | None = None,
         remove_later: Callable[..., list[tuple[pathlib.Path, str]]] | None = None,
         memory_now: Callable[[], object] | None = None, port_free: Callable[[int], bool] | None = None,
         listening: Callable[[int], bool] | None = None, temporary: pathlib.Path | None = None,
         own_entry: Callable[[], dict] | None = None, change_yield: Callable[[dict], object] | None = None) -> int:
    import platform

    words = list(sys.argv[1:] if argv is None else argv)
    if words[:1] and words[0] in ("run", "wait", "get", "cancel"):  # its own words, `--` and all, untouched
        from .job.command_run import main as command_run

        folder = settings_folder(system or platform.system(), environ, home or pathlib.Path.home())
        return command_run(words, out=out, host=settings_path(None, environ, folder))

    parser = argparse.ArgumentParser(prog=NAME, description="Fjotur: lend this machine to a pool, and use the pool.")
    parser.add_argument("what", choices=["open", "setup", "status", "pool", "invite", "join", "leave", "logs", "endpoint", "connect", "lend", "pause", "resume",
                                         "jobs", "install", "uninstall", "version", "catalog", "record", "upgrade"])
    parser.add_argument("--settings", default=None, help="this machine's settings (default: where `fjotur install` noted them)")
    args, args.rest = parser.parse_known_args(argv)  # what follows is the subcommand's own (e.g. `fjotur jobs submit job.json`)
    say = lambda line="": print(line, file=out, flush=True)  # noqa: E731 - each line at once, also into a file a script waits on
    folder = settings_folder(system or platform.system(), environ, home or pathlib.Path.home())
    settings = settings_path(args.settings, environ, folder)
    here = settings.parent
    if run_host is None:
        from .host.__main__ import main as run_host  # noqa: N806 - the host's own command, called as it is
    if args.what == "open":
        import tomllib
        import webbrowser

        try:
            port = int(tomllib.loads(settings.read_text(encoding="utf-8-sig")).get("page_port", 47315))
        except FileNotFoundError:  # in no pool yet: its host runs the page where one is made
            port = 47315
        answers = page_answers or _page_answers
        if "--wait" in args.rest:  # (as `fjotur upgrade` asks: its host has only just been started again)
            for _ in range(int(PAGE_WAITED_S)):
                if answers(port):
                    break
                sleep(1.0)
        if (listening or _listening)(port) and not answers(port):
            say(_anothers(port))
            return 2
        from .host.way_in import address, opening

        if "--no-browser" in args.rest:
            say(f"the page: {address(settings, port)}")
            return 0
        if not _browser_here(system or platform.system(), environ):
            say(f"the page: {address(settings, port)} (open it in a browser on this machine)" if out.isatty() else
                f"the page: http://127.0.0.1:{port}/ (`fjotur open --no-browser` prints the address that opens it in a browser on this machine)")
            return 0
        say(f"the page: http://127.0.0.1:{port}/")
        (open_page or webbrowser.open)(opening(settings, port))
        say("nothing opened, or it cannot be read? `fjotur open --no-browser` prints an address to paste into the browser")
        return 0
    if args.what == "version":
        say(f"fjotur {VERSION}")
        return 0
    if args.what == "upgrade":
        from .upgrade import upgrade

        return upgrade(say, version=VERSION, settings_folder=folder, opener=outside.opener())
    if args.what == "catalog":
        return device_catalog(settings, say, host)
    if args.what == "record":
        return record(settings, args.rest, say, ask, clock, host)
    if args.what == "jobs":
        if run_jobs is None:
            from .job.__main__ import main as run_jobs  # noqa: N806
        return run_jobs(args.rest, environ=environ, out=out)
    of_a_pool = args.what in ("invite", "leave", "endpoint", "connect", "pause", "resume") or (args.what == "pool" and args.rest[:1] in (["remove"], ["api"]))
    if of_a_pool and not settings.exists():
        say("this machine is in no pool yet: run `fjotur pool create` on the first machine, or `fjotur join` on another"
            + (f" (no settings at {settings})" if args.settings else ""))
        return 2
    if args.what == "pool" and args.rest[-1:] == ["--model"]:
        say("--model: the name of the model is missing, as in `fjotur pool create --model Qwen/Qwen3.5-4B`; without --model, one that fits "
            "this machine is chosen")
        return 2
    if args.what in ("pause", "resume"):
        return _by_the_host(run_host, [args.what, "--settings", str(settings)], say)
    if args.what == "lend" and not settings.exists():
        say("this machine is in no pool yet: `fjotur pool create` on the first machine, or `fjotur join` on another, shows what it "
            "would lend and asks")
        return 2
    if args.what == "lend" and args.rest[:1] == ["commands"]:
        return lend_commands(settings, args.rest[1:], say, ask, run_host, folder, system or platform.system())
    if args.what == "lend":
        return _by_the_host(run_host, ["plan", "--settings", str(settings)], say)
    if args.what == "uninstall" and "--purge" in args.rest:
        import shutil

        found = shutil.which("fjotur", path=environ.get("PATH", ""))
        here = system or platform.system()
        if remove_later is None and here == "Windows":
            from .purge import remove_after_exit as remove_later  # noqa: N806
        return purge(here, environ, home or pathlib.Path.home(), folder,
                     pathlib.Path(found) if found else None, say, ask, yes="--yes" in args.rest, rmtree=rmtree or shutil.rmtree,
                     later=remove_later, stop=lambda: run_host(["uninstall-service", "--settings", str(settings)]),
                     # (this machine's own only with its owner's own home: whoever hands another home hands this one too)
                     temporary=temporary if temporary is not None or home is not None else pathlib.Path(tempfile.gettempdir()))
    if args.what in ("install", "uninstall"):
        run_host([f"{args.what}-service", "--settings", str(settings), *args.rest])
        if args.what == "uninstall" and settings.parent.exists():
            write_text(settings.parent / STOPPED, "")
        if args.what == "uninstall":
            stays(system or platform.system(), environ, home or pathlib.Path.home(), folder, say)
        if args.what == "install":
            for mark in install_release.NOT_KEPT:
                (settings.parent / mark).unlink(missing_ok=True)
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            (folder / "settings-path").write_text(str(settings), encoding="utf-8")  # so that every later `fjotur` finds them
        return 0
    if args.what == "setup" and "--check" not in args.rest:  # what the installer runs last: the host, and its page
        import shutil
        import webbrowser

        return start_here(settings, args.rest, say, run_host, folder, page_answers=page_answers or _page_answers,
                          open_page=open_page or webbrowser.open, sleep=sleep, listening=listening or _listening,
                          read=out.isatty(), typed=shutil.which("fjotur", path=environ.get("PATH", "")) is not None,
                          browser_here=_browser_here(system or platform.system(), environ))
    if args.what in ("pool", "join", "setup") and stock is None:
        from .host.__main__ import take_stock

        stock = lambda: take_stock(build=True)  # noqa: E731 - what this machine could lend, its engine built
    if args.what in ("pool", "setup") and reach is None:  # how the others reach this machine: chosen here only
        from .reach import reach_for

        # The home network unless said: the machines on one Wi-Fi or cable need nothing else installed. A tailnet is for
        # machines that are not on one network, until Fjotur reaches them itself.
        network = args.rest[args.rest.index("--network") + 1] if "--network" in args.rest[:-1] else "home"
        try:
            reach = reach_for("home network" if network == "home" else network, system or platform.system())
        except ValueError as e:
            say(str(e))
            return 2

    def read_memory() -> Callable[[], object]:  # what this machine lends now: which model it can serve, whether it can lend at all
        if memory_now is not None:
            return memory_now
        from .host.memory_now import memory_here

        reader = memory_here()
        return reader.now if reader is not None else lambda: None

    if args.what == "setup":
        return setup(say, reach, stock, wait="--wait" in args.rest, sleep=sleep)
    if args.what == "pool" and args.rest[:1] == ["create"]:
        from .setup import asked_beside_gib

        if not node:  # on a Mac, the name its owner gave it (Sharing): the network's name for it can be a DHCP server's
            from .reach import local_name

            node = local_name(system or platform.system()) or platform.node()
        return pool_create(settings, args.rest[1:], say, reach=reach, stock=stock, ask=ask, node=node,
                           run_host=run_host, folder=folder, clock=clock, sleep=sleep, memory_now=read_memory(),
                           port_free=port_free or _port_free, listening=listening or _listening, beside_gib=asked_beside_gib(system or platform.system()),
                           change_yield=change_yield or (lambda given: _by_its_page(settings, "PUT", "/api/yield", given)))
    if args.what == "pool" and args.rest[:1] == ["remove"]:
        return pool_remove(settings, args.rest[1:], say)
    if args.what == "pool" and args.rest[:1] == ["api"]:
        return pool_api(settings, args.rest[1:], say)
    if args.what == "invite":
        in_a_terminal = ask is not input or (sys.stdin is not None and sys.stdin.isatty() and out.isatty())
        return invite(settings, args.rest, say, clock, ask if in_a_terminal else None)
    if args.what == "join":
        from . import languages as system_languages
        from .tray.words import words_for

        asked = languages or system_languages.for_system(system or platform.system(), environ)
        return join(settings, args.rest, say, run_host, folder, stock=stock, ask=ask, clock=clock, sleep=sleep, memory_now=read_memory(),
                    words=lambda key: words_for(asked())(key))  # asked only once there is something to say
    if args.what == "leave":
        return leave(settings, args.rest, say, run_host)
    status, status_age = snapshot.read(here / "status.json", clock)
    if args.what == "status":
        json_out = "--json" in args.rest
        if json_out:
            say(json.dumps({"state": status, "age_s": status_age}, ensure_ascii=False, indent=1))
        elif status is None and not settings.exists() and not (here / LEFT).exists() and (page_answers or _page_answers)(PAGE_PORT):
            say("Fjotur runs, and this machine is in no pool yet: make one on its page (`fjotur open`) or with `fjotur pool create`, "
                "or join one with `fjotur join`")
        else:
            pool = snapshot.read(here / "pool.json", clock)[0] if status and status.get("driver") else None
            for line in [*status_lines(status, status_age, settings), *served_lines(pool)]:
                say(line)
            if settings.exists() and here.resolve() != folder.resolve() and others_come_in(here):
                say(SEEN_BY_OTHERS.format(folder=here))
        return 0
    if args.what == "pool":
        pool, pool_age = snapshot.read(here / "pool.json", clock)
        jobs = job_counts(here / "jobs") if status and status.get("takes_jobs") else None
        for line in pool_lines(pool, pool_age, jobs, status):
            say(line)
        return 0
    if args.what == "logs":
        words, count = list(args.rest), 40
        if "-n" in words:  # with its number taken out: what is left names a unit
            at = words.index("-n")
            said = words[at + 1] if at + 1 < len(words) else ""
            if not (said.isascii() and said.isdigit()) or not int(said):
                say("-n: how many of the last lines, a number above 0, as in `fjotur logs -n 100`")
                return 2
            count = int(said)
            del words[at:at + 2]
        unit = next((word for word in words if not word.startswith("-")), None)
        for line in log_lines(here / "host.log", unit, count):
            say(line)
        return 0
    # endpoint
    import tomllib

    try:
        data = tomllib.loads(settings.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        say(f"no settings at {settings}")
        return 2
    front = data.get("front")
    pool, _ = snapshot.read(here / "pool.json", clock)
    own_entry = own_entry or (lambda: _own_entry(settings))
    if args.what == "connect":
        return connect(args.rest, data, here, pool, say, environ, home or pathlib.Path.home(), clock, post, own_entry)
    if not front:  # this machine's own address, which the pool's driver answers through
        try:
            url = own_entry()["url"]
        except RuntimeError as why:
            say(f"no LLM entry on this machine: {why}")
            return 2
        say(f"LLM entry: {url}  (OpenAI's, Anthropic's and Ollama's formats; this machine only, answered by the pool's driver)")
        say("models: " + (", ".join(sorted((pool or {}).get("models", {}))) or "(the pool has not said yet)"))
        say(f"key: in {here / 'secrets' / 'entry-key.json'}, this machine's own; send it as `Authorization: Bearer <key>`")
        return 0
    say(f"LLM entry: http://127.0.0.1:{front['http_port']}/v1  (OpenAI-compatible chat completions; this machine only, unless the pool's network serves it)")
    say("models: " + ", ".join(sorted((pool or {}).get("models", {})) or [front["model"]]))
    key = data.get("key_file")
    say(f"key: in {here / key if key else '(none: FJOTUR_KEY in the host environment)'}; send it as `Authorization: Bearer <key>`")
    return 0


def _own_entry(settings: pathlib.Path) -> dict:
    """The address and key the pool's API has on this machine, as its host says; ``RuntimeError`` with why there is none."""
    return _by_its_page(settings, "GET", "/api/endpoint")


def _by_its_page(settings: pathlib.Path, method: str, path: str, body: dict | None = None) -> dict:
    """What the host that runs here answers, asked as its page asks it; ``RuntimeError`` with why it does not."""
    from .mcp import Host, ToolFailed

    try:
        return Host(settings, "command", lambda: None, timeout=10).call(method, path, body)
    except ToolFailed as why:
        raise RuntimeError(f"{why}" + (f"; {why.next_step}" if why.next_step else "")) from why


def connect(rest: list[str], data: dict, here: pathlib.Path, pool: dict | None, say, environ, home: pathlib.Path, clock, post=None,
            own_entry: Callable[[], dict] | None = None) -> int:
    """``fjotur connect <tool>``: set a coding tool on this machine to use the pool (``connect``), by the entry on the driver
    or, on another machine, by this machine's own address and key (``own_entry``)."""
    from . import connect as connecting

    words = [w for w in rest if not w.startswith("--")]
    model = rest[rest.index("--model") + 1] if "--model" in rest[:-1] else None
    words = [w for w in words if w != model]
    if len(words) != 1 or words[0] not in connecting.TOOLS:
        say(f"which tool: fjotur connect <{'|'.join(connecting.TOOLS)}> [--model M] [--write] [--check]")
        return 2
    front = data.get("front")
    if front:
        url = f"http://127.0.0.1:{front['http_port']}"
        key_file = data.get("key_file")
        key = (here / key_file).read_text(encoding="utf-8").strip() if key_file else environ.get("FJOTUR_KEY", "")
        if not key:
            say("the entry's key is not in the settings (key_file) nor in FJOTUR_KEY")
            return 2
    else:
        try:
            at = own_entry()
        except RuntimeError as why:
            say(f"the pool's API is not on this machine: {why}")
            return 2
        url, key = at["url"].removesuffix("/v1"), at["key"]
    served = sorted((pool or {}).get("models", {})) or ([front["model"]] if front and "model" in front else [])
    if not served:
        say("the pool has not said yet which models it serves: try again in a minute (`fjotur status` says how it stands)")
        return 2
    if model is not None and model not in served:
        say(f"the pool does not serve {model}; it serves {', '.join(served)}")
        return 2
    if model is None:
        if len(served) > 1:
            say(f"the pool serves several models ({', '.join(served)}): say which with --model")
            return 2
        model = served[0]
    post = post or connecting.post_to(url)
    try:
        context = connecting.context_of(model, key, post)
    except RuntimeError as error:
        say(str(error))
        return 2
    rereads = connecting.read_whole_each_turn((pool or {}).get("models", {}).get(model))
    return connecting.run(connecting.TOOLS[words[0]], connecting.Target(url, key, model, context), say,
                          do_write="--write" in rest, do_check="--check" in rest, post=post, home=home, environ=environ, clock=clock,
                          also=[rereads] if rereads else [])


def lend_commands(settings: pathlib.Path, rest: list[str], say, ask, run_host, folder: pathlib.Path, system: str) -> int:
    """``fjotur lend commands [--threads N] [--memory GIB] [--yes]``, and ``--off``: whether this machine runs command jobs.
    Off until its owner says yes, once told what it means: a program handed in runs as them, and nothing holds it."""
    from .host.actions import remove_unit, set_in_section
    from .job.where import PROGRAMS, driver_of

    parser = argparse.ArgumentParser(prog="fjotur lend commands", description="Let this machine run command jobs (`fjotur run`).")
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="threads they may use together (default: half)")
    parser.add_argument("--memory", type=float, default=None, metavar="GIB", help="memory they may use together (default: what is free, less what you keep)")
    parser.add_argument("--off", action="store_true", help="run none here any more")
    parser.add_argument("--yes", action="store_true", help="do not ask")
    parser.add_argument("--no-install", action="store_true", help="only write the settings")
    a = parser.parse_args(rest)
    text = settings.read_text(encoding="utf-8-sig")
    data = _settings_data(settings)
    driver = "front" in data
    here = "commands" in data if driver else any(u.get("engine") == "program" for u in data.get("unit", []))
    if a.off:
        if not here:
            say("this machine runs no command jobs already")
            return 0
        text = remove_table(text, "[commands]") if driver else remove_unit(text, PROGRAMS)
    else:
        if system == "Windows":
            say("command jobs do not run on Windows itself yet, only on macOS and Linux (inside WSL: docs/job-contract.md)")
            return 2
        if a.threads < 1 or (a.memory is not None and a.memory <= 0):
            say("--threads is a whole number above 0, and --memory GiB above 0")
            return 2
        whose = "you hand in with `fjotur run` on this machine" if driver else f"the pool's driver{f', {named},' if (named := driver_of(settings)) else ''} hands on: from every person and program that can hand jobs in on that machine"
        say(f"Command jobs are programs {whose}. They run here as you, with no sandbox: such a program can read, change and delete "
            "whatever your account can on this machine, and use the network. An AI assistant connected through MCP cannot hand them in as you.")
        say(f"They may use {a.threads} threads together and " + (f"{a.memory:g} GiB of memory" if a.memory else "the memory that is free, less what you keep")
            + "; `fjotur lend commands --off` turns them off again.")
        if not a.yes:
            try:
                answer = ask("run command jobs on this machine? [y/N] ").strip().lower()
            except EOFError:
                answer = ""
                say("(no answer: no; add --yes to turn them on without being asked)")
            if answer not in ("y", "yes"):
                say("nothing changed: this machine runs no command jobs" if not here else "nothing changed")
                return 2
        lent = {"threads": a.threads, **({"memory_gib": a.memory} if a.memory else {})}
        if driver:
            kept = data.get("commands") or {}
            text = set_in_section(remove_table(text, "[commands]"), "[commands]", {**lent, "callers": kept.get("callers", ["owner"]),
                                                                                  **({"folder": kept["folder"]} if "folder" in kept else {})})
        else:
            text = remove_unit(text, PROGRAMS).rstrip() + "\n\n" + "\n".join([
                "[[unit]]", f'name = "{PROGRAMS}"', 'engine = "program"', f'folder = {json.dumps(str(settings.parent / "programs"))}',
                f"threads = {json.dumps(str(a.threads))}", *([f"memory_gib = {a.memory:g}"] if a.memory else [])]) + "\n"
    part = settings.with_name(settings.name + ".part")
    write_text(part, text)
    part.replace(settings)
    say("command jobs are off on this machine from now on" if a.off else "command jobs are on: this machine runs them from now on")
    if not a.no_install:
        _keep_running(settings, rest, say, run_host, folder)
    if not a.off and driver:
        say("hand one in from the folder it works in: `fjotur run --memory 1 -- <command>`")
    return 0


def remove_table(text: str, header: str) -> str:
    """The settings without the table ``header`` (from its header to the next table)."""
    kept, inside = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("["):
            inside = line.strip() == header
        if not inside:
            kept.append(line)
    return "\n".join(kept).rstrip() + "\n"


def set_top(text: str, key: str, value: str) -> str:
    """The settings with a top-level key set (a TOML literal), the rest as it was."""
    import re

    lines = text.splitlines()
    end = next((i for i, line in enumerate(lines) if line.lstrip().startswith("[")), len(lines))
    for i in range(end):
        if re.match(rf"^\s*{re.escape(key)}\s*=", lines[i]):
            lines[i] = f"{key} = {value}"
            return "\n".join(lines) + "\n"
    lines.insert(next((i for i in range(end) if lines[i].strip() and not lines[i].lstrip().startswith("#")), end), f"{key} = {value}")
    return "\n".join(lines) + "\n"


def _settings_data(settings: pathlib.Path) -> dict:
    import tomllib

    # utf-8-sig: an editor on Windows (Notepad, PowerShell 5.1) may put a byte order mark first, which TOML refuses
    return tomllib.loads(settings.read_text(encoding="utf-8-sig"))


PAGE_PORT = 47315  # the host's page when its settings do not say another, as on a machine in no pool yet


def _page_port(settings: pathlib.Path) -> int:
    import tomllib

    try:
        return int(tomllib.loads(settings.read_text(encoding="utf-8-sig")).get("page_port", PAGE_PORT))
    except (OSError, ValueError):
        return PAGE_PORT


def _page_answers(port: int) -> bool:
    """Whether a host's page answers on this machine at ``port``: whatever it answers, it says it is one (``Server``),
    which another program that listens there does not."""
    import http.client
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=2) as answer:
            said = answer.headers.get("Server", "")
    except urllib.error.HTTPError as e:
        said = e.headers.get("Server", "")
    except (OSError, http.client.HTTPException):
        return False
    return said.startswith("fjotur-page")


def _listening(port: int) -> bool:
    import socket

    try:
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
    except OSError:
        return False
    return True


def _anothers(port: int) -> str:
    return (f"port {port}, where Fjotur's page opens, is another program's on this machine: stop that program, and the page "
            "opens there within seconds")


def _browser_here(system: str, environ) -> bool:
    """Whether a browser opened here would be in front of its owner: not over ssh, and on Linux only with a screen
    (else Python opens a text browser in the very terminal)."""
    if environ.get("SSH_CONNECTION") or environ.get("SSH_TTY"):
        return False
    return system in ("Darwin", "Windows") or bool(environ.get("DISPLAY") or environ.get("WAYLAND_DISPLAY"))


PAGE_WAITED_S = 60.0  # what `fjotur open --wait` waits for a host that is starting
PAGE_OPENS_S = 10.0  # a page of ours that listens answers well before this


def start_here(settings: pathlib.Path, rest: list[str], say, run_host, folder: pathlib.Path, *, page_answers, open_page,
               sleep, browser_here: bool, listening: Callable[[int], bool] = lambda port: False, typed: bool = True, read: bool = True, wait_s: float = 120.0, every: float = 1.0) -> int:
    """Keep this machine's host running and open its page, where a pool is made or joined: what the installer does
    last, so that its owner goes on in the browser rather than in a terminal. A host that runs already is left as it is.
    ``read``: what is said goes to a terminal, and not into a file or another program, which would keep the address."""
    from .host.way_in import address, opening

    port = _page_port(settings)
    url = f"http://127.0.0.1:{port}/"
    if page_answers(port):
        say("Fjotur runs on this machine already")
    else:
        if not _keep_running(settings, rest, say, run_host, folder):
            return 0
        waited = 0.0
        while not page_answers(port):
            if waited >= PAGE_OPENS_S and listening(port):
                say(f"Fjotur is kept running, but {_anothers(port)}")
                return 1
            if waited >= wait_s:
                say(f"Fjotur is kept running, but its page does not answer yet: open {url} in a minute; "
                    "`fjotur status` and `fjotur logs` say how it stands")
                return 1
            sleep(every)
            waited += every
    if browser_here and "--no-browser" not in rest and open_page(opening(settings, port)):
        say(f"its page is open in your browser: {url}")
    elif read:
        say(f"its page: {address(settings, port)} (open it in a browser on this machine)")
    else:
        say(f"its page: {url} (`fjotur open --no-browser` prints the address that opens it in a browser on this machine)")
    say("there: make a pool on the first machine, and add each other one to it" if not settings.exists() else
        "there: how this machine and its pool stand")
    if not typed:  # the shell the installer ran in was open before the command was put on its path
        say("to type `fjotur` commands, open a new terminal window first: this one does not know the command yet")
    return 0


def setup(say, reach, stock, *, wait: bool, sleep, every: float = 5.0, most: int = 720) -> int:
    """Look at what this machine needs before it can be in a pool, and say what to do about each; with ``wait``, look
    again every few seconds until the network is ready (the owner connecting the machine, or installing and logging in
    to Tailscale meanwhile)."""
    from .host.plan import propose
    from .setup import lent_lines

    told: list[str] = []
    for _ in range(most):
        problems = reach.problems()
        if not problems:
            break
        if problems != told:
            for problem in problems:
                say(f"waiting: {problem}" if wait else f"not yet: {problem}")
            told = problems
        if not wait:
            return 2
        sleep(every)
    else:
        say("still waiting after an hour; run `fjotur setup --check --wait` again when ready")
        return 2
    say(f"network: ready, this machine is {reach.address()} on the {getattr(reach, 'setting', 'home network')}")
    say("building and checking the engine on this machine (a minute or two the first time)...")
    units = propose(stock())
    if units:
        say("this machine could lend:")
        for line in lent_lines(units):
            say(line)
    else:
        say("this machine has nothing the pool's engines can use; `fjotur lend` says why")
    say("next: on the first machine, `fjotur pool create`; on every other one, what `fjotur invite <its name>` prints on the first")
    return 0


def _lend(stock, ask, say, rest, fitted: Callable[[tuple], tuple] = lambda units: units) -> tuple | None:
    """The units this machine could lend, shown to its owner, and the ones the owner says yes to (all, with --yes).
    None where it has an engine for them that could not be built, with why said. ``fitted``: each unit with what it is
    to lend, where that depends on the model."""
    from .host.plan import propose
    from .setup import lent_lines

    say("looking at what this machine can lend (its engine is built the first time: up to a few minutes on Windows)...")
    found = stock()
    units = propose(found)
    if not units:
        broken = [e["reason"] for e in found.get("engines", ()) if e.get("usable") is None]
        if broken:  # an engine that belongs here and could not be made: to be put right first, not joined without
            say("this machine could lend to the pool, but its engine could not be made ready:")
            for why in broken:
                say(f"  {why}")
            return None
        say("this machine has nothing the pool's engines can use (see `fjotur lend` for why); it joins lending nothing")
        return ()
    units = fitted(units)
    say("this machine would lend:")
    for line in lent_lines(units):
        say(line)
    if "--yes" in rest:
        return units
    try:
        answer = ask("lend these? [Y/n] ").strip().lower()
    except EOFError:  # no one to ask (run from a script): the default, as Enter would
        answer = ""
        say("(no answer: yes)")
    if answer in ("n", "no"):
        say("lending nothing for now: add units later with `fjotur lend`")
        return ()
    return units


def stays(system: str, environ, home: pathlib.Path, folder: pathlib.Path, say) -> None:
    """What ``fjotur uninstall`` leaves on this machine, said where it is, and how all of it goes."""
    import shutil

    from . import purge as places_of

    found = shutil.which("fjotur", path=environ.get("PATH", ""))
    left = places_of.places(system, environ, home, folder, pathlib.Path(found) if found else None)
    if left:
        say("Fjotur no longer runs here. These stay, so that `fjotur install` goes on where it was:")
        for place in left:
            say(f"  {place.path}  ({places_of.size(place.path) / 2**30:.1f} GiB): {place.what}")
        say("to remove all of it: `fjotur uninstall --purge`")


def purge(system: str, environ, home: pathlib.Path, folder: pathlib.Path, command: pathlib.Path | None, say, ask, *,
          yes: bool, rmtree, later: Callable[..., list[tuple[pathlib.Path, str]]] | None = None,
          stop: Callable[[], object] = lambda: None, temporary: pathlib.Path | None = None) -> int:
    """Take Fjotur off this machine whole, once its owner says yes: what is there is listed first, with its size,
    because the settings of a machine that made a pool hold the pool's keys, which nothing gives back. What cannot
    be removed while this runs (on Windows, the command doing this and the Python it runs on) is given to ``later``,
    which moves it out of the way now, has it deleted once this has ended, and says what it could not move
    (``purge.remove_after_exit``: the command itself stays where it is until then).
    ``temporary``: the folder versions up to 1.11.0 kept the engine they built in; what is left of it goes too, and
    where it cannot the rest is removed all the same. ``stop``: stops keeping its host running, once the answer is yes:
    on a no, what ran runs on."""
    from . import purge as places_of

    found = places_of.places(system, environ, home, folder, command)
    old = places_of.old_engines(temporary) if temporary is not None else []
    if not found and not old:
        say("nothing of Fjotur is left on this machine")
        return 0
    say("this removes, for good:")
    for place in found:
        say(f"  {place.path}  ({places_of.size(place.path) / 2**30:.1f} GiB): {place.what}")
    if old:
        say(f"  {temporary}: {len(old)} file{'s' if len(old) > 1 else ''} named integer_forward_..., the engine as earlier versions built it")
    if not yes:
        try:
            answer = ask("remove all of these? [y/N] ").strip().lower()
        except EOFError:  # no one to ask: nothing is removed without a yes
            answer = ""
        if answer not in ("y", "yes"):
            say("nothing removed, and Fjotur runs on as it did (to stop it and keep everything: `fjotur uninstall`)")
            return 1
    stop()
    listed = {place.path for place in found}
    for place in places_of.places(system, environ, home, folder, command):  # made by the host after the list, before it stopped
        if place.path not in listed:
            say(f"  {place.path}: {place.what}")
            found.append(place)
    left = []
    for place in found:
        why = places_of.remove(place, rmtree, pathlib.Path.unlink)
        if why:
            left.append((place, why))
    stay = [(place.path, why) for place, why in left]
    if left and later is not None:
        data = places_of.data_folder(system, environ, home)
        stay = later([path for path, _ in stay], command=command, note=places_of.note_of(data))
        if system == "Windows" and any(place.path == command for place, _ in left) and command.exists():
            try:
                places_of.keep_known(data)
            except OSError as error:
                say(f"{command} is Fjotur's own: delete it before installing again ({error})")
        for place, _ in left:
            if not any(path.is_relative_to(place.path) for path, _ in stay):
                say(f"{place.path} is in use by this command: what it held is deleted a moment after this ends")
    for path, why in stay:
        say(f"left {path}: {why}; remove it once this has ended")
    for path, why in places_of.remove_old_engines(temporary) if temporary is not None else ():  # not counted as a removal that failed
        say(f"left {path}, a file of an earlier version that nothing uses: {why}")
    say("removed" + (" the rest" if stay else "") + ". Python and uv's cache are uv's, which other programs may use: "
        "`uv cache clean` empties the cache")
    return 0 if not stay else 1


class StoppedWaiting(Exception):
    """The owner stopped a command that only waits (Ctrl-C) for what the host does."""


@contextlib.contextmanager
def _waiting():
    """Around what only waits for the host: stopped by hand, it ends nothing the host does."""
    try:
        yield
    except KeyboardInterrupt:
        raise StoppedWaiting from None


def _keep_running(settings: pathlib.Path, rest: list[str], say, run_host, folder: pathlib.Path) -> bool:
    if "--no-install" in rest:
        say("not kept running (--no-install): `fjotur install` when ready")
        return False
    run_host(["install-service", "--settings", str(settings)])
    for mark in install_release.NOT_KEPT:
        (settings.parent / mark).unlink(missing_ok=True)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    (folder / "settings-path").write_text(str(settings), encoding="utf-8")
    return True


def _size(count: int) -> str:
    return f"{count / 2**30:.1f} GiB" if count >= 2**30 / 10 else f"{count / 2**20:.0f} MiB"


def _why_not(said: str, model: dict) -> str:
    return f"{said}: {model['why_not']}" if model.get("why_not") else said


def progress_lines(status: dict | None, pool: dict | None) -> list[str]:
    """What a machine just set up is doing, as its owner would want to hear it while waiting: each model being
    downloaded and how far, each unit waiting and for what, and, on the driver, how each model is laid out."""
    lines = []
    for name, roles in ((status or {}).get("models") or {}).items():
        for role, state in roles.items():
            if state.get("state") in ("downloading", "waiting") and state.get("total_bytes"):
                lines.append(f"downloading {name}: {state.get('done_bytes', 0) / state['total_bytes']:.0%} "
                             f"of {_size(state['total_bytes'])}")
    lines += _not_had(status)
    for name, process in ((status or {}).get("processes") or {}).items():
        if process.get("state") == "running" and process.get("cannot_join"):
            lines.append(f"{name} cannot join the pool: {process['cannot_join']}")
        if process.get("state") == "waiting":
            lines.append(f"{name} waits: {process.get('waiting_for')}")
        elif process.get("state") == "gave up":
            lines.append(f"{name} stopped: {process.get('gave_up')}")
        elif process.get("state") == "held":
            yielding = (status or {}).get("yielding") or {}
            lines.append(f"{name} held: {yielding.get('why') or 'this machine is held for its owner'}")
            if yielding.get("for") == "memory":  # it lasts as long as the owner keeps this much: say where that is set
                lines.append(memory_waits((((status or {}).get("yield") or {}).get("memory") or {}).get("stepped_aside", {}).get(name)))
    for name, model in ((pool or {}).get("models") or {}).items():
        lines.append(f"{name}: " + (model["layout"].splitlines()[0] if model.get("layout") else _why_not("not served yet", model)))
    return lines


# What keeping less for oneself may bring, by ``no_pool.Shortage.effect``.
KEEPING_LESS = {"slow": "your computer may slow down", "stops": "the model stops by itself when memory runs low"}


def memory_waits(out: dict | None) -> str:
    """What a unit held for memory waits for, and what its owner can do now. ``out``: what the host says of it
    (``memory.Lending.status``); None from one that says nothing of it."""
    lacks, after = (out or {}).get("lacks_gib"), (out or {}).get("back_after_s")
    if (out or {}).get("not_started"):
        if not lacks and not out.get("short"):
            return "not started yet: there is enough memory now. If it stays that way for a minute, the model starts."
        found = out.get("shortage") or {}
        less = found.get("keep_free_gib")
        return ((f"not started yet: {lacks:.1f} GiB of memory short" if lacks else "not started yet: short of memory")
                + ". The model starts by itself once there is enough. You can close some programs"
                + (f", or lower \"Keep for myself\" to {less:g} GiB on this computer's page (`fjotur open`); {KEEPING_LESS[found.get('effect')]}" if less is not None else "") + ".")
    until = (f"until {lacks:.1f} GiB more is free: close some programs, or" if lacks else
             "until there is more than the owner keeps: close some programs, or" if lacks is None else "to see that memory stays free; to need less of it,")
    looks = f"; it is looked at again in {math.ceil(after / 60)} min" if after else ""
    return (f"held for memory {until} lower \"Keep for myself\" under Memory on this machine's page (`fjotur open`), or "
            f"keep_free_gib under [yield] in its settings{looks}")


def ready(status: dict | None, pool: dict | None, driver: bool) -> bool:
    """A driver is ready when a model it serves is laid out; another machine when every unit it lends runs."""
    if driver:
        return any(model.get("layout") for model in ((pool or {}).get("models") or {}).values())
    processes = (status or {}).get("processes") or {}
    return bool(processes) and all(p.get("state") == "running" and not p.get("cannot_join") for p in processes.values())


def stopped_for_good(status: dict | None, driver: bool) -> list[str]:
    """The processes the host gave up on that keep this machine from ever being ready: on a driver its meeting point
    and front (the other machines' units can still lay a model out without one of its own), elsewhere any unit."""
    return [name for name, process in ((status or {}).get("processes") or {}).items()
            if process.get("state") == "gave up" and (not driver or name in ("meet", "front"))]


HELD_FOR_MEMORY_S = 45.0  # a unit held for memory this long is not waiting for a moment's peak to pass


def cannot_start(status: dict | None, model: str | None = None) -> str | None:
    """What keeps a new pool serving ``model`` from starting until its owner does something: ``disk`` (no room for the model) or
    ``memory`` (the unit is held for it); None while there is nothing of the kind."""
    status = status or {}
    if any(role.get("no_room") and role.get("state") == "failed" for name, roles in (status.get("models") or {}).items()
           if model is None or name == model for role in roles.values()):
        return "disk"
    out = list((((status.get("yield") or {}).get("memory") or {}).get("stepped_aside") or {}).values())
    if out and all(o.get("not_started") and not o.get("lacks_gib") and not o.get("short") for o in out):
        return None  # there is room by now: it starts within a minute
    if (status.get("yielding") or {}).get("for") == "memory" and any(p.get("state") == "held" for p in (status.get("processes") or {}).values()):
        return "memory"
    return None


def _no_room_for_any(status: dict | None) -> bool:
    """Whether the disk has no room for any model of the pool this machine was to help with."""
    models = (status or {}).get("models") or {}
    return bool(models) and all(any(role.get("no_room") and role.get("state") == "failed" for role in roles.values()) for roles in models.values())


def about_to_stop(status: dict | None) -> bool:
    """Whether what this machine lends runs, while the host says memory is short: it is stopped some seconds later, if
    that stays so, and saying in between that it lends would be taken back at once."""
    memory = ((status or {}).get("yield") or {}).get("memory") or {}
    return bool(memory.get("short")) and ready(status, None, driver=False)


def _what_to_do(short_of: str, smaller: str | None) -> str:
    again = f"or serve a smaller model: `fjotur pool create --model {smaller}`" if smaller else ""
    if short_of == "disk":
        return "not started: free that much on the disk and it goes on by itself (`fjotur status` says when)" + (f"; {again}" if again else "")
    return ("not started: this machine is short of memory (by how much is above): close some programs and it goes on by itself"
            + (f"; {again}" if again else "; or lower \"Keep for myself\" on its page (`fjotur open`)"))


def _joined_but_held(status: dict | None, short_of: str = "memory") -> str:
    """What a machine that has joined says when what it lends is held for memory, or has no room on the disk: it is in the
    pool, and need not be joined again."""
    if short_of == "disk":
        return ("joined, but it lends nothing yet: the disk has no room for the model (how much it takes is above). Free that much and it "
                "goes on by itself; `fjotur status` says how it stands")
    from .host.memory import down_to_a_tenth
    from .host.no_pool import LEAST_ASKED_GIB

    processes = (status or {}).get("processes") or {}
    some = "the rest of what it lends runs; " if any(p.get("state") == "running" for p in processes.values()) else ""
    memory = ((status or {}).get("yield") or {}).get("memory") or {}
    kept = memory.get("keep_free_gib") if memory.get("keep_free_gib") is not None else memory.get("keep_free_default_gib")
    lacks = max((out.get("lacks_gib") or 0 for out in (memory.get("stepped_aside") or {}).values()), default=0)
    less = down_to_a_tenth(kept - lacks) if kept is not None and lacks else None
    to = " until it goes on by itself" if less is None else f" to {less:g} GiB" if less >= LEAST_ASKED_GIB else (
        f" to {LEAST_ASKED_GIB:g} GiB, and close some programs as well")
    return (f"joined, but {some or 'it lends nothing yet: '}this machine is short of memory (by how much is above). Lower \"Keep for "
            f"myself\" under Memory on its page (`fjotur open`){to}; closing some programs may be enough too. `fjotur status` says how it stands")


def follow(here: pathlib.Path, say, *, driver: bool, clock, sleep, every: float = 5.0, most_s: float = 1800.0,
           model: str | None = None, smaller: str | None = None) -> bool:
    """Say what the machine is doing until it is ready (or ``most_s`` has gone by, or the host gave up on a process
    it cannot be ready without, or the disk or the memory is short: said, rather than waited on for half an hour), each
    change once. Only what is written from now on counts: what is there may be of a host stopped a moment ago.
    ``model``: the one a driver is to serve; ``smaller``: a smaller one to name where it cannot start."""
    said: list[str] = []
    held_since = short_since = None
    began = clock()
    while clock() - began < most_s:
        status, pool = (found if age is not None and age <= clock() - began else None for found, age in
                        (snapshot.read(here / "status.json", clock), snapshot.read(here / "pool.json", clock) if driver else (None, None)))
        lines = progress_lines(status, pool)
        for line in lines:
            if line not in said:
                say(f"  {line}")
        said = lines
        waits = not driver and about_to_stop(status)
        short_since = (short_since if short_since is not None else clock()) if waits else None
        if ready(status, pool, driver) and (not waits or clock() - short_since >= HELD_FOR_MEMORY_S):  # (short that long and not stopped: it is not going to be)
            return True
        short_of = cannot_start(status, model)
        if not driver and short_of == "disk" and not _no_room_for_any(status):  # (another of the pool's models may still fit)
            short_of = None
        waited_out = short_of == "memory" or (short_of == "disk" and not driver)  # (the pool's models come one after another)
        held_since = (held_since if held_since is not None else clock()) if waited_out else None
        if (short_of == "disk" and driver) or (held_since is not None and clock() - held_since >= HELD_FOR_MEMORY_S):
            say(_what_to_do(short_of, smaller) if driver else _joined_but_held(status, short_of))
            return False
        if stopped_for_good(status, driver):
            say(f"not ready: the host gave up on {', '.join(stopped_for_good(status, driver))} (why is above); "
                "`fjotur status` says where it stands")
            return False
        sleep(every)
    say("not ready yet after 30 minutes: `fjotur status` says where it stands")
    return False


CREATE_TAKES = ("--model", "--keep-free-gib", "--lend-gib", "--name", "--address", "--network")  # each with what follows it
CREATE_SAYS = ("--yes", "--no-wait", "--no-install")


def not_taken(rest: list[str], takes: tuple[str, ...], says: tuple[str, ...]) -> list[str]:
    """The options in ``rest`` a command does not know: left unsaid, it would do another thing than it was asked."""
    values = {i + 1 for i, word in enumerate(rest) if word in takes}
    return [word for i, word in enumerate(rest) if i not in values and word.startswith("--") and word not in takes + says]


HOST_SILENT_S = 60.0  # a running host rewrites its status every few seconds: one this old is not running


def pool_create(settings: pathlib.Path, rest: list[str], say, *, reach=None, stock=None, ask=input, node: str = "",
                run_host=None, folder: pathlib.Path | None = None, clock=time.time, sleep=time.sleep,
                memory_now: Callable[[], object] = lambda: None, port_free: Callable[[int], bool] = lambda port: True,
                listening: Callable[[int], bool] = lambda port: False, beside_gib: float = 0.0,
                change_yield: Callable[[dict], object] = lambda given: None) -> int:
    from . import members

    if unknown := not_taken(rest, CREATE_TAKES, CREATE_SAYS):
        say(f"`fjotur pool create` does not know {', '.join(unknown)}: nothing was done. It takes {', '.join(CREATE_TAKES + CREATE_SAYS)}, "
            "each value after a space, as in `--model Qwen/Qwen2.5-0.5B-Instruct`")
        return 2
    if not settings.exists():
        if "--lend-gib" in rest:
            say(LEND_GIB)
            return 2
        return _new_pool(settings, rest, say, reach=reach, stock=stock, ask=ask, node=node, run_host=run_host, folder=folder,
                         clock=clock, sleep=sleep, follow_after="--no-wait" not in rest, memory_now=memory_now, port_free=port_free, listening=listening,
                         beside_gib=beside_gib)
    data = _settings_data(settings)
    if "front" not in data:
        say("this machine runs no front: the driver is the machine whose settings have [front]")
        return 2
    if "--keep-free-gib" in rest and "pool" in data:
        if (keep := _kept(rest)) is None:
            say(KEEP_FREE_GIB)
            return 2
        if not _keep_from_now_on(settings, keep, say, change_yield, clock):
            return 2
        if "--model" not in rest and _running(settings, clock):
            return 0
    named = "--model" in rest[:-1] and "pool" in data
    if named and rest[rest.index("--model") + 1] != data["front"].get("model"):
        return _serve_instead(settings, rest, say, run_host, folder, clock=clock, sleep=sleep, memory_now=memory_now, ask=ask)
    if "--lend-gib" in rest:
        say(LEND_GIB)
        return 2
    if named and (done := _lend_what_it_takes(settings, rest, say, run_host, folder, clock=clock, sleep=sleep, memory_now=memory_now)) is not None:
        return done
    address = rest[rest.index("--address") + 1] if "--address" in rest else (data.get("pool") or {}).get("address")
    if not address:
        say("give --address HOST:PORT: where the other machines reach this machine's meeting point (its address on the home network or tailnet)")
        return 2
    folder_text = (data.get("pool") or {}).get("folder", "secrets/pool")
    pool = members.create(settings.parent / folder_text)
    if "pool" not in data:
        write_text(settings, settings.read_text(encoding="utf-8").rstrip() + f'\n\n[pool]\nfolder = "{folder_text}"\naddress = "{address}"\n'
                             "accept_shared_secret = true   # machines that have not joined with `fjotur join` yet\n")
    say(f"pool {pool}: this machine is its driver; invite each other machine with `fjotur invite <its name>`")
    # Made before, but kept running by no host here (installing it failed then, or it was uninstalled): a pool no host
    # runs answers no one, so it is installed now rather than said to be there.
    if not _running(settings, clock) and _keep_running(settings, rest, say, run_host, folder):
        say("no host ran it here: it is kept running now; `fjotur status` says where it stands")
    return 0


KEEP_FREE_GIB = "--keep-free-gib: how many GiB stay free for you, a number 0 or above, as in `fjotur pool create --keep-free-gib 3`"


def _kept(rest: list[str]) -> float | None:
    """What ``--keep-free-gib`` in ``rest`` says; None where it is no amount."""
    from .host.plan import is_gib

    try:
        keep = float(rest[rest.index("--keep-free-gib") + 1])
    except (IndexError, ValueError):
        return None
    return keep if is_gib(keep) else None


def _running(settings: pathlib.Path, clock) -> bool:
    """Whether a host runs by these settings now."""
    _, age = snapshot.read(settings.parent / "status.json", clock)
    return age is not None and age <= HOST_SILENT_S


def _keep_from_now_on(settings: pathlib.Path, keep: float, say, change_yield: Callable[[dict], object], clock) -> bool:
    """``fjotur pool create --keep-free-gib N`` where the pool is made already: kept from now on. The host that runs takes
    it at once and starts nothing again, so that no answer is cut off; where none runs it is written down for when one does."""
    from .host.actions import set_in_section

    if _running(settings, clock):
        try:
            change_yield({"keep_free_gib": keep})
        except RuntimeError as why:
            say(f"nothing changed: {why}")
            return False
    else:
        _put(settings, set_in_section(settings.read_text(encoding="utf-8-sig"), "[yield]", {"keep_free_gib": keep}))
    say(f"From now on, {keep:g} GiB of this computer's memory is kept for you.")
    return True


LEND_GIB = ("--lend-gib goes with another model for a pool made here already, as in `fjotur pool create --model <model> --lend-gib 12`; "
            "at any time, what this machine lends is changed on its page (`fjotur open`)")
LINGERS_S = 65.0  # how long a system may keep a port whose program has just ended (Linux 60 s, macOS 30)


def _comes_free(port: int, port_free, listening, sleep) -> bool:
    """Whether ``port`` can be listened on, once what a program that has just ended left of it is gone: a pool removed a
    moment ago is not another program. One that listens there now is said at once."""
    waited = 0.0
    while not port_free(port):
        if listening(port) or waited >= LINGERS_S:
            return False
        sleep(1.0)
        waited += 1.0
    return True


def _new_pool(settings: pathlib.Path, rest: list[str], say, *, reach, stock, ask, node, run_host, folder,
              clock=time.time, sleep=time.sleep, follow_after: bool = True, memory_now: Callable[[], object] = lambda: None,
              port_free: Callable[[int], bool] = lambda port: True, listening: Callable[[int], bool] = lambda port: False, beside_gib: float = 0.0) -> int:
    """A pool from nothing: this machine its driver, reached over the owner's network, lending what the owner says yes
    to, its front serving a model of the catalog (where none is named, the one for what this machine lends now); then
    kept running."""
    from .host.no_pool import (keep_at_first_gib, least_gib, lendable_now_gib, needs_gib, runs_on, shares_memory, said_to_lack, short_now_gib,
                               shortage, sized, starts_gib)
    from .host.memory import up_to_a_tenth
    from .host.plan import keep_free_default
    from .models import catalog
    from .new_pool import make_pool
    from .setup import DEFAULT_MODEL, HTTP_PORT, MEET_PORT, ONE_REQUEST_GIB, default_model, larger_default, machine_name

    keep = None  # what is kept for the owner, where it is not the default
    worked_out = False  # and whether it was worked out here, not said by them
    if "--keep-free-gib" in rest:
        if (keep := _kept(rest)) is None:
            say(KEEP_FREE_GIB)
            return 2
    problems = reach.problems()
    if problems:
        for problem in problems:
            say(f"not yet: {problem}")
        say("then run `fjotur pool create` again")
        return 2
    models = catalog.shipped()
    model = rest[rest.index("--model") + 1] if "--model" in rest else None
    if model is not None and model not in models:
        say(f"no model {model} in this version; one of: {', '.join(catalog.offered(models))}")
        return 2
    if model is not None and (instead := models[model].instead) is not None:
        say(catalog.retired_words(model, instead))
        return 2
    try:
        reach.open(MEET_PORT)
    except RuntimeError as e:
        say(f"not yet: {e}")
        return 2
    taken = [port for port in (MEET_PORT, HTTP_PORT) if not _comes_free(port, port_free, listening, sleep)]
    if taken:
        for port in taken:
            say(f"not yet: port {port} is already taken: another program on this machine listens there, and the pool needs it")
        say("stop that program, then run `fjotur pool create` again")
        return 2
    machine = rest[rest.index("--name") + 1] if "--name" in rest else machine_name(node)
    named, shelf = model is not None, catalog.Shelf(settings.parent / "models")
    lendable: float | None = None
    reading = None
    larger = ""  # what would let this machine serve a larger model, where only its free memory now stands in the way

    def fitted(units: tuple) -> tuple:
        """The model chosen, where none was named, by what these units can lend now; and each unit lending what it takes."""
        nonlocal model, lendable, larger, reading, keep, worked_out
        reading = _reading(memory_now)
        if keep is None and (less := keep_at_first_gib(reading, models.values(), units, shelf)) is not None:
            keep, worked_out = less, True
            say(f"{keep:g} GiB of memory stays free for you: beside the usual {keep_free_default(reading.total_bytes):g} GiB not even the smallest "
                "model would run here now (another amount with --keep-free-gib, or later on its page)")
        lendable = lendable_now_gib(reading, units, keep)
        if model is None:
            model = default_model(lendable, lambda name: runs_on(models.get(name), units, shelf, reading, lendable))
            model = model if model in models else DEFAULT_MODEL
            most = lendable_now_gib(reading.all_free(), units, keep) if reading else 0.0
            if reading and (more := larger_default(lendable, most)):
                larger = (f"with {more[1]:.1f} GiB more memory free this machine could serve {more[0]}: close some programs, then "
                          f"`fjotur pool create --model {more[0]}`")
        if reading is None:
            return units
        needs, starts = needs_gib(models[model], units, shelf), starts_gib(models[model], units, shelf, beside_gib)
        share = lendable_now_gib(reading, (), keep)
        if starts is not None and starts <= lendable_now_gib(reading.all_free(), units, keep):
            # Never less than the model takes where only what is free now is short: written down as less, it would not
            # start once there was room. What is lent is the most there may be; its host says when there is room for it.
            share = max(share, up_to_a_tenth(needs + ONE_REQUEST_GIB) - sum(u.memory_gib or 0 for u in units if not shares_memory(u)))
        return sized(units, share, needs)

    units = _lend(stock, ask, say, rest, fitted) or ()  # a driver whose own engine could not be built still serves with the others'
    if model is None:  # nothing to lend here: the others lend it all
        model = DEFAULT_MODEL
    needs = needs_gib(models[model], units, shelf)
    # Turned away only with less than it takes to start; what is advised leaves room for it to go on (``least``).
    starts, least = (starts_gib(models[model], units, shelf, beside_gib), least_gib(models[model], units, shelf, reading.total_bytes)) if units and reading else (None, None)
    too_little = starts is not None and lendable is not None and lendable < starts
    if too_little and not named:  # not made: it would be downloaded and loaded only to be stopped for the owner's memory
        cards = sum(u.memory_gib or 0 for u in units if not shares_memory(u))
        at, lacking = keep if keep is not None else keep_free_default(reading.total_bytes), said_to_lack(shortage(reading, least, cards, keep, starts), reading)
        say(f"no pool was made: beside the {at:.1f} GiB kept free for you this machine can lend {lendable:.1f} GiB now, and the smallest model "
            f"needs {up_to_a_tenth(least):.1f} GiB to keep running. " + ("This machine has too little memory for it. " if lacking.unfit else "")
            + "Any of these helps:")
        for line in what_would_help(lacking, reading, "run `fjotur pool create` again", "`fjotur pool create --keep-free-gib {:g}`"):
            say(f"  - {line}")
        say("  - join a pool another machine makes: `fjotur invite <this machine's name>` there, `fjotur join` here")
        say(f"  - make it all the same: `fjotur pool create --model {model}`; the model stays stopped until enough memory is free, or other "
            "machines lend it")
        return 2
    if not named:
        said = "how much it lends now is not known" if lendable is None else f"it could lend {lendable:.1f} GiB now"
        say(f"serving {model}: {said} (another with --model)")
    pool = make_pool(settings, machine=machine, model=models[model], address=reach.address(),
                     network=getattr(reach, "setting", "home network"), units=units, keep_free_gib=keep, keep_worked_out=worked_out)
    say(f"pool {pool}: {machine} is its driver, serving {model}; its settings are {settings}")
    if least is not None and lendable is not None and not too_little and lendable < least:  # it is made, and is not said to fit
        say(f"{model} can start now, but there is little memory to spare, so it may stop by itself now and then. "
            f"It is {up_to_a_tenth(least - lendable):.1f} GiB short of what it needs to keep running.")
        lacking = shortage(reading, least, sum(u.memory_gib or 0 for u in units if not shares_memory(u)), keep, starts)
        if lacking is not None and lacking.keep_free_gib is not None:
            say(f"To make that less likely, keep {lacking.keep_free_gib:g} GiB for yourself instead of {keep if keep is not None else keep_free_default(reading.total_bytes):g} "
                f"({KEEPING_LESS[lacking.effect]}). Run:")
            say(f"  fjotur pool create --keep-free-gib {lacking.keep_free_gib:g}")
    kept = _keep_running(settings, rest, say, run_host, folder)
    if not units:
        say(f"this machine lends nothing: the pool answers once other machines of it lend enough for {model}"
            + (f" (some {needs:.1f} GiB)" if needs is not None else ""))
    elif named and too_little:  # to be made up by the others
        # (what the owner lacks already of what they keep comes first: what can be lent, 0.0, does not say it)
        short = short_now_gib(reading, least, sum(u.memory_gib or 0 for u in units if not shares_memory(u)), keep)
        say(f"{model} needs some {least:.1f} GiB lent to keep running and this machine can lend {lendable:.1f} GiB now: it starts once {up_to_a_tenth(short):.1f} GiB more "
            "is free here, or other machines of the pool lend the rest")
    elif kept and follow_after:
        return _follow_new(settings, model, say, clock=clock, sleep=sleep, larger=larger, lendable=lendable)
    if larger:
        say(larger)
    say(NEXT_MACHINE)
    return 0


NEXT_MACHINE = "next: on each other machine, install fjotur and run what `fjotur invite <its name>` prints here"


def what_would_help(lacking, reading, again: str, keep: str) -> list[str]:
    """What the owner of a machine short of memory could do, one line each (``no_pool.Shortage``). ``again``: what to do
    once programs are closed; ``keep``: how to keep the amount put in its braces."""
    lines = []
    if lacking.closing_helps and lacking.available_gib + lacking.lacks_gib <= reading.total_bytes / 2**30:
        lines.append(f"close some programs, until {lacking.lacks_gib:.1f} GiB more is free, and {again}")
    elif lacking.closing_helps:  # beside what is kept now not even all of it is enough
        lines.append(f"close some programs, and {again}: it then says how much less to keep for yourself")
    if lacking.keep_free_gib is not None:
        lines.append(f"keep less for yourself: {keep.format(lacking.keep_free_gib)}; "
                     + KEEPING_LESS[lacking.effect])
    return lines


def lends_too_little(units, reading, models, shelf, keep_free_gib: float | None = None) -> str:
    """What the owner of a machine about to join is told where its free memory now does not reach even for the smallest of
    ``models``: its host would hold what it lends back for the owner from the start. "" where it reaches, or cannot be told."""
    from .host.no_pool import joining_gib, shortage

    lacking = shortage(reading, joining_gib(units, models, shelf, reading.total_bytes), 0.0, keep_free_gib) if reading is not None else None
    if lacking is None:
        return ""
    if lacking.unfit:
        return "this machine has too little memory to lend to a model by itself: it would join, and lend nothing until it has more"
    return "\n".join([f"this machine has too little memory free now ({lacking.available_gib:.1f} GiB, what is kept for you with it): it would join, and hold "
                      "back what it lends. With the smallest model, any of these helps; a larger one takes more:",
                      *(f"  - {line}" for line in what_would_help(lacking, reading, "join then", '"Keep for myself" at {:g} GiB on its page once it has joined (`fjotur open`)'))])


def _reading(memory_now):
    try:
        return memory_now()
    except (OSError, ValueError, AttributeError):
        return None


def _follow_new(settings: pathlib.Path, model: str, say, *, clock, sleep, larger: str = "", lendable: float | None = None) -> int:
    """Wait for a new pool to serve ``model``, and say what comes next: how to ask it, or what to do where it cannot."""
    from .models import catalog
    from .setup import HTTP_PORT, smaller_default

    say("starting (the model is downloaded the first time):")
    models = catalog.shipped()

    def size(name: str) -> float:
        return models[name].whole.size if name in models and models[name].whole else float("inf")

    with _waiting():
        served = follow(settings.parent, say, driver=True, clock=clock, sleep=sleep, model=model, smaller=smaller_default(model, size, lendable))
    if not served:  # why is said; inviting another machine to a pool that does not answer is not the next step
        return 1
    key = (settings.parent / "secrets" / "key").read_text(encoding="utf-8").strip()
    say(f"ready. Ask it at http://127.0.0.1:{HTTP_PORT}/v1 (OpenAI-compatible) with the key {key}")
    if larger:
        say(larger)
    say(NEXT_MACHINE)
    return 0


def _with_lent(text: str, units) -> str:
    """The settings with what each of ``units`` lends, and whether its owner said so or Fjotur worked it out."""
    from .host.actions import drop_in_unit, set_in_section

    for unit in units:
        if unit.owner_set:
            text = drop_in_unit(set_in_section(text, "[[unit]]", {"memory_gib": unit.memory_gib}, unit=unit.name), unit.name, {"memory_gib_worked_out"})
        else:
            text = set_in_section(text, "[[unit]]", {"memory_gib": unit.memory_gib, "memory_gib_worked_out": unit.memory_gib}, unit=unit.name)
    return text


def _put(settings: pathlib.Path, text: str) -> None:
    part = settings.with_name(settings.name + ".part")
    write_text(part, text)
    part.replace(settings)


def _others_lend_gib(pool: dict | None, machine: str) -> float:
    """What the pool's other machines lend to a model now, by ``pool.json`` as it was read."""
    here = set((pool or {}).get("devices") or {})  # the units connected now: a machine that left is listed a while longer
    return sum(unit.get("memory_bytes") or 0 for name, said in ((pool or {}).get("machines") or {}).items() if name != machine
               for unit_name, unit in (said.get("units") or {}).items() if unit_name in here and unit.get("does", "model") == "model") / 2**30


def _lend_what_it_takes(settings: pathlib.Path, rest: list[str], say, run_host, folder: pathlib.Path, *, clock, sleep, memory_now) -> int | None:
    """``fjotur pool create --model M`` where M is the pool's model already: where it is not served, and what this machine
    lends is less than M takes though the machine could hold it, that is raised to what it takes and the host started again.
    A pool made while other programs held the memory was once written down as lending the little that was free (0 GiB, on a
    small machine), and never started. None where there is nothing of this to put right."""
    from .host.memory import up_to_a_tenth
    from .host.no_pool import least_gib, lendable_now_gib, lent_for, needs_gib, shares_memory, share_now_gib, short_now_gib, starts_gib
    from .host.plan import read_settings
    from .models import catalog

    text = settings.read_text(encoding="utf-8-sig")
    before, reading = read_settings(text), _reading(memory_now)
    model = catalog.shipped().get(before.front.model)
    pool, age = snapshot.read(settings.parent / "pool.json", clock)
    if age is None or age > HOST_SILENT_S:
        pool = None
    if model is None or reading is None or any(m.get("layout") for m in ((pool or {}).get("models") or {}).values()):
        return None
    if _others_lend_gib(pool, before.machine):  # little may be lent here on purpose
        return None
    units, shelf = before.units, catalog.Shelf(settings.parent / "models")
    needs, cards = needs_gib(model, units, shelf), sum(u.memory_gib or 0 for u in units if not shares_memory(u))
    runs = least_gib(model, units, shelf, reading.total_bytes, starting=False)
    if runs is None or starts_gib(model, units, shelf) > lendable_now_gib(reading.all_free(), units, before.keep_free_gib):  # other machines lend the rest
        return None
    share = share_now_gib(reading, before.keep_free_gib, before.lend_at_most_gib)
    # An amount without a word on who said it may be from a version that did not write one down: it is worked out again,
    # and what it was is said.
    lent = lent_for(tuple(dataclasses.replace(u, memory_worked_out=u.memory_gib) for u in units), share, needs, cards)
    was = round(sum(u.memory_gib for u in units if u.name in {v.name for v in lent.units}), 2)
    if not lent.units or was >= lent.least:
        return None
    if before.lend_at_most_gib is not None and lent.least > before.lend_at_most_gib:
        say(f"nothing changed: {before.front.model} needs {lent.least:g} GiB of this machine's memory, and you lend {before.lend_at_most_gib:g} GiB at most: "
            "raise that on its page (`fjotur open`), or choose a smaller model")
        return 2
    _put(settings, _with_lent(text, lent.units))
    say(f"this machine lends {lent.gib:g} GiB of its memory to {before.front.model} from now on: it lent {was:g}, less than the model takes")
    if (short := short_now_gib(reading, runs, cards, before.keep_free_gib)) > 0:
        say(f"it starts once {up_to_a_tenth(short):.1f} GiB more memory is free: close some programs, and it goes on by itself")
    if _keep_running(settings, rest, say, run_host, folder) and "--no-wait" not in rest:
        return _follow_new(settings, before.front.model, say, clock=clock, sleep=sleep, lendable=lendable_now_gib(reading, units))
    return 0


def _serve_instead(settings: pathlib.Path, rest: list[str], say, run_host, folder: pathlib.Path, *, clock, sleep, memory_now, ask) -> int:
    """``fjotur pool create --model M`` on a machine whose pool is made: that pool, with M in place of the model it
    serves or could not start. Nothing being answered or batched is cut off, and a pool that serves is left as it is
    where M would not fit, or where its owner would rather not wait for M to be downloaded."""
    import sqlite3

    from .batch.ledger import open_in
    from .host.actions import set_in_section
    from .host.memory import up_to_a_tenth
    from .host.no_pool import least_gib, lendable_now_gib, lent_for, needs_gib, shares_memory, share_now_gib, short_now_gib, wanted
    from .host.plan import is_gib, read_settings
    from .models import catalog
    from .models.fetch import SPARE_DISK
    from .setup import ONE_REQUEST_GIB

    models, model = catalog.shipped(), rest[rest.index("--model") + 1]
    if model not in models:
        say(f"no model {model} in this version; one of: {', '.join(catalog.offered(models))}")
        return 2
    set_to = None  # what its owner says this machine lends from now on
    if "--lend-gib" in rest:
        try:
            set_to = float(rest[rest.index("--lend-gib") + 1])
        except (IndexError, ValueError):
            set_to = -1.0
        if not is_gib(set_to) or not set_to:
            say("--lend-gib: how many GiB of its memory this machine lends, a number above 0, as in `--lend-gib 12`")
            return 2
    pool, age = snapshot.read(settings.parent / "pool.json", clock)
    if age is None or age > HOST_SILENT_S:  # of a front that runs no more: it serves nothing, and answers no request
        pool = None
    served = {name: m for name, m in ((pool or {}).get("models") or {}).items() if m.get("layout")}
    text = settings.read_text(encoding="utf-8-sig")
    before = read_settings(text)
    if (instead := models[model].instead) is not None and model != before.front.model and model not in served:
        say(catalog.retired_words(model, instead))
        return 2
    if served and "--also" in before.front.args:
        say("this pool serves several models: choose them on its page (`fjotur open`)")
        return 2

    def needed_now() -> bool:
        """Whether something still needs the model served now, with what it is said; looked at anew each time."""
        found, _ = snapshot.read(settings.parent / "pool.json", clock)
        working = any(m.get("working") for name, m in ((found or {}).get("models") or {}).items() if name in served)
        try:
            batches = open_in(settings.parent / "batches.db")
        except sqlite3.Error as e:
            say(f"nothing changed: whether a batch still needs the model served now cannot be read ({e})")
            return True
        if working or batches:
            say("a request is being answered, or a batch runs or waits: the model it needs stays; try again once they end")
        return bool(working or batches)

    if needed_now():
        return 2
    units, reading = before.units, _reading(memory_now)
    shelf = catalog.Shelf(settings.parent / "models")
    needs = needs_gib(models[model], units, shelf)
    takes = None if needs is None else needs + ONE_REQUEST_GIB
    # What the model served now holds is not added: some systems count it as available already (a Mac does), and saying
    # too much is short does less harm than a pool that served and no longer starts.
    others = _others_lend_gib(pool, before.machine)
    if not others and units and reading is not None:  # by itself: what this machine's host goes on serving it with
        takes = least_gib(models[model], units, shelf, reading.total_bytes, starting=False)
    cards = sum(u.memory_gib or 0 for u in units if not shares_memory(u))
    share, beside = share_now_gib(reading, before.keep_free_gib, before.lend_at_most_gib), cards + others
    if served and share is not None and takes is not None and takes > share + beside:
        short = max(takes - share - beside, short_now_gib(reading, takes, beside, before.keep_free_gib))
        whose = "the pool's machines" if others else "this machine"
        say(f"nothing changed: {model} needs {up_to_a_tenth(short):.1f} GiB more than {whose} can lend now; close some programs, or lend more, and try again")
        return 2
    # What its owner set is not changed without a yes to the very amount: a --yes given beforehand is none to it.
    lent = lent_for(units, share, needs, beside, set_to)
    if set_to is not None and not lent.units:
        say("nothing changed: this machine lends none of its own memory to a model (`fjotur lend`), so --lend-gib has nothing to set")
        return 2
    total = reading.total_bytes / 2**30 if reading is not None else None
    if total is not None and max(set_to or 0.0, lent.raise_to or 0.0) > total:
        say(f"nothing changed: {model} would need {max(set_to or 0.0, lent.raise_to or 0.0):g} GiB lent by this machine, which has {total:.1f} GiB in all")
        return 2
    most = before.lend_at_most_gib
    if most is not None and lent.units and max(lent.least, set_to or 0.0) > most:
        say(f"nothing changed: {model} needs {max(lent.least, set_to or 0.0):g} GiB of this machine's memory, and you lend {most:g} GiB at most: raise that "
            "on its page (`fjotur open`), or choose a smaller model")
        return 2
    asked = False
    if lent.raise_to is not None:
        say(f"{model} needs {lent.raise_to:g} GiB of this machine's memory, and you lend {lent.gib:g} GiB"
            + ("" if pool else " (the pool does not run now, so what other machines lend is not counted)"))
        by_hand = f"to lend that much and change the model: `fjotur pool create --model {model} --lend-gib {lent.raise_to:g}`"
        if "--yes" in rest or set_to is not None:
            say(f"nothing changed: what you lend is not raised without you; {by_hand}")
            return 2
        try:
            answer = ask(f"lend {lent.raise_to:g} GiB from now on? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
            say(f"(no answer: no; {by_hand})")
        if answer not in ("y", "yes"):
            say("nothing changed")
            return 2
        asked, lent = True, lent_for(units, share, needs, beside, lent.raise_to)
    status, _ = snapshot.read(settings.parent / "status.json", clock)
    had = ((status or {}).get("models") or {}).get(model) or {}
    downloaded = bool(had) and all(role.get("state") == "ready" for role in had.values())
    size = sum(w.file.size for files in wanted(models[model], units, shelf) for w in files)
    left = (status or {}).get("disk_free_bytes")
    if served and not downloaded and left is not None and size + SPARE_DISK > left:
        say(f"nothing changed: {model} is {_size(size)} to download with {_size(SPARE_DISK)} to spare, and the disk has {_size(left)}")
        return 2
    if served and not downloaded and "--yes" not in rest:
        say(f"{model} is not on this machine yet: {_size(size)} to download, and the pool answers nothing until it is here")
        try:
            answer = ask("change to it now? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
            say("(no answer: no; add --yes to change without being asked)")
        if answer not in ("y", "yes"):
            say("nothing changed")
            return 2
        asked = True
    if asked and needed_now():  # one that came while its owner was asked
        return 2
    # A length or a type its owner chose for the model before stays, for when it is served again: the host leaves out
    # of what it starts the front with whatever is for a model not served (``plan.args_for_served``).
    words = before.front.args
    args = [word for i, word in enumerate(words) if word != "--also" and not (i and words[i - 1] == "--also")]
    text = set_in_section(text, "[front]", {"model": model, "layers": models[model].layers, "args": args})
    if models[model].context is not None:
        text = set_top(text, "context", str(models[model].context))
    was = {u.name: u for u in units}
    lent_before = round(sum(was[u.name].memory_gib for u in lent.units), 2)
    _put(settings, _with_lent(text, lent.units))
    (settings.parent / "serve_change.json").unlink(missing_ok=True)  # a switch still loading would put the model before back
    say(f"the pool's model is {model} from now on" + (f", in place of {before.front.model}" if before.front.model != model else ""))
    if served:
        again = f" --lend-gib {lent_before:g}" if any(was[u.name].owner_set for u in lent.units) and lent.gib != lent_before else ""
        say(f"to go back: `fjotur pool create --model {before.front.model}{again}`")
    if lent.gib != lent_before:
        say(f"this machine lends {lent.gib:g} GiB of its memory to it from now on (it lent {lent_before:g})")
    if share is not None and takes is not None and takes > share + beside:
        say(f"it starts once {up_to_a_tenth(short_now_gib(reading, takes, beside, before.keep_free_gib)):.1f} GiB more memory is free: close some programs, and it goes on by itself")
    if _keep_running(settings, rest, say, run_host, folder) and "--no-wait" not in rest:
        return _follow_new(settings, model, say, clock=clock, sleep=sleep,
                           lendable=None if reading is None else lendable_now_gib(reading, units))
    return 0


def _pool_folder(settings: pathlib.Path) -> tuple[pathlib.Path, dict] | None:
    pool = _settings_data(settings).get("pool")
    return (settings.parent / pool["folder"], pool) if pool else None


WHOSE = {"owner": "one of your own: it lends, and its programs can use the pool's API", "supplier": "someone else's: it only lends"}
# (without the API there, whose it is still decides whether it is given what is asked, so it is asked all the same)
WHOSE_WITHOUT_API = {"owner": "one of your own: it helps run the model", "supplier": "someone else's: it only lends, and is given nothing of what is asked"}


def _whose_words() -> dict[str, str]:
    from . import members

    return WHOSE if members.API_ELSEWHERE else WHOSE_WITHOUT_API


def _whose(machine: str, say, ask) -> str:
    """The role ``machine`` is invited in, as whoever invites it says; asked again until it is one of the two."""
    say(f"whose computer is {machine}?")
    for number, what in enumerate(_whose_words().values(), 1):
        say(f"  {number}  {what}")
    while True:
        try:
            answer = ask("1 or 2 [1]: ").strip()
        except EOFError:
            answer = ""
        if answer in ("", "1", "2"):
            return list(WHOSE)[int(answer or 1) - 1]


def invite(settings: pathlib.Path, rest: list[str], say, clock, ask=None) -> int:
    """``fjotur invite <machine>``. Whose machine it is decides what it may do in the pool: said by ``--role``, or asked
    where someone sits at the terminal (``ask``); a script that says nothing gets one of the owner's own, as ever."""
    from . import members
    from .reach import behind_name

    found = _pool_folder(settings)
    machine = next((w for w in rest if not w.startswith("-")), None)
    if found is None or machine is None:
        say("on the driver: `fjotur invite <machine>` (after `fjotur pool create`)")
        return 2
    folder, pool = found
    hours = float(rest[rest.index("--hours") + 1]) if "--hours" in rest else members.INVITE_HOURS
    if rest[-1] == "--role":  # cut short: not taken for one of the owner's own, which may do the most
        say("no invite: whose computer it is comes after --role: owner (one of your own) or supplier (someone else's)")
        return 2
    role = rest[rest.index("--role") + 1] if "--role" in rest else _whose(machine, say, ask) if ask else "owner"
    try:
        text = members.invite(folder, machine, pool["address"], hours, clock, role=role, ip=behind_name(pool["address"]))
    except ValueError as e:
        say(f"no invite: {e}")
        return 2
    say(f"an invite for {machine}, {_whose_words()[role]}. Good once, for {hours:g} h:\n\n  {text}\n\n"
        f"on {machine}, run `fjotur join` and paste it when it asks")
    if not members.sees_content(role):
        say(f"\nnote: {machine} will be {members.SUPPLIER_WHY}. It does not make the pool faster.")
    return 0


ENDS_THE_POOL = ("To stop it here and keep everything: `fjotur uninstall`. To end the pool and take Fjotur off this machine: "
                 "`fjotur uninstall --purge`")


def pool_api(settings: pathlib.Path, rest: list[str], say) -> int:
    """``fjotur pool api``: whether a machine's own programs may ask the pool, as the switch on the driver's API access page has it;
    with no machine named, how each stands."""
    from . import members

    if not members.API_ELSEWHERE:
        say("in this version only the machine that made the pool has its API")
        return 2
    found = _pool_folder(settings)
    if found is None:
        say("on the driver: `fjotur pool api <machine> on` or `off`")
        return 2
    folder, own = found[0], _settings_data(settings).get("machine")
    known = members.Members(folder)
    asks = {name: "asks" in members.ROLES.get(known.role_of_machine(name) or "", ()) for name in known.machines() if name != own}
    if not rest:
        on = members.entry_machines(folder)
        for name, may in sorted(asks.items()):
            say(f"{name}: " + ("on" if may and name in on else "off" if may else "never: it is someone else's, and only lends"))
        if not asks:
            say("no other machine is in this pool yet")
        return 0
    if len(rest) != 2 or rest[1] not in ("on", "off"):
        say("which machine, and on or off: `fjotur pool api <machine> on`; `fjotur pool api` alone says how each stands")
        return 2
    machine, on = rest[0], rest[1] == "on"
    if machine == own:
        say(f"nothing changed: {machine} is this machine, which made the pool: its programs use the API here (`fjotur endpoint`)")
        return 2
    if machine not in asks:
        say(f"no machine {machine} in this pool" + (f"; it has {', '.join(sorted(asks))}" if asks else ""))
        return 2
    if on and not asks[machine]:
        say(f"nothing changed: {machine} is someone else's, and only lends")
        return 2
    members.entry_for(folder, machine, on)
    say(f"{machine}'s programs can use the pool's API within half a minute: `fjotur endpoint` on it says where" if on else
        f"{machine}'s programs can no longer use the pool's API; it goes on lending what it lends")
    return 0


def pool_remove(settings: pathlib.Path, rest: list[str], say) -> int:
    from . import members

    found = _pool_folder(settings)
    machine = next((w for w in rest if not w.startswith("-")), None)
    if found is None or machine is None:
        say("on the driver: `fjotur pool remove <machine>`")
        return 2
    if machine == _settings_data(settings).get("machine"):
        say(f"nothing changed: {machine} is this machine, which made the pool. {ENDS_THE_POOL}")
        return 2
    members.remove(found[0], machine)
    say(f"{machine} is taken out: the meeting point drops it within seconds, and its credential no longer lets it in")
    return 0


def join(settings: pathlib.Path, rest: list[str], say, run_host, folder: pathlib.Path, *, stock=None, ask=input,
         clock=time.time, sleep=time.sleep, take=None, memory_now: Callable[[], object] = lambda: None, words: Callable[[str], str] = lambda key: key) -> int:
    """Keep the invite for this machine's host to trade for its credential, and keep the host running; then say how the
    trade went. The host trades it, not this command: on macOS what reaches across the local network is asked about by
    name, and the host runs as Fjotur (``joining``). With ``--no-install`` there is no host to do it, and this does."""
    import tomllib

    from . import joining, members

    # Asked for rather than given on the command line, where the other programs on this machine can read it while it runs
    text = next((w for w in rest if w.startswith(members.INVITE)), None)
    if text is None:
        try:
            text = ask("the invite (what `fjotur invite` printed on the driver): ").strip()
        except EOFError:
            text = ""
    if not text.startswith(members.INVITE):
        say(f"not joined: an invite is what `fjotur invite` printed on the driver (it starts with {members.INVITE})")
        return 2
    try:
        invite = members.decode_invite(text)
        machine, address = invite["m"], invite["a"]
    except (ValueError, KeyError) as e:
        say(f"not joined: {e}")
        return 2
    if why := _drives_a_pool(settings, invite):
        say(f"not joined: {why}")
        return 2
    if (already := joining.taken(settings, text)) is not None:
        say("this machine took this invite already: asking the pool whether it is still in it")
        if "--no-install" in rest:
            try:
                joining.still_in(settings)
            except (ValueError, OSError) as e:
                say(f"not joined: {e}")
                return 2
            return _joined(already, settings, rest, say, clock=clock, sleep=sleep)
        joining.keep(settings.parent, text, took=True)
        return _trade_by_host(settings, text, rest, say, run_host, folder, clock=clock, sleep=sleep, words=words)
    body = settings.read_text(encoding="utf-8") if settings.exists() else (
        "# This machine's settings (fjotur join wrote the first lines). Lend units with [[unit]] sections: see `fjotur lend`.\nweights = []\n")
    # What it lends is asked before the invite is used: an invite is good once, and is not spent on a join that stops here
    if stock is not None and not any(line.strip() == "[[unit]]" for line in body.splitlines()):
        from .models import catalog
        from .setup import units_text

        try:
            kept = (tomllib.loads(body.lstrip("\ufeff")).get("yield") or {}).get("keep_free_gib")
        except tomllib.TOMLDecodeError:
            kept = None

        def fitted(units: tuple) -> tuple:
            if line := lends_too_little(units, _reading(memory_now), catalog.shipped().values(), catalog.Shelf(settings.parent / "models"), kept):
                say(line)
            return units

        units = _lend(stock, ask, say, rest, fitted)
        if units is None:
            say("not joined: put that right and join again (the invite is not used)")
            return 2
        if units:
            body = body.rstrip() + "\n\n" + units_text(units)
    # A machine in no pool yet is pointed at this one now, so that its host can start and trade the invite; one already
    # in a pool keeps its settings until the pool has taken the invite.
    try:
        in_a_pool = "join" in tomllib.loads(body.lstrip("\ufeff"))
    except tomllib.TOMLDecodeError:
        in_a_pool = False
    if not in_a_pool:
        for key, value in (("machine", machine), ("join", address), ("credential_file", joining.CREDENTIAL)):
            body = set_top(body, key, json.dumps(value))
    settings.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_text(settings, body)
    (settings.parent / LEFT).unlink(missing_ok=True)
    joining.keep(settings.parent, text)
    if "--no-install" in rest:
        try:
            credential = joining.trade(settings, text, **({"take": take} if take else {}))
        except (ValueError, OSError) as e:
            joining.done_with(settings.parent, text)
            say(f"not joined: {e}")
            return 2
        say(f"joined pool {credential.pool} as {credential.machine}; its credential is in {settings.parent / joining.CREDENTIAL}")
        say("not kept running (--no-install): `fjotur install` when ready")
        return 0
    return _trade_by_host(settings, text, rest, say, run_host, folder, clock=clock, sleep=sleep, words=words)


def _trade_by_host(settings: pathlib.Path, text: str, rest: list[str], say, run_host, folder: pathlib.Path, *, clock, sleep, words) -> int:
    """The invite kept for this machine's host, traded by it as it starts; how that went, and then how it comes up."""
    (settings.parent / "status.json").unlink(missing_ok=True)  # the host writes it again; one from before would say it is ready
    _keep_running(settings, rest, say, run_host, folder)
    with _waiting():
        said = traded(settings.parent, text, say, clock=clock, sleep=sleep, words=words)
    if said is None or said.get("state") != "joined":
        why = (said or {}).get("why") or "its host has not said how the trade went"
        say(f"not joined{' yet' if (said or {}).get('state') != 'refused' else ''}: {why}")
        return 2
    return _joined(said, settings, rest, say, clock=clock, sleep=sleep)


def _drives_a_pool(settings: pathlib.Path, invite: dict) -> str | None:
    """Why this machine cannot take ``invite``, where it made a pool of its own: the credential and the name it would get
    would take the place of the ones its pool knows it by. Its own invite, for the name it has, only renews them."""
    from . import members

    try:
        data = _settings_data(settings)
    except (OSError, ValueError):
        return None
    if "front" not in data or "pool" not in data:
        return None
    own = members._read(settings.parent / data["pool"].get("folder", "secrets/pool") / "members.json") or {}
    if invite["p"] == own.get("pool") and invite["m"] == data.get("machine"):
        return None
    return ("this machine made a pool, and is the one the others join. Run `fjotur join` on the other machine. To give this pool up and "
            "join another one instead, take Fjotur off this machine first (`fjotur uninstall --purge`: the pool ends)")


def _joined(said: dict, settings: pathlib.Path, rest: list[str], say, *, clock, sleep) -> int:
    say(f"joined pool {said.get('pool')} as {said.get('machine')}")
    if "--no-install" in rest:
        return 0
    say("its host is kept running now; starting (the model is downloaded the first time):")
    if "--no-wait" in rest:
        return 0
    with _waiting():
        lends = follow(settings.parent, say, driver=False, clock=clock, sleep=sleep)
    if lends:
        say(f"ready: {said.get('machine')} lends to the pool now; `fjotur status` shows what it does")
    return 0


def machine_named(address: str) -> str:
    """A machine as its owner knows it, from where it is reached: ``Alexs-Mac-mini`` for ``Alexs-Mac-mini.local:47311``."""
    host = address.rpartition(":")[0] if ":" in address and not address.endswith("]") else address
    host = host.strip("[]")
    return host[:-len(".local")] if host.lower().endswith(".local") else host


def traded(here: pathlib.Path, text: str, say, *, clock, sleep, words: Callable[[str], str] = lambda key: key,
           every: float = 1.0, most_s: float = 600.0) -> dict | None:
    """How this machine's host's trade of ``text`` went, once it has gone one way or the other (or ``most_s`` has gone
    by, while the host keeps trying): meanwhile, why it cannot yet, in its owner's language (``words``), each change
    once."""
    from . import joining

    said_last, began, wanted = None, clock(), joining.invite_id(text)
    say("joining: this machine's host trades the invite with the pool")
    while clock() - began < most_s:
        found, _ = snapshot.read(here / joining.RESULT, clock)
        if found and found.get("invite") == wanted:
            if found.get("state") in ("joined", "refused"):
                return found
            reason = found.get("reason")
            if reason != said_last and reason in ("asking", "denied", "unreachable"):
                say("  " + words(f"join.{reason}").format(driver=machine_named(found.get("driver", ""))))
            said_last = reason
        sleep(every)
    found, _ = snapshot.read(here / joining.RESULT, clock)
    return found if found and found.get("invite") == wanted else None


def leave(settings: pathlib.Path, rest: list[str], say, run_host) -> int:
    from . import joining, members

    data = _settings_data(settings)
    if "front" in data and "pool" in data:
        say(f"nothing changed: this machine made the pool, and the others are in it only as long as it is. {ENDS_THE_POOL}")
        return 2
    path = settings.parent / data.get("credential_file", "secrets/credential.json")
    try:
        credential = members.Credential.from_json(json.loads(path.read_text(encoding="utf-8")))
        members.leave_pool(data["join"], credential)
        say(f"{credential.machine} left the pool")
    except (OSError, ValueError, KeyError) as e:
        say(f"could not tell the pool ({e}); the driver can take this machine out with `fjotur pool remove`")
    (settings.parent / joining.RESULT).unlink(missing_ok=True)  # it is in no pool by the invite it took
    if "--no-uninstall" not in rest:
        run_host(["uninstall-service", "--settings", str(settings)])
        # Only once its host is stopped does it lend nothing: one that runs on is said as it stands (``fjotur status``).
        write_text(settings.parent / LEFT, str(data.get("join", "")))
    if "--purge" in rest:
        for name in (path, settings.parent / "status.json", settings.parent / "pool.json"):
            pathlib.Path(name).unlink(missing_ok=True)
        say("its credential and kept state are deleted; models and caches are where the settings name them")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
