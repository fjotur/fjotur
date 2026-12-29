"""The one command its owner uses: ``fjotur`` (or ``fjotur``).

    fjotur open                this machine's page in the browser (127.0.0.1 only)
    fjotur setup [--no-browser]                   keep Fjotur running here and open its page (what the installer does last)
    fjotur setup --check [--wait] [--network tailnet]   what this machine needs before it is in a pool (the network, the engine)
    fjotur status              this machine now: its role in the pool, each unit and what it is doing
    fjotur pool                the pool as the driver sees it (on the driver)
    fjotur pool create --address HOST:PORT   make this machine (it runs the front) the driver of a new pool
    fjotur invite <machine>    an invite for one machine, by the name it will have (on the driver)
    fjotur join                take this machine into the pool (it asks for the invite): its own credential, then keep
                               its host running
    fjotur leave [--purge]     take this machine out of the pool, and stop keeping its host running
    fjotur pool remove <machine>  take a machine out (on the driver): it is dropped at once and kept out
    fjotur logs [unit] [-n N]  this machine's recent log, or one unit's lines
    fjotur endpoint            where the LLM entry is, which models it serves, where its key is
    fjotur connect <tool> [--model M] [--write] [--check]   set a coding tool (claude-code, opencode, codex) to use the pool
    fjotur lend                what this machine lends, and what of it cannot run here and why
    fjotur pause | resume      stop lending / lend again
    fjotur jobs …              submit, status, result, cancel (the same as the MCP tools)
    fjotur install | uninstall keep this machine's host running, with this system's own way / stop doing so
    fjotur uninstall --purge   also take Fjotur off this machine whole: its settings, models and program (asks first)
    fjotur catalog             run the device catalog's standard test on the pool and print the report it would share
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
import os
import pathlib
import sys
import time
from typing import Callable

from . import install_release, snapshot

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


def _ago(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 90:
        return f"{seconds} s"
    if seconds < 5400:
        return f"{seconds // 60} min"
    return f"{seconds // 3600} h {seconds % 3600 // 60} min"


LEFT, STOPPED = install_release.LEFT, install_release.STOPPED


def status_lines(state: dict | None, age: float | None, settings: pathlib.Path) -> list[str]:
    if settings is not None and (settings.parent / LEFT).exists():
        return ["this machine left its pool and lends nothing: `fjotur join` takes it into one again"]
    if state is None:
        return [f"no host has run with {settings} (nothing it keeps is there): start it with `fjotur install`"]
    lines = []
    when = f"as of {_ago(age)} ago" if age is not None and age <= FRESH else f"LAST KNOWN, {_ago(age)} ago: the host is not running"
    role = []
    if state.get("driver"):
        role.append("the pool's driver (meeting point and front)")
    if state.get("takes_jobs"):
        role.append("takes command jobs")
    lines.append(f"{state['machine']}: " + (", ".join(role) if role else "lends to the pool") + f"; joins {state['join']} ({when})")
    if state.get("paused"):
        lines.append("  PAUSED: nothing of this machine is lent until `fjotur resume`")
    elif (state.get("yielding") or {}).get("held"):
        lines.append(f"  stepping aside: {state['yielding']['why']}")
    for name, process in state.get("processes", {}).items():
        lent = state.get("lent", {}).get(name)
        what = f" ({lent['engine']} on the {lent['device']}, {lent['memory_gib']:g} GiB)" if lent else ""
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
    if jobs is not None:
        lines.append("  command jobs: " + ", ".join(f"{n} {state}" for state, n in sorted(jobs.items())) if jobs else "  command jobs: none")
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
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return [f"no log at {log}"]
    if unit:  # (a unit's own lines begin with its name; the host's about it name it after a word. The time before a line is not of what it says.)
        from .host.stamped import unstamped

        lines = [line for line in lines if unstamped(line).startswith(f"[{unit}]") or f" {unit}" in unstamped(line)]
    return lines[-count:]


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
         remove_later: Callable[[list[pathlib.Path]], str | None] | None = None,
         memory_now: Callable[[], object] | None = None, port_free: Callable[[int], bool] | None = None,
         listening: Callable[[int], bool] | None = None) -> int:
    import platform

    words = list(sys.argv[1:] if argv is None else argv)
    if words[:1] and words[0] in ("run", "wait", "get", "cancel"):  # its own words, `--` and all, untouched
        from .job.command_run import main as command_run

        folder = settings_folder(system or platform.system(), environ, home or pathlib.Path.home())
        return command_run(words, out=out, host=settings_path(None, environ, folder))

    parser = argparse.ArgumentParser(prog=NAME, description="Fjotur: lend this machine to a pool, and use the pool.")
    parser.add_argument("what", choices=["open", "setup", "status", "pool", "invite", "join", "leave", "logs", "endpoint", "connect", "lend", "pause", "resume",
                                         "jobs", "install", "uninstall", "version", "catalog", "upgrade"])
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
        if (listening or _listening)(port) and not (page_answers or _page_answers)(port):
            say(_anothers(port))
            return 2
        from .host.way_in import address, opening

        if "--no-browser" in args.rest:
            say(f"the page: {address(settings, port)}")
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

        return upgrade(say, version=VERSION, settings_folder=folder)
    if args.what == "catalog":
        return device_catalog(settings, say, host)
    if args.what == "jobs":
        if run_jobs is None:
            from .job.__main__ import main as run_jobs  # noqa: N806
        return run_jobs(args.rest, environ=environ, out=out)
    of_a_pool = args.what in ("invite", "leave", "endpoint", "connect", "pause", "resume") or (args.what == "pool" and args.rest[:1] == ["remove"])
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
                     later=remove_later, stop=lambda: run_host(["uninstall-service", "--settings", str(settings)]))
    if args.what in ("install", "uninstall"):
        run_host([f"{args.what}-service", "--settings", str(settings), *args.rest])
        if args.what == "uninstall" and settings.parent.exists():
            (settings.parent / STOPPED).write_text("", encoding="utf-8")
        if args.what == "install":
            for mark in install_release.NOT_KEPT:
                (settings.parent / mark).unlink(missing_ok=True)
            folder.mkdir(parents=True, exist_ok=True)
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
    if args.what == "setup":
        return setup(say, reach, stock, wait="--wait" in args.rest, sleep=sleep)
    if args.what == "pool" and args.rest[:1] == ["create"]:
        if not node:  # on a Mac, the name its owner gave it (Sharing): the network's name for it can be a DHCP server's
            from .reach import local_name

            node = local_name(system or platform.system()) or platform.node()
        if memory_now is None:  # what this machine lends now decides the model served, where none is named
            from .host.memory_now import memory_here

            reader = memory_here()
            memory_now = reader.now if reader is not None else lambda: None
        return pool_create(settings, args.rest[1:], say, reach=reach, stock=stock, ask=ask, node=node,
                           run_host=run_host, folder=folder, clock=clock, sleep=sleep, memory_now=memory_now,
                           port_free=port_free or _port_free, listening=listening or _listening)
    if args.what == "pool" and args.rest[:1] == ["remove"]:
        return pool_remove(settings, args.rest[1:], say)
    if args.what == "invite":
        return invite(settings, args.rest, say, clock)
    if args.what == "join":
        from . import languages as system_languages
        from .tray.words import words_for

        asked = languages or system_languages.for_system(system or platform.system(), environ)
        return join(settings, args.rest, say, run_host, folder, stock=stock, ask=ask, clock=clock, sleep=sleep,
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
            for line in status_lines(status, status_age, settings):
                say(line)
        return 0
    if args.what == "pool":
        pool, pool_age = snapshot.read(here / "pool.json", clock)
        jobs = job_counts(here / "jobs") if status and status.get("takes_jobs") else None
        for line in pool_lines(pool, pool_age, jobs, status):
            say(line)
        return 0
    if args.what == "logs":
        unit = next((word for word in args.rest if not word.startswith("-")), None)
        count = int(args.rest[args.rest.index("-n") + 1]) if "-n" in args.rest else 40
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
    if not front:
        say(f"this machine runs no LLM entry; the pool's is on its driver ({data.get('join', '?')}): run `fjotur endpoint` there")
        return 0
    pool, _ = snapshot.read(here / "pool.json", clock)
    if args.what == "connect":
        return connect(args.rest, data, here, pool, say, environ, home or pathlib.Path.home(), clock, post)
    say(f"LLM entry: http://127.0.0.1:{front['http_port']}/v1  (OpenAI-compatible chat completions; this machine only, unless the pool's network serves it)")
    say("models: " + ", ".join(sorted((pool or {}).get("models", {})) or [front["model"]]))
    key = data.get("key_file")
    say(f"key: in {here / key if key else '(none: FJOTUR_KEY in the host environment)'}; send it as `Authorization: Bearer <key>`")
    return 0


def connect(rest: list[str], data: dict, here: pathlib.Path, pool: dict | None, say, environ, home: pathlib.Path, clock, post=None) -> int:
    """``fjotur connect <tool>``: on the machine that runs the entry, set a coding tool to use the pool (``connect``)."""
    from . import connect as connecting

    words = [w for w in rest if not w.startswith("--")]
    model = rest[rest.index("--model") + 1] if "--model" in rest[:-1] else None
    words = [w for w in words if w != model]
    if len(words) != 1 or words[0] not in connecting.TOOLS:
        say(f"which tool: fjotur connect <{'|'.join(connecting.TOOLS)}> [--model M] [--write] [--check]")
        return 2
    front = data["front"]
    url = f"http://127.0.0.1:{front['http_port']}"
    key_file = data.get("key_file")
    key = (here / key_file).read_text(encoding="utf-8").strip() if key_file else environ.get("FJOTUR_KEY", "")
    if not key:
        say("the entry's key is not in the settings (key_file) nor in FJOTUR_KEY")
        return 2
    served = sorted((pool or {}).get("models", {})) or [front["model"]]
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
    part.write_text(text, encoding="utf-8")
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


def purge(system: str, environ, home: pathlib.Path, folder: pathlib.Path, command: pathlib.Path | None, say, ask, *,
          yes: bool, rmtree, later: Callable[[list[pathlib.Path]], str | None] | None = None,
          stop: Callable[[], object] = lambda: None) -> int:
    """Take Fjotur off this machine whole, once its owner says yes: what is there is listed first, with its size,
    because the settings of a machine that made a pool hold the pool's keys, which nothing gives back. What cannot
    be removed while this runs (on Windows, the command doing this and the Python it runs on) is given to ``later``,
    which removes it once this has ended. ``stop``: stops keeping its host running, once the answer is yes: on a no,
    what ran runs on."""
    from . import purge as places_of

    found = places_of.places(system, environ, home, folder, command)
    if not found:
        say("nothing of Fjotur is left on this machine")
        return 0
    say("this removes, for good:")
    for place in found:
        say(f"  {place.path}  ({places_of.size(place.path) / 2**30:.1f} GiB): {place.what}")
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
    if left and later is not None and later([place.path for place, _ in left]) is None:
        for place, _ in left:
            say(f"{place.path} is in use by this command: it is removed a moment after this ends")
        left = []
    for place, why in left:
        say(f"left {place.path}: {why}; remove it once this has ended")
    say("removed" + (" the rest" if left else "") + ". Python and uv's cache are uv's, which other programs may use: "
        "`uv cache clean` empties the cache")
    return 0 if not left else 1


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
    folder.mkdir(parents=True, exist_ok=True)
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
                lines.append("held for memory until there is more than the owner keeps: lower \"Keep for myself\" under "
                             "Memory on this machine's page (`fjotur open`), or keep_free_gib under [yield] in its settings")
    for name, model in ((pool or {}).get("models") or {}).items():
        lines.append(f"{name}: " + (model["layout"].splitlines()[0] if model.get("layout") else _why_not("not served yet", model)))
    return lines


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
    if (status.get("yielding") or {}).get("for") == "memory" and any(p.get("state") == "held" for p in (status.get("processes") or {}).values()):
        return "memory"
    return None


def _what_to_do(short_of: str, smaller: str | None) -> str:
    again = f"or serve a smaller model: `fjotur pool create --model {smaller}`" if smaller else ""
    if short_of == "disk":
        return "not started: free that much on the disk and it goes on by itself (`fjotur status` says when)" + (f"; {again}" if again else "")
    return ("not started: this machine is short of memory (by how much is above): close some programs and it goes on by itself"
            + (f"; {again}" if again else "; or lower \"Keep for myself\" on its page (`fjotur open`)"))


def _joined_but_held(status: dict | None) -> str:
    """What a machine that has joined says when what it lends is held for memory: it is in the pool, and need not be joined again."""
    processes = (status or {}).get("processes") or {}
    some = "the rest of what it lends runs; " if any(p.get("state") == "running" for p in processes.values()) else ""
    return (f"joined, but {some or 'it lends nothing yet: '}this machine is short of memory (by how much is above). Lower \"Keep for "
            "myself\" under Memory on its page (`fjotur open`) until it goes on by itself, which a computer with 8 GB may do only at 1.5 GB; "
            "closing some programs may be enough too. `fjotur status` says how it stands")


def follow(here: pathlib.Path, say, *, driver: bool, clock, sleep, every: float = 5.0, most_s: float = 1800.0,
           model: str | None = None, smaller: str | None = None) -> bool:
    """Say what the machine is doing until it is ready (or ``most_s`` has gone by, or the host gave up on a process
    it cannot be ready without, or the disk or the memory is short: said, rather than waited on for half an hour), each
    change once. Only what is written from now on counts: what is there may be of a host stopped a moment ago.
    ``model``: the one a driver is to serve; ``smaller``: a smaller one to name where it cannot start."""
    said: list[str] = []
    held_since = None
    began = clock()
    while clock() - began < most_s:
        status, pool = (found if age is not None and age <= clock() - began else None for found, age in
                        (snapshot.read(here / "status.json", clock), snapshot.read(here / "pool.json", clock) if driver else (None, None)))
        lines = progress_lines(status, pool)
        for line in lines:
            if line not in said:
                say(f"  {line}")
        said = lines
        if ready(status, pool, driver):
            return True
        short_of = cannot_start(status, model)
        if not driver and short_of == "disk":  # (another of the pool's models may still fit: which do is the host's to find out)
            short_of = None
        held_since = (held_since if held_since is not None else clock()) if short_of == "memory" else None
        if short_of == "disk" or (held_since is not None and clock() - held_since >= HELD_FOR_MEMORY_S):
            say(_what_to_do(short_of, smaller) if driver else _joined_but_held(status))
            return False
        if stopped_for_good(status, driver):
            say(f"not ready: the host gave up on {', '.join(stopped_for_good(status, driver))} (why is above); "
                "`fjotur status` says where it stands")
            return False
        sleep(every)
    say("not ready yet after 30 minutes: `fjotur status` says where it stands")
    return False


HOST_SILENT_S = 60.0  # a running host rewrites its status every few seconds: one this old is not running


def pool_create(settings: pathlib.Path, rest: list[str], say, *, reach=None, stock=None, ask=input, node: str = "",
                run_host=None, folder: pathlib.Path | None = None, clock=time.time, sleep=time.sleep,
                memory_now: Callable[[], object] = lambda: None, port_free: Callable[[int], bool] = lambda port: True,
                listening: Callable[[int], bool] = lambda port: False) -> int:
    from . import members

    if not settings.exists():
        return _new_pool(settings, rest, say, reach=reach, stock=stock, ask=ask, node=node, run_host=run_host, folder=folder,
                         clock=clock, sleep=sleep, follow_after="--no-wait" not in rest, memory_now=memory_now, port_free=port_free, listening=listening)
    data = _settings_data(settings)
    if "front" not in data:
        say("this machine runs no front: the driver is the machine whose settings have [front]")
        return 2
    if "--model" in rest[:-1] and "pool" in data and rest[rest.index("--model") + 1] != data["front"].get("model"):
        return _serve_instead(settings, rest, say, run_host, folder, clock=clock, sleep=sleep, memory_now=memory_now, ask=ask)
    address = rest[rest.index("--address") + 1] if "--address" in rest else (data.get("pool") or {}).get("address")
    if not address:
        say("give --address HOST:PORT: where the other machines reach this machine's meeting point (its address on the home network or tailnet)")
        return 2
    folder_text = (data.get("pool") or {}).get("folder", "secrets/pool")
    pool = members.create(settings.parent / folder_text)
    if "pool" not in data:
        settings.write_text(settings.read_text(encoding="utf-8").rstrip() + f'\n\n[pool]\nfolder = "{folder_text}"\naddress = "{address}"\n'
                            "accept_shared_secret = true   # machines that have not joined with `fjotur join` yet\n", encoding="utf-8")
    say(f"pool {pool}: this machine is its driver; invite each other machine with `fjotur invite <its name>`")
    # Made before, but kept running by no host here (installing it failed then, or it was uninstalled): a pool no host
    # runs answers no one, so it is installed now rather than said to be there.
    _, age = snapshot.read(settings.parent / "status.json", clock)
    if (age is None or age > HOST_SILENT_S) and _keep_running(settings, rest, say, run_host, folder):
        say("no host ran it here: it is kept running now; `fjotur status` says where it stands")
    return 0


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
              port_free: Callable[[int], bool] = lambda port: True, listening: Callable[[int], bool] = lambda port: False) -> int:
    """A pool from nothing: this machine its driver, reached over the owner's network, lending what the owner says yes
    to, its front serving a model of the catalog (where none is named, the one for what this machine lends now); then
    kept running."""
    from .host.no_pool import lendable_now_gib, needs_gib, sized
    from .models import catalog
    from .new_pool import make_pool
    from .setup import DEFAULT_MODEL, HTTP_PORT, MEET_PORT, default_model, larger_default, machine_name

    problems = reach.problems()
    if problems:
        for problem in problems:
            say(f"not yet: {problem}")
        say("then run `fjotur pool create` again")
        return 2
    models = catalog.shipped()
    model = rest[rest.index("--model") + 1] if "--model" in rest else None
    if model is not None and model not in models:
        say(f"no model {model} in this version; one of: {', '.join(sorted(models))}")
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
    larger = ""  # what would let this machine serve a larger model, where only its free memory now stands in the way

    def fitted(units: tuple) -> tuple:
        """The model chosen, where none was named, by what these units can lend now; and each unit lending what it takes."""
        nonlocal model, lendable, larger
        reading = _reading(memory_now)
        lendable = lendable_now_gib(reading, units)
        if model is None:
            model = default_model(lendable)
            model = model if model in models else DEFAULT_MODEL
            most = lendable_now_gib(dataclasses.replace(reading, available_bytes=reading.total_bytes), units) if reading else 0.0
            if reading and (more := larger_default(lendable, most)):
                larger = (f"with {more[1]:.1f} GiB more memory free this machine could serve {more[0]}: close some programs, then "
                          f"`fjotur pool create --model {more[0]}`")
        if reading is None:
            return units
        return sized(units, lendable_now_gib(reading, ()), needs_gib(models[model], units, shelf))

    units = _lend(stock, ask, say, rest, fitted) or ()  # a driver whose own engine could not be built still serves with the others'
    if model is None:  # nothing to lend here: the others lend it all
        model = DEFAULT_MODEL
    if not named:
        said = "how much it lends now is not known" if lendable is None else f"it could lend {lendable:.1f} GiB now"
        say(f"serving {model}: {said} (another with --model)")
    pool = make_pool(settings, machine=machine, model=models[model], address=reach.address(),
                     network=getattr(reach, "setting", "home network"), units=units)
    say(f"pool {pool}: {machine} is its driver, serving {model}; its settings are {settings}")
    kept = _keep_running(settings, rest, say, run_host, folder)
    needs = needs_gib(models[model], units, shelf)
    if not units:
        say(f"this machine lends nothing: the pool answers once other machines of it lend enough for {model}"
            + (f" (some {needs:.1f} GiB)" if needs is not None else ""))
    elif named and lendable is not None and needs is not None and needs > lendable:  # to be made up by the others
        say(f"{model} needs some {needs:.1f} GiB lent and this machine can lend {lendable:.1f} GiB now: it starts once other machines "
            "of the pool lend the rest")
    elif kept and follow_after:
        return _follow_new(settings, model, say, clock=clock, sleep=sleep, larger=larger, lendable=lendable)
    if larger:
        say(larger)
    say(NEXT_MACHINE)
    return 0


NEXT_MACHINE = "next: on each other machine, install fjotur and run what `fjotur invite <its name>` prints here"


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


def _serve_instead(settings: pathlib.Path, rest: list[str], say, run_host, folder: pathlib.Path, *, clock, sleep, memory_now, ask) -> int:
    """``fjotur pool create --model M`` on a machine whose pool is made: that pool, with M in place of the model it
    serves or could not start. Nothing being answered or batched is cut off, and a pool that serves is left as it is
    where M would not fit, or where its owner would rather not wait for M to be downloaded."""
    import sqlite3

    from .batch.ledger import open_in
    from .host.actions import set_in_section
    from .host.no_pool import lendable_now_gib, needs_gib, shares_memory, sized, wanted
    from .host.plan import read_settings
    from .models import catalog
    from .models.fetch import SPARE_DISK
    from .setup import ONE_REQUEST_GIB

    models, model = catalog.shipped(), rest[rest.index("--model") + 1]
    if model not in models:
        say(f"no model {model} in this version; one of: {', '.join(sorted(models))}")
        return 2
    pool, age = snapshot.read(settings.parent / "pool.json", clock)
    if age is None or age > HOST_SILENT_S:  # of a front that runs no more: it serves nothing, and answers no request
        pool = None
    served = {name: m for name, m in ((pool or {}).get("models") or {}).items() if m.get("layout")}
    text = settings.read_text(encoding="utf-8-sig")
    before = read_settings(text)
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
    here = set((pool or {}).get("devices") or {})  # the units connected now: a machine that left is listed a while longer
    others = sum(unit.get("memory_bytes") or 0 for machine, said in ((pool or {}).get("machines") or {}).items() if machine != before.machine
                 for name, unit in (said.get("units") or {}).items() if name in here and unit.get("does", "model") == "model") / 2**30
    if served and reading is not None and takes is not None and takes > lendable_now_gib(reading, units) + others:
        short = takes - lendable_now_gib(reading, units) - others
        whose = "the pool's machines" if others else "this machine"
        say(f"nothing changed: {model} needs {short:.1f} GiB more than {whose} can lend now; close some programs, or lend more, and try again")
        return 2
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
        if needed_now():  # one that came while its owner was asked
            return 2
    # A length or a type its owner chose for the model before stays, for when it is served again: the host leaves out
    # of what it starts the front with whatever is for a model not served (``plan.args_for_served``).
    words = before.front.args
    args = [word for i, word in enumerate(words) if word != "--also" and not (i and words[i - 1] == "--also")]
    text = set_in_section(text, "[front]", {"model": model, "layers": models[model].layers, "args": args})
    if models[model].context is not None:
        text = set_top(text, "context", str(models[model].context))
    if reading is not None:
        mine = tuple(u for u in units if shares_memory(u) and u.memory_gib is not None)
        for unit in sized(mine, lendable_now_gib(reading, ()), needs):
            text = set_in_section(text, "[[unit]]", {"memory_gib": unit.memory_gib}, unit=unit.name)
    part = settings.with_name(settings.name + ".part")
    part.write_text(text, encoding="utf-8")
    part.replace(settings)
    (settings.parent / "serve_change.json").unlink(missing_ok=True)  # a switch still loading would put the model before back
    say(f"the pool's model is {model} from now on" + (f", in place of {before.front.model}" if before.front.model != model else ""))
    if served:
        say(f"to go back: `fjotur pool create --model {before.front.model}`")
    if _keep_running(settings, rest, say, run_host, folder) and "--no-wait" not in rest:
        return _follow_new(settings, model, say, clock=clock, sleep=sleep,
                           lendable=None if reading is None else lendable_now_gib(reading, units))
    return 0


def _pool_folder(settings: pathlib.Path) -> tuple[pathlib.Path, dict] | None:
    pool = _settings_data(settings).get("pool")
    return (settings.parent / pool["folder"], pool) if pool else None


def invite(settings: pathlib.Path, rest: list[str], say, clock) -> int:
    from . import members
    from .reach import behind_name

    found = _pool_folder(settings)
    machine = next((w for w in rest if not w.startswith("-")), None)
    if found is None or machine is None:
        say("on the driver: `fjotur invite <machine>` (after `fjotur pool create`)")
        return 2
    folder, pool = found
    hours = float(rest[rest.index("--hours") + 1]) if "--hours" in rest else members.INVITE_HOURS
    role = rest[rest.index("--role") + 1] if "--role" in rest else "owner"
    try:
        text = members.invite(folder, machine, pool["address"], hours, clock, role=role, ip=behind_name(pool["address"]))
    except ValueError as e:
        say(f"no invite: {e}")
        return 2
    say(f"an invite for {machine} ({role}), good once, for {hours:g} h:\n\n  {text}\n\n"
        f"on {machine}, run `fjotur join` and paste it when it asks")
    if not members.sees_content(role):
        say(f"\nnote: {machine} will be {members.SUPPLIER_WHY}. It does not make the pool faster.")
    return 0


ENDS_THE_POOL = ("To stop it here and keep everything: `fjotur uninstall`. To end the pool and take Fjotur off this machine: "
                 "`fjotur uninstall --purge`")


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
         clock=time.time, sleep=time.sleep, take=None, words: Callable[[str], str] = lambda key: key) -> int:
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
        from .setup import units_text

        units = _lend(stock, ask, say, rest)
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
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(body, encoding="utf-8")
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
        (settings.parent / LEFT).write_text(str(data.get("join", "")), encoding="utf-8")
    if "--purge" in rest:
        for name in (path, settings.parent / "status.json", settings.parent / "pool.json"):
            pathlib.Path(name).unlink(missing_ok=True)
        say("its credential and kept state are deleted; models and caches are where the settings name them")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
