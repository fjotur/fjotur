"""What the local page may read and do on this machine, as the host does it (``page.Actions``).

Reading is the host's own state files and the app's catalog. A change is written into this machine's settings
file (the same file its owner may edit by hand, kept as it was except for the keys changed) and takes effect the way
it can: the pause file and how the machine yields at once; what it lends, which models the pool serves and the
entry's key by starting the host again (``restart``), since they decide which processes run.
"""

from __future__ import annotations

import json
import pathlib
import re
import secrets
import time
from typing import Callable

from .. import snapshot
from ..only_the_owners import write_text
from .lent_most import lent_most
from .no_pool import HEADROOM
from .page import PageError
from .serving import CANNOT

STALE_S = 45.0  # a member's copy of the pool this old is the last known, not the current one (its host asks every 15 s)
YIELD_KEYS = {"full_screen": bool, "on_battery": bool, "input": bool, "active_seconds": (int, float), "away_minutes": (int, float),
              "keep_free_gib": (int, float), "lend_at_most_gib": (int, float), "short_of_memory": str}
LEND_KEYS = {"memory_gib": (int, float), "threads": (str, int)}


def _literal(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{value:g}" if isinstance(value, float) else str(value)
    return json.dumps(value)


def drop_in_section(text: str, header: str, keys) -> str:
    """The settings without ``keys`` in the table ``header``; the rest stays."""
    if not keys:
        return text
    lines, inside, kept = text.splitlines(), False, []
    for line in lines:
        if line.lstrip().startswith("["):
            inside = line.strip() == header
        if inside and any(re.match(rf"^\s*{re.escape(k)}\s*=", line) for k in keys):
            continue
        kept.append(line)
    return "\n".join(kept) + ("\n" if text.endswith("\n") else "")


def set_in_section(text: str, header: str, values: dict, *, unit: str | None = None) -> str:
    """The settings with ``values`` set in the table ``header`` (``[yield]``), or in the ``[[unit]]`` whose name is
    ``unit``; the table is added at the end when it is not there (never a unit). Comments and the rest stay."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.lstrip().startswith("[")]
    target = None
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        if lines[start].strip() != header:
            continue
        if unit is None or any(re.match(rf'^\s*name\s*=\s*"{re.escape(unit)}"\s*$', line) for line in lines[start:end]):
            target = (start, end)
            break
    if target is None:
        if unit is not None:
            raise PageError("not_found", f"this machine lends no unit named {unit}", 404)
        lines += ["", header]
        target = (len(lines) - 1, len(lines))
    start, end = target
    for key, value in values.items():
        at = next((i for i in range(start + 1, end) if re.match(rf"^\s*{re.escape(key)}\s*=", lines[i])), None)
        if at is None:
            while end > start + 1 and not lines[end - 1].strip():  # before the blank lines that end the table
                end -= 1
            lines.insert(end, f"{key} = {_literal(value)}")
            end += 1
        else:
            lines[at] = f"{key} = {_literal(value)}"
    return "\n".join(lines) + "\n"


def drop_in_unit(text: str, name: str, keys) -> str:
    """The settings without ``keys`` in the ``[[unit]]`` whose name is ``name``; the rest stays."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.lstrip().startswith("[")]
    for start, end in zip(starts, [*starts[1:], len(lines)], strict=True):
        if lines[start].strip() == "[[unit]]" and any(re.match(rf'^\s*name\s*=\s*"{re.escape(name)}"\s*$', line) for line in lines[start:end]):
            kept = [line for line in lines[start:end] if not any(re.match(rf"^\s*{re.escape(k)}\s*=", line) for k in keys)]
            return "\n".join(lines[:start] + kept + lines[end:]) + ("\n" if text.endswith("\n") else "")
    return text


def remove_unit(text: str, name: str) -> str:
    """The settings without the ``[[unit]]`` whose name is ``name`` (from its header to the next table)."""
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if line.lstrip().startswith("[")]
    for n, start in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        if lines[start].strip() == "[[unit]]" and any(re.match(rf'^\s*name\s*=\s*"{re.escape(name)}"\s*$', line) for line in lines[start:end]):
            return "\n".join(lines[:start] + lines[end:]).rstrip() + "\n"
    return text


def short_by(missing: dict | None) -> str:
    """How much more would have to be lent for a model to be served (the pool's ``missing``: any one of them would do),
    to say before why it is not; "" where that is not known."""
    ways = [f"lend {more / 2**30:.1f} GiB more on {name}" for name, more in sorted(((missing or {}).get("lend_more") or {}).items(), key=lambda way: way[1])]
    if (missing or {}).get("another_machine"):
        ways.append(f"add a machine that lends {missing['another_machine'] / 2**30:.1f} GiB")
    return f"it would fit if you {', or '.join(ways)}: " if ways else ""


UNSEEN = "\u115f\u1160\u2800\u3164\uffa0"  # letters and signs that show nothing (the control characters are refused already)


class HostActions:
    def __init__(self, settings_path: pathlib.Path, settings, *, catalog_text: Callable[[], str], pause_file: pathlib.Path,
                 yielding=None, restart: Callable[[str], None], invite: Callable[[str], str] | None = None,
                 lendable: dict | None = None, role: Callable[[], str | None] = lambda: "owner", asks=None,
                 clock: Callable[[], float] = time.time, usage_state=None, record_state=None, system: str | None = None,
                 usage_to: str | None = None, renamed: Callable[[], None] = lambda: None,
                 tell_front: Callable[[str], bool] | None = None, entry_key: Callable[[], str] | None = None):
        """``lendable``: the units this machine could lend that are not in its settings yet, by name (``plan.Unit``s as
        ``plan.propose`` makes them), for the page to lend one it does not yet. ``entry_key``: how the key of the
        front's HTTP entry is read, where it is not from the file the settings name (the environment the host was
        started in: whoever starts the host knows)."""
        self._entry_key = entry_key
        self.lendable, self._role = dict(lendable or {}), role
        self.asks = asks  # the questions this host runs (``asks.Asks``): on the driver only, for now
        self.entry_here = None  # the pool's entry at this machine's own address (``entry_here.EntryHere``), where it is not the driver
        self.batches = None  # the batches this host runs (``batch.desk.Desk``): on the driver only, set by whoever starts it
        self.memory = None  # how this machine lends its memory now (``memory.Lending``), set by whoever starts it
        self.command_batches = None  # command jobs handed in together (``job.batches.CommandBatches``), where they are run
        self.job_desk = None  # the job service's desk here (``job.store.Desk``): every command job running or queued
        self.updating = None  # updating this machine from its page (``update_here.UpdateHere``), set by whoever starts it
        self.downloads = None  # the models had without being served (``downloads.Downloads``), on the driver
        self.fetch: Callable[[str], None] = lambda name: None  # this machine's files of a model wanted here from now on (``keep.Keeper``) ...
        self.drop: Callable[[str], None] = lambda name: None  # ... and no longer: a download of them ends, what is whole stays
        self.removals = None  # the files of models deleted here, and asked of the pool's machines (``delete_files.Removals``)
        self.delete_here: Callable[[dict], None] = lambda ask: None  # do such an ask on this machine, not waited for
        self.serve_change = None  # where switching the model served stands (``serving.ServeChange``), on the driver
        self.openai_batches = None  # the same batches as the OpenAI batch API has them (``batch.openai.OpenAIBatches``)
        self.path, self.settings, self._catalog, self.pause_file = settings_path, settings, catalog_text, pause_file
        self.yielding, self._restart, self._invite, self._clock = yielding, restart, invite, clock
        self._tell_front = tell_front  # a line to the running front's input; False when it is not running
        from .usage_state import UsageState

        # the owner's choice about usage statistics, and this week's tallies (``usage_state``); this system's name
        self.usage_state = usage_state if usage_state is not None else UsageState(settings_path.parent / "usage.json", clock)
        # Where usage reports would be sent. None: no service takes them, so the page is not asked whether to share
        # (``/api/usage`` is not there): a choice nothing acts on, and a promise about what is received with nothing
        # receiving, would mislead whoever answers.
        self.usage_to = usage_to
        self._system = system
        self.record_state = record_state  # the pool's record (``record_state.RecordState``): on the driver only
        self._renamed = renamed  # a machine was given a name: the pool as this machine keeps it is to be asked again now

    # reading


    def jobs(self) -> dict:
        """Every command job running or queued here, for this machine's owner: what runs, what waits and why, its place
        in line and when it starts at the latest if only these jobs keep it waiting (``Desk.open_jobs``), and what jobs
        may have here now, usually and at most (``Desk.room``)."""
        if self.job_desk is None:
            return {"jobs": [], "room": None}
        from ..job.spec import Refused

        try:
            room = self.job_desk.room()
        except Refused:
            room = None
        return {"jobs": self.job_desk.open_jobs("owner"), "room": room}

    def status(self) -> dict:
        """This machine's ``status.json``; on the driver also the network the pool's machines join it over (``pool_network``,
        "home network" or "tailnet"), for the page to say how a new machine gets there. And, where this machine lends alone,
        how much more memory each model of the catalog would need free here (``would_lack_gib``)."""
        found, age = snapshot.read(self.path.parent / "status.json", self._clock)
        pool = self.settings.pool
        would_lack = {}
        if self.memory is not None and self.settings.front is not None:
            laid, _ = snapshot.read(self.path.parent / "pool.json", self._clock)
            would_lack = self._would_lack(self.catalog()["models"], laid)
        change = self.serve_change.public() if self.serve_change is not None else None
        if change is not None and change["state"] == "loading" and self.memory is not None and (aside := self.memory.aside()) is not None:
            change["waiting"] = aside  # it loads once there is room: what it waits for, and how much is lacking
        return {**(found or {}), "age_s": age, **({"would_lack_gib": would_lack} if would_lack else {}),
                **({"files_gone": self.removals.gone()} if self.removals is not None else {}),  # (as it is now: once seen, it is not shown again)
                **({"pool_network": "home network" if pool.home_network else "tailnet"} if pool is not None else {}),
                **({"serve_change": change} if self.serve_change is not None else {}),
                **(self.updating.status() if self.updating is not None else {})}

    def _driver(self) -> None:
        if self.settings.front is None:
            found, _ = snapshot.read(self.path.parent / "pool.json", self._clock)
            driver = (found or {}).get("via") or self.settings.join
            raise PageError("not_driver", f"this machine is not the pool's driver; that is {driver}", 409, driver=driver)

    def pool(self) -> dict:
        """The pool: on the driver, as its front sees it; on another machine whose role may see it, the copy its host
        keeps of what the driver said (``via`` names the driver; ``stale`` when that copy is older than the host asks)."""
        from ..members import ROLES

        found, age = snapshot.read(self.path.parent / "pool.json", self._clock)
        if self.settings.front is not None:
            # (what each device did is for the pool's record alone, read with the page's token: ``card``)
            shown = {k: v for k, v in (found or {}).items() if k not in ("did", "front")}
            return {**self._with_removals(shown), "age_s": age, **self._lent_most(found), **self._may_ask()}
        said, _ = snapshot.read(self.path.parent / "status.json", self._clock)
        if (said or {}).get("taken_out"):  # the copy kept here is of a pool this machine is not in any more
            from ..joining import TAKEN_OUT

            raise PageError("taken_out", TAKEN_OUT, 409, driver=(found or {}).get("via"))
        if "sees_pool" not in ROLES.get(self._role() or "owner", ()):
            raise PageError("not_allowed", "this machine's role in the pool does not see the pool", 403)
        if not found:
            raise PageError("driver_unreachable", f"the pool's driver ({self.settings.join}) has not been reached yet", 404)
        return {**found, "age_s": age, "stale": age is None or age > STALE_S, **self._lent_most(found)}

    def _lent_most(self, pool: dict | None) -> dict:
        """The most the machines lend together at any time in the day ahead (``lent_most``); left out before the front
        has said which machines there are."""
        machines = (pool or {}).get("machines")
        return {"lent_most": lent_most(machines, self._clock())} if machines else {}

    def models(self) -> dict:
        """The models the pool serves, by name, and how loaded each is (``cold``, ``warming``, ``warm``; None before the
        front has said): what a program needs to hand in a batch, and nothing of the machines that serve them."""
        self._driver()
        found, _ = snapshot.read(self.path.parent / "pool.json", self._clock)
        said = (found or {}).get("models") or {}
        state = lambda name: ((said.get(name) or {}).get("warmth") or {}).get("state")  # noqa: E731
        return {"models": [{"id": name, "state": state(name)} for name, _ in self._models()]}

    def setup(self) -> dict:
        """Where making a pool stands, on a machine in one: ``creating`` while the pool its page made is not ready yet
        (``creating``), then ``ready`` (the driver serves a model), ``driver`` or ``member``."""
        from . import creating

        folder = self.path.parent
        if self.settings.front is None:
            return {"stage": "member", "machine": {"name": self.settings.machine}, "models": [], "creating": None}
        status, _ = snapshot.read(folder / "status.json", self._clock)
        pool, _ = snapshot.read(folder / "pool.json", self._clock)
        marker = creating.asked(folder)
        now = creating.progress(marker, status, pool) if marker else None
        if marker and (now is None or (now.get("error") or {}).get("code") in creating.FOR_THE_OVERVIEW):
            creating.done(folder)  # laid out: made; or what is short is the overview's to say (it says by how much)
            now = None
        if now:
            now["step_for_s"] = creating.step_for_s(folder, now, self._clock)
        served = any(m.get("layout") for m in ((pool or {}).get("models") or {}).values())
        stage = "creating" if now else "ready" if served else "driver"
        return {"stage": stage, "machine": {"name": self.settings.machine}, "models": [], "creating": now}

    def create_pool(self, body: dict) -> dict:
        """On a machine in a pool already: only trying again a pool its page made that stopped on an error, by starting
        this host again (a download not had, a process given up on). The pool itself is not made again."""
        from . import creating

        found = self.setup()
        if found["stage"] == "creating" and (found["creating"] or {}).get("error"):
            asked = body.get("model")
            if asked is not None and asked != found["creating"]["model"]:
                raise PageError("pool_exists", "a pool is being made here with another model", 409, stage="creating")
            creating.again(self.path.parent)
            self._restart("trying again to make the pool")
            return {"stage": "creating"}
        raise PageError("pool_exists", "this machine is in a pool already", 409, stage=found["stage"])

    def catalog(self) -> dict:
        return json.loads(self._catalog())

    # usage statistics (docs/web-api.md, docs/usage-data.md)

    def _served(self, pool: dict) -> dict:
        return {model: m["served"] for model, m in (pool.get("models") or {}).items() if isinstance(m.get("served"), dict)}

    def usage_facts(self, data: dict):
        """What is known for the usage reports: of this machine, and on the driver of its pool (the pool's view, which
        its front keeps, and each machine's hardware as the machines report it)."""
        import platform

        from ..app import VERSION as ours  # installed, or read from the source a machine runs from (``app._version``)
        from ..usage import Facts

        system = self._system or platform.system()
        os_kind = {"Darwin": "macOS", "Windows": "Windows", "Linux": "Linux"}.get(system, "other")
        if self.settings.front is None:
            return Facts(driver=False, version=ours, os_kind=os_kind)
        pool, _ = snapshot.read(self.path.parent / "pool.json", self._clock)
        pool = pool or {}
        machines = [m["hardware"] for m in (pool.get("machines") or {}).values() if m.get("hardware")]
        own = (self.status() or {}).get("hardware")
        if own:  # the driver lends too
            machines.append(own)
        model = self.settings.front.model
        pace = ((pool.get("models") or {}).get(model) or {}).get("pace_ms")
        tally = data["tally"]
        return Facts(driver=True, version=ours, os_kind=os_kind, machines=machines,
                     weeks=max(0.0, self._clock() - data["since"]) / (7 * 86400), tokens_week=tally["tokens"], model=model,
                     tokens_per_s=1000 / pace if pace else None, carried=tally["carried"] > 0, errors=tally["failed"])

    def usage(self) -> dict:
        from ..usage import COMMON, VERSION, reports

        if self.settings.front is not None:
            found, _ = snapshot.read(self.path.parent / "pool.json", self._clock)
            data = self.usage_state.observe(self._served(found or {}))
        else:
            data = self.usage_state.read()
        catalogue = set(json.loads(self._catalog()).get("models", {}))
        return {"version": VERSION, "choice": data["choice"], "chosen_version": data["chosen_version"],
                "preview": reports(self.usage_facts(data), COMMON, catalogue),
                "sent": []}  # nothing is sent until the service that takes the reports is there

    def set_usage(self, given: dict) -> dict:
        from ..usage import VERSION

        given = self._checked(given, {"choice": str, "version": int})
        if set(given) != {"choice", "version"}:
            raise PageError("bad_request", "give choice and version")
        if given["choice"] not in ("share", "no"):
            raise PageError("bad_request", "choice is share or no")
        if given["version"] != VERSION:
            raise PageError("stale_version", f"what is collected is at version {VERSION} now, not {given['version']}: read it again",
                            409, version=VERSION)
        self.usage_state.choose(given["choice"], given["version"])
        return self.usage()

    # the pool's record (docs/web-api.md, docs/progression.md)

    def record(self) -> dict:
        found = self._pool_for_record()
        return self._of_record(lambda: self.record_state.view(found, self.status()))

    def card(self) -> dict:
        """The pool's card: its name, its machines, and what each did month by month."""
        found = self._pool_for_record()
        return {"card": self._of_record(lambda: self.record_state.card(found, self.status(), self._public_models()))}

    def _public_models(self) -> dict[str, int]:
        return {name: sum(f["size"] for f in (m.get("original") or {}).get("files", {}).values())
                for name, m in self.catalog()["models"].items()}

    def record_backup(self) -> dict:
        """The record as a file to take to a new first machine (``record_moved``)."""
        found = self._pool_for_record()
        return self._of_record(lambda: self.record_state.backup(found, self.status()))

    def look_at_backup(self, raw: bytes) -> dict:
        """What a backup holds and what the record would be with it: for its owner to see first. Nothing is changed."""
        found = self._pool_for_record()
        return self._of_record(lambda: self.record_state.look(raw, found, self.status(), self._public_models()))

    def put_backup_back(self, raw: bytes) -> dict:
        found = self._pool_for_record()
        self._of_record(lambda: self.record_state.put_back(raw, found, self.status()))
        return self.card()

    def name_pool(self, given: dict) -> dict:
        """Give the pool a name for its card (empty, or null: take it away); the card after."""
        from ..members import shown_name

        if not isinstance(given, dict) or set(given) != {"name"}:
            raise PageError("bad_request", "send {\"name\": \"...\"} (empty or null: no name)")
        try:
            shown = shown_name("" if given["name"] is None else given["name"])
        except ValueError as e:
            raise PageError("bad_name", str(e)) from None
        if any(c in UNSEEN for c in shown):
            raise PageError("bad_name", "the name has a character that cannot be seen")
        self._pool_for_record()
        self._of_record(lambda: self.record_state.name(shown or None))
        return self.card()

    def _of_record(self, does):
        from ..record_moved import NotABackup
        from .record_state import RecordUnreadable

        try:
            return does()
        except NotABackup as e:
            raise PageError("bad_backup", f"{e}. Nothing was changed.") from None
        except RecordUnreadable as e:
            raise PageError("failed", f"the pool's record cannot be read, and is left as it is: {e}", 500) from None

    def _pool_for_record(self) -> dict:
        """The pool as its front sees it, where this host keeps the pool's record; refused elsewhere."""
        from ..members import ROLES

        if self.settings.front is None:
            if "sees_pool" not in ROLES.get(self._role() or "owner", ()):
                raise PageError("not_allowed", "this machine's role in the pool does not see the pool's record", 403)
            self._driver()
        if self.record_state is None:
            raise PageError("not_found", "this host keeps no record", 404)
        found, _ = snapshot.read(self.path.parent / "pool.json", self._clock)
        return found or {}

    def _key_file(self) -> pathlib.Path:
        if not self.settings.key_file:
            raise PageError("failed", "the settings name no file for the entry's key: it is the one the host was started with, and is "
                                      "changed where the host is started", 500)
        return self.path.parent / self.settings.key_file

    def entry(self) -> tuple[int, str] | None:
        if self.settings.front is None:
            return None
        if self._entry_key is not None:
            return self.settings.front.http_port, self._entry_key()
        return self.settings.front.http_port, self._key_file().read_text(encoding="utf-8").strip()

    def endpoint(self) -> dict:
        """Where this machine's programs ask the pool, and the key they bring: the front's own on the driver; on another
        machine, its own address and key (``entry_here``), or why it has none."""
        if self.settings.front is None and self.entry_here is not None:
            from .entry_here import WHY

            if (why := self.entry_here.why) is not None:
                # (the page has a sentence of its own for a machine that only lends, by its role)
                raise PageError("api_not_here", WHY[why], 409, why="off" if why == "lends_only" else why)
            return {"url": self.entry_here.url, "key": self.entry_here.key()}
        self._driver()
        from .plan import entry_url

        _, key = self.entry()
        return {"url": entry_url(self.settings), "key": key}

    # changing

    def pause(self) -> None:
        self.pause_file.touch()

    def resume(self) -> None:
        self.pause_file.unlink(missing_ok=True)

    def _write(self, text: str) -> None:
        backup = self.path.with_name(self.path.name + ".before-page")
        write_text(backup, self.path.read_text(encoding="utf-8"))
        write_text(self.path, text)

    @staticmethod
    def _checked(given: dict, keys: dict) -> dict:
        unknown = set(given) - set(keys)
        if unknown:
            raise PageError("bad_request", f"no setting called {', '.join(sorted(unknown))}")
        for key, value in given.items():
            if not isinstance(value, keys[key]) or (keys[key] is not bool and isinstance(value, bool)):
                raise PageError("bad_request", f"{key} is not of the right kind")
        return given

    def set_yield(self, given: dict) -> dict:
        import tomllib

        from .plan import SHORT_OF_MEMORY, is_gib, watches_input

        cleared = {k for k in ("keep_free_gib", "lend_at_most_gib") if k in given and given[k] is None}  # back to none set
        values = self._checked({k: v for k, v in given.items() if k not in cleared}, YIELD_KEYS)
        for key in ("keep_free_gib", "lend_at_most_gib"):
            if key in values and not is_gib(values[key]):
                raise PageError("bad_request", f"{key} is GiB, 0 or above")
        reading = getattr(self.memory, "reading", None)  # (None until the first look)
        if reading is not None and values.get("keep_free_gib", 0) * 2**30 >= reading.total_bytes:
            raise PageError("bad_request", "keep_free_gib is all of this machine's memory or more")  # as where a pool is made
        if "short_of_memory" in values and values["short_of_memory"] not in SHORT_OF_MEMORY:
            raise PageError("bad_request", f"short_of_memory is one of {', '.join(SHORT_OF_MEMORY)}")
        restart = bool({"full_screen", "on_battery", "input"} & set(values))  # which conditions are watched is set at start
        text = self.path.read_text(encoding="utf-8")
        if "input" not in values:  # written out as it is now, so that nothing written later turns it on or off by itself
            values = {**values, "input": watches_input(tomllib.loads(text).get("yield", {}))}
        self._write(drop_in_section(set_in_section(text, "[yield]", values), "[yield]", cleared))
        if self.memory is not None:  # how memory is lent changes at once, without starting anything again
            self.memory.change(**{k: values.get(k) for k in cleared | ({"keep_free_gib", "lend_at_most_gib", "short_of_memory"} & set(values))})
        if restart:
            self._restart("how this machine yields changed")
        elif self.yielding is not None:  # the times at once, without starting anything again
            if "active_seconds" in values:
                self.yielding.active = float(values["active_seconds"])
            if "away_minutes" in values:
                self.yielding.away = float(values["away_minutes"]) * 60
        return {"yield": {**{k: v for k, v in values.items() if k in given}, **dict.fromkeys(cleared)}, "restarting": restart}

    def set_lend(self, given: dict) -> dict:
        units = given.get("units")
        if not isinstance(units, dict) or not units:
            raise PageError("bad_request", "say which units lend what: {\"units\": {\"<unit>\": {\"memory_gib\": ...}}}")
        from .plan import read_settings
        from ..setup import units_text

        text = self.path.read_text(encoding="utf-8")
        lent = {u.name for u in read_settings(text).units}
        for name, values in units.items():
            if not isinstance(values, dict):
                raise PageError("bad_request", f"what {name} lends is a JSON object")
            values = self._checked(values, LEND_KEYS)
            if values.get("memory_gib") == 0:  # lends nothing of it any more
                text = remove_unit(text, name) if name in lent else text
            elif name in lent:
                text = set_in_section(text, "[[unit]]", values, unit=name)
                if "memory_gib" in values:  # its owner's from now on, the amount worked out for it too
                    text = drop_in_unit(text, name, {"memory_gib_worked_out"})
            elif name in self.lendable:  # lent for the first time: as the machine would propose it, with what was asked
                import dataclasses

                unit = dataclasses.replace(self.lendable[name], **{k: (float(v) if k == "memory_gib" else str(v)) for k, v in values.items()},
                                           **({"memory_worked_out": None} if "memory_gib" in values else {}))
                text = text.rstrip() + "\n\n" + units_text([unit])
            else:
                raise PageError("not_found", f"this machine has no unit {name} to lend", 404)
        self._write(text)
        self._restart("what this machine lends changed")
        return {"units": units, "restarting": True}

    def invite(self, name: str, role: str = "owner") -> dict:
        self._driver()
        if self._invite is None:
            raise PageError("failed", "this driver keeps no pool's members", 500)
        from .. import members

        try:
            text = self._invite(name, role)
        except ValueError as e:
            raise PageError("bad_request", str(e)) from e

        # sees_content false: the machine will run nothing that holds what is asked, so it will not make the pool faster
        # "invite" alone, to paste where `fjotur join` asks for it; "join", the whole command, for pages written before
        return {"invite": text, "join": f"fjotur join {text}", "expires_at": int(self._clock() + members.INVITE_HOURS * 3600), "role": role,
                "sees_content": members.sees_content(role)}

    def _front(self):
        """The front as the settings file says now (a change written a moment ago included)."""
        from .plan import read_settings

        return read_settings(self.path.read_text(encoding="utf-8")).front

    def _models(self) -> list[tuple[str, int]]:
        front = self._front()
        words = list(front.args)
        also = [(w.rpartition(":")[0], int(w.rpartition(":")[2])) for i, w in enumerate(words) if i and words[i - 1] == "--also"]
        return [(front.model, front.layers), *also]

    def _set_models(self, models: list[tuple[str, int]]) -> None:
        """Write which models the front serves. One that was not served before is given the positions a request may fill
        that the catalog says for it: those the settings give all models were chosen for another, and may be more than
        this one's file has, or too few to be of use. A length its owner chose stands, also while it is not served
        (``plan.args_for_served``)."""
        words, before = list(self._front().args), {name for name, _ in self._models()}
        args = [w for i, w in enumerate(words) if w != "--also" and not (i and words[i - 1] == "--also")]
        for name, layers in models[1:]:
            args += ["--also", f"{name}:{layers}"]
        chosen = {w.rpartition("=")[0] for i, w in enumerate(words) if i and words[i - 1] == "--context-of"}
        known = self.catalog()["models"]
        for name, _ in models:
            if name not in before and name not in chosen and (tokens := known.get(name, {}).get("context")):
                args += ["--context-of", f"{name}={tokens}"]
        self._write(set_in_section(self.path.read_text(encoding="utf-8"), "[front]",
                                   {"model": models[0][0], "layers": models[0][1], "args": args}))

    def add_model(self, name: str) -> dict:
        """Download a model's files, to this machine and to the pool's others that would run it, and nothing more: what the pool
        serves stays, and nothing is started again. ``serve`` runs it once it is here."""
        self._driver()
        known = self.catalog()["models"]
        if name not in known:
            raise PageError("unknown_model", f"this version of the app has no model {name}", 404)
        served = [m for m, _ in self._models()]
        if name not in served:
            self._not_retired(name, known)
            if self.downloads is not None:
                self.downloads.add(name, self._would_run(snapshot.read(self.path.parent / "pool.json", self._clock)[0]))
            self.fetch(name)
        return {"models": served, "restarting": False}

    def _would_run(self, pool: dict | None) -> list[str]:
        """The machines a model is downloaded to: this one, and each that lends a unit for models and may see their content."""
        from .. import members

        return list(dict.fromkeys([self.settings.machine or "", *(
            machine for machine, said in ((pool or {}).get("machines") or {}).items() if members.sees_content(said.get("role"))
            and any(unit.get("does", "model") == "model" for unit in (said.get("units") or {}).values()))]))

    def _not_busy(self, pool: dict | None) -> None:
        """Refused while something is answered or batched: starting again would cut it off."""
        working = sum(1 for m in ((pool or {}).get("models") or {}).values() if m.get("working"))
        batches = self.batches.open_batches() if self.batches is not None else []
        if working or batches:
            raise PageError("busy", "a request is being answered or a batch runs or waits: the model it needs stays until they end",
                            409, requests=working, batches=batches)

    def _lenders(self, pool: dict | None) -> dict[str, int]:
        """The units that lend for models, and the bytes each lends: the pool's, and this machine's that are out for its
        owner's memory, which the front does not see until they are back and which a model asked for now would have."""
        out = {unit: self.memory.models[unit] for unit in self.memory.out} if self.memory is not None else {}
        return {**out, **{unit: said.get("memory_bytes") or 0 for machine in ((pool or {}).get("machines") or {}).values()
                          for unit, said in (machine.get("units") or {}).items() if said.get("does", "model") == "model"}}

    def _would_lack(self, known: dict, pool: dict | None) -> dict[str, float]:
        """Each of these models of the catalog, and how many GiB more this machine would have to have free to go on serving
        it, as its host weighs a model once it runs (``Lending.lacks_for``). Empty where another machine or a card lends
        too: those may hold it."""
        lenders = self._lenders(pool)
        if self.memory is None or not lenders or not set(lenders) <= set(self.memory.models):
            return {}
        sizes = {name: (model.get("whole") or {}).get("size") for name, model in known.items()}
        return self.memory.lacks_for({name: size for name, size in sizes.items() if size})

    @staticmethod
    def _not_retired(name: str, known: dict) -> None:
        """A model retired is not chosen anew. Asked only where the owner names one: going back to the model before
        (``go_back``) is no new choice, and a pool is not left with none."""
        if retired := known[name].get("retired"):
            from ..models.catalog import retired_words

            raise PageError("retired", retired_words(name, retired["instead"]), 409, instead=retired["instead"])

    def serve(self, given: dict) -> dict:
        """Serve ``model`` only, in place of the model or models served now (``PUT /api/serve``): checked first (in this
        version's catalog, nothing being answered or batched, its file here where this machine lends a unit, the pool's
        machines lending enough), written into the settings' ``[front]``, and the host started again for the front to
        lay it out; ``serve_change`` follows it, and goes back to the model before where it cannot be laid out.
        ``anyway``: served even where it would be stopped for its owner's memory, by whoever has been told so. Back to the
        model before while the switch from it still loads is always taken: nothing is answered yet, and that one was held."""
        self._driver()
        given = self._checked(given, {"model": str, "anyway": bool})
        name = given.get("model")
        if not name:
            raise PageError("bad_request", "model: the name of the model to serve, as the catalog has it")
        known = self.catalog()["models"]
        if name not in known:
            raise PageError("unknown_model", f"this version of the app has no model {name}", 404,
                            available=sorted(n for n, entry in known.items() if not entry.get("retired")))
        models = self._models()
        was = models[0][0]
        if [m for m, _ in models] == [name]:
            return {"model": name, "was": was, "restarting": False}
        if name not in [m for m, _ in models]:
            self._not_retired(name, known)
        pool, _ = snapshot.read(self.path.parent / "pool.json", self._clock)
        pool = pool or {}
        change = (self.serve_change.read() if self.serve_change is not None else None) or {}
        undone = change.get("state") == "loading" and change.get("from") == name
        if not undone:
            self._not_busy(pool)
        whole = known[name].get("whole") or {}
        if self.settings.units and not self._whole_here(whole):
            raise PageError("not_downloaded", f"{name} is not downloaded to this machine yet", 409,
                            download=f"POST /api/models/{name}/download")
        lent = sum(self._lenders(pool).values()) / 2**30
        # weighed as the page weighs it (``no_pool.HEADROOM``): the weights held in memory over what placement fills of what is lent;
        # the front weighs the real layout once the model is loaded
        needs = (whole.get("in_memory") or whole.get("size") or 0) / 2**30 / HEADROOM
        if needs > lent and not undone:
            raise PageError("does_not_fit", f"{name} needs some {needs:.1f} GiB and the pool's machines lend {lent:.1f} GiB", 409,
                            needs_gib=round(needs, 1), lent_gib=round(lent, 1), short_gib=round(needs - lent, 1))
        short = self._would_lack({name: known[name]}, pool).get(name)
        if short and not given.get("anyway") and not undone:
            raise PageError("does_not_fit", f"{name} would be stopped for the memory kept for this machine's owner: {short:.1f} GiB "
                            "more has to be free; with \"anyway\": true it is served all the same", 409,
                            needs_gib=round(needs, 1), lent_gib=round(lent, 1), short_gib=short, can_anyway=True)
        front = self._front()
        before = {"model": front.model, "layers": front.layers, "args": list(front.args)}
        if self.serve_change is not None:
            self.serve_change.begin(name, was, before, anyway=bool(short))
        self._set_models([(name, int(known[name]["layers"]))])
        self._restart(f"the pool serves {name} in place of {was}")
        return {"model": name, "was": was, "restarting": True}

    def _whole_here(self, whole: dict) -> bool:
        """Whether the model's whole-number file is in this machine's folder for them, whole (by its size)."""
        found, _ = snapshot.read(self.path.parent / "status.json", self._clock)
        folder = (found or {}).get("whole_folder")
        if not folder or not whole.get("path"):
            return False
        path = pathlib.Path(folder) / whole["path"]
        return path.is_file() and (whole.get("size") is None or path.stat().st_size == whole["size"])

    def go_back(self, why: str) -> bool:
        """The switch could not be laid out: the ``[front]`` it had before written back, and the host started again.
        Where memory is what was short, how much is said with the reason."""
        change = (self.serve_change.read() if self.serve_change is not None else None) or {}
        pool, _ = snapshot.read(self.path.parent / "pool.json", self._clock)
        missing = (((pool or {}).get("models") or {}).get(change.get("to")) or {}).get("missing")
        if change.get("code") not in (None, CANNOT):  # it ran out of time or of starts: what was short once is not why
            missing = None
        why = short_by(missing) + why
        before = self.serve_change.went_back(why, missing) if self.serve_change is not None else None
        if not before:
            return False
        self._write(set_in_section(self.path.read_text(encoding="utf-8"), "[front]",
                                   {"model": before["model"], "layers": before["layers"], "args": before["args"]}))
        self._restart(f"back to {before['model']}: {why}")
        return True

    IDLE_CHOICES = (0, 1, 5, 15, 30, 60)

    def set_idle(self, given: dict) -> dict:
        """How many minutes a model stays loaded on its devices after its last request (0: let go as soon as it has
        answered), written into the settings; the host starts again for the front to take it."""
        self._driver()
        minutes = given.get("minutes")
        if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or minutes < 0 or minutes > 24 * 60:
            raise PageError("bad_request", "minutes: a number from 0 to 1440", next=f"one of {list(self.IDLE_CHOICES)}")
        self._write(set_in_section(self.path.read_text(encoding="utf-8"), "[front]", {"idle_minutes": minutes}))
        self._restart(f"a model now stays loaded {minutes:g} min after its last request")
        return {"idle_minutes": minutes, "restarting": True}

    # What an owner may choose a model's context from: up to 128K, what the model files are written for. Whether one
    # fits on the devices here now is the front's to weigh (the pool's "contexts"); one that does not is refused there.
    CONTEXT_CHOICES = (2048, 4096, 8192, 16384, 32768, 65536, 131072)

    def set_context(self, given: dict) -> dict:
        """How many positions one request to a model may fill, the prompt and the answer together, written into the
        settings (``--context-of``) and told to the running front, which lays that model out again with no new start;
        the host starts again only when the front cannot be told. Whether it took is in the pool's view (its models'
        "context"), since the front refuses one that does not fit and keeps the one before."""
        self._driver()
        given = self._checked(given, {"model": str, "tokens": int})
        name, tokens = given.get("model"), given.get("tokens")
        if name is None or tokens is None:
            raise PageError("bad_request", "model and tokens: the model served, and the positions one of its requests may fill")
        if name not in [m for m, _ in self._models()]:
            raise PageError("unknown_model", f"the pool does not serve {name}", 404)
        if tokens not in self.CONTEXT_CHOICES:
            raise PageError("bad_request", f"tokens: one of {list(self.CONTEXT_CHOICES)}")
        self._write_of_model("--context-of", name, str(tokens))
        if self._tell_front is not None and self._tell_front(json.dumps({"context": {name: tokens}})):
            return {"model": name, "tokens": tokens, "restarting": False}
        self._restart(f"{name} is served for {tokens} positions a request now")
        return {"model": name, "tokens": tokens, "restarting": True}

    def _write_of_model(self, option: str, name: str, value: str) -> None:
        """What the front is told of one model it serves, into the settings, in place of what was said of it there."""
        words = list(self._front().args)
        of_it = {i for i, w in enumerate(words) if w == option and i + 1 < len(words) and words[i + 1].rpartition("=")[0] == name}
        args = [w for i, w in enumerate(words) if i not in of_it and i - 1 not in of_it]
        self._write(set_in_section(self.path.read_text(encoding="utf-8"), "[front]", {"args": [*args, option, f"{name}={value}"]}))

    SEAT_CHOICES = (1, 2, 3, 4)

    def set_seats(self, given: dict) -> dict:
        """How many requests at once a model takes, as ``set_context`` for its context. ``seats`` null: as many as its
        devices are measured to gain from, which is measured as they come: the host starts again for it. One that the
        front has found not to fit here now is refused, and nothing is changed."""
        self._driver()
        if not isinstance(given, dict) or set(given) != {"model", "seats"}:
            raise PageError("bad_request", "model and seats: the model served, and how many requests at once it takes (null: as many as is measured)")
        name, seats = given["model"], given["seats"]
        if name not in [m for m, _ in self._models()]:
            raise PageError("unknown_model", f"the pool does not serve {name}", 404)
        if seats is not None and (type(seats) is not int or seats not in self.SEAT_CHOICES):  # (2.0 is among them, and the front does not start with it)
            raise PageError("bad_request", f"seats: one of {list(self.SEAT_CHOICES)}, or null")
        found, age = snapshot.read(self.path.parent / "pool.json", self._clock)
        found = found if age is not None and age < 120 else None  # (of a front that has stopped it says nothing of now)
        choice = (((found or {}).get("models") or {}).get(name) or {}).get("seat_choices", {}).get(str(seats)) or {}
        if choice.get("fits") is False:
            raise PageError("does_not_fit", f"{seats} at once does not fit here now: {choice.get('why')}", 409,
                            **({"missing": choice["missing"]} if choice.get("missing") else {}))
        self._write_of_model("--seats-of", name, "auto" if seats is None else str(seats))
        if seats is not None and self._tell_front is not None and self._tell_front(json.dumps({"seats": {name: seats}})):
            return {"model": name, "seats": seats, "restarting": False}
        self._restart(f"{name} takes {seats or 'as many as is measured'} at once now")
        return {"model": name, "seats": seats, "restarting": True}

    def remove_model(self, name: str) -> dict:
        """A model of several served is served no longer; one only downloaded is no longer kept, and a download of it ends (the
        files that are whole stay on the disk)."""
        self._driver()
        models = self._models()
        kept = [(m, n) for m, n in models if m != name]
        if len(kept) == len(models) and self.downloads is not None and self.downloads.remove(name):
            self.drop(name)
            return {"models": [m for m, _ in models], "restarting": False}
        if len(kept) == len(models):
            raise PageError("unknown_model", f"the pool does not serve {name}", 404)
        if not kept:
            raise PageError("bad_request", "the pool serves at least one model: add another before taking this one away")
        self._not_busy(snapshot.read(self.path.parent / "pool.json", self._clock)[0])
        self._set_models(kept)
        self._restart(f"the pool no longer serves {name}")
        return {"models": [m for m, _ in kept], "restarting": True}

    def _with_removals(self, pool: dict) -> dict:
        """The pool with, on each machine asked to delete a model's files that has not said how it went, that it is waited for."""
        machines = pool.get("machines") or {}
        awaited = self.removals.awaited(machines) if self.removals is not None else {}
        if not awaited:
            return pool
        put = lambda files, new: {**(files or {}), **{name: {"disk_bytes": 0, **((files or {}).get(name) or {}), "removal": how} for name, how in new.items()}}  # noqa: E731
        return {**pool, "machines": {name: {**said, "model_files": put(said.get("model_files"), awaited[name])} if awaited.get(name) else said for name, said in machines.items()}}

    def delete_files(self, name: str) -> dict:
        """Delete the files of a model that is not run, here and on the pool's other machines that are on: each does it for
        itself, and says how it went (``model_files``). A name of the catalog only."""
        self._driver()
        if self.removals is None or name not in self.catalog()["models"]:
            raise PageError("unknown_model", f"this version of the app has no model {name}", 404)
        if name in [m for m, _ in self._models()]:
            raise PageError("served", f"the pool serves {name}: serve another first", 409)
        change = (self.serve_change.read() if self.serve_change is not None else None) or {}
        if change.get("state") == "loading" and name in (change.get("to"), change.get("from")):
            raise PageError("busy", f"the pool is switching between {change.get('from')} and {change.get('to')}: neither goes until that is done", 409,
                            requests=0, batches=[])
        if self.downloads is not None:  # (or it would be fetched again at once)
            self.downloads.remove(name)
        own, pool = self.settings.machine or "", snapshot.read(self.path.parent / "pool.json", self._clock)[0] or {}
        others = {machine: said for machine, said in (pool.get("machines") or {}).items() if machine != own}
        asked = [machine for machine, said in others.items() if "model_files" in said and self._clock() - (said.get("reported_at") or 0) < STALE_S]
        ask = self.removals.ask(name, own, asked)
        self.delete_here(ask)
        return {"asked": [own, *asked], "not_asked": [machine for machine, said in others.items() if machine not in asked
                                                      and (name in (said.get("model_files") or {}) or name in (said.get("models") or {}))]}

    def files_gone_seen(self) -> dict:
        if self.removals is not None:
            self.removals.seen()
        return {"files_gone": []}

    def let_ask(self, machine: str, given: dict) -> dict:
        """Whether ``machine``'s own programs may ask the pool's API, as the pool's owner says on the driver. Off ends what
        that machine has open within a second; it goes on lending what it lends."""
        from .. import members

        self._driver()
        if not members.API_ELSEWHERE:
            raise PageError("not_found", "in this version only the machine that made the pool has its API", 404)
        if not isinstance(given, dict) or set(given) != {"on"} or not isinstance(given["on"], bool):
            raise PageError("bad_request", "send {\"on\": true} or {\"on\": false}")
        if self.settings.pool is None:
            raise PageError("refused", "the machines of this pool have no credentials of their own: invite them again first", 409)
        folder = self.path.parent / self.settings.pool.folder
        known = members.Members(folder)
        role = known.role_of_machine(machine)
        if role is None:
            raise PageError("not_found", f"no machine {machine!r} in this pool", 404)
        if given["on"] and "asks" not in members.ROLES.get(role, ()):
            raise PageError("refused", f"{machine} is lent in by someone else: it does not ask this pool's models", 403)
        members.entry_for(folder, machine, given["on"])
        return {"machine": machine, "on": given["on"]}

    def _may_ask(self) -> dict:
        """For the driver's page: the machines whose programs may ask the pool's API (``api_on``); not said
        where this version has no such thing: the page then has no switch."""
        from .. import members

        if self.settings.pool is None or not members.API_ELSEWHERE:
            return {}
        try:
            return {"api_on": sorted(members.entry_machines(self.path.parent / self.settings.pool.folder))}
        except OSError:
            return {}  # not to be looked up just now: the page says nothing of it

    def new_key(self) -> dict:
        if self.settings.front is None and self.entry_here is not None:
            self.endpoint()  # (or why there is none)
            self.entry_here.new_key()  # read for each request: the old one stops working at once
            return self.endpoint()
        self._driver()
        path = self._key_file()
        path.write_text(secrets.token_urlsafe(32) + "\n", encoding="utf-8")
        self._restart("the entry has a new key")
        return self.endpoint() | {"restarting": True}

    # asks: questions to the pool's models that the host runs and keeps (``asks.Asks``)

    def _asks_here(self):
        from ..members import ROLES

        if "asks" not in ROLES.get(self._role() or "owner", ()):
            raise PageError("not_allowed", "this machine's role in the pool does not ask its models", 403)
        if self.asks is None:
            found, _ = snapshot.read(self.path.parent / "pool.json", self._clock)
            driver = (found or {}).get("via") or self.settings.join
            raise PageError("not_driver", f"asking is on the pool's driver for now: {driver}", 409, driver=driver,
                            next=f"ask on {driver}, or wait for this machine's update that asks through the driver")
        return self.asks

    def _asked(self, call):
        from .asks import AskFailed

        try:
            return call()
        except AskFailed as e:
            status = {"not_found": 404, "not_finished": 409, "busy": 503, "not_allowed": 403, "not_driver": 409,
                      "unknown_model": 404, "driver_unreachable": 503}.get(e.code, 400 if e.code == "bad_request" else 500)
            raise PageError(e.code, str(e), status, **({"retry_after": e.retry_after} if e.retry_after is not None else {})) from e

    def start_ask(self, caller: str, ask: dict, client: str | None, member: str | None = None) -> dict:
        asks = self._asks_here()
        if self.settings.front is None:  # handed to the driver, which knows what the pool serves
            return self._asked(lambda: asks.start(caller, ask, client))
        served = [m for m, _ in self._models()]
        if ask.get("model") not in served:
            raise PageError("unknown_model", f"the pool does not serve {ask.get('model')!r}", 404, available=served,
                            next="ask one of the models in available")
        return self._asked(lambda: asks.start(caller, ask, client, member))

    def ask_status(self, caller: str, job_id: str, wait: float, from_char: int | None = None,
                   from_thought: int | None = None) -> dict:
        return self._asked(lambda: self._asks_here().status(caller, job_id, wait, from_char, from_thought))

    def ask_result(self, caller: str, job_id: str) -> dict:
        return self._asked(lambda: self._asks_here().result(caller, job_id))

    def cancel_ask(self, caller: str, job_id: str) -> dict:
        return self._asked(lambda: self._asks_here().cancel(caller, job_id))

    def list_asks(self, caller: str, state: str | None) -> list:
        return self._asked(lambda: self._asks_here().list(caller, state))

    # batches: many pieces of the same work, run across the pool and kept here (docs/batch.md)

    def _batches_here(self):
        if self.batches is None:
            found, _ = snapshot.read(self.path.parent / "pool.json", self._clock)
            driver = (found or {}).get("via") or self.settings.join
            raise PageError("not_driver", f"batches are run on the pool's driver for now: {driver}", 409, driver=driver)
        return self.batches

    def _commands_here(self):
        if self.command_batches is None:
            raise PageError("not_found", "command jobs are not run on this machine", 404)
        return self.command_batches

    @staticmethod
    def _is_command(batch: str) -> bool:
        return batch.startswith("run-")  # ``fjotur run`` names its batches so; asks' are batch_…

    def _not_for_commands(self, batch: str, what: str) -> None:
        if self._is_command(batch):
            raise PageError("bad_request", f"{what} is not done for a batch of command jobs (yet)")

    def _batched(self, call):
        from ..batch.desk import NotFound, Refused
        from ..job.batches import NotFound as CommandNotFound

        try:
            return call()
        except (NotFound, CommandNotFound) as e:
            raise PageError("not_found", str(e), 404) from e
        except Refused as e:
            raise PageError(e.code, str(e), 400) from e

    def hand_in_batch(self, caller: str, body: dict) -> dict:
        """A batch from the page: ``model``, ``instruction``, ``shape``, ``files`` (each ``{name, data}``, the data in
        base64), and, if wanted, ``settings``, ``trial``, ``chosen``, ``start_at``."""
        import base64
        import binascii

        from ..batch.desk import Handed

        desk = self._batches_here()
        served = [m for m, _ in self._models()]
        if body.get("model") not in served:
            raise PageError("unknown_model", f"the pool does not serve {body.get('model')!r}", 404, available=served)
        files = body.get("files")
        if not isinstance(files, list) or not all(isinstance(f, dict) and isinstance(f.get("name"), str) and isinstance(f.get("data"), str)
                                                  for f in files):
            raise PageError("bad_request", "files is a list of {name, data}, the data in base64")
        try:
            handed = [Handed(f["name"], base64.b64decode(f["data"], validate=True)) for f in files]
        except (binascii.Error, ValueError):
            raise PageError("bad_request", "a file's data is not base64") from None
        start_at = body.get("start_at")
        if start_at is not None and (isinstance(start_at, bool) or not isinstance(start_at, (int, float))):
            raise PageError("bad_request", "start_at is a time, in seconds since 1970 (UTC)")
        return self._batched(lambda: desk.hand_in(caller, body["model"], body.get("instruction") or "", body.get("shape") or {},
                                                  handed, settings=body.get("settings"), trial=bool(body.get("trial")),
                                                  chosen=body.get("chosen"), start_at=start_at, intent=body.get("intent"),
                                                  destination=body.get("destination")))

    def batch_list(self, caller: str) -> list:
        """Batches of asks (``kind: ask``) and of command jobs (``kind: command``), the newest first."""
        if self.batches is None and self.command_batches is None:
            self._batches_here()  # says which machine is the driver
        asks = self._batched(lambda: self.batches.listed(caller)) if self.batches else []
        commands = self.command_batches.listed(caller) if self.command_batches else []
        return sorted(asks + commands, key=lambda b: b.get("created_at") or 0, reverse=True)

    def batch_progress(self, caller: str, batch: str) -> dict:
        if self._is_command(batch):
            return self._batched(lambda: self._commands_here().progress(caller, batch))
        return self._batched(lambda: self._batches_here().progress(caller, batch))

    def batch_results(self, caller: str, batch: str) -> list:
        if self._is_command(batch):
            return self._batched(lambda: self._commands_here().results(caller, batch))
        return self._batched(lambda: self._batches_here().results(caller, batch))

    def batch_export(self, caller: str, batch: str) -> tuple[str, str, bytes]:
        self._not_for_commands(batch, "export")
        return self._batched(lambda: self._batches_here().export(caller, batch))

    def batch_retry(self, caller: str, batch: str, body: dict) -> dict:
        self._not_for_commands(batch, "retry")
        return self._batched(lambda: self._batches_here().retry(caller, batch, body.get("instruction"), body.get("pieces"),
                                                                draft=bool(body.get("draft"))))

    def plan_get(self, caller: str, plan: str) -> dict:
        return self._batched(lambda: self._batches_here().plan(caller, plan))

    def plan_start(self, caller: str, plan: str, body: dict) -> dict:
        intent = body.get("intent")
        if intent is not None and (not isinstance(intent, str) or not 0 < len(intent) <= 128):
            raise PageError("bad_request", "an intent is text, 1 to 128 characters")
        return self._batched(lambda: self._batches_here().start_plan(caller, plan, intent))

    def batch_cancel(self, caller: str, batch: str) -> dict:
        if self._is_command(batch):
            return self._batched(lambda: self._commands_here().cancel(caller, batch))
        return self._batched(lambda: self._batches_here().cancel(caller, batch))

    def batch_delete(self, caller: str, batch: str) -> dict:
        self._not_for_commands(batch, "delete")
        self._batched(lambda: self._batches_here().delete(caller, batch))
        return {"deleted": batch}

    def device_report(self, caller: str) -> dict:
        """The device catalog's standard test, asked of the pool as any question is (its devices step aside as always),
        and its report: only the fields the catalog shares (``catalog_report``). A test cut short is refused."""
        from . import catalog_report
        from ..app import VERSION

        asks = self._asks_here()
        pool = self.pool()
        served = [name for name, placed in (pool.get("models") or {}).items() if placed.get("layers")]

        def machines() -> dict:
            found = {name: {"os": r.get("os"), "hardware": r.get("hardware") or {}} for name, r in ((self.pool().get("machines") or {}).items())}
            own = self.status()
            if own.get("machine"):
                found[own["machine"]] = {"os": own.get("os"), "hardware": own.get("hardware") or {}}
            return found

        try:
            return catalog_report.run(lambda ask: self._asked(lambda: asks.start(caller, ask, "device-catalog"))["job_id"],
                                      lambda job: self._asked(lambda: asks.status(caller, job, 30.0))["state"],
                                      lambda job: self._asked(lambda: asks.result(caller, job)),
                                      served, machines, VERSION, time.monotonic)
        except catalog_report.ReportFailed as e:
            raise PageError(e.code, str(e), {"no_standard_model": 409, "yielded": 409, "timeout": 504}.get(e.code, 500),
                            **({"next": e.next_step} if e.next_step else {})) from e

    def remove_machine(self, machine: str) -> dict:
        """Take a machine out of the pool, as ``fjotur pool remove`` does: its credential no longer lets it in, and the
        meeting point drops it within seconds. On the driver only, and never the driver itself."""
        from .. import members

        self._driver()
        if machine == self.settings.machine:
            raise PageError("is_driver", f"{machine} is this machine, which made the pool", 409)
        folder = self.path.parent / self.settings.pool.folder if self.settings.pool is not None else None
        if folder is None or machine not in members.Members(folder).machines():
            raise PageError("not_found", f"no machine {machine} in this pool", 404)
        members.remove(folder, machine)
        return {"machine": machine, "removed": True}

    def rename(self, machine: str, given: dict) -> dict:
        """Show ``machine`` by another name. On the driver, whose host keeps the pool's members (and has no credential
        of its own to ask with), its owner names any machine of the pool, the driver too; elsewhere it is asked of the
        meeting point with this machine's credential: it names itself, and a machine whose role sees the pool names any."""
        from .. import members

        if not isinstance(given, dict) or set(given) != {"display_name"}:
            raise PageError("bad_request", "send {\"display_name\": \"...\"} (empty: show the machine by its own name)")
        try:
            shown = members.shown_name(given["display_name"])
        except ValueError as e:
            raise PageError("bad_request", str(e)) from None
        if self.settings.pool is not None:  # the driver
            try:
                kept = members.Members(self.path.parent / self.settings.pool.folder).name_by_owner(machine, shown, self.settings.machine)
            except ValueError as e:
                raise PageError("refused", str(e), 403) from None
            self._renamed()
            return {"machine": machine, "display_name": kept}
        if not self.settings.credential_file or not self.settings.join:
            raise PageError("not_member", "this machine has no credential in a pool", 409)
        try:
            credential = members.Credential.from_json(json.loads((self.path.parent / self.settings.credential_file).read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError) as e:
            raise PageError("not_member", f"this machine's credential cannot be read: {e}", 409) from None
        try:
            answer = members.name_machine(self.settings.join, credential, machine, shown)
        except Exception as e:  # noqa: BLE001 - not reached, or the connection broke: said as such, nothing changed here
            raise PageError("unreachable", f"the pool's driver at {self.settings.join} could not be reached: {type(e).__name__}", 502) from None
        if "refused" in answer:
            raise PageError("refused", str(answer["refused"]), 403)
        self._renamed()
        return {"machine": answer.get("machine", machine), "display_name": answer.get("display_name")}

    def update(self, body: dict) -> dict:
        if self.updating is None:
            raise PageError("not_built", "this machine is not updated from its page: `fjotur upgrade`", 501)
        return self.updating.begin(body)

    def jobs_running(self) -> int:
        """The command jobs an update would end now: those of this machine's job service, wherever they run, or those run
        here for another machine's. The ones still waiting are not among them: they wait on, and start under the new version."""
        found, _ = snapshot.read(self.path.parent / "status.json", self._clock)
        lent = [p.get("jobs_now") for p in ((found or {}).get("processes") or {}).values() if isinstance(p, dict)]  # run here for another machine
        return sum(j["state"] == "running" for j in self.jobs()["jobs"]) or sum(int(j.get("running") or 0) for j in lent if isinstance(j, dict))

    def at_work(self) -> dict:
        """What an update of this machine is not begun beside: the command jobs here, running or waiting, and the batches."""
        return {"jobs": len(self.jobs()["jobs"]) or self.jobs_running(), "batches": self.batches.open_batches() if self.batches is not None else []}

    def leave(self, purge: bool) -> dict:
        raise PageError("not_built", "leaving the pool from the page is not built yet: `fjotur leave` in a terminal", 501)
