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
        self.batches = None  # the batches this host runs (``batch.desk.Desk``): on the driver only, set by whoever starts it
        self.memory = None  # how this machine lends its memory now (``memory.Lending``), set by whoever starts it
        self.command_batches = None  # command jobs handed in together (``job.batches.CommandBatches``), where they are run
        self.job_desk = None  # the job service's desk here (``job.store.Desk``): every command job running or queued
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
        "home network" or "tailnet"), for the page to say how a new machine gets there."""
        found, age = snapshot.read(self.path.parent / "status.json", self._clock)
        pool = self.settings.pool
        return {**(found or {}), "age_s": age,
                **({"pool_network": "home network" if pool.home_network else "tailnet"} if pool is not None else {}),
                **({"serve_change": self.serve_change.public()} if self.serve_change is not None else {})}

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
            return {**(found or {}), "age_s": age, **self._lent_most(found)}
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
        served = any(m.get("layout") for m in ((pool or {}).get("models") or {}).values())
        stage = "creating" if now else "ready" if served else "driver"
        return {"stage": stage, "machine": {"name": self.settings.machine}, "models": [], "creating": now}

    def create_pool(self, body: dict) -> dict:
        """On a machine in a pool already: only trying again a pool its page made that stopped on an error, by starting
        this host again (a download not had, a process given up on). The pool itself is not made again."""
        found = self.setup()
        if found["stage"] == "creating" and (found["creating"] or {}).get("error"):
            asked = body.get("model")
            if asked is not None and asked != found["creating"]["model"]:
                raise PageError("pool_exists", "a pool is being made here with another model", 409, stage="creating")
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
        from ..members import ROLES
        from .record_state import RecordUnreadable

        if self.settings.front is None:
            if "sees_pool" not in ROLES.get(self._role() or "owner", ()):
                raise PageError("not_allowed", "this machine's role in the pool does not see the pool's record", 403)
            self._driver()
        if self.record_state is None:
            raise PageError("not_found", "this host keeps no record", 404)
        found, _ = snapshot.read(self.path.parent / "pool.json", self._clock)
        try:
            return self.record_state.view(found or {}, self.status())
        except RecordUnreadable as e:
            raise PageError("failed", f"the pool's record cannot be read, and is left as it is: {e}", 500) from None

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
        backup.write_text(self.path.read_text(encoding="utf-8"), encoding="utf-8")
        self.path.write_text(text, encoding="utf-8")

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

        from .plan import SHORT_OF_MEMORY, watches_input

        cleared = {k for k in ("keep_free_gib", "lend_at_most_gib") if k in given and given[k] is None}  # back to none set
        values = self._checked({k: v for k, v in given.items() if k not in cleared}, YIELD_KEYS)
        for key in ("keep_free_gib", "lend_at_most_gib"):
            if key in values and values[key] < 0:
                raise PageError("bad_request", f"{key} is GiB, 0 or above")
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
            elif name in self.lendable:  # lent for the first time: as the machine would propose it, with what was asked
                import dataclasses

                unit = dataclasses.replace(self.lendable[name], **{k: (float(v) if k == "memory_gib" else str(v)) for k, v in values.items()})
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
        self._driver()
        known = self.catalog()["models"]
        if name not in known:
            raise PageError("unknown_model", f"this version of the app has no model {name}", 404)
        models = self._models()
        served = [m for m, _ in models]
        if name in served:
            return {"models": served, "restarting": False}
        self._set_models(models + [(name, int(known[name]["layers"]))])
        self._restart(f"the pool serves {name} now")
        return {"models": served + [name], "restarting": True}

    def serve(self, given: dict) -> dict:
        """Serve ``model`` only, in place of the model or models served now (``PUT /api/serve``): checked first (in this
        version's catalog, nothing being answered or batched, its file here where this machine lends a unit, the pool's
        machines lending enough), written into the settings' ``[front]``, and the host started again for the front to
        lay it out; ``serve_change`` follows it, and goes back to the model before where it cannot be laid out."""
        self._driver()
        given = self._checked(given, {"model": str})
        name = given.get("model")
        if not name:
            raise PageError("bad_request", "model: the name of the model to serve, as the catalog has it")
        known = self.catalog()["models"]
        if name not in known:
            raise PageError("unknown_model", f"this version of the app has no model {name}", 404, available=sorted(known))
        models = self._models()
        was = models[0][0]
        if [m for m, _ in models] == [name]:
            return {"model": name, "was": was, "restarting": False}
        pool, _ = snapshot.read(self.path.parent / "pool.json", self._clock)
        pool = pool or {}
        working = sum(1 for m in (pool.get("models") or {}).values() if m.get("working"))
        batches = self.batches.open_batches() if self.batches is not None else []
        if working or batches:
            raise PageError("busy", "a request is being answered or a batch runs or waits: the model it needs stays until they end",
                            409, requests=working, batches=batches)
        whole = known[name].get("whole") or {}
        if self.settings.units and not self._whole_here(whole):
            raise PageError("not_downloaded", f"{name} is not downloaded to this machine yet", 409,
                            download=f"POST /api/models/{name}/download")
        lent = sum(unit.get("memory_bytes") or 0 for machine in (pool.get("machines") or {}).values()
                   for unit in (machine.get("units") or {}).values() if unit.get("does", "model") == "model") / 2**30
        # weighed as the page weighs it (``no_pool.HEADROOM``): the weights held in memory over what placement fills of what is lent;
        # the front weighs the real layout once the model is loaded
        needs = (whole.get("in_memory") or whole.get("size") or 0) / 2**30 / HEADROOM
        if needs > lent:
            raise PageError("does_not_fit", f"{name} needs some {needs:.1f} GiB and the pool's machines lend {lent:.1f} GiB", 409,
                            needs_gib=round(needs, 1), lent_gib=round(lent, 1), short_gib=round(needs - lent, 1))
        front = self._front()
        before = {"model": front.model, "layers": front.layers, "args": list(front.args)}
        if self.serve_change is not None:
            self.serve_change.begin(name, was, before)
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
        words = list(self._front().args)
        args = [w for i, w in enumerate(words) if not (w == "--context-of" and i + 1 < len(words) and words[i + 1].rpartition("=")[0] == name)
                and not (i and words[i - 1] == "--context-of" and w.rpartition("=")[0] == name)]
        self._write(set_in_section(self.path.read_text(encoding="utf-8"), "[front]", {"args": [*args, "--context-of", f"{name}={tokens}"]}))
        if self._tell_front is not None and self._tell_front(json.dumps({"context": {name: tokens}})):
            return {"model": name, "tokens": tokens, "restarting": False}
        self._restart(f"{name} is served for {tokens} positions a request now")
        return {"model": name, "tokens": tokens, "restarting": True}

    def remove_model(self, name: str) -> dict:
        self._driver()
        models = self._models()
        kept = [(m, n) for m, n in models if m != name]
        if len(kept) == len(models):
            raise PageError("unknown_model", f"the pool does not serve {name}", 404)
        if not kept:
            raise PageError("bad_request", "the pool serves at least one model: add another before taking this one away")
        self._set_models(kept)
        self._restart(f"the pool no longer serves {name}")
        return {"models": [m for m, _ in kept], "restarting": True}

    def new_key(self) -> dict:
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

    def start_ask(self, caller: str, ask: dict, client: str | None) -> dict:
        asks = self._asks_here()
        if self.settings.front is None:  # handed to the driver, which knows what the pool serves
            return self._asked(lambda: asks.start(caller, ask, client))
        served = [m for m, _ in self._models()]
        if ask.get("model") not in served:
            raise PageError("unknown_model", f"the pool does not serve {ask.get('model')!r}", 404, available=served,
                            next="ask one of the models in available")
        return self._asked(lambda: asks.start(caller, ask, client))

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

    def leave(self, purge: bool) -> dict:
        raise PageError("not_built", "leaving the pool from the page is not built yet: `fjotur leave` in a terminal", 501)
