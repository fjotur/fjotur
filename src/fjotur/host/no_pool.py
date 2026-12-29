"""The page of a machine in no pool yet: what making one here would be (``setup``), and making it (``create_pool``).

A host started on a machine without settings runs only this page: there is nothing else to run until there is a pool.
Making one writes the pool (``new_pool.make_pool``), the very writing ``fjotur pool create`` does, and then this host
starts again as the pool's driver; ``creating`` follows it from there. Everything this asks of the machine (its
memory, the network, what it could lend) is handed in, so that the page can be tried with none of them real.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import threading
from typing import Callable, Mapping

from ..models import catalog
from ..models.fetch import verified
from .creating import begin, done
from .page import PageError
from ..setup import FOR_REQUESTS_GIB, ONE_REQUEST_GIB, OWN_PROGRAMS_GIB
from .plan import Unit, keep_free_default, propose

GIB = 2**30
# What Fjotur's own programs come to hold beside the model once the pool runs, of the ``OWN_PROGRAMS_GIB`` left to them where
# there is room: with not even this left, the model is stopped for its owner's memory as soon as they have started. (0.22 on a Mac
# with 8 GB, 0.25 to 0.28 on Linux machines with 6 and 8, all serving the 0.5B; not measured on Windows. More was asked for at
# first, and a Mac was turned away with as much free as served one for ten minutes.)
RUNNING_GIB = 0.25
HEADROOM = 0.9  # what placement may fill of what a device lends (``place._usable``): a model needs its size over this
LOOKED_FOR_S = 5.0  # the network is looked at again after this long: the page asks every second or two


def short_name(name: str) -> str:
    return name.split("/")[-1].removesuffix("-Instruct")


def shares_memory(unit: Unit) -> bool:
    """A unit lending the machine's own memory (the processor, an Apple chip), not a card's."""
    return not (unit.device or "").startswith("cuda")


def lendable_now_gib(reading, units) -> float | None:
    """What this machine lends now: its free memory less what its owner keeps by default, with its cards' memory; None
    while its memory cannot be read."""
    if reading is None:
        return None
    share = max(0.0, reading.room(keep_free_default(reading.total_bytes) * GIB) / GIB)
    return share + sum(u.memory_gib or 0 for u in units or () if not shares_memory(u))


def sized(units: tuple[Unit, ...], share_gib: float, needs_gib: float | None = None) -> tuple[Unit, ...]:
    """``units`` as ``propose`` gives them, those lending the machine's own memory given ``share_gib`` together (what
    its owner lets go of now) in place of the quarter it guesses, each no more than the model ``needs_gib`` and what its
    requests fill: what is left stays free for the front, the meeting point and the owner, so a small machine is not
    short the moment they start. Where not all of that is there, the weights and one request come first. A card's as it is."""
    mine = [u for u in units if shares_memory(u)]
    each = max(share_gib, 0.0) / len(mine) if mine else 0.0
    if needs_gib is None:
        each = round(each, 1)
    else:
        most = math.ceil(needs_gib * 10) / 10 + FOR_REQUESTS_GIB
        least = math.ceil((needs_gib + ONE_REQUEST_GIB) * 10) / 10  # never under it
        beside_programs = round(each - OWN_PROGRAMS_GIB / len(mine), 1) if mine else 0.0
        each = min(round(each, 1), max(least, min(most, beside_programs)))
    return tuple(dataclasses.replace(u, memory_gib=each) if shares_memory(u) else u for u in units)


def wanted(model: catalog.Model, units, shelf: catalog.Shelf) -> tuple[list, list]:
    """The files a machine downloads of ``model`` as the driver: the front's, and what its units run (the whole-number
    model, or the original weights for MLX; the whole-number one until what it lends is known)."""
    mlx_only = bool(units) and all(u.engine == "mlx" for u in units)

    def files(role: str) -> list:
        try:
            return catalog.needs(model, role, shelf, lambda origin: ())
        except ValueError:  # this catalog has none for that role
            return []
    return files(catalog.FRONT), files(catalog.WEIGHTS if mlx_only else catalog.WHOLE)


def needs_gib(model: catalog.Model, units, shelf: catalog.Shelf) -> float | None:
    """What must be lent for ``model``: its weights as the units hold them (what is read from the disk as it is asked for
    left out), over what placement fills of a unit."""
    runs = wanted(model, units, shelf)[1]
    return sum(model.held(w.file) for w in runs) / HEADROOM / GIB if runs else None


class NoPool:
    """What the page may read and do on a machine in no pool. Anything else it asks for is not there yet (409
    ``no_pool``): the page shows only the making of a pool then."""

    asks = batches = openai_batches = usage_to = command_batches = memory = None  # what a host with a pool may have

    def __init__(self, settings: pathlib.Path, *, machine: Callable[[], str], system: str, reach, meet_port: int,
                 models: Mapping[str, catalog.Model], shelf: catalog.Shelf, default_for: Callable[[float | None], str], memory_now: Callable,
                 stock: Callable[[], dict], stocked: Callable[[], dict | None], make_pool: Callable,
                 port_free: Callable[[int], bool], restart: Callable[[str], None], clock: Callable[[], float],
                 start: Callable[[Callable[[], None]], None] = lambda work: threading.Thread(target=work, daemon=True).start()):
        self.path, self._machine, self._system, self._reach, self._meet_port = settings, machine, system, reach, meet_port
        self._models, self._shelf, self._default_for, self._memory_now = models, shelf, default_for, memory_now
        self._stock, self._stocked, self._make_pool, self._port_free = stock, stocked, make_pool, port_free
        self._restart, self._clock, self._start = restart, clock, start
        self._network: tuple[float, dict] | None = None
        self._creating: dict | None = None
        self._lock = threading.Lock()

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)

        def not_yet(*args, **kwargs):
            raise PageError("no_pool", "this machine is in no pool yet: make one, or join one", 409)
        return not_yet

    def entry(self) -> None:  # no front, so no batch API: the page says 404 to it, as on a machine that is not the driver
        return None

    def status(self) -> dict:
        return {"machine": self._machine(), "system": self._system, "stage": "creating" if self._is_making(self._creating) else "no_pool",
                "processes": {}}

    @staticmethod
    def _is_making(creating: dict | None) -> bool:
        """Whether a pool is being made, or stopped on the way for something to be tried again. One that was not begun for want
        of memory is not: its owner is to choose again, how much to keep or a smaller model (``creating`` says what was short)."""
        return creating is not None and (creating.get("error") or {}).get("code") != "does_not_fit"

    # -- reading ------------------------------------------------------------------------------------------------------

    def setup(self) -> dict:
        reading = self._reading()
        total = reading.total_bytes if reading else None
        available = reading.room(0) if reading else None
        keep_default = keep_free_default(total) if total else None
        lendable = self._share(reading, None, None)
        stock = self._stocked()
        units = propose(stock) if stock is not None else None
        cards = sum(u.memory_gib or 0 for u in units if not shares_memory(u)) if units is not None else None
        default = self._default_for(lendable_now_gib(reading, units))
        with self._lock:
            creating = dict(self._creating) if self._creating else None
        return {
            "stage": "creating" if self._is_making(creating) else "no_pool",
            "machine": {"name": self._machine(), "system": self._system,
                        "memory_total_gib": round(total / GIB, 1) if total else None,
                        "available_gib": round(available / GIB, 1) if available is not None else None},
            "memory": {"keep_free_default_gib": round(keep_default, 1) if keep_default is not None else None,
                       "keep_free_gib": None, "lend_at_most_gib": None,
                       "lendable_now_gib": round(lendable, 1) if lendable is not None else None,
                       "cards_gib": round(cards, 1) if cards is not None else None},
            "network": self.network(),
            "models": [self._model(name, model, None if lendable is None else lendable + (cards or 0), units, default)
                       for name, model in self._models.items()],
            "creating": creating,
        }

    def network(self) -> dict:
        """Whether a pool made now could be reached by the others; looked at once in a while, not at every ask."""
        now = self._clock()
        if self._network is not None and now - self._network[0] < LOOKED_FOR_S:
            return self._network[1]
        # Whether macOS lets Fjotur onto the local network is not asked here: a driver is reached, it reaches nothing
        # there (its own units come in over loopback), and asking would raise the system's question as the page opens.
        problems = [{"code": "no_address", "message": text} for text in self._reach.problems()]
        if not self._port_free(self._meet_port):
            from ..meet import port_taken

            problems.append({"code": "port_taken", "message": port_taken("0.0.0.0", self._meet_port)})
        said = {"ready": not problems, "problems": problems}
        self._network = (now, said)
        return said

    def _reading(self):
        try:
            return self._memory_now()
        except (OSError, ValueError, AttributeError):
            return None

    @staticmethod
    def _share(reading, keep_free_gib: float | None, lend_at_most_gib: float | None) -> float | None:
        """What the units lending this machine's own memory may have together now: what is free, less what the owner
        keeps, no more than the most the owner lends."""
        if reading is None:
            return None
        keep = keep_free_gib if keep_free_gib is not None else keep_free_default(reading.total_bytes)
        share = max(0.0, reading.room(keep * GIB) / GIB)
        return share if lend_at_most_gib is None else min(share, lend_at_most_gib)

    def _needs(self, model: catalog.Model, units) -> float | None:
        """Its weights as the units hold them, over what placement fills of a unit: an estimate, until the first start
        measures what each job adds; None when this catalog says nothing of them."""
        return needs_gib(model, units, self._shelf)

    def _model(self, name: str, model: catalog.Model, lendable: float | None, units, default: str) -> dict:
        front, runs = self._wanted(model, units)
        wanted = front + runs
        # Its weights as the units hold them, over what placement fills of a unit: an estimate, until the first start
        # measures what each job adds.
        needs = self._needs(model, units)
        return {"name": name, "short": short_name(name), "size_gib": round(sum(w.file.size for w in wanted) / GIB, 1),
                "needs_gib": round(needs, 1) if needs is not None else None,
                "fits_here": needs is not None and lendable is not None and needs <= lendable,
                "downloaded": bool(wanted) and all(verified(w.into, w.file) for w in wanted),
                "default": name == default}

    def _wanted(self, model: catalog.Model, units) -> tuple[list, list]:
        return wanted(model, units, self._shelf)

    # -- making a pool -------------------------------------------------------------------------------------------------

    def create_pool(self, body: dict) -> dict:
        name = body.get("model")
        if not isinstance(name, str) or not name:
            raise PageError("bad_request", "say which model the pool serves: {\"model\": \"...\"}")
        if name not in self._models:
            raise PageError("unknown_model", f"no model {name} in this version", 404, available=sorted(self._models))
        given = {}
        for key in ("keep_free_gib", "lend_at_most_gib"):
            value = body.get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0):
                raise PageError("bad_request", f"{key} is GiB, 0 or above, or null")
            given[key] = None if value is None else float(value)
        reading = self._reading()
        if reading and given["keep_free_gib"] is not None and given["keep_free_gib"] * GIB >= reading.total_bytes:
            raise PageError("bad_request", "keep_free_gib is all of this machine's memory or more")
        with self._lock:
            if self._creating is not None and self._creating.get("error") is None:
                raise PageError("pool_exists", "a pool is being made here already", 409, stage="creating")
            if self.path.exists():
                raise PageError("pool_exists", "this machine has its settings already", 409, stage="driver")
            stock = self._stocked()
            if stock is not None and not propose(stock):
                raise PageError("nothing_to_lend", "this machine has nothing the pool's engines can use", 409)
            self._network = None  # looked at again now, not as it was a moment ago
            network = self.network()
            if not network["ready"]:
                raise PageError("network_not_ready", "the others could not reach a pool made here yet", 409,
                                problems=network["problems"])
            if stock is not None and (short := self._short_now(name, given, propose(stock))) is not None:
                raise PageError("does_not_fit", f"{name} needs {short:.1f} GiB more memory free on this machine now", 409, short_gib=short)
            self._creating = {"model": name, "step": "starting", "error": None, "started_at": int(self._clock())}
        self._start(lambda: self._make(name, given))
        return {"stage": "creating"}

    def _short_now(self, name: str, given: dict, units) -> float | None:
        """How many GiB more have to be free for a model this machine would hold with its memory free: a pool made now would be
        written down as lending the little there is, and the model never start, whatever was closed afterwards. None
        where there is enough, and where this machine never holds it alone: other machines are to lend the rest."""
        reading, needs = self._reading(), self._needs(self._models[name], units)
        cards = sum(u.memory_gib or 0 for u in units if not shares_memory(u))
        if reading is None or needs is None or cards >= needs + ONE_REQUEST_GIB:
            return None
        least = math.ceil((needs + ONE_REQUEST_GIB) * 10) / 10 - cards
        all_free = dataclasses.replace(reading, available_bytes=reading.total_bytes, limit_left_bytes=reading.limit_bytes)
        now, could = (self._share(r, given["keep_free_gib"], None) for r in (reading, all_free))
        most = given["lend_at_most_gib"]
        if now >= least + RUNNING_GIB or could < least or (most is not None and most < least):
            return None
        keep = given["keep_free_gib"] if given["keep_free_gib"] is not None else keep_free_default(reading.total_bytes)
        return max(0.1, math.ceil(round((least + RUNNING_GIB - reading.room(keep * GIB) / GIB) * 10, 6)) / 10)  # (with what its owner already lacks)

    def _make(self, name: str, given: dict) -> None:
        try:
            self._reach.open(self._meet_port)
        except RuntimeError as e:  # Windows: its firewall lets the others in only once someone with the rights says so
            return self._failed("firewall", str(e))
        try:
            units = propose(self._stock())
            if not units:
                return self._failed("nothing_to_lend", "this machine has nothing the pool's engines can use (`fjotur lend` says why)")
            if (short := self._short_now(name, given, units)) is not None:  # (what it lends was not known yet, or less is free by now)
                return self._failed("does_not_fit", f"{name} needs {short:.1f} GiB more memory free on this machine now", short_gib=short)
            units = sized(units, self._share(self._reading(), given["keep_free_gib"], given["lend_at_most_gib"]) or 0.0,
                          self._needs(self._models[name], units))
            # Said before the settings are there: the host starts again as soon as they are, and goes on from this.
            begin(self.path.parent, name, self._clock())
            self._make_pool(self.path, machine=self._machine(), model=self._models[name], address=self._reach.address(),
                            network=getattr(self._reach, "setting", "home network"), units=units, **given)
        except Exception as e:  # noqa: BLE001 - said on the page, where its owner can try again
            if not self.path.exists():
                done(self.path.parent)
            return self._failed("failed", f"{type(e).__name__}: {e}")
        self._restart("a pool was made here: this machine is its driver now")

    def _failed(self, code: str, error: str, **more) -> None:
        with self._lock:
            self._creating = {**(self._creating or {}), "error": {"code": code, "error": error, **more}}
