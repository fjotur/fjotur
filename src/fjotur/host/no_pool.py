"""The page of a machine in no pool yet: what making one here would be (``setup``), and making it (``create_pool``).

A host started on a machine without settings runs only this page: there is nothing else to run until there is a pool.
Making one writes the pool (``new_pool.make_pool``), the very writing ``fjotur pool create`` does, and then this host
starts again as the pool's driver; ``creating`` follows it from there. Everything this asks of the machine (its
memory, the network, what it could lend) is handed in, so that the page can be tried with none of them real.
"""

from __future__ import annotations

import pathlib
import threading
from typing import Callable, Mapping

from ..models import catalog
from ..models.fetch import verified
from .creating import begin
from .page import PageError
from .plan import keep_free_default, propose

GIB = 2**30
HEADROOM = 0.9  # what placement may fill of what a device lends (``place._usable``): a model needs its size over this
LOOKED_FOR_S = 5.0  # the network is looked at again after this long: the page asks every second or two


def short_name(name: str) -> str:
    return name.split("/")[-1].removesuffix("-Instruct")


class NoPool:
    """What the page may read and do on a machine in no pool. Anything else it asks for is not there yet (409
    ``no_pool``): the page shows only the making of a pool then."""

    asks = batches = openai_batches = usage_to = command_batches = memory = None  # what a host with a pool may have

    def __init__(self, settings: pathlib.Path, *, machine: Callable[[], str], system: str, reach, meet_port: int,
                 models: Mapping[str, catalog.Model], shelf: catalog.Shelf, default_model: str, memory_now: Callable,
                 stock: Callable[[], dict], make_pool: Callable, port_free: Callable[[int], bool],
                 blocked: Callable[[], bool], restart: Callable[[str], None], clock: Callable[[], float],
                 start: Callable[[Callable[[], None]], None] = lambda work: threading.Thread(target=work, daemon=True).start()):
        self.path, self._machine, self._system, self._reach, self._meet_port = settings, machine, system, reach, meet_port
        self._models, self._shelf, self._default, self._memory_now = models, shelf, default_model, memory_now
        self._stock, self._make_pool, self._port_free, self._blocked = stock, make_pool, port_free, blocked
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
        return {"machine": self._machine(), "system": self._system, "stage": "no_pool" if self._creating is None else "creating",
                "processes": {}}

    # -- reading ------------------------------------------------------------------------------------------------------

    def setup(self) -> dict:
        reading = self._reading()
        total = reading.total_bytes if reading else None
        available = reading.available_bytes if reading else None
        keep_default = keep_free_default(total) if total else None
        lendable = max(0.0, available / GIB - keep_default) if available is not None and keep_default is not None else None
        with self._lock:
            creating = dict(self._creating) if self._creating else None
        return {
            "stage": "creating" if creating else "no_pool",
            "machine": {"name": self._machine(), "system": self._system,
                        "memory_total_gib": round(total / GIB, 1) if total else None,
                        "available_gib": round(available / GIB, 1) if available is not None else None},
            "memory": {"keep_free_default_gib": round(keep_default, 1) if keep_default is not None else None,
                       "keep_free_gib": None, "lend_at_most_gib": None,
                       "lendable_now_gib": round(lendable, 1) if lendable is not None else None},
            "network": self.network(),
            "models": [self._model(name, model, lendable) for name, model in self._models.items()],
            "creating": creating,
        }

    def network(self) -> dict:
        """Whether a pool made now could be reached by the others; looked at once in a while, not at every ask."""
        now = self._clock()
        if self._network is not None and now - self._network[0] < LOOKED_FOR_S:
            return self._network[1]
        problems = [{"code": "no_address", "message": text} for text in self._reach.problems()]
        if self._blocked():
            problems.append({"code": "local_network_denied", "message": "the system keeps Fjotur off the local network"})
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

    def _model(self, name: str, model: catalog.Model, lendable: float | None) -> dict:
        wanted = self._wanted(model)
        needs = model.whole.size / HEADROOM / GIB if model.whole else None
        return {"name": name, "short": short_name(name), "size_gib": round(sum(w.file.size for w in wanted) / GIB, 1),
                "needs_gib": round(needs, 1) if needs is not None else None,
                "fits_here": needs is not None and lendable is not None and needs <= lendable,
                "downloaded": bool(wanted) and all(verified(w.into, w.file) for w in wanted),
                "default": name == self._default}

    def _wanted(self, model: catalog.Model) -> list:
        """The files a driver lending its own processor downloads of ``model``: the front's, and the whole-number model."""
        found = []
        for role in (catalog.FRONT, catalog.WHOLE):
            try:
                found += catalog.needs(model, role, self._shelf, lambda origin: ())
            except ValueError:
                pass
        return found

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
            self._network = None  # looked at again now, not as it was a moment ago
            network = self.network()
            if not network["ready"]:
                raise PageError("network_not_ready", "the others could not reach a pool made here yet", 409,
                                problems=network["problems"])
            self._creating = {"model": name, "step": "starting", "error": None, "started_at": int(self._clock())}
        self._start(lambda: self._make(name, given))
        return {"stage": "creating"}

    def _make(self, name: str, given: dict) -> None:
        try:
            self._reach.open(self._meet_port)
        except RuntimeError as e:  # Windows: its firewall lets the others in only once someone with the rights says so
            return self._failed("firewall", str(e))
        try:
            units = propose(self._stock())
            self._make_pool(self.path, machine=self._machine(), model=self._models[name], address=self._reach.address(),
                            network=getattr(self._reach, "setting", "home network"), units=units, **given)
            begin(self.path.parent, name, self._clock())
        except Exception as e:  # noqa: BLE001 - said on the page, where its owner can try again
            return self._failed("failed", f"{type(e).__name__}: {e}")
        self._restart("a pool was made here: this machine is its driver now")

    def _failed(self, code: str, error: str) -> None:
        with self._lock:
            self._creating = {**(self._creating or {}), "error": {"code": code, "error": error}}
