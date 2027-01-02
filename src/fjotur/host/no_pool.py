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
from .creating import begin, done, seconds_since
from .page import PageError
from ..setup import FOR_REQUESTS_GIB, ONE_REQUEST_GIB, OWN_PROGRAMS_GIB, RUNNING_GIB, asked_beside_gib
from .memory import back_room_bytes, down_to_a_tenth, looked_to_need, up_to_a_tenth
from .plan import Unit, keep_free_default, propose, unused

GIB = 2**30
HEADROOM = 0.9  # what placement may fill of what a device lends (``place._usable``): a model needs its size over this
LOOKED_FOR_S = 5.0  # the network is looked at again after this long: the page asks every second or two


def short_name(name: str) -> str:
    return name.split("/")[-1].removesuffix("-Instruct")


def shares_memory(unit: Unit) -> bool:
    """A unit lending the machine's own memory (the processor, an Apple chip), not a card's."""
    return not (unit.device or "").startswith("cuda")


def lendable_now_gib(reading, units, keep_free_gib: float | None = None) -> float | None:
    """What this machine lends now: its free memory less what its owner keeps (``keep_free_gib``; None: the default), with
    its cards' memory; None while its memory cannot be read."""
    if reading is None:
        return None
    keep = keep_free_default(reading.total_bytes) if keep_free_gib is None else keep_free_gib
    share = max(0.0, reading.room(keep * GIB) / GIB)
    return share + sum(u.memory_gib or 0 for u in units or () if not shares_memory(u))


def short_now_gib(reading, needed_gib: float, beside_gib: float = 0.0, keep_free_gib: float | None = None) -> float:
    """How much more memory has to be free for this machine to lend ``needed_gib``, ``beside_gib`` of it lent by its cards
    and other machines: also what its owner already lacks of what they keep, which ``lendable_now_gib`` calls nothing to lend."""
    keep = keep_free_default(reading.total_bytes) if keep_free_gib is None else keep_free_gib
    return needed_gib - beside_gib - reading.room(keep * GIB) / GIB


def sized(units: tuple[Unit, ...], share_gib: float, needs_gib: float | None = None) -> tuple[Unit, ...]:
    """``units`` as ``propose`` gives them, those lending the machine's own memory given ``share_gib`` together (what
    its owner lets go of now) in place of the quarter it guesses, each no more than the model ``needs_gib`` and what its
    requests fill: what is left stays free for the front, the meeting point and the owner, so a small machine is not
    short the moment they start. Where not all of that is there, the weights and one request come first. Never more than
    there is, by a rounding either: a unit lent that is held back from the start. A card's as it is."""
    mine = [u for u in units if shares_memory(u)]
    each = max(share_gib, 0.0) / len(mine) if mine else 0.0
    if needs_gib is None:
        each = down_to_a_tenth(each)
    else:
        most = math.ceil(needs_gib * 10) / 10 + FOR_REQUESTS_GIB
        least = math.ceil((needs_gib + ONE_REQUEST_GIB) * 10) / 10  # never under it
        beside_programs = down_to_a_tenth(each - OWN_PROGRAMS_GIB / len(mine)) if mine else 0.0
        each = min(down_to_a_tenth(each), max(least, min(most, beside_programs)))
    return tuple(dataclasses.replace(u, memory_gib=each, memory_worked_out=each) if shares_memory(u) else u for u in units)


@dataclasses.dataclass(frozen=True)
class Lent:
    """What a machine would lend of its own memory for another model."""
    units: tuple[Unit, ...]  # those lending the machine's own memory, each with its amount
    gib: float  # what they lend together
    least: float  # what they would have to lend together for the model to be placed
    raise_to: float | None  # that, where the amounts their owner set are what is too little


def lent_for(units, share_gib: float | None, needs_gib: float | None, others_gib: float = 0.0, set_to: float | None = None) -> Lent:
    """What ``units`` lend for a model that ``needs_gib``: an amount their owner set stays, neither raised nor lowered,
    and one Fjotur worked out is worked out again from ``share_gib`` (None: not known, so it stays too), never to less than
    the model takes, however little is free now: what is lent is the most there may be, and its host says when there is
    room for it. Written down as less, the model would not start once there was. ``others_gib``:
    what other machines and this one's cards lend beside it. ``set_to``: what the owner says they lend together from now on."""
    mine = tuple(u for u in units if shares_memory(u) and u.does == "model" and u.memory_gib is not None)
    if set_to is not None and mine:
        mine = tuple(dataclasses.replace(u, memory_gib=math.ceil(round(set_to / len(mine) * 100, 6)) / 100, memory_worked_out=None) for u in mine)
    fixed = sum(u.memory_gib for u in mine if u.owner_set)
    least = max(0.0, up_to_a_tenth(needs_gib + ONE_REQUEST_GIB - others_gib)) if needs_gib is not None else 0.0
    ours = tuple(u for u in mine if not u.owner_set)
    if share_gib is not None and ours:
        again = iter(sized(ours, max(share_gib - fixed, up_to_a_tenth((least - fixed) / len(ours)) * len(ours)), needs_gib))
        mine = tuple(u if u.owner_set else next(again) for u in mine)
    gib = round(sum(u.memory_gib for u in mine), 2)
    return Lent(mine, gib, least, least if fixed and least > gib else None)


def share_now_gib(reading, keep_free_gib: float | None, lend_at_most_gib: float | None) -> float | None:
    """What the units lending this machine's own memory may have together now: what is free, less what the owner keeps,
    no more than the most the owner lends."""
    share = lendable_now_gib(reading, (), keep_free_gib)
    return share if share is None or lend_at_most_gib is None else min(share, lend_at_most_gib)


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


def least_gib(model: catalog.Model, units, shelf: catalog.Shelf, total_bytes: int, *, starting: bool = True) -> float | None:
    """What a machine has to be able to lend now, its cards' memory with it, to go on serving ``model`` by itself and have
    it come back once stopped: ``starts_gib``, and the room its host asks for before it lets a model come back. That room is
    also what free memory may go down by itself: its host stops the model with less than its share free beside what the owner
    keeps, with nothing over. What is said to fit and what is advised are weighed by this, so that no model is put forward
    only to be stopped soon after. None where it cannot be told."""
    return _alone_gib(model, units, shelf, back_room_bytes(total_bytes) / GIB + (RUNNING_GIB if starting else 0.0))


def starts_gib(model: catalog.Model, units, shelf: catalog.Shelf, beside_gib: float = 0.0) -> float | None:
    """What a machine has to be able to lend now, its cards' memory with it, to serve ``model`` by itself: the least that
    must be lent, the weights and one request, and ``beside_gib`` for what else takes of the same memory (where its owner asks
    for a pool: ``setup.asked_beside_gib``). Only with less is that owner turned away; it is not enough to say that the model
    fits (``least_gib``): between the two its owner is told what is short, and may have the pool made. None where it cannot be told."""
    return _alone_gib(model, units, shelf, beside_gib)


def _alone_gib(model: catalog.Model, units, shelf: catalog.Shelf, beside_gib: float) -> float | None:
    """What has to be there for ``model`` by what its host looks for (``memory.looked_to_need``), with ``beside_gib`` more
    of the machine's own memory. None where it cannot be told."""
    needs = needs_gib(model, units, shelf)
    if needs is None:
        return None
    lent = math.ceil((needs + ONE_REQUEST_GIB) * 10) / 10
    cards = sum(u.memory_gib or 0 for u in units or () if not shares_memory(u))
    if cards >= lent:
        return lent
    runs = [w.file.size for w in wanted(model, units, shelf)[1]]
    whole = not (units and all(u.engine == "mlx" for u in units))  # the host knows the size of the whole-number files alone
    looked = looked_to_need(int((lent - cards) * GIB), sum(runs) if whole else None)
    return max(lent, cards + looked / GIB + beside_gib)  # it has to be placed as well: a large model takes more over what placement fills than all that


def runs_on(model: catalog.Model | None, units, shelf: catalog.Shelf, reading, lendable_gib: float | None) -> bool:
    """Whether a machine lending ``lendable_gib`` now goes on serving ``model`` by itself."""
    least = least_gib(model, units, shelf, reading.total_bytes) if model is not None and reading is not None else None
    return least is not None and lendable_gib is not None and least <= lendable_gib


# What stays its owner's at least, wherever it is Fjotur that says how much. Measured on a virtual Linux machine of 6 GB with
# no desktop, serving the 0.5B: as its owner's programs took more and more, the model stepped aside with 3.1 GiB still
# free, and nothing was swapped but a few KiB. A desktop, and a Mac, are not measured.
LEAST_KEPT_GIB = 2.0


def keep_to_fit_gib(reading, least: float | None, cards_gib: float = 0.0, keep_free_gib: float | None = None) -> float | None:
    """What the owner could keep instead of ``keep_free_gib`` (None: the default), half a GiB at a time, for this machine to
    lend the ``least`` a model needs now; None where it fits already, or keeping less would not do. Beside the model the
    ``least`` holds what Fjotur's own programs take and, on a small machine, 0.5 GiB for what is free to go up and down
    (``least_gib``): on one of 6 GB that differed by 0.2 from one time to the next, on a Mac with 8 by 0.5 within ten minutes."""
    if reading is None or least is None or least <= (lendable_now_gib(reading, (), keep_free_gib) or 0.0) + cards_gib:
        return None
    keep = math.floor((reading.available_bytes / GIB + cards_gib - least) * 2) / 2
    return keep if keep >= LEAST_KEPT_GIB and lendable_now_gib(reading, (), keep) + cards_gib >= least else None


# The least an owner is told they could keep, where they are to say it themselves (``LEAST_KEPT_GIB`` is for what Fjotur
# settles by itself). A virtual Mac of 8 GB with five pages open served the 0.5B at 1.5 for eight minutes and swapped nothing.
LEAST_ASKED_GIB = 1.5


@dataclasses.dataclass(frozen=True)
class Shortage:
    """What a machine lacks to run a model by itself now, and what its owner could do: the one answer the page and the
    commands give, before anything is downloaded."""
    available_gib: float  # free now, rounded down
    lacks_gib: float  # how much more has to be free beside what is kept now, rounded up: 0.1 at least
    keep_free_gib: float | None  # keeping this instead, it runs with what is free now; None: no less that may be asked would do
    effect: str | None  # what keeping that brings: "stops" (the model, when memory runs short) or "slow" (the owner's programs, too)
    closing_helps: bool  # closing programs may do: with all of its memory free the model starts beside what is kept now
    unfit: bool  # neither does: this machine is too small for it


def shortage(reading, takes_gib: float | None, cards_gib: float = 0.0, keep_free_gib: float | None = None,
             starts_gib: float | None = None) -> Shortage | None:
    """What is lacking for a model that ``takes_gib`` to run and to come back once stopped (``least_gib``), beside the
    ``keep_free_gib`` its owner keeps (None: the default); None where nothing is, or it cannot be told. What closing
    programs could free is all that is in use, the system's own part too, which is not known: so it only may help.
    ``starts_gib``: what it takes to start, where that is less: by it a pool is not made until programs are closed, and what
    is said here is not to be otherwise."""
    if reading is None or takes_gib is None or (short := short_now_gib(reading, takes_gib, cards_gib, keep_free_gib)) <= 0:
        return None
    kept = keep_free_default(reading.total_bytes) if keep_free_gib is None else keep_free_gib
    less = down_to_a_tenth(reading.available_bytes / GIB + cards_gib - takes_gib)
    # (a memory limit that is what is short is no roomier for keeping less)
    lower = less if LEAST_ASKED_GIB <= less < kept and short_now_gib(reading, takes_gib, cards_gib, less) <= 0.001 else None
    closing = short_now_gib(reading.all_free(), takes_gib if starts_gib is None else starts_gib, cards_gib, kept) <= 0
    return Shortage(available_gib=down_to_a_tenth(reading.room(0) / GIB), lacks_gib=max(0.1, up_to_a_tenth(short)), keep_free_gib=lower,
                    effect=None if lower is None else "stops" if lower >= LEAST_KEPT_GIB else "slow",
                    closing_helps=closing, unfit=lower is None and not closing)


def waits_for(reading, takes_gib: float, keep_free_gib: float | None = None) -> Shortage | None:
    """The same for a model that waits to start, ``takes_gib`` being just what it starts with. Nothing over is asked for
    to start it; what is said to be lacking, and an amount to keep that is advised, leave what one that is out comes back
    with (``back_room_bytes``), as where a pool is made. On a virtual Mac with 8 GB, keeping 1.7 with 2.95 free and 2.9 needed did not start it in five
    minutes; and free memory went down by 0.43 GiB within half a minute, on which with less over it is stopped again."""
    return None if reading is None else shortage(reading, takes_gib + back_room_bytes(reading.total_bytes) / GIB, 0.0, keep_free_gib, takes_gib)


def said_to_lack(found: Shortage | None, reading) -> Shortage:
    """What is said where a pool is not made for want of memory: what was found lacking to go on running, which is more
    than to start; and where the two were reckoned apart by a hair and nothing was, that a little more has to be free."""
    return found or Shortage(available_gib=down_to_a_tenth(reading.room(0) / GIB), lacks_gib=0.1, keep_free_gib=None, effect=None,
                             closing_helps=True, unfit=False)


def joining_gib(units, models, shelf: catalog.Shelf, total_bytes: int) -> float | None:
    """What has to be free, beside what its owner keeps, for a machine about to join to lend to the smallest of ``models``
    and go on: which of them its pool serves is known only once it is in, and its host then gives it what it takes
    (``memory.Lending.given``). None where it lends none of its own memory."""
    mine = tuple(u for u in units if shares_memory(u) and u.memory_gib)
    return min((n for m in models if (n := least_gib(m, mine, shelf, total_bytes)) is not None), default=None) if mine else None


def least_given_gib(model: catalog.Model, unit: Unit, shelf: catalog.Shelf) -> float | None:
    """The least a unit is to be given for ``model`` to be placed on it and to answer: its weights and one request."""
    needs = needs_gib(model, (unit,), shelf)
    return None if needs is None else up_to_a_tenth(needs + ONE_REQUEST_GIB)


def keep_at_first_gib(reading, models, units, shelf: catalog.Shelf) -> float | None:
    """What a machine keeps for its owner from the making of its pool, where they have not said: None, the default, but on a
    machine too small for the smallest of ``models`` beside that even with all its memory free, the most that leaves room for
    it now. Where programs hold too much for that too, the least there is: the model lacks what they hold then, and not
    another machine, and no pool is made before it is free (``_short_now``). A larger machine merely short just then keeps
    the default: programs open for an hour are not to leave its owner less for good."""
    least = [n for n in (least_gib(m, units, shelf, reading.total_bytes) for m in models) if n is not None] if reading and units else []
    cards = sum(u.memory_gib or 0 for u in units or () if not shares_memory(u))
    if not least:
        return None
    all_free = reading.all_free()
    if min(least) <= lendable_now_gib(all_free, ()) + cards:
        return None
    if (keep := keep_to_fit_gib(reading, min(least), cards)) is None and min(least) <= lendable_now_gib(all_free, (), LEAST_KEPT_GIB) + cards:
        return LEAST_KEPT_GIB
    return keep


SHOWN_FOR_S = 30.0  # how long what the page was told of the memory free stands for what its owner chose by


class NoPool:
    """What the page may read and do on a machine in no pool. Anything else it asks for is not there yet (409
    ``no_pool``): the page shows only the making of a pool then."""

    updating = None  # updating this machine from its page (``update_here.UpdateHere``), set by whoever starts it
    asks = batches = openai_batches = usage_to = command_batches = memory = None  # what a host with a pool may have

    def __init__(self, settings: pathlib.Path, *, machine: Callable[[], str], system: str, reach, meet_port: int,
                 models: Mapping[str, catalog.Model], shelf: catalog.Shelf, default_for: Callable[[float | None, Callable[[str], bool]], str], memory_now: Callable,
                 stock: Callable[[], dict], stocked: Callable[[], dict | None], make_pool: Callable,
                 port_free: Callable[[int], bool], restart: Callable[[str], None], clock: Callable[[], float],
                 start: Callable[[Callable[[], None]], None] = lambda work: threading.Thread(target=work, daemon=True).start()):
        self.path, self._machine, self._system, self._reach, self._meet_port = settings, machine, system, reach, meet_port
        self._models, self._shelf, self._default_for, self._memory_now = models, shelf, default_for, memory_now
        self._stock, self._stocked, self._make_pool, self._port_free = stock, stocked, make_pool, port_free
        self._restart, self._clock, self._start = restart, clock, start
        self._keep: float | None = None  # what is kept for the owner where they say nothing; None: the default
        self._keep_known = False  # whether that was worked out with what this machine lends known
        self._shown: tuple[float, object] | None = None  # the memory the page's last word on what fits was said by, and when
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
                "processes": {}, **(self.updating.status() if self.updating is not None else {})}

    def update(self, body: dict) -> dict:
        if self.updating is None:
            raise PageError("not_built", "this machine is not updated from its page: `fjotur upgrade`", 501)
        return self.updating.begin(body)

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
        stock = self._stocked()
        units = propose(stock) if stock is not None else None
        self._shown = (self._clock(), reading)
        # What the page shows is what a pool made from it keeps (``_make``), whatever is free by then.
        self._work_out_keep(reading, units)
        keep_default = (keep_free_default(total) if self._keep is None else self._keep) if total else None
        lendable = share_now_gib(reading, self._keep, None)
        cards = sum(u.memory_gib or 0 for u in units if not shares_memory(u)) if units is not None else None
        lends = lendable_now_gib(reading, units, self._keep)
        needed = {name: n for name, model in self._models.items() if model.instead is None and (n := self._needs(model, units)) is not None}
        default = self._default_for(lends, lambda name: runs_on(self._models.get(name), units, self._shelf, reading, lends))
        with self._lock:
            creating = dict(self._creating) if self._creating else None
        if creating:
            creating["step_for_s"] = seconds_since(creating["started_at"], self._clock)
            if stock is None and creating["error"] is None:  # the first time here, the engine is built to know what runs
                creating["doing"] = "building"
        return {
            "stage": "creating" if self._is_making(creating) else "no_pool",
            "machine": {"name": self._machine(), "system": self._system,
                        "memory_total_gib": round(total / GIB, 1) if total else None,
                        "available_gib": round(available / GIB, 1) if available is not None else None,
                        **({"unused": found} if (found := unused(stock or {})) else {})},
            "memory": {"keep_free_default_gib": round(keep_default, 1) if keep_default is not None else None,
                       "keep_free_gib": None, "lend_at_most_gib": None,
                       "lendable_now_gib": down_to_a_tenth(lendable) if lendable is not None else None,
                       "cards_gib": round(cards, 1) if cards is not None else None},
            "network": self.network(),
            "models": [self._model(name, model, None if lendable is None else lendable + (cards or 0), units, default,
                                   smallest=name == min(needed, key=needed.get, default=None))
                       for name, model in self._models.items() if model.instead is None],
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

    def _needs(self, model: catalog.Model, units) -> float | None:
        """Its weights as the units hold them, over what placement fills of a unit: an estimate, until the first start
        measures what each job adds; None when this catalog says nothing of them."""
        return needs_gib(model, units, self._shelf)

    def _model(self, name: str, model: catalog.Model, lendable: float | None, units, default: str, smallest: bool) -> dict:
        front, runs = self._wanted(model, units)
        wanted = front + runs
        # By the rule its host stops models by: an estimate, until the first start measures what each job adds.
        reading, cards = self._reading(), sum(u.memory_gib or 0 for u in units or () if not shares_memory(u))
        starts = starts_gib(model, units, self._shelf, asked_beside_gib(self._system))
        needs = least_gib(model, units, self._shelf, reading.total_bytes) if reading else starts
        fits = needs is not None and lendable is not None and needs <= lendable
        lacking = self._shortage(reading, model, units, cards, self._keep) if not fits else None
        if lacking is not None and lacking.unfit and not smallest:  # other machines are to lend the rest: no memory of this one's would do
            lacking = None
        return {"name": name, "short": short_name(name), "size_gib": round(sum(w.file.size for w in wanted) / GIB, 1),
                "needs_gib": up_to_a_tenth(needs) if needs is not None else None,
                "starts_gib": up_to_a_tenth(starts) if starts is not None else None,
                "keep_free_to_fit_gib": self._to_fit(reading, model, units, cards, self._keep) if reading and not fits else None,
                "fits_here": fits, "shortage": dataclasses.asdict(lacking) if lacking is not None else None,
                "downloaded": bool(wanted) and all(verified(w.into, w.file) for w in wanted),
                "default": name == default}

    def _to_fit(self, reading, model: catalog.Model, units, cards: float, keep: float | None) -> float | None:
        """What its owner could keep instead for ``model`` to go on running here."""
        return keep_to_fit_gib(reading, least_gib(model, units, self._shelf, reading.total_bytes), cards, keep)

    def _shortage(self, reading, model: catalog.Model, units, cards: float, keep: float | None) -> Shortage | None:
        if reading is None:
            return None
        return shortage(reading, least_gib(model, units, self._shelf, reading.total_bytes), cards, keep,
                        starts_gib(model, units, self._shelf, asked_beside_gib(self._system)))

    def _wanted(self, model: catalog.Model, units) -> tuple[list, list]:
        return wanted(model, units, self._shelf)

    # -- making a pool -------------------------------------------------------------------------------------------------

    def create_pool(self, body: dict) -> dict:
        name = body.get("model")
        if not isinstance(name, str) or not name:
            raise PageError("bad_request", "say which model the pool serves: {\"model\": \"...\"}")
        if name not in self._models:
            raise PageError("unknown_model", f"no model {name} in this version", 404, available=catalog.offered(self._models))
        if (instead := self._models[name].instead) is not None:
            raise PageError("retired", catalog.retired_words(name, instead), 409, instead=instead)
        given = {}
        for key in ("keep_free_gib", "lend_at_most_gib"):
            value = body.get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0):
                raise PageError("bad_request", f"{key} is GiB, 0 or above, or null")
            given[key] = None if value is None else float(value)
        anyway = body.get("anyway", False)
        if not isinstance(anyway, bool):
            raise PageError("bad_request", "anyway is true or false")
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
            if stock is not None and not anyway and (short := self._short_now(name, given, propose(stock), reading)):
                raise PageError("does_not_fit", f"{name} needs {short['shortage']['lacks_gib']:.1f} GiB more memory free on this machine now", 409, **short)
            self._creating = {"model": name, "step": "starting", "error": None, "started_at": int(self._clock())}
        self._start(lambda: self._make(name, given, anyway, looked_at=stock is not None))
        return {"stage": "creating"}

    def _work_out_keep(self, reading, units) -> None:
        self._keep, self._keep_known = keep_at_first_gib(reading, self._models.values(), units, self._shelf), units is not None

    def _short_now(self, name: str, given: dict, units, reading, *, to_start: bool = False) -> dict | None:
        """What is lacking now for a model this machine could hold by itself with its memory free: a pool made now would
        not serve it, or have it stopped at once or before long. With enough for it to start (``can_anyway``) its owner may
        have the pool made all the same. None where it fits, and where it never does: then other machines are to lend the
        rest. ``to_start``: only whether it could start is looked at."""
        if not self._keep_known:  # the page was read before it was known what this machine lends, or not at all
            self._work_out_keep(reading, units)
        needs = starts_gib(self._models[name], units, self._shelf, asked_beside_gib(self._system)) if reading else None
        if needs is None:
            return None
        keep = self._keep if given["keep_free_gib"] is None else given["keep_free_gib"]
        cards = sum(u.memory_gib or 0 for u in units if not shares_memory(u))
        all_free = reading.all_free()
        lends, could = (share_now_gib(r, keep, given["lend_at_most_gib"]) + cards for r in (reading, all_free))
        starts = needs <= lends
        # What the page said a moment ago to fit is not asked about for a little less by now: what it takes to go on holds
        # that much over for the ups and downs. (The most its owner lends is no memory that is lacking: weighed without it.)
        shown = [self._shown[1]] if self._shown and self._shown[1] and 0 <= self._clock() - self._shown[0] < SHOWN_FOR_S else []
        least = least_gib(self._models[name], units, self._shelf, reading.total_bytes)
        goes_on = any(least <= share_now_gib(r, keep, None) + cards for r in (reading, *shown))
        if (starts and (to_start or goes_on)) or needs > could:
            return None
        lacking = said_to_lack(self._shortage(reading, self._models[name], units, cards, keep), reading)
        return {"shortage": dataclasses.asdict(lacking), "can_anyway": starts,
                "short_gib": 0.0 if starts else max(0.1, up_to_a_tenth(short_now_gib(reading, needs, cards, keep))),
                "needs_gib": up_to_a_tenth(least_gib(self._models[name], units, self._shelf, reading.total_bytes)),  # as the page says it
                "keep_free_to_fit_gib": self._to_fit(reading, self._models[name], units, cards, keep)}

    def _make(self, name: str, given: dict, anyway: bool, looked_at: bool) -> None:
        """``anyway``: its owner has chosen to have it made though memory is short, and is not asked again. ``looked_at``:
        whether there was room for it to go on was looked at as it was asked for; only what it takes to start is, then."""
        try:
            self._reach.open(self._meet_port)
        except RuntimeError as e:  # Windows: its firewall lets the others in only once someone with the rights says so
            return self._failed("firewall", str(e))
        try:
            units = propose(self._stock())
            if not units:
                return self._failed("nothing_to_lend", "this machine has nothing the pool's engines can use (`fjotur lend` says why)")
            reading = self._reading()  # (one for all of it: a little gone between two would be written down as too little for good)
            if not anyway and (short := self._short_now(name, given, units, reading, to_start=looked_at)):  # looked at again: what it lends was not known yet, or less is free by now
                return self._failed("does_not_fit", f"{name} needs {short['shortage']['lacks_gib']:.1f} GiB more memory free on this machine now", **short)
            worked_out = self._keep if given["keep_free_gib"] is None else None
            if worked_out is not None:
                given = {**given, "keep_free_gib": worked_out}
            needs, share = self._needs(self._models[name], units), share_now_gib(reading, given["keep_free_gib"], given["lend_at_most_gib"]) or 0.0
            if anyway and needs is not None and given["lend_at_most_gib"] is None and (
                    starts_gib(self._models[name], units, self._shelf, asked_beside_gib(self._system))
                    <= (share_now_gib(reading.all_free(), given["keep_free_gib"], None) if reading else 0.0) + sum(u.memory_gib or 0 for u in units if not shares_memory(u))):
                # Never less than the model takes where only what is free now is short, as less may be by now than when its
                # owner chose: written down as less, it would not start once there was room. Its host says when there is.
                share = max(share, up_to_a_tenth(needs + ONE_REQUEST_GIB) - sum(u.memory_gib or 0 for u in units if not shares_memory(u)))
            units = sized(units, share, needs)
            # Said before the settings are there: the host starts again as soon as they are, and goes on from this.
            begin(self.path.parent, name, self._creating["started_at"])
            self._make_pool(self.path, machine=self._machine(), model=self._models[name], address=self._reach.address(),
                            network=getattr(self._reach, "setting", "home network"), units=units, keep_worked_out=worked_out is not None, **given)
        except Exception as e:  # noqa: BLE001 - said on the page, where its owner can try again
            if not self.path.exists():
                done(self.path.parent)
            return self._failed("failed", f"{type(e).__name__}: {e}")
        self._restart("a pool was made here: this machine is its driver now")

    def _failed(self, code: str, error: str, **more) -> None:
        with self._lock:
            self._creating = {**(self._creating or {}), "error": {"code": code, "error": error, **more}}
