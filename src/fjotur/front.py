"""One program that makes a pool of devices answer requests.

    FJOTUR_SECRET=... FJOTUR_KEY=... python -m fjotur.front \\
        --model REPO --layers N --device NAME [--device NAME ...]

It opens a meeting point that devices connect to (``serve --join``), waits
for the devices named, surveys each on the model, lets placement lay the
model out over them, opens the queue, and takes requests over HTTP in the
chat completions format (``entry_http``). Nothing here decides anything:
this is the place where the parts that do are put together.

Everything it listens on is a loopback address unless told otherwise. The
secret is what the devices hold; the key is what a caller of the HTTP
interface sends. Both come from the environment and neither has a default.

It prints ``MEETING <port>`` when devices can come, and ``READY <port>``
with what placement decided when requests can be sent. It stops when its
standard input closes.

Devices that came to the meeting point hand work to each other through it,
so a model that none of them holds can be cut between them. With
``--whole-only`` the model is laid whole on one of them or not at all.

Every few seconds it looks which of the named devices are there. When one
has gone or come back, the model is laid out again over those that are
there, and it says so (``LEFT``, ``CAME``, ``PLACED``, ``CANNOT SERVE``, ``PUT OFF``).
Requests under way on a device that went fail; later ones get the new
layout.

With ``--guesser`` a smaller model writes ahead for batch requests (a
request that carries ``"kind": "batch"``) from a device that has room for it
beside whatever else it holds, and is never waited for. A device must allow
that model's weights to be asked to hold it. What a pass of the main line
costs with guesses to check is measured once for each layout, right after
it is laid out (requests wait those few seconds); a guesser is laid out
again like everything else when devices go and come.

With ``--anyone`` every device that comes with the secret is taken, named
on the command line or not, and requests are refused until one that can
serve has come. A name belongs to one device process at a time; another
that says the same name is refused, and a device that comes back as a new
process is surveyed anew.

A request whose line is lost while it is being answered goes on over the
next layout: the devices are looked at at once, and the text so far is read
again there (``--carry-wait``).

With ``--also`` it serves several models over the same devices. Each is
laid out as if it were alone, in the order given, on what the ones before
it left; none takes room back from another, and a device on one model's
main line is not made a helper or a guesser for another. The guesser, if
any, is for the first model.

With ``--check-share`` a share of the answers is read again by another
device that holds the model, after they have been given out; where that
device would have chosen otherwise is said (``CHECKED``). It says that two
devices differ, not which is wrong, and nothing is done about it here but
this: with ``--check-trust-after``, how often a device is checked follows
its record (``checks.py``).

Where no other device can hold the guesser, it is tried beside the main line,
taking turns: measured there once, and used only if it was found to pay.

What it does not do yet: guess for interactive requests; remember a conversation that was written with guesses.
"""

from __future__ import annotations

import argparse
import faulthandler
import ipaddress
import math
import queue
import random
import re
import os
import pathlib
import secrets
import signal
import ssl
import statistics
import sys
import threading
import time
import traceback
import weakref
from collections import deque
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from itertools import count

from . import snapshot
from .app import versions
from .agent import AgentError
from .engine import EngineError
from .assemble import Assembled, NotAssembled, open_queue, plan_from, update_helpers, whole_from
from .warmth import IDLE_AFTER_S, WARM, WARMING, Warmth
from .capability import Capabilities, Source, model_key
from .contract import ChunkRef, Sampling, Slot
from .coordinate import DraftingLine, whole_model_only
from .dispatch import Dispatch, GuessCosts, HelpTheWaiting
from .jobs import NOT_STARTED, Busy, JobQueue, LineLost, NoRoomHere, NotServed, Reading, TooLongNow, Yielded
from .measure import SHALLOWER_PROBES, TRUSTED_PROBE_LAYERS, measure_sharing, shallower_than, survey, time_checking, time_drafting, time_guessing
from .pace import STRETCH_S, LineWatch, Slowdowns, busy_otherwise, scaled
from .place import KeepShare, Link, NoPlacement, Request, Stage, WithinBudget, line_of
from .place import _needs as needs
from .share import Book
from .tolerance import Within, why_not
from .tool_answers import MEASURED
from .engine import NoRoom
from .only_the_owners import write_text
from .request_log import RequestLog
from .transport import TransportError
from .checks import CheckRate, Earned
from .verify import Checked, recheck

SECRET_VARIABLE = "FJOTUR_SECRET"
KEY_VARIABLE = "FJOTUR_KEY"


# Two devices that hand work to each other on one machine, over the loopback: given, not measured (a round trip
# there is a fraction of a millisecond, and a copy of a hidden state far faster than any network's).
LOCAL = Link(gbps=10.0, round_trip_ms=0.2)
# Positions a pass when a long prompt is read in pieces: a whole number of a card's passes (256 positions at most),
# and enough that the extra trips along the line cost little (8 for a 4,000-token prompt).
READ_IN = 512
# A layout is weighed by one typical request: a new prompt of half the context the pool is laid out for, read
# ``READ_IN`` a pass, and an answer of this many tokens (as most coding tools ask). Half the context: what a pool laid
# out for long prompts is there for, short of filling it. A short context weighs mostly writing, a long one reading.
WEIGHED_WRITTEN = 500


def batches_at(port: int, key: bytes):
    """The OpenAI batch API's requests, handed to the host on this machine that keeps the batches, with the entry's key
    (which it checks). While the host cannot be reached, said as the entry's own 503."""
    import http.client
    import json

    def forward(method: str, path: str, content_type: str, body: bytes) -> tuple[int, str, bytes]:
        link = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
        try:
            link.request(method, path, body or None, {"Authorization": "Bearer " + key.decode(), "Content-Type": content_type,
                                                       "Host": f"127.0.0.1:{port}"})
            answer = link.getresponse()
            return answer.status, answer.getheader("Content-Type", "application/json"), answer.read()
        except OSError:
            said = {"error": {"message": "the host that keeps batches cannot be reached now", "type": "server_error"}}
            return 503, "application/json", json.dumps(said).encode()
        finally:
            link.close()

    return forward


def link_between(a: str, b: str, trips: Mapping[str, float], gbps: float, direct: Callable[[str], Collection[str]], when: str):
    """The route between two devices, and where its figures come from. Through the meeting point a hand-off
    costs both devices' trips to it; two that each say they reach the other directly (units of one machine,
    wired by their host) hand off over the loopback."""
    if b in direct(a) and a in direct(b):
        return LOCAL, Source(when, given=True)
    return Link(gbps, trips[a] + trips[b]), Source(when, given=True)


def budget_outgrew(curve, rule) -> bool:
    """A curve whose measuring the per-token budget ended, kept from when the budget was smaller: what it does not
    show could now be seated, so it is measured again."""
    return curve.cut_at_ms is not None and isinstance(rule, WithinBudget) and rule.ms_per_token > curve.cut_at_ms


BUSY_AFTER_S = 120.0  # what an interactive caller is let wait for a seat before it is told to come back (``Busy``)
# The contexts a model is weighed at for its owner to choose from (``Pool.try_contexts``): 8K to 128K. And those a
# model asked to be served for more than its devices hold is served for instead: the longest below what was asked.
SEATS_TRIED = (1, 2, 3, 4)  # how many requests at once an owner may choose from the page
CONTEXTS_TRIED = (8192, 16384, 32768, 65536, 131072)
HOURS_NOTICE_S = 600.0  # a device lent in its hours that closes within this takes no new request that would need it
# Answered conversations a pool keeps when it is not told how many: as many as fit beside the layout, up to these.
KEEP_MOST = 4
# Beginnings new conversations have in common kept besides, where conversations are kept on a line whose jobs cannot be
# taken back any number of tokens (``JobQueue``'s ``keep_common``): two, as the tools that open most conversations here
# each begin their own way (Claude Code's 1,116 tokens, Codex's 1,579); with one, each takes the other's place.
KEEP_COMMON = 2
# With one seat, layers are moved among the same devices to keep one conversation where that costs less than this: each
# token written, and the first reading of a prompt that fills half the context, against the layout that keeps none.
# (Reading that prompt again is what every later turn is spared, so a reading 15% slower is made up for by the first.)
MOVED_WRITING_MOST, MOVED_READING_MOST = 1.10, 1.15
# How many requests a line over several computers gains from at once is not measured, so it takes one. Where one device
# alone takes several, the model stays on it unless the line answers a request alone (the one layouts are weighed by) in
# less than this share of the time. The share is chosen, not measured. Measured once, with many requests at once: two
# computers together took longer than one of them alone, and requests were turned away.
LINE_WORTH_ONE_AT_ONCE = 2 / 3
KEEP_REFUSALS = 3  # layouts with something kept that devices refused one after another, before none is kept


def not_served_briefly(error: Exception | None, context: int | None) -> str:
    """Why nothing serves a model, for whoever asks with a key: the kind of cause in a sentence, with how much
    memory is short or how long the context is where that is the matter, and no machine's name nor what any one
    of them holds. ``error``: what failed the layout (None: no device is here); "" where it is of no such kind."""
    if error is None:
        return "no device is in the pool"
    positions = getattr(error, "file_positions", None)
    if positions is not None:
        return f"the context set, {context} positions, is longer than the model's file reads, {positions}"
    if isinstance(error, NoPlacement):
        missing = getattr(error, "missing", None) or {}
        short = [*(missing.get("lend_more") or {}).values(), *([missing["another_machine"]] if missing.get("another_machine") else [])]
        return "the pool's devices do not have the memory for it" + (f": about {min(short) / 2**30:.1f} GiB short" if short else "")
    return ""


def aside_briefly(held: Mapping[str, Mapping]) -> str:
    """Why nothing serves a model where machines of the pool hold their devices back for want of memory, for whoever asks
    with a key: that they do and when the first of them looks again, and no machine's name nor how much any lacks.
    ``held``: as ``Pool.held_machines`` says; "" where none is held for that. What a machine says of itself is another
    program's word: anything but a number of seconds is taken as not said."""
    out = [found for found in held.values() if isinstance(found, Mapping) and found.get("for") == "memory"]
    if not out:
        return ""
    if all(found.get("not_started") is True for found in out):
        return NOT_STARTED
    # One whose time out is over waits for memory alone, however long that takes: no time is said for it.
    lacking = [found for found in out if found.get("back_after_s") == 0 and (found.get("lacks_gib") or found.get("short"))]
    if len(lacking) == len(out):
        return ("it was stopped to leave its machine's owner enough memory, and there is not enough free yet: closing programs "
                "there lets it come back")
    waits = [s for found in out if found not in lacking and isinstance(s := found.get("back_after_s"), (int, float)) and not isinstance(s, bool) and 0 <= s <= 86400]
    soonest = f"about {max(1, math.ceil(min(waits) / 60))} min" if waits else "a while"
    return ("it was stopped to leave its machine's owner enough memory; closing programs there lets it come back, and it is "
            f"tried again in {soonest}")


class Pool:
    """The devices that serve one model, and the queue over them as it now
    stands. When a device goes away or another comes, the model is laid out
    again over those that are there and a new queue takes the place of the
    old one; whoever submits always gets the one that stands.

    A device is surveyed once, when it first comes; if it leaves and comes
    back, what was measured then is used again. Jobs under way when the
    layout changes go on with the old queue: on devices that are still there
    they finish, on one that has gone they fail and say so. Nothing is
    carried over from the old layout to the new.

    Without ``peers`` the devices are not taken to reach each other, and the
    model is laid whole on one of them. With it, the way from one device to
    another is taken to lead through here (as it does for devices that came
    to a meeting point), so its round trip is the sum of theirs to here:
    nothing here can measure it directly. ``coordinator`` is the device
    requests are driven from, or a name that is none of them when it is
    this program.

    A job whose line is lost goes on over the next layout (``Carried``), for
    up to ``most_carries`` losses and ``carry_wait`` seconds without a
    layout; with ``carry_wait`` 0 it fails as the queue fails it.

    ``guesser`` is a smaller model's weights and its number of layers. Every
    device that will load it is surveyed on it too, and the layout may put
    it on one of them to write ahead for batch jobs. What a pass of the main
    line costs with guesses is measured the first time a layout stands, and
    kept for when that layout stands again."""

    def __init__(
        self,
        weights: str,
        layers: int,
        prompts: Sequence[Sequence[int]],
        *,
        coordinator: str,
        rule: Dispatch,
        when: Callable[[], str],
        probe: int | None = None,
        compute_dtype: str = "",
        peers: bool = False,
        link_gbps: float = 1.0,
        keep: int | None = 0,
        keep_common: int = KEEP_COMMON,
        read_in: int = 0,
        guesser: tuple[str, int] | None = None,
        carry_wait: float = 60.0,
        busy_after: float = BUSY_AFTER_S,
        most_carries: int = 3,
        alone_wait: float = 10.0,
        check_share: float = 0.0,
        check_draw: Callable[[], float] = random.random,
        check_rate: CheckRate | None = None,
        check_order: Callable[[list[str]], list[str]] = lambda names: random.sample(names, len(names)),
        book: Book | None = None,
        clock=time.perf_counter,
        direct: Callable[[str], Collection[str]] = lambda name: (),
        idle_after: float | None = None,
        capabilities: Capabilities | None = None,
        slowdowns: Slowdowns | None = None,
        **placement,
    ) -> None:
        """``idle_after``: seconds after the last request when the devices let the model go, to load it again at the
        next request (``warmth``); None: the model stays loaded for as long as it is laid out."""
        self._weights, self._layers, self._prompts = weights, layers, prompts
        # The model as every device is to hold it: computed in ``compute_dtype`` ("": the engine's own) and timed,
        # sized and laid out under that name, since the same weights computed otherwise are another model to time.
        self._ref, self._compute_dtype = ChunkRef(weights, compute_dtype=compute_dtype), compute_dtype
        self.warmth = None if idle_after is None else Warmth(idle_after, say=lambda line: print(line, flush=True), name=weights)
        self.load_waits: dict[str, float] = {}  # job -> seconds it waited for the model to load, until it is said
        self._coordinator, self._rule, self._when, self._clock = coordinator, rule, when, clock
        self._probe, self._peers, self._link_gbps, self._placement = probe, peers, link_gbps, placement
        # Answered conversations kept, so that the next turn does not read again what came before. None: as many as
        # fit, up to ``KEEP_MOST``, never at the cost of the layout (``_keep_for``); what was chosen is ``_keep``.
        self._asked_keep, self._keep = keep, keep or 0  # (what was asked for stands, whatever a device that was here allowed)
        # Beginnings new conversations share, kept besides (``_common``): as many as were asked for, or none where
        # only without them a conversation is kept with the model laid out as it is (``_keep_for``).
        self._asked_common = self._keep_common = keep_common
        # Layouts with something kept that a device refused, and why, while the same devices are here and the context is
        # the same (``_step_down``): not tried again, or a device whose memory comes and goes had the model loaded over and over.
        self._keep_refused: dict[tuple, str] = {}
        self._keep_refused_for: tuple | None = None
        self.seat_choices: dict[int, dict] = {}  # by how many requests at once: whether that fits, and what is kept (``_try_seats``)
        self._to_weigh: list[tuple[str, int]] = []  # contexts and numbers of requests at once still to be weighed for the layout that stands
        self._tried_with: tuple | None = None
        self._weighed_in = 0.0
        self.context_for_kept = False  # served shorter than asked for the conversations it was told to keep (``_shorter_for_kept``)
        self.kept_why: str | None = None  # why fewer than ``KEEP_MOST`` are kept, where they are chosen
        self._opened_keep, self._opened_common = self._keep, 0  # what the queue that stands was opened with
        self._read_in = read_in  # positions a pass for a long prompt, where every device of the line reads in pieces exactly
        self._lay_out_again_at = 0.0  # when a model not served though devices are here is laid out again (``_look``)
        self._held_last: dict[str, tuple[int, int, int | None]] = {}  # what ``holding`` found last, said again while warming
        self.sharing: dict[str, str] = {}  # device -> why it was not measured sharing passes (it is served one job at a time)
        self.probed: dict[str, str] = {}  # device -> how it was timed, where not half the model deep (it would not load that)
        self._direct = direct  # name -> the devices it says it hands work to without the meeting point
        self._guesser, self._passes, self.without_guesser = guesser, {}, {}
        self._drafting: dict = {}  # the main line's stages -> what a pass costs over k guesses there, and a draft
        self.only_guesser: dict[str, str] = {}  # device that holds the guesser and not the model -> why not the model
        self._measure_later = False  # a measurement on the main line was put off because the line had work
        self._no_gain: dict = {}  # (device, model, guesser) measured beside each other and found not to pay -> the costs
        self._carry_wait, self._most_carries = carry_wait, most_carries
        self._busy_after = busy_after  # an interactive job reckoned to wait longer than this for a seat is refused (``Busy``)
        self._alone_wait = alone_wait  # with no device of this model here at all, an answer that lost its line ends this soon
        self.held_machines = None  # () -> {machine: why it is held}, from the hosts' reports: said when an answer ends so
        self._check_share, self._check_draw = check_share, check_draw
        self._check_rate = check_rate  # who wrote an answer -> its odds of being checked; without one, ``check_share`` of every answer
        self._check_order = check_order  # the order the devices that could check are asked in: by chance, so that no writer knows its checker
        self._to_check: queue.Queue = queue.Queue(maxsize=8)  # answers waiting to be checked; more than that are let go
        self._checking: threading.Thread | None = None
        self.checked: dict[str, int] = {}  # verdict -> how many answers
        self.unchecked: dict[str, int] = {}  # why an answer drawn for checking was not checked -> how many
        self.on_checked: Callable[[str, Sequence[str], str, Checked], object] | None = None  # job, who wrote it, who checked, what it found
        self._book = book  # with several models over the same devices: who holds which rows of them (``share``)
        self._unsettled = False  # newcomers were taken in and the model has not been laid out again yet
        self.looking_now: Callable[[], bool] = lambda: self._looking.locked()
        self.on_loss: Callable[[], object] | None = None  # called by a job that lost its line, to have the devices looked at now
        self.on_failed: Callable[[str, BaseException], object] | None = None  # told of every job that ended in an error, and which
        self.on_carried: Callable[[str, int, float, str], object] | None = None  # told of every job that went on over another line
        self._looking = threading.Lock()  # one look at a time: the watcher's and a job's that lost its line
        self._seen_to = threading.Event()  # not set: a look is seeing to the devices that have gone, and the layout without them does not stand yet
        self._seen_to.set()
        self.departures_seen_to: Callable[[float], object] = self._seen_to.wait  # waits (so many seconds at most) until it is set
        self.no_seat: dict[str, str] = {}  # helper -> why it could not be given a slot for checking
        self._told: dict[str, dict] = {}  # device that runs whole models only -> what it says of this one (``told_of``)
        self.curves_said: dict[str, str] = {}  # device -> its curve as just measured, to be said with its coming
        self._ids: dict[str, str] = {}  # name -> the process that was surveyed under it
        self._refused: dict[tuple[str, str], str] = {}  # (name, process) that could not be taken -> why
        self._refused_beside: dict[tuple[str, str], frozenset[str]] = {}  # … -> the devices here it could not be taken beside, where that was why
        self._again_at: dict[tuple[str, str], float] = {}  # those of them that could not be reached: when to try once more
        # What was measured of the devices: given (pools that share devices share it; a front started again reads it
        # back from where it was kept), or begun empty.
        self._cap, self._trips = (capabilities if capabilities is not None else Capabilities()), {}
        # Devices found slower than they were measured (``pace``): shared, like what was measured, by pools over the same
        # devices. The line is watched while it writes; ``_made_with`` is what was counted when the layout was made.
        self.slowdowns = slowdowns if slowdowns is not None else Slowdowns()
        self._watch: LineWatch | None = None
        self._read_from: dict[str, int] = {}  # device -> the first of its settlements not read yet, for the watch
        self._recent: dict[str, deque] = {}  # device -> its settlements read lately, whoever's they were
        self._pace_at = 0.0  # when the line's pace is next looked at
        self._quiet_until = 0.0  # after the model was moved for a slow device, none is acted on until then
        self.say_pace = False  # say each stretch of the line's pace as it ends (``pace_said``): for measuring
        # What this pool has served since the front started, for the host's usage statistics: tokens given out, answers
        # that went on over another layout, and answers that failed, by the kind of error. Counts only, nothing asked.
        self.served: dict = {"tokens": 0, "carried": 0, "failed": {}}
        # Answers given out whole since the front started, by the devices of the line that wrote them (joined by
        # commas), with how fast the first of them was written: for the pool's record (``record``).
        self.wrote: dict[str, dict] = {}
        # What each device did since the front started: the layers it holds times the tokens that went through them, read
        # and written, for the pool's record (``Carried._tally``).
        self.did: dict[str, int] = {}
        self.on_working: Callable[[], object] | None = None  # told when a request comes or ends: the pool's view says it soon
        self.others_work: Callable[[], bool] | None = None  # whether another model's pool has a job on these devices; None: no other pool
        # While a device that came is measured and the model is not served yet (the first start of a pool: minutes on a
        # slow processor), what is measured and since when; the pool's view says it at once (``on_measuring``).
        self.measuring: dict | None = None
        self.on_measuring: Callable[[], object] | None = None
        self.on_searched: Callable[[], object] | None = None  # called after each search for a layout, on the thread that made it
        self._counting = threading.Lock()
        self._paced: int | None = None  # the stretch said last
        self._made_with: dict[str, float] = {}
        self._said_predicted: str | None = None  # the last PREDICTED line printed
        self._read_not_timed_said: dict[str, str] = {}  # by device, the reason READ NOT TIMED was last printed with
        self._agents: dict[str, object] = {}
        self._lock = threading.RLock()
        self._serving_agents: dict[str, object] = {}
        self.skipped = ""  # what the last layout did not weigh, if anything
        self.made: Assembled | None = None
        self.queue: JobQueue | None = None
        self.why_not = "no device has come yet"
        self.why_not_briefly = not_served_briefly(None, None)  # the same for whoever asks with a key (``NotServed.brief``)
        self.missing: dict | None = None  # with why_not, where placement worked out what would make it fit
        self._tried_for: tuple | None = None  # the devices and layout the contexts were last weighed for (``try_contexts``)
        self._stands: dict[tuple, bool] = {}  # devices, layout and the devices left out -> whether it stands without them
        self._tried: dict[int, dict] = {}
        # The context asked for (``--context-of``, or the owner's change): served where the devices here hold it, else
        # the longest of those tried below it that they do (``_served_below``), until they hold it again (a machine lent
        # only in its hours closed, or one went away). ``on_context``: told when what a request may fill changes (``offered``).
        self.asked_context = self.context
        # How many requests at once its owner asked for; None: as many as its devices were measured to gain from. Where they
        # do not hold the context asked for so many, it is served for fewer, and for as many again once they do: one who
        # waits a turn is answered, and a request too long for a shorter context is not.
        self.asked_seats: int | None = placement.get("main_seats")
        self._fits_for: tuple | None = None
        self._fitting, self._fitting_seats = self.asked_context, self.asked_seats
        self._none_held: tuple[int, Exception] | None = None  # where no context is held: the shortest, and why not that
        self.on_context: Callable[[], object] | None = None
        # Devices lent in their hours (``follow_hours``): those left out of the layout as their hours end, the context
        # a request may fill while some close soon and when they open again, and when the asked context comes back.
        self.leaving: frozenset[str] = frozenset()
        self.put_off = ""  # why the layout over the devices that are here now is not made yet; empty: it stands
        self._put_off_at: float | None = None  # since when
        self._forms: weakref.WeakSet[Carried] = weakref.WeakSet()  # answers whose calls are kept to their grammar
        self._forms_lock = threading.Lock()
        self._now = False
        self.notice: tuple[int, float] | None = None
        self.back_at: float | None = None
        self._seen: set[str] = set()  # every device that was ever here: a closed one is waited for
        self._short_for: dict[tuple, int] = {}  # the devices that stay as some close -> the context they hold

    def offered(self) -> tuple[int, tuple[int, float] | None]:
        """What a new request may fill now, and where more comes back later: how many positions and from when. Less
        than the layout's own while a device that holds part of it closes soon, so nothing new needs it at its close."""
        tokens, back = self.context, self.back_at
        if self.notice is not None:
            tokens, back = min(tokens, self.notice[0]), self.notice[1]
        return tokens, ((self.asked_context, back) if back is not None and tokens < self.asked_context else None)

    @property
    def whole_again_at(self) -> float | None:
        """When all that was asked for is served again, the context and how many requests at once, where a device that is lent
        only in its hours is why it is not now; None where nothing is missing, or where it is not known."""
        back = self.offered()[1]
        if back is not None:
            return back[1]
        fewer = self.made is not None and self.asked_seats is not None and self.made.serving.main_seats < self.asked_seats
        return self.back_at if fewer else None

    def _fit(self, agents: dict, tokens: int, seats: int | None = None) -> int | None:
        """How many requests at once ``agents`` would hold the model for, at ``tokens`` positions a request: as many as were
        asked for, or the most below that (None: as many as is measured); ``seats``: exactly so many. Raises where the
        model would not be laid out on them for any. Weighed as a layout is (``_weigh``, with no guesser), nothing loaded."""
        if not agents:
            raise NotAssembled("no device is here")
        busy = {} if self._book is None else {"no_help": self._book.lines_of_others(self._weights)}
        measured = scaled(self._cap, self.slowdowns.factors(self._clock()))
        asked, why = self.asked_seats if seats is None else seats, None
        fewer = () if asked is None or seats is not None else (n for n in {asked // 2, *SEATS_TRIED} if 0 < n < asked)
        for n in (asked, *sorted(fewer, reverse=True)):
            placement = {**self._placement, "context_tokens": tokens, **({"main_seats": n} if n is not None else {})}
            try:
                # What a pool that chooses it would keep is never in the way of a layout: weighed with none.
                made = self._weigh(measured, agents, None, busy, placement, keep=self._asked_keep or 0,
                                   common=self._asked_common if self._asked_keep else 0)
                if seats is not None and made.serving.main_seats != seats:
                    raise NotAssembled(f"{made.serving.main_seats} at once is the most these devices take")
                return n
            except (NotAssembled, NoPlacement) as error:
                why = error
        raise why

    def _served_below(self) -> list[int]:
        """The contexts tried where the asked one is not held, longest first."""
        # (None shorter than the shortest of those: a model served for less stays so once its devices hold more, until
        # one comes or goes, and devices that hold less than that for a moment are better tried again than served so.)
        return sorted({tokens for tokens in CONTEXTS_TRIED if tokens < self.asked_context}, reverse=True)

    def _longest_held(self, agents: dict) -> tuple[int | None, int | None, Exception | None]:
        """The asked context where ``agents`` would hold it, else the longest of those tried below it that they would
        (``_served_below``), and for how many requests at once (``_fit``: fewer come before shorter). Where they would hold
        none: None, and why not the shortest of them."""
        why = None
        for tokens in [self.asked_context, *self._served_below()]:
            try:
                return tokens, self._fit(agents, tokens), None
            except (NotAssembled, NoPlacement) as error:
                why = error
        return None, None, why

    def longest_fitting(self, agents: dict) -> int:
        """The asked context where ``agents`` would hold it, else the longest of those tried below it that they would
        (``_served_below``); the asked one where none would (the layout then says why not)."""
        held, _, _ = self._longest_held(agents)
        return self.asked_context if held is None else held

    def _laid_out_for(self, agents: dict) -> None:
        """Set the context the layout is made for: weighed again only once the devices or the asked context changed,
        where a context was found that they hold. Where none was (or it could not be weighed: a device not measured
        yet), the asked one, and it is weighed again the next time: what stood in the way may have passed, and a
        pool that remembered "none" for its devices stayed without a layout for as long as they were here.

        Where none was found, why not the shortest is kept (``_none_held``): the layout fails for the asked context,
        and said of that alone it reads as if a shorter one would do, with far more named as what would make it fit
        than what would serve the model at all."""
        key = (tuple(sorted(agents)), self.asked_context, self.asked_seats)
        if key != self._fits_for:
            self._fitting, self._fitting_seats, self._fits_for, self._none_held = self.asked_context, self.asked_seats, None, None
            try:
                held, seats, why = self._longest_held(agents)
            except Exception:  # noqa: BLE001 - not weighed: the asked one, and the layout says why not
                held, seats, why = None, None, None
            if held is not None:
                self._fitting, self._fitting_seats, self._fits_for = held, seats, key
            elif isinstance(why, NoPlacement) and self._served_below():  # it does not fit; not: it could not be weighed
                self._none_held = (self._served_below()[-1], why)
        self._placement["context_tokens"] = self._fitting
        if self._fitting_seats is not None:
            self._placement["main_seats"] = self._fitting_seats

    def follow_hours(self, units: Mapping[str, dict], longest_open: int, now: float) -> list[str]:
        """Follow the devices lent only in their hours, as their hosts say (``host.hours``: ``open``, ``closes_at``,
        ``opens_at`` of each unit, by device): from ``HOURS_NOTICE_S`` before one of this model's devices closes, a
        new request may fill only what the rest would hold (``offered``); at its close, once no request open may
        need more (``longest_open``), the model is laid out without it, and its host then holds it. While one is
        closed, a request too long is told when the asked context comes back. What happened, to say."""
        told = []
        with self._lock:
            here = set(self._agents)
            closing = {name: unit for name, unit in units.items() if name in here and unit.get("open")
                       and unit.get("closes_at") is not None and unit["closes_at"] - now <= HOURS_NOTICE_S}
            closed = {name: unit for name, unit in units.items() if name in self._seen and unit.get("open") is False}
            # Left out until its host says it is open again: gone, or held, it stays out of the layout meanwhile.
            leaving = frozenset(name for name in self.leaving if name in closing or units.get(name, {}).get("open") is not True)
            notice = None
            if closing:
                rest = {name: agent for name, agent in self._agents.items() if name not in closing and name not in leaving}
                key = (tuple(sorted(rest)), self.asked_context, self.asked_seats)
                if key not in self._short_for:  # weighed once for these devices, not at every look of the notice
                    try:
                        self._short_for = {key: self.longest_fitting(rest) if rest else 0}
                    except Exception:  # noqa: BLE001 - not weighed: nothing is held back for it
                        self._short_for = {key: self.asked_context}
                short = self._short_for[key]
                opens = [unit["opens_at"] for unit in closing.values() if unit.get("opens_at")]
                if short < self.asked_context:
                    notice = (short, min(opens) if opens else now)
                if short >= self.context or longest_open <= short:
                    leaving |= {name for name, unit in closing.items() if now >= unit["closes_at"]}
            opening = [unit["opens_at"] for unit in closed.values() if unit.get("opens_at")]
            back_at = min(opening) if opening else None
            changed = (notice, back_at) != (self.notice, self.back_at)
            if notice != self.notice:
                told.append(f"HOURS {self._weights}: " + (f"a request may fill {notice[0]} until its devices open again"
                                                          if notice else "none of its devices closes soon"))
            self.notice, self.back_at = notice, back_at
            moved = leaving != self.leaving
            self.leaving = leaving
        if moved:
            told.append(f"HOURS {self._weights}: " + (f"laid out without {', '.join(sorted(leaving))}" if leaving
                                                       else "laid out with every device here again"))
            try:
                told.append("PLACED " + said(self.lay_out()))
            except Exception as error:  # noqa: BLE001 - said as any layout that cannot stand
                told.append(f"CANNOT SERVE: {str(error) or type(error).__name__}")
        elif changed and self.on_context is not None:
            self.on_context()
        return told

    def devices(self) -> list[str]:
        with self._lock:
            return sorted(self._agents)

    def _measuring(self, step: str | None) -> None:
        """Say what is measured now ("layers", "together"), or that nothing is (None). Only while the model is not
        served: a device that comes later is measured beside the line that serves, which goes on serving."""
        now = None if step is None or self.made is not None else {
            "since": (self.measuring or {}).get("since") or time.time(), "step": step, "eta_s": None}
        if now == self.measuring:
            return
        self.measuring = now
        if self.on_measuring is not None:
            self.on_measuring()

    def add(self, name: str, agent, instance: str = "") -> None:
        """Take a device in: survey it if it was never here, and time the way
        to it. ``instance`` tells one process from another under the same
        name; what was measured under that name for another process is
        dropped first, since it was another machine or another engine."""
        built = getattr(agent, "build", None)
        with self._lock:
            # What was measured belongs to the process measured: another process under the name is measured anew,
            # unless it says it is the same build (the same code, started the same way, on the same machine).
            same_build = built is not None and self._cap.builds.get(name) == built
            if self._ids.get(name) != instance and not same_build:
                self._cap.forget(name)
                self._passes = {key: value for key, value in self._passes.items()
                                if name not in [stage[0] for stage in key[0]] and (key[1] is None or key[1][0] != name)}
                self._drafting = {key: value for key, value in self._drafting.items() if name not in [stage[0] for stage in key]}
                self.without_guesser.pop(name, None)
                self.only_guesser.pop(name, None)
            self._ids[name] = instance
        self._whole_only_alone(name, agent)
        self._let_go_of_strays(name, agent)
        whole_only = whole_model_only(agent)
        told = agent.told_of(self._ref) if whole_only else None
        try:
            not_the_model = None
            if whole_only:
                pass  # no part of the model runs there: nothing to time, and no speed is made up for it
            elif (name, model_key(self._ref)) not in self._cap.timings and name not in self.only_guesser:
                options = {**({} if self._probe is None else {"layers": self._probe}),
                           **({"compute_dtype": self._compute_dtype} if self._compute_dtype else {})}
                self._measuring("layers")
                try:
                    try:
                        survey(self._cap, agent, self._weights, self._layers, self._prompts, when=self._when(), curves=(), **options)
                    except (AgentError, NoRoom) as error:
                        # Half the model, the probe's own depth, may be more than a device lends that would still hold
                        # its share of a line: it is timed again with as many layers as it loads, down to a few. (The
                        # device may load that much and then have no room for the job that times it: ``NoRoom``.)
                        depths = () if self._probe is not None else shallower_than(self._layers // 2)
                        if not depths:
                            raise
                        for depth in depths:
                            try:
                                survey(self._cap, agent, self._weights, self._layers, self._prompts, when=self._when(), curves=(),
                                       **{**options, "layers": depth})
                            except (AgentError, NoRoom) as again:
                                last = again
                                continue
                            self.probed[name] = (f"timed {depth} layers deep, as half the model would not load: {error}"
                                                 + ("" if depth >= TRUSTED_PROBE_LAYERS else "; so few make the timing a rough one"))
                            break
                        else:
                            raise AgentError(f"{last} (timed {depths[-1]} layers deep, after half the model: {error}; "
                                             "--probe sets how deep)") from None
                except (AgentError, NoRoom) as error:
                    # It will not hold the model. A device too small for it (a phone) can still hold the guesser
                    # and write ahead for a line that is elsewhere, so it is turned away only if it holds neither.
                    if self._guesser is None:
                        raise
                    not_the_model = error
            if self._guesser is not None and (name, model_key(ChunkRef(self._guesser[0]))) not in self._cap.timings:
                try:  # a device that will not load the guesser serves all the same
                    survey(self._cap, agent, *self._guesser, self._prompts, when=self._when(), curves=())
                    self.without_guesser.pop(name, None)
                except Exception as error:
                    if not_the_model is not None:
                        raise not_the_model from None
                    self.without_guesser[name] = str(error) or type(error).__name__
            if not_the_model is None and not whole_only:  # (only of a device that takes layers of the model)
                self._say_read_not_timed(name)
            if not_the_model is not None:
                self.only_guesser[name] = str(not_the_model) or type(not_the_model).__name__
            elif not whole_only and self._placement.get("batch") and "main_seats" not in self._placement and not any(
                    device == name and way and chunk.weights == self._weights and not budget_outgrew(curve, self._placement.get("seat_rule"))
                    for (device, chunk, way), (curve, _) in self._cap.curves.items()):
                # How many jobs it serves at once sharing passes, found on the device (doubled until they gain nothing):
                # the seats of a line that is this device alone are read off it. One that cannot (the whole model does
                # not fit, its engine does not share passes) serves one job at a time, as before; it is not turned away.
                self._measuring("together")
                try:
                    rule = self._placement.get("seat_rule")
                    timing = measure_sharing(self._cap, agent, self._weights, self._prompts, when=self._when(),
                                             budget_ms=rule.ms_per_token if isinstance(rule, WithinBudget) else None)
                    self.sharing.pop(name, None)
                    self.curves_said[name] = curve_said(timing)
                except Exception as error:  # noqa: BLE001 - said, and the device is taken all the same
                    self.sharing[name] = str(error) or type(error).__name__
        finally:  # also where the device is turned away
            self._measuring(None)
        times = []
        for _ in range(12):
            began = self._clock()
            agent.table
            times.append((self._clock() - began) * 1000)
        with self._lock:
            self._trips[name] = statistics.median(times[2:])
            if built is not None:
                self._cap.builds[name] = built  # what was measured above, was measured of this build
            self._agents[name] = agent if self.warmth is None else self.warmth.kept(agent)
            self._told.pop(name, None)
            if told is not None:
                self._told[name] = told
            self._seen.add(name)

    def _whole_only_alone(self, name: str, agent) -> None:
        """A device that runs whole models only is never one of several: whichever of them comes second is refused, so
        that what is answered is always that engine's work, or nothing."""
        with self._lock:
            others = sorted(set(self._agents) - {name})
            here = sorted(set(self._told) & set(others))
        if whole_model_only(agent):
            if others:
                raise NotBeside(f"this engine runs the whole model only, alone in its pool, and the pool has {', '.join(others)} already", others)
            if self._guesser is not None:
                raise AgentError("this engine runs the whole model only, alone in its pool: start the front without a guesser")
        elif here:
            raise NotBeside(f"{here[0]}'s engine runs the whole model only, alone in its pool: no other device is taken in", here)

    def _let_go_of_strays(self, name: str, agent) -> None:
        """A device that comes in may still be writing or remembering jobs of this model that no queue here knows of:
        it was given up while writing them (taken for gone when it was only slow to answer, say) and they went on
        elsewhere, or a front before this one gave them. Nobody will read them, and the seats and memory they hold
        would refuse the layout made over it. So they are stopped and forgotten before it is taken in. Jobs of other
        models are left alone: another pool may be writing them there."""
        mine = {self._weights, *([self._guesser[0]] if self._guesser else [])}
        try:
            live = agent.live()
        except Exception:  # noqa: BLE001 - one that cannot say is taken in as before
            return
        strays = {(work["job"], work["chunk"]) for work in live.get("running", ()) if work["chunk"].weights in mine}
        remembered = live.get("job_memory_bytes") or {}
        strays |= {(job, ref) for ref, jobs in dict(remembered).items() if ref.weights in mine for job in jobs}
        for job, ref in sorted(strays, key=lambda pair: (pair[0], str(pair[1]))):
            try:
                agent.drop(job, ref, stop=True)
            except Exception:  # noqa: BLE001 - what cannot be let go now shows when the layout is made
                pass
        if strays:
            print(f"STRAYS {name}: let go of {len(strays)} job(s) of {self._weights} that no queue here knows of", flush=True)

    def remove(self, name: str) -> None:
        """A device is given up. Whatever still waits for an answer from it is told so at once."""
        with self._lock:
            agent = self._agents.pop(name, None)
            self._told.pop(name, None)
        cut = getattr(agent, "cut", None)
        if cut is not None:
            cut()

    def _request(self, placement: dict) -> Request | None:
        """The request a layout is weighed by (``WEIGHED_WRITTEN``); None where prompts are read in one pass, which does
        not overlap down a line."""
        if not self._read_in:
            return None
        return Request(prompt=placement.get("context_tokens", 2048) // 2, written=WEIGHED_WRITTEN, piece=self._read_in)

    def _weigh(self, measured, agents: dict, small, busy: dict, placement: dict, pass_ms=None, draft_ms=None,
               keep: int | None = None, common: int | None = None, one_device: bool = False) -> Assembled:
        """A layout of this model over ``agents`` by ``placement``: weighed, nothing loaded or assigned. ``keep``
        conversations and ``common`` beginnings are counted as kept, else what is kept now (``_kept``). ``one_device``:
        with no line over several."""
        for name in agents:
            if name in self._told:  # (it is the only one: ``_whole_only_alone``)
                return whole_from(self._ref, self._layers, name, agents[name], self._told[name], self._rule, placement.get("context_tokens", 2048))
        # Every way of laying a line over k of n devices is weighed, and that grows very fast
        # with both (12 devices, any number of them in the line: minutes). So lines over few
        # devices are tried first, and once one fits, one device more is allowed and no further.
        # On a model of many layers the places to cut multiply that again, so when the count is
        # large cuts are weighed at every few layers only (``plan_line``), and the one device
        # more is not tried at all if that alone would be too much.
        fits, longest = None, len(agents) if self._peers and not one_device else 1
        for most in range(1, longest + 1):
            # Past ``MOST_WAYS`` the devices of a line are chosen first and only lines over those weighed
            # (``plan_line``); cuts are then weighed at every layer if that is few enough, else at every few.
            devices = len(agents) if ways(len(agents), most, self._layers - 1) <= MOST_WAYS else most
            every = 1 if ways(devices, most, self._layers - 1) <= MOST_WAYS else max(1, self._layers // 12)
            try:
                made = plan_from(measured, self._ref, agents, self._coordinator, self._rule,
                                 most_devices=most, guesser=small, pass_ms=pass_ms, draft_ms=draft_ms, cut_every=every,
                                 narrow_above=MOST_WAYS, kept=self._kept(keep, common), weigh=self._request(placement),
                                 searched=self._searched, **busy, **placement)
            except NoPlacement:
                if fits is not None:
                    break
                if most == longest:
                    raise
                continue
            if fits is not None:
                return made
            fits = made
        return fits

    def _searched(self) -> None:
        """Told as each search ends, for whoever watches that the thread making them goes on (``Rounds``)."""
        if self.on_searched is not None:
            self.on_searched()

    @property
    def kept(self) -> int:
        """How many answered conversations the queue that stands remembers."""
        return self._opened_keep if self.queue is not None else 0

    @property
    def kept_common(self) -> int:
        """How many beginnings new conversations share the queue that stands remembers besides."""
        return self._opened_common if self.queue is not None else 0

    @property
    def context(self) -> int:
        """Positions one request may fill: what each seat is planned to remember."""
        return self._placement.get("context_tokens", 2048)

    def set_context(self, tokens: int) -> Assembled:
        """Lay the model out again for ``tokens`` positions a request, with no new start: the devices keep what they
        hold, and a layout that cannot have them raises and leaves the one before standing."""
        with self._lock:
            before, asked = dict(self._placement), self.asked_context
            try:
                self._fit({name: agent for name, agent in self._agents.items() if name not in self.leaving}, tokens)
                self.asked_context = tokens
                self._fits_for = None  # (asked anew: weighed anew, also where the same length is asked again)
                return self.lay_out(now=True)
            except Exception:
                self.asked_context = asked
                self._placement.clear()
                self._placement.update(before)
                try:
                    self.lay_out()
                except Exception:  # noqa: BLE001 - nothing stands either way: said by why_not
                    pass
                raise

    def set_seats(self, seats: int) -> Assembled:
        """Lay the model out again for so many requests at once, with no new start and for the context asked: as
        ``set_context``, a number the devices cannot hold at the context served now raises, and leaves the layout before
        standing. They share the main line's passes, as those of a pool that finds the number itself do."""
        with self._lock:
            before, asked = dict(self._placement), self.asked_seats
            try:
                self._placement["batch"] = True
                self._fit({name: agent for name, agent in self._agents.items() if name not in self.leaving}, self.context, seats)
                self.asked_seats, self._fits_for = seats, None  # fewer at once may leave room for the whole context asked
                return self.lay_out(now=True)
            except Exception:
                self.asked_seats, self._fits_for = asked, None
                self._placement.clear()
                self._placement.update(before)
                try:
                    self.lay_out()
                except Exception:  # noqa: BLE001 - nothing stands either way: said by why_not
                    pass
                raise

    def _try_seats(self, seats: int) -> dict:
        """What ``try_contexts`` says of a context, of one number of requests at once at the context served now."""
        agents, busy, measured = self._weighed_now()
        placement = {**self._placement, "main_seats": seats, "batch": True}
        try:
            keep, common, _ = self._keep_for(measured, agents, busy, placement)
            made = self._weigh(measured, agents, None, busy, placement, keep=keep, common=common)
            return ({"fits": True, "kept": keep} if made.serving.main_seats == seats else
                    {"fits": False, "why": f"{made.serving.main_seats} at once is the most these devices take"})
        except (NotAssembled, NoPlacement) as error:
            missing = getattr(error, "missing", None)
            return {"fits": False, "why": str(error) or type(error).__name__, **({"missing": missing} if missing else {})}

    def _weighed_now(self) -> tuple[dict, dict, object]:
        """The devices here, what other models have of them, and what was measured of them, as a layout is weighed by."""
        return (dict(self._agents), {} if self._book is None else {"no_help": self._book.lines_of_others(self._weights)},
                scaled(self._cap, self.slowdowns.factors(self._clock())))

    def try_contexts(self, tried: tuple[int, ...] = CONTEXTS_TRIED, most: int | None = None) -> dict[int, dict]:
        """For each context in ``tried``, whether this model would fit on the devices here, weighed as a layout is
        (``_weigh``, with no guesser) and nothing loaded: with how many seats on which devices, or why not and what
        would make it fit; and, after them, each number of requests at once (``seat_choices``). A context is left out where
        that is not known: on a device that runs whole models only, which cannot say beforehand what a job takes, only what
        rules a context out is said. Weighed again only once the devices or the layout have changed.

        ``most``: so many of them now, the rest at later calls (``left_to_weigh``); meanwhile what was found for the same
        devices before is said. Each takes a good part of a second with several devices, and a request that comes waits
        for the lock that is held for it: it is given up after each. While the model loads none is weighed: a device says
        what it holds only once its load has ended, and the lock would be held until then."""
        done = 0
        with self._lock:
            key = (tuple(sorted(self._agents)), id(self.made), tried)
            if key != self._tried_for:
                same = self._tried_for is not None and self._tried_with == (key[0], self.asked_seats, tried)
                self._tried = dict(self._tried) if same else {}
                self._tried_for, self._tried_with, self._weighed_in = key, (key[0], self.asked_seats, tried), 0.0
                self.seat_choices, self.context_for_kept = {}, False
                self._to_weigh = [("context", tokens) for tokens in tried]
                if self.made is not None and not any(name in self._told for name in self._agents):
                    self._to_weigh += [("seats", seats) for seats in SEATS_TRIED]
        while most is None or done < most:
            with self._lock:
                if self.warmth is not None and self.warmth.state == WARMING:
                    break
                if not self._to_weigh or self._tried_for != (tuple(sorted(self._agents)), id(self.made), tried):
                    break  # (laid out anew meanwhile: begun again at the next call)
                (what, n), started = self._to_weigh.pop(0), self._clock()
                if what == "seats":
                    self.seat_choices[n] = self._try_seats(n)
                else:
                    said = self._try_context(n)
                    self._tried.pop(n, None)
                    self._tried.update({n: said} if said is not None else {})
                    self._weighed_in += self._clock() - started
                    if not any(kind == "context" for kind, _ in self._to_weigh):
                        self.context_for_kept = self._shorter_for_kept()
                        print(f"CONTEXTS of {self._weights} weighed in {self._weighed_in:.1f} s: " + ", ".join(
                            f"{tokens}: {'not known' if tokens not in self._tried else self._tried[tokens]['seats'] if self._tried[tokens]['fits'] else 'no'}"
                            for tokens in tried), flush=True)
            done += 1
        with self._lock:
            return {tokens: self._tried[tokens] for tokens in tried if tokens in self._tried}

    @property
    def left_to_weigh(self) -> bool:
        """Whether ``try_contexts`` has more to weigh for the layout that stands."""
        return bool(self._to_weigh)

    def _try_context(self, tokens: int) -> dict | None:
        agents, busy, measured = self._weighed_now()
        try:
            seats = self._fit(agents, tokens)
            placement = {**self._placement, "context_tokens": tokens, **({"main_seats": seats} if seats is not None else {})}
            keep, common, _, one = self._choose(measured, agents, busy, placement)
            made = self._weigh(measured, agents, None, busy, placement, keep=keep, common=common, one_device=one)
            if any(name in self._told for name in agents):
                return None
            return {"fits": True, "seats": made.serving.main_seats, "kept": keep, "devices": [name for name, _ in line_of(made.serving.plan)]}
        except (NotAssembled, NoPlacement) as error:
            missing, positions = getattr(error, "missing", None), getattr(error, "file_positions", None)
            return {"fits": False, "why": str(error) or type(error).__name__, **({"missing": missing} if missing else {}),
                    **({"file_positions": positions} if positions else {})}

    def _shorter_for_kept(self) -> bool:
        """Whether the context asked for would be served, were it not for the conversations the pool was told to keep: the
        one case in which keeping shortens what a request may fill, as a pool that chooses never gives a context up for it."""
        if self.made is None or not self._asked_keep or self.context >= self.asked_context:
            return False
        agents, busy, measured = self._weighed_now()
        try:
            self._weigh(measured, agents, None, busy, {**self._placement, "context_tokens": self.asked_context}, keep=0, common=0)
            return True
        except (NotAssembled, NoPlacement):
            return False

    @property
    def kept_if(self) -> dict | None:
        """Where the layout that stands keeps no conversation, though it was let choose: the most requests at once, of those
        weighed so far (``seat_choices``), with which it would keep some at the context served now, and how many
        (``{"seats": 1, "kept": 1}``); None where none of them would. (What a shorter context would keep is in ``try_contexts``.)"""
        if self.made is None or self.kept or self._asked_keep is not None:
            return None
        found = [seats for seats, said in self.seat_choices.items() if seats < self.made.serving.main_seats and said.get("kept")]
        return {"seats": max(found), "kept": self.seat_choices[max(found)]["kept"]} if found else None

    def stands_without(self, leaving: Collection[str]) -> bool | None:
        """Whether this model would be laid out on the devices here besides ``leaving``, weighed as a layout is
        (``_weigh``, with no guesser) and nothing loaded; None when ``leaving`` is none of the devices here. Weighed
        again only once the devices or the layout have changed."""
        with self._lock:
            agents = dict(self._agents)
            leaving = frozenset(leaving) & set(agents)
            if not leaving:
                return None
            key = (tuple(sorted(agents)), id(self.made), leaving)
            if key not in self._stands:
                rest = {name: agent for name, agent in agents.items() if name not in leaving}
                busy = {} if self._book is None else {"no_help": self._book.lines_of_others(self._weights)}
                try:
                    if not rest:
                        raise NotAssembled("no device is here")
                    self._weigh(scaled(self._cap, self.slowdowns.factors(self._clock())), rest, None, busy, self._placement)
                    stands = True
                except (NotAssembled, NoPlacement):
                    stands = False
                self._stands = {key: stands}  # only the devices and layout of now are asked about again
            return self._stands[key]

    def lay_out(self, now: bool = False) -> Assembled:
        """Lay the model out over the devices that are here and open its
        queue, which replaces the one before. Raises, and leaves the pool
        without a queue, when they cannot serve it.

        Where the line that stands is whole and writes more answers on a device than the new layout has seats for there,
        the device would refuse its new rows, and nothing would be served until enough of them ended. The line that
        stands goes on instead, for new questions too, and the new layout is made at a later look (``put_off``);
        not with ``now``. So it does while a call to a tool is being written there, which cannot go on over another
        line, for ``CALLS_PUT_OFF_S`` at most. After ``PUT_OFF_S`` of that, new questions wait for the new layout, so that a line that is
        never idle gets it too. A device that goes, or is wanted by its owner, is never waited for."""
        with self._lock:
            stood = {name: getattr(self, name) for name in ("_fits_for", "_fitting", "_fitting_seats", "_none_held", "_keep", "_keep_common", "kept_why")}
            stands = self.queue
            placement = dict(self._placement)
            self.put_off, self._now = "", now
            agents, when = {name: agent for name, agent in self._agents.items() if name not in self.leaving}, self._when()
            offered = self.offered()
            # The links first: a cut between two devices is not weighed without the link between them, and the
            # context is chosen by weighing. (Put only when the layout itself was made, every context was weighed
            # as not fitting wherever the links were not known yet: a front started with nothing measured before,
            # or devices that came back as another build, whose links were forgotten with what was measured.)
            self._links_put(agents, when)
            self._laid_out_for(agents)
            try:
                return self._lay_out(agents, when)
            except StillWriting as error:
                for name, value in stood.items():  # what was chosen for the layout that is not made yet
                    setattr(self, name, value)
                self._placement.clear()
                self._placement.update(placement)
                self.put_off = str(error)
                self._put_off_at = self._clock() if self._put_off_at is None else self._put_off_at
                if self._clock() - self._put_off_at >= PUT_OFF_S:
                    self.queue.hold()
                return self.made
            except Exception:
                # The context was found to fit by what the devices held when it was weighed, and that changes with
                # neither the devices nor what was asked (another model's rows, another program's memory): it is
                # weighed again at the next layout, not tried again as it is for as long as these devices are here.
                self._fits_for = None
                raise
            finally:
                if stands is not None and self.queue is not stands:
                    stands.over()  # (also where no layout stands now: what waited in it is told so, and waits no more)
                if not self.put_off:
                    self._put_off_at = None
                    if self.queue is not None:
                        self.queue.hold(False)  # (the one that stood, where the devices are again what it was made for)
                if self.offered() != offered and self.on_context is not None:
                    self.on_context()

    def _opened(self, made: Assembled, agents: dict) -> tuple[Assembled, JobQueue, dict[str, str]]:
        """The line of ``made``, its devices given their rows: the layout as it stands, its queue, and the helpers that
        have no seat for checking, with why."""
        def opened(one: Assembled) -> JobQueue:
            return open_queue(one.serving, agents, one.rule, keep=self._keep, goes_back=self._goes_back(), keep_common=self._common(), admitted=one.admitted,
                              yields=self._carry_wait > 0,  # its readers (``Carried``) put a job that stepped aside in again
                              read_in=self._read_in if one.reads_in_pieces else 0)

        try:
            return made, opened(made), {}
        except Exception as error:
            if not self._check_share > 0:
                raise
            # Perhaps only the seats for checking did not fit: the layout as it was planned, without them.
            made = replace(made, serving=replace(made.serving, table={
                name: tuple(slot for slot in rows if not slot.name.endswith(CHECKS)) for name, rows in made.serving.table.items()}))
            return made, opened(made), {name: str(error) or type(error).__name__ for name in made.serving.helpers}

    def _links_put(self, agents: dict, when: str) -> None:
        """What is known of the links between these devices, and from here to each, is put where placement reads it.
        Under ``_lock``."""
        names = sorted(agents)
        if self._peers:
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    self._cap.put_link(a, b, *link_between(a, b, self._trips, self._link_gbps, self._direct, when))
                if a != self._coordinator:
                    self._cap.put_link(self._coordinator, a, Link(self._link_gbps, self._trips[a]), Source(when))

    def _lay_out(self, agents: dict, when: str) -> Assembled:
        with self._lock:
            self._links_put(agents, when)
            try:
                if not agents:
                    raise NotAssembled("no device is here")
                cannot_guess = self._cannot_guess()
                small = None if self._guesser is None or cannot_guess else ChunkRef(self._guesser[0])
                busy = {} if self._book is None else {"no_help": self._book.lines_of_others(self._weights)}
                factors = self.slowdowns.factors(self._clock())
                measured = scaled(self._cap, factors)  # a device found slower is counted so; what was measured stays
                self._keep, self._keep_common, self.kept_why, one = self._choose(measured, agents, busy, self._placement)

                def plan(pass_ms, draft_ms=None) -> Assembled:
                    return self._weigh(measured, agents, small, busy, self._placement, pass_ms, draft_ms, one_device=one)

                self.skipped = ""
                made = self._with_seats_for_checking((None if cannot_guess else self._beside(plan, agents)) or plan(None))
                if cannot_guess:
                    made = replace(made, rests_on=(*made.rests_on, cannot_guess))
                if made.serving.guesser_apart:
                    standing = (tuple((s.device, s.first_layer, s.layers) for s in made.serving.plan.chosen.stages), made.serving.guesser)
                    if standing not in self._passes and (self._line_has_work() or not self._loaded()):
                        self._measure_later = True  # as beside the line: not while a job may ask for the seat, nor cold
                    elif standing not in self._passes:
                        # Only now can it be measured: the line has to stand. Then the same layout, with a rule that guesses.
                        # (The queue opened here is only for its assigning; it starts nothing, and rows a device was
                        # given a moment ago are not loaded again.)
                        try:
                            open_queue(made.serving, agents, made.rule, keep=self._keep, goes_back=self._goes_back(), keep_common=self._common(), admitted=made.admitted)
                            line = [(agents[name], ref) for name, ref in line_of(made.serving.plan)]
                            self._passes[standing] = time_checking(line, self._prompts[0], clock=self._clock)
                        except Exception:
                            self._measure_later = True
                    if standing in self._passes:
                        made = self._with_seats_for_checking(plan(self._passes[standing]))
                made = self._with_drafts(made, agents, plan)
                def noticed(one: Assembled):  # what a job would notice of a layout; not how many ways were weighed
                    serving = one.serving
                    return (line_of(serving.plan), serving.main_seats, dict(serving.helpers), dict(serving.table), serving.guesser, serving.guesser_apart,
                            serving.drafts, serving.draft_costs)

                same = (self.queue is not None and self.made is not None and noticed(made) == noticed(self.made)
                        and (self._keep, self._common()) == (self._opened_keep, self._opened_common)
                        and type(made.rule) is type(self.made.rule) and getattr(made.rule, "guesses", 0) == getattr(self.made.rule, "guesses", 0)
                        and set(made.serving.table) <= set(self._serving_agents) and all(agents[n] is self._serving_agents[n] for n in made.serving.table))
                self._made_with = factors
                if same:  # nothing a job would notice has changed: the queue that stands keeps its jobs and what it remembers
                    self.made = made
                    self._say_predicted()
                    if self._book is not None:
                        self._book.laid_out(self._weights, self.planned_bytes(made), [name for name, _ in line_of(made.serving.plan)])
                    return made

                def of_the_main_line(one: Assembled):  # the main line, the guesser, and their rows: what a job being written sits on
                    serving = one.serving
                    on_it = {name for name, _ in line_of(serving.plan)} | ({serving.guesser[0]} if serving.guesser else set())
                    return (line_of(serving.plan), serving.main_seats, serving.guesser, serving.guesser_apart,
                            {name: serving.table[name] for name in on_it if name not in serving.helpers})

                if same is False and self.queue is not None and self.made is not None and of_the_main_line(made) == of_the_main_line(self.made) \
                        and type(made.rule) is type(self.made.rule) and getattr(made.rule, "guesses", 0) == getattr(self.made.rule, "guesses", 0) \
                        and all(agents.get(n) is self._serving_agents.get(n) for n in of_the_main_line(made)[4]):
                    # Only helpers have come or gone. The queue that stands goes on with its jobs: a new one would take the
                    # main line's seats for free while those jobs still sat in them, and the devices would refuse its work.
                    try:
                        update_helpers(self.queue, made.serving, agents, made.admitted)
                    except Exception:
                        pass  # a helper that will not take its rows, or cannot stand in: laid out anew below, as before
                    else:
                        self.made, self._serving_agents, self.no_seat = made, agents, {}
                        self._say_predicted()
                        if self._book is not None:
                            self._book.laid_out(self._weights, self.planned_bytes(made), [name for name, _ in line_of(made.serving.plan)])
                            for name, agent in agents.items():
                                if name not in made.serving.table:  # one that is no longer a helper gives up what it held of this model
                                    try:
                                        if agent.table:
                                            agent.assign(())
                                    except Exception:
                                        pass
                        return made
                if not self._now:
                    self._wait_for_what_is_written(made, agents)
                try:
                    made, queue, self.no_seat = self._opened(made, agents)
                except (AgentError, NoRoom) as error:
                    if self._step_down(agents, made, error):
                        return self._lay_out(agents, when)
                    raise
                self._serving_agents, self._opened_keep, self._opened_common = agents, self._keep, self._common()
            except StillWriting:
                raise  # nothing was changed on any device: what stands goes on
            except Exception as error:
                self.made, self.queue, self.why_not = None, None, str(error) or type(error).__name__
                self.missing = getattr(error, "missing", None)
                self.why_not_briefly = not_served_briefly(error if agents else None, self.asked_context)  # (the last one left: as before any came)
                # Every shorter context was weighed, and none is held: said of the shortest. Only where not fitting is
                # what failed the layout: one that fails otherwise (a device that will not take its table, a queue that
                # cannot be opened) keeps its own words. And only where it is a matter of length: a reason that reads
                # the same for the shortest (no device here begins the model's line) is no memory an owner could find.
                # (A context longer than the model's file has positions for is a matter of length as well: it says
                # to lower the context, where no lower one is held either.)
                of_length = isinstance(error, NoPlacement) or (isinstance(error, NotAssembled) and getattr(error, "file_positions", None) is not None)
                if self._none_held is not None and of_length and str(self._none_held[1]) != str(error):
                    shortest, why = self._none_held
                    self.why_not = f"not even for {shortest} positions a request ({self.asked_context} were asked): {why}"
                    self.missing = getattr(why, "missing", None)
                    self.why_not_briefly = not_served_briefly(why, shortest)
                if self._book is not None:
                    # A model that is not served holds nothing: what it had on the devices that are left
                    # is given up, so that the room is there for the models that are.
                    self._book.not_served(self._weights)
                    for agent in agents.values():
                        try:
                            agent.assign(())
                        except Exception:
                            pass
                raise
            self.made, self.queue, self.why_not, self.missing, self.why_not_briefly = made, queue, "", None, ""
            self._watch_line(made, queue)
            self._say_predicted()
            if self._book is not None:
                self._book.laid_out(self._weights, self.planned_bytes(made), [name for name, _ in line_of(made.serving.plan)])
                for name, agent in agents.items():
                    if name not in made.serving.table:  # a device this layout no longer uses gives up what it held of this model
                        try:
                            if agent.table:
                                agent.assign(())
                        except Exception:
                            pass
            return made

    def _wait_for_what_is_written(self, made: Assembled, agents: dict) -> None:
        """Raises ``StillWriting`` where the queue that stands has more jobs in work on a device than ``made`` has seats
        for there, on what both hold, or is in the middle of a call to a tool (``Carried.in_a_call``). Not where a device of its main line has gone or is left out: those jobs are lost
        with it, and go on over the new layout (``Carried``)."""
        if self.queue is None or self.made is None:
            return
        line = [name for name, _ in line_of(self.made.serving.plan)]
        if any(name not in agents or agents[name] is not self._serving_agents.get(name) for name in line):
            return
        written = self.queue.in_work()
        for name, jobs in written.items():
            held = {ref for slot in self.made.serving.table.get(name, ()) for ref in slot.chunks}
            rows = [slot for slot in made.serving.table.get(name, ()) if held & set(slot.chunks)]
            seats = sum(slot.max_concurrency for slot in rows)
            if rows and jobs > seats:
                raise StillWriting(f"{jobs} answers are being written with {name}, which would have {seats} seats")
        if self._put_off_at is not None and self._clock() - self._put_off_at >= CALLS_PUT_OFF_S:
            return
        with self._forms_lock:
            forms = list(self._forms)
        calls = sum(answer.in_a_call(self.queue) for answer in forms)
        if calls:
            raise StillWriting(f"{calls} calls to tools are being written" if calls > 1 else "a call to a tool is being written")

    def _watch_line(self, made: Assembled, queue: JobQueue) -> None:
        """Watch the pace of a new layout's main line from now on: every token it writes for a job by itself."""
        chosen, key = made.serving.plan.chosen, model_key(self._ref)
        if chosen.ms_per_token is None:  # never timed: there is no pace to have fallen behind
            self._watch = None
            return
        expected = {}
        for stage in chosen.stages:  # each device's own time per pass, as its timings predict it (no round trip in it)
            timing = self._cap.timings.get((stage.device, key))
            if timing is not None:
                scores = stage.last_layer >= self._layers
                expected[stage.device] = stage.layers * timing[0].ms_per_layer + (timing[0].ms_to_score if scores else 0.0)
        watch = self._watch = LineWatch(chosen.ms_per_token, [stage.device for stage in chosen.stages], expected)
        self._read_from, self._recent = {}, {}
        for name in watch.stages:  # what each did before this layout is not read
            try:
                self._read_from[name] = self._serving_agents[name].settled_since(2**62, 1)["total"]
            except Exception:  # noqa: BLE001 - then from its next answer on (``_read_passes``)
                pass
        queue.on_token = lambda job, held, position: watch.token(job, self._clock(), held == 1, position)
        queue.on_main_ended = watch.ended

    def _read_line(self, watch: LineWatch) -> None:
        """What each device of the line has done since last asked: kept a while, to see what else it was busy with; and
        on a cut line, its own times for the passes of jobs that had the line alone. What a device did before the line
        was watched is not read: it may have been other layers."""
        for name in watch.stages:
            agent = self._serving_agents.get(name)
            if agent is None:
                continue
            try:
                seq, records = self._read_from.get(name), []
                while True:
                    answer = agent.settled_since(seq if seq is not None else 2**62, 1 if seq is None else 5000)
                    if seq is None or answer["total"] < seq:  # first look, or the device counts from the start again
                        seq = answer["total"]
                        break
                    records += answer["records"]
                    seq = answer["next"]
                    if seq >= answer["total"]:
                        break
            except Exception:  # noqa: BLE001 - a device that cannot say now is asked again next time
                continue
            self._read_from[name] = seq
            self._recent.setdefault(name, deque(maxlen=20_000)).extend(records)
            if len(watch.stages) == 1:
                continue
            alone, by_job = watch.alone_jobs, {}
            for r in records:  # passes that wrote one token, in the order computed; another pass (a prompt read) is not one
                if r.kind == "run" and r.read == 1 and r.job in alone:
                    by_job.setdefault(r.job, []).append((r.finished - r.started) * 1000 if r.outcome == "done" else None)
            for job, ms in by_job.items():
                watch.passes(name, job, ms)

    def _pace(self) -> list[str]:
        """Whether the main line has become slower than it was, and if a device of it made it so, the model laid out
        again with that device counted slower (``pace``). Also lays out again when what is counted has changed since the
        layout was made: a slowdown forgiven, or one another model's line found."""
        now = self._clock()
        if now < self._pace_at or self.made is None:
            return []
        self._pace_at = now + PACE_EVERY_S
        factors = self.slowdowns.factors(now)
        if factors != self._made_with and not self._line_has_work():
            # Laid out again only while no job is being written: one under way would be left on rows that change under it.
            said_ = [f"FORGIVEN {device}: counted as it was measured again" for device in sorted(set(self._made_with) - set(factors))]
            self._made_with, before = factors, said(self.made)  # tried once: a layout that cannot be made now is tried again as any other is (``_look``)
            try:
                now_said = said(self.lay_out())
            except Exception as error:
                return [*said_, f"CANNOT SERVE: {str(error) or type(error).__name__}"]
            return [*said_, "PLACED " + now_said] if now_said != before else said_
        watch = self._watch
        if watch is None:
            return []
        self._read_line(watch)
        found = watch.verdict(now)
        told = []
        latest = watch.latest
        if self.say_pace and latest is not None and latest.index != self._paced:
            self._paced = latest.index
            told.append(pace_said(self._weights, latest, watch.stages))
        if found is None:
            return told
        pace = (f"the line wrote a token in {found.now_ms:.0f} ms where it wrote one in {found.reference_ms:.0f} "
                f"({found.line_factor:.1f}x) in two stretches in a row")
        if found.device is None:
            return [*told, f"SLOWER LINE {self._weights}: {pace}, and every device of it computes as fast as it did: what lies "
                    "between them is slower; left as it is"]
        busy = busy_otherwise(self._recent.get(found.device, ()), watch.jobs, 2 * STRETCH_S)
        if busy > BUSY_OTHERWISE:
            return [*told, f"SLOWER {found.device}: {pace}; but it spent {busy:.0%} of that time on other work of ours (another "
                    "model, a measurement), which is not counted against it"]
        if now < self._quiet_until:
            return [*told, f"SLOWER {found.device}: {pace}; the model was moved for a slow device less than "
                    f"{QUIET_AFTER_MOVE_S / 60:.0f} minutes ago, and is left as it is"]
        slow = self.slowdowns.slowed(found.device, found.factor, now)
        self._quiet_until = now + QUIET_AFTER_MOVE_S
        before = said(self.made)
        lines = [*told, f"SLOWER {found.device}: {pace}; it computes {found.factor:.1f}x slower than it did, and is counted so "
                 f"for {(slow.until - now) / 60:.0f} minutes" + (f" (slow again soon after it was forgiven: {slow.relapses} time(s))" if slow.relapses else "")]
        if self._line_has_work():
            return [*lines, "  - laid out again once no job is being written"]  # when what is counted differs (above)
        try:
            now_said = said(self.lay_out())
        except Exception as error:
            return [*lines, f"CANNOT SERVE: {str(error) or type(error).__name__}"]
        return [*lines, ("PLACED " + now_said) if now_said != before else "  - laid out as before: nothing is faster without it"]

    def working_changed(self) -> None:
        if self.on_working is not None:
            self.on_working()

    def counted(self, what: str, kind: str | None = None) -> None:
        with self._counting:
            if kind is None:
                self.served[what] += 1
            else:
                self.served[what][kind] = self.served[what].get(kind, 0) + 1

    def wrote_on(self, devices: Collection[str], per_s: float | None) -> None:
        """An answer was given out whole, written on a line over ``devices``, at ``per_s`` tokens a second."""
        with self._counting:
            found = self.wrote.setdefault(",".join(sorted(set(devices))), {"answers": 0, "per_s": per_s})
            found["answers"] += 1

    def worked(self, did: Mapping[str, int]) -> None:
        """What each device did (layers times tokens) for one stretch of an answer."""
        with self._counting:
            for device, n in did.items():
                self.did[device] = self.did.get(device, 0) + n

    def whole_bytes(self) -> dict[str, int]:
        """What holding the whole model takes on each device it was measured on (one job, at full context): to tell
        whether some one machine could hold it by itself."""
        key, context = model_key(self._ref), self._placement.get("context_tokens", 2048)
        return {name: needs(found[0], Stage("", 0, self._layers), context, 1)
                for (name, k), found in list(self._cap.models.items()) if k == key} | {
                    name: told["bytes"] for name, told in dict(self._told).items()}

    def pace_ms(self) -> float | None:
        """The time between two tokens of a job written alone, in the last stretch that counted; None before one did."""
        latest = self._watch.latest if self._watch is not None else None
        return None if latest is None else latest.ms

    def predicted(self) -> dict | None:
        """What the placement predicted for the layout that stands: a written token in milliseconds, and, where it
        was weighed by a request, that request and what it was predicted to take, as the placement recorded them
        (``Layout.by``, ``Layout.reads``). ``reading_counted``: whether that time has the reading of the prompt in
        it. None where nothing is laid out or nothing was timed. To be held against what is measured (``pace_ms``):
        a layout is chosen on these numbers."""
        with self._lock:
            chosen = None if self.made is None else self.made.serving.plan.chosen
        if chosen is None or chosen.ms_per_token is None:
            return None
        said = {"ms_per_token": chosen.ms_per_token}
        if chosen.by is not None and chosen.weighed is not None:
            said.update(request={"prompt": chosen.by.prompt, "written": chosen.by.written}, request_ms=chosen.weighed,
                        reading_counted=chosen.reads)
        return said

    def _say_predicted(self) -> None:
        """Print what the layout that stands was chosen on, beside what ``PACE`` then measures: when one stands, and
        again when the same cut is weighed anew and comes to other numbers (never raising: a layout that stands is
        not undone for a line of the log)."""
        try:
            said = self.said_predicted()
        except Exception as error:
            said = f"PREDICTED {self._weights}: could not be said ({type(error).__name__}: {error})"
        if said is not None and said != self._said_predicted:
            print(said, flush=True)
        self._said_predicted = said

    def _say_read_not_timed(self, name: str) -> None:
        """Say that a device's reading of a prompt was not timed, and why: the placement then weighs every layout with
        it by writing alone (``place``), which may choose one that reads far slower. Said once while it stays so, and
        anew when the reason is another (another device under the name). The reason is the device's own text: it is
        said in one line, whatever it holds, and no longer than a line should be."""
        timed = self._cap.timings.get((name, model_key(self._ref)))
        if timed is None or timed[0].read_ms_per_position is not None:
            self._read_not_timed_said.pop(name, None)
            return
        # (No reason: timed by a device from before reasons were said, v1.10.1 or earlier. Timing its reading, such a
        # device read four pieces of 512 positions one after another, more than a job has room for where its machine's
        # settings give no context. That is one way to have no reading speed and no reason, not the only one.)
        why = timed[0].read_not_timed or ("it did not say why (a device of v1.10.1 or earlier does not, and cannot time its reading where its "
                                          "machine's settings give no 'context': if so, update that machine, or give one there, as context = 8192)")
        why = " ".join("".join(ch if ch.isprintable() else " " for ch in why).split())[:400]
        if self._read_not_timed_said.get(name) != why:
            self._read_not_timed_said[name] = why
            print(f"READ NOT TIMED on {name}: {why}; every layout with it is weighed by writing alone", flush=True)

    def said_predicted(self) -> str | None:
        """``predicted`` in one line; None where there is none."""
        said = self.predicted()
        if said is None:
            return None
        line = f"PREDICTED {self._weights}: a token written in {said['ms_per_token']:.2f} ms"
        if "request" in said:
            asked, seconds = said["request"], said["request_ms"] / 1000
            line += (f"; {asked['prompt']} positions read and {asked['written']} written in {seconds:.1f} s" if said["reading_counted"]
                     else f"; {asked['written']} written in {seconds:.1f} s (reading is not in it: not every device's reading was timed)")
        return line

    def _with_drafts(self, made: Assembled, agents, plan) -> Assembled:
        """The layout again with what drafting costs on its main line, where that line's last device has the model's
        own guessing layer (``Serving.drafts``): measured once the line stands, as the costs of guessing beside it are,
        and not while a job may want the line, nor cold."""
        if not made.serving.drafts or made.serving.draft_costs is not None or not made.serving.draft_most:
            return made  # (a line that takes back no guesses is not measured: a pass over some would be refused)
        standing = tuple((s.device, s.first_layer, s.layers) for s in made.serving.plan.chosen.stages)
        if standing not in self._drafting and (self._line_has_work() or not self._loaded()):
            self._measure_later = True
        elif standing not in self._drafting:
            try:
                open_queue(made.serving, agents, made.rule, keep=self._keep, goes_back=self._goes_back(), keep_common=self._common(), admitted=made.admitted)
                line = DraftingLine([(agents[name], ref) for name, ref in line_of(made.serving.plan)])
                counts = tuple(range(made.serving.draft_most + 1))
                self._drafting[standing] = (time_checking(line, self._prompts[0], counts=counts, clock=self._clock),
                                            time_drafting(line, self._prompts[0], counts=counts, clock=self._clock))
            except Exception:
                self._measure_later = True
        if standing not in self._drafting:
            return made
        guessing = made.serving.guesser_apart and made.serving.guesser is not None
        key = (tuple((s.device, s.first_layer, s.layers) for s in made.serving.plan.chosen.stages), made.serving.guesser)
        return self._with_seats_for_checking(plan(self._passes.get(key) if guessing else None, self._drafting[standing]))

    def _line_has_work(self) -> bool:
        return self.queue is not None and not self.queue.idle()

    def _nothing_to_wait_for(self, job: str) -> bool:
        """Whether nothing we know of is on this model's devices beside the job of this name: no other job of its
        line nor a beginning the line keeps, and no job of another model laid out over the same devices. Then what
        the job was refused for will not have changed by itself when it is put in again. (What other programs hold
        of a card is not ours to know.)"""
        with self._lock:
            queue = self.queue
        return queue is not None and queue.alone(job) and not (self.others_work is not None and self.others_work())

    def _loaded(self) -> bool:
        return self.warmth is None or self.warmth.state == WARM

    def _kept(self, keep: int | None = None, common: int | None = None) -> int:
        """How many jobs' memory the main line holds besides its seats: the answered conversations it keeps (``keep``,
        else what is kept now), and, where the prompt as it was read is kept too, as many again, and the beginnings
        new conversations have in common (``_common``)."""
        keep = self._keep if keep is None else keep
        return keep * (1 if self._goes_back(keep) is None else 2) + self._common(keep, common)

    def _common(self, keep: int | None = None, common: int | None = None) -> int:
        """How many beginnings new conversations have in common the main line keeps: ``common`` (else as many as are
        kept now) where it keeps conversations and its jobs cannot be taken back any number of tokens, as
        ``JobQueue`` keeps them; else none."""
        keep = self._keep if keep is None else keep
        return (self._keep_common if common is None else common) if keep > 0 and self._goes_back(keep) is not None else 0

    def _choose(self, measured, agents: dict, busy: dict, placement: dict) -> tuple[int, int, str | None, bool]:
        """What ``_keep_for`` says, and whether the model is laid out on one device alone though a line over several
        computers would answer one request sooner: where nobody said how many at once, the line takes one, the device
        takes several and keeps a conversation where the line does, and the line is not much sooner
        (``LINE_WORTH_ONE_AT_ONCE``). A line within one computer is left as it is."""
        chosen = self._keep_for(measured, agents, busy, placement)
        if "main_seats" in placement or not placement.get("batch") or len(agents) < 2 or not self._peers or any(name in self._told for name in agents):
            return *chosen, False
        try:
            over = self._weigh(measured, agents, None, busy, placement, keep=chosen[0], common=chosen[1])
            names = {name for name, _ in line_of(over.serving.plan)}
            if over.serving.main_seats > 1 or all(b in self._direct(a) for a in names for b in names - {a}):
                return *chosen, False
            one = self._keep_for(measured, agents, busy, placement, one_device=True)
            alone = self._weigh(measured, agents, None, busy, placement, keep=one[0], common=one[1], one_device=True)
        except (NotAssembled, NoPlacement):
            return *chosen, False
        line, single = over.serving.plan.chosen, alone.serving.plan.chosen
        weighed = line.weighed is not None and single.weighed is not None
        took, alone_took = (line.weighed, single.weighed) if weighed else (line.ms_per_token, single.ms_per_token)
        if alone.serving.main_seats > 1 and (one[0] > 0 or not chosen[0]) and took >= LINE_WORTH_ONE_AT_ONCE * alone_took:
            return *one, True
        return *chosen, False

    def _keep_for(self, measured, agents: dict, busy: dict, placement: dict, one_device: bool = False) -> tuple[int, int, str | None]:
        """How many answered conversations to keep and how many beginnings new conversations share, where it is
        chosen, and why not more. Never for a shorter context or another device; in this order:

        - The most conversations up to ``KEEP_MOST`` with which the model is laid out as it is keeping none, with as
          many beginnings as were asked for. Where not one conversation is kept so, and the beginnings are part of what
          that takes (a model whose jobs are not taken back any number of tokens), the same with one beginning fewer at
          a time, and last without them: the next turn of a conversation is then not read again, which is most of what
          keeping saves, and a new conversation is read from its start.
        - With one seat, one conversation with layers moved among the same devices, where writing and a first reading
          are slowed by no more than ``MOVED_WRITING_MOST`` and ``MOVED_READING_MOST``; the beginnings are given up for
          that as above. (With more seats a conversation kept for one caller is pushed out by the others' turns, and
          everyone would pay for it.)
        - Where nobody said how many requests are served at once (it is read off the device's curve then), one
          conversation at the cost of some of them: the most at once, of those measured or one, beside which one is kept on
          the same line, then as many beginnings and as many conversations as fit beside so many. Someone who writes to a
          pool alone waits less for a next turn than several who write to it at once gain by the seats given up. Never
          where the number was given. (Weighed for it: ``KEEP_MOST`` times one more than the beginnings asked for, at
          most, each time the model is laid out.)
        - None. The reason is then why not one, and it says what follows for whoever uses the pool: each turn of a
          conversation is read whole again. (Why four would not fit says nothing of why one does not.)

        What a device refused is passed over (``_step_down``). Where it is not weighed at all (an engine that cannot
        say beforehand what a conversation takes, a model not laid out), the reason is that alone."""
        if any(name in self._told for name in agents):
            return 0, self._asked_common, "what a conversation takes on this engine is not known beforehand"
        if self._asked_keep is not None:
            return self._asked_keep, self._asked_common, None
        try:
            alone = self._weigh(measured, agents, None, busy, placement, keep=0, one_device=one_device)
        except (NotAssembled, NoPlacement):
            return 0, self._asked_common, "the model is not laid out"
        line, seats = line_of(alone.serving.plan), alone.serving.main_seats
        refused = self._keep_refused if self._keep_refused_for == self._keeping_here(agents, placement) else {}
        if len(refused) >= KEEP_REFUSALS:
            return 0, self._asked_common, (f"no conversation is kept, so every turn of one is read whole again: tried {len(refused)} ways, "
                                           f"and a device refused each: {list(refused.values())[-1]}")

        def weighed(keep: int, common: int) -> tuple[Assembled | None, str]:
            """The layout with so much kept, and why it is not to be had."""
            try:
                made = self._weigh(measured, agents, None, busy, placement, keep=keep, common=common, one_device=one_device)
            except (NotAssembled, NoPlacement) as error:
                return None, f"{keep} would not fit: {str(error) or type(error).__name__}"
            if why := refused.get((keep, self._common(keep, common), tuple(line_of(made.serving.plan)))):
                return None, f"{keep} was refused by a device: {why}"
            return made, ""

        def most(common: int) -> tuple[int, str | None, str | None]:
            """The most conversations kept with ``common`` beginnings besides and nothing moved, why not more, and why not one."""
            why, why_not_one = None, None
            for keep in range(KEEP_MOST, 0, -1):
                made, said_why = weighed(keep, common)
                if made is not None:
                    if line_of(made.serving.plan) == line and made.serving.main_seats >= seats:
                        return keep, why, None
                    said_why = (f"{keep} would take a seat from requests" if line_of(made.serving.plan) == line
                                else f"{keep} would move layers: {said(made)}")
                why = why or said_why
                if keep == 1:
                    why_not_one = said_why
            return 0, why, why_not_one

        counts = range(self._common(1, self._asked_common), -1, -1)  # (0 alone where they are no part of what one takes)
        keep, why, why_not_one = most(self._asked_common)
        if keep:
            return keep, self._asked_common, why
        for common in counts[1:]:
            keep, _, _ = most(common)
            if keep:
                return keep, common, f"{keep} kept {self._without(common)}: with {'more' if common else 'them'}, {why_not_one}"
        if seats > 1 and "main_seats" not in placement:
            # Each weighed for itself: beside what is kept ``assemble.plan_from`` takes the most at once that fit, and one
            # way of keeping that a device refused says nothing of the others.
            fewer = [(made.serving.main_seats, common, keep) for common in counts for keep in range(1, KEEP_MOST + 1)
                     if (made := weighed(keep, common)[0]) is not None and line_of(made.serving.plan) == line and 1 <= made.serving.main_seats < seats]
            if fewer:
                at_once, common, keep = max(fewer)
                return keep, common, (f"{keep} kept with {at_once} at once: {seats}, which the device gains from, leave no room for one"
                                      + (f"; {self._without(common)}" if common < counts[0] else ""))
        for common in counts if seats == 1 else ():
            made, _ = weighed(1, common)
            if made is None:
                continue
            slower, too_slow = self._slowed(alone, made, placement)
            if {name for name, _ in line_of(made.serving.plan)} <= {name for name, _ in line} and made.serving.main_seats >= seats and not too_slow:
                return 1, common, (f"1 kept with layers moved for it, {said(made)} instead of {said(alone)}: {slower}"
                                   + (f"; {self._without(common)}" if common < counts[0] else ""))
            why_not_one = f"1 would move layers: {said(made)}; {slower}"
        return 0, self._asked_common, (f"no conversation is kept at {placement.get('context_tokens', 2048)} tokens, so every turn of one "
                                       f"is read whole again: {why_not_one}")

    @staticmethod
    def _without(common: int) -> str:
        return (f"with {common} of the beginnings new conversations share" if common else
                "without the beginnings new conversations share, so a new conversation is read from its start")

    def _slowed(self, alone: Assembled, made: Assembled, placement: dict) -> tuple[str, bool]:
        """How much slower a request is on ``made`` than on ``alone``, in words, and whether it is more than is given
        for keeping a conversation. Where reading was not measured on every device nothing says what it would cost, and
        it is taken for too much."""
        before, after, request = alone.serving.plan.chosen, made.serving.plan.chosen, self._request(placement)
        writing = after.ms_per_token / before.ms_per_token
        if before.weighed is None or after.weighed is None:
            return f"a token written takes {writing:.2f} times as long, and how long a prompt is read is not known", True
        reading = (after.weighed - request.written * after.ms_per_token) / (before.weighed - request.written * before.ms_per_token)
        return (f"a token written takes {writing:.2f} times as long, a new prompt of {request.prompt} read {reading:.2f} times",
                writing > MOVED_WRITING_MOST or reading > MOVED_READING_MOST)

    def _keeping_here(self, agents: dict, placement: dict) -> tuple:
        """What a refusal holds for: these devices, as they came, and this context."""
        return tuple(sorted((name, self._ids.get(name, "")) for name in agents)), placement.get("context_tokens")

    def _step_down(self, agents: dict, made: Assembled, error: Exception) -> bool:
        """A device refused the layout ``made`` with something kept: whether another is to be tried, keeping less. What
        the attempt took is let go first, so that the devices say what they hold without it."""
        if self._asked_keep is not None:
            return False
        if not self._keep:  # refused with nothing kept as well: what was refused before was not for what is kept
            self._keep_refused = {}
            return False
        here = self._keeping_here(agents, self._placement)
        if self._keep_refused_for != here:
            self._keep_refused, self._keep_refused_for = {}, here
        tried = (self._keep, self._common(), tuple(line_of(made.serving.plan)))
        if tried in self._keep_refused:  # chosen again after it was refused: not a third time, whatever the reason
            return False
        self._keep_refused[tried] = str(error) or type(error).__name__
        for name in made.serving.table:
            try:
                agents[name].assign(())
            except Exception:  # noqa: BLE001 - it has gone, or says so when it is asked next
                pass
        self.made = self.queue = None  # (its devices' tables are gone: there is nothing to compare the next with)
        return True

    def trips(self) -> dict[str, float]:
        """Device -> the round trip to it from here in milliseconds, as measured when it came."""
        with self._lock:
            return dict(self._trips)

    def _goes_back(self, keep: int | None = None) -> int | None:
        """How many tokens this model's jobs at rest can be taken back, the least its devices measured
        (``place.ModelFacts.back_at_rest``); None: any number, or nothing is kept. Where it is a number, each job is
        also kept as it stood when its prompt was read, and a kept job is used only so far back (``JobQueue``)."""
        said = [facts.back_at_rest() for (_, key), (facts, _) in self._cap.models.items() if key[0] == self._weights]
        return min((back for back in said if back is not None), default=None) if (self._keep if keep is None else keep) > 0 else None

    def _cannot_guess(self) -> str:
        """Why nothing is guessed for this model, if the guesser is there and that is so. The guesser writes a token a
        pass and, when the line chose otherwise, is taken back over several of its passes: a job of it must be taken
        back part of the way at any time (``place.ModelFacts.takes_back``), which is not so where a layer keeps a
        matrix, or only the last positions it looks at. (The main line takes back only guesses of the pass just read, which the layout weighs for the devices
        it lands on: ``assemble.given_back``.)"""
        if self._guesser is None:
            return ""
        small = self._guesser[0]
        if any(key[0] == small and not facts.takes_back for (_, key), (facts, _) in self._cap.models.items()):
            return (f"nothing is guessed: a job of the guesser {small} cannot be taken back any number of tokens (a layer "
                    "keeps a matrix, or only the last positions it looks at), and so not over the tokens it guessed that "
                    "did not hold")
        return ""

    def _beside(self, plan, agents) -> Assembled | None:
        """Where nothing else would guess: try the guesser beside the main line, taking turns. Whether that pays
        has to be measured with both in place, so they are put there, measured (requests wait those seconds), and
        the layout planned again from what was found; a pair that does not pay is not tried again. Returns the
        layout that guesses, or nothing."""
        if self._guesser is None:
            return None
        first = plan(None)
        stages = first.serving.plan.chosen.stages
        home, main, small = stages[0].device, self._ref, ChunkRef(self._guesser[0])
        pair = (home, model_key(main), model_key(small))
        if (first.serving.guesser is not None or len(stages) != 1 or first.serving.main_seats != 1
                or (home, model_key(small)) not in self._cap.models or pair in self._cap.guesses or pair in self._no_gain):
            return None
        if self._line_has_work() or not self._loaded():
            self._measure_later = True  # measuring takes the line's seat, and a job that asked for it meanwhile would fail
            return None  # (and a cold model is not loaded only to be measured: that waits for a request)
        self._cap.put_guess(home, main, small, GuessCosts(1.0, {2: 1.0}, 0.01, 0.99), Source(self._when(), given=True))  # so that it is placed at all
        try:
            trial = plan(None)
            if trial.serving.guesser is None or trial.serving.guesser_apart:
                return None  # no room beside the line
            open_queue(trial.serving, agents, trial.rule, keep=self._keep, goes_back=self._goes_back(), keep_common=self._common(), admitted=trial.admitted)
            line = [(agents[name], ref) for name, ref in line_of(trial.serving.plan)]
            costs = time_guessing(line, (agents[home], trial.serving.guesser[1]), self._prompts, clock=self._clock)
        except Exception:
            self._measure_later = True  # it could not be measured now: the layout without guessing, and another try later
            return None
        finally:
            self._cap.guesses.pop(pair, None)
        self._cap.put_guess(home, main, small, costs, Source(self._when()))
        made = plan(None)
        if getattr(made.rule, "guesses", 0):
            return made
        self._cap.guesses.pop(pair, None)  # it does not pay: the guesser is not kept beside the line for nothing
        self._no_gain[pair] = costs
        return None

    def _with_seats_for_checking(self, made: Assembled) -> Assembled:
        """The layout with one more slot on every helper, on the model it already holds, for checking answers in.
        The queue counts a helper's seats as its own, and a check that took one would have a job's copy refused
        there; in a slot of its own a check computes beside the copy and takes nothing from it but speed. The slot
        is part of the table from the start: a table without it, even for a moment, could not seat a check under way."""
        if self._check_share <= 0 or not made.serving.helpers:
            return made
        table = dict(made.serving.table)
        for name in made.serving.helpers:
            rows = table[name]
            table[name] = (*rows, Slot(f"{self._weights}{CHECKS}", 1, None, rows[0].chunks, room=rows[0].room))
        return replace(made, serving=replace(made.serving, table=table))

    def _checker(self, writers) -> tuple[str, list, list] | str:
        """A device to check an answer of these writers: its name, the line to ask, and (name, process, how it
        computes); or why there is none. It holds the whole model, wrote none of it, and computes as they do."""
        with self._lock:
            made, agents = self.made, dict(self._serving_agents)
        if made is None:
            return "no layout stands"
        key, wrote = model_key(self._ref), {(name, process) for name, process, _ in writers}
        why = "no other device holds the whole model"
        for name in self._check_order(sorted(made.serving.helpers)):
            if name not in agents or name in self.no_seat:
                why = f"{name} has no seat for checking: {self.no_seat.get(name, 'it has gone')}"
                continue
            one = (name, self._ids.get(name, ""), (self._cap.profiles.get((name, key)) or (None,))[0])
            if one[:2] in wrote:
                continue
            differently = self._cannot_follow(writers, [one])
            if differently:
                why = f"the only other holders compute differently ({differently})"
                continue
            return name, [(agents[name], next(iter(made.serving.table[name][0].chunks)))], [one]
        return why

    def _ended(self, answer: Carried) -> None:
        """An answer was given out whole: perhaps it is checked, later and elsewhere."""
        if self._check_share <= 0:
            return
        odds = self._check_share if self._check_rate is None else self._check_rate.share(name for name, _, _ in answer._devices)
        if self._check_draw() >= odds:
            return
        try:
            self._to_check.put_nowait(answer)
        except queue.Full:
            self.unchecked["too many were waiting to be checked"] = self.unchecked.get("too many were waiting to be checked", 0) + 1
            return
        with self._lock:
            if self._checking is None or not self._checking.is_alive():
                self._checking = threading.Thread(target=self._check_all, name=f"checks-{self._weights}", daemon=True)
                self._checking.start()

    def _check_all(self) -> None:
        while True:
            try:
                answer = self._to_check.get(timeout=5.0)
            except queue.Empty:
                return
            why = ("it changed lines while it was written" if answer.carries else
                   "a helper wrote it, and the main line is not asked to check" if answer.by_helper else None)
            found = why or self._checker(answer._devices)
            if isinstance(found, str):
                self.unchecked[found] = self.unchecked.get(found, 0) + 1
                continue
            name, line, _ = found
            try:
                result = recheck(line, f"check-{answer._job}", answer._tokens, answer._written, answer._sampling)
            except Exception as error:  # the checker went away, or was busy: nothing is concluded
                reason = f"the check could not be made ({type(error).__name__})"
                self.unchecked[reason] = self.unchecked.get(reason, 0) + 1
                continue
            self.checked[result.verdict] = self.checked.get(result.verdict, 0) + 1
            if self._check_rate is not None:
                self._check_rate.found([writer for writer, _, _ in answer._devices], name, result.verdict)
            if self.on_checked is not None:
                self.on_checked(answer._job, [writer for writer, _, _ in answer._devices], name, result)

    def holding(self) -> dict[str, tuple[int, int, int | None]]:
        """Per device of the layout that stands: the bytes of this model it has in memory now, the bytes the layout
        counts on there (which also cover what jobs will remember, so more than is in memory while idle), and the most
        the device says it holds now (None where it says nothing): on a card, what its driver leaves, which can shrink
        as the card fills.

        While the model is warming, what was found last is given and no device is asked: a device answers what it
        holds only once the load it is doing has ended, so asking held whoever says how the pool stands until the
        whole model was in, and the page saw nothing of the load (``Warmth.changed``)."""
        if self.warmth is not None and self.warmth.state == WARMING:
            return dict(self._held_last)
        with self._lock:
            made, agents = self.made, dict(self._serving_agents)
        if made is None:
            return {}
        planned, held = self.planned_bytes(made), {}
        for name in made.serving.table:
            try:
                live = agents[name].live()
            except Exception:
                continue
            mine = {ref for slot in made.serving.table[name] for ref in slot.chunks}
            held[name] = (sum(size for ref, size in live["loaded"].items() if ref in mine), planned.get(name, 0), live.get("device_room_bytes"))
        self._held_last = held
        return held

    def planned_bytes(self, made: Assembled) -> dict[str, int]:
        """What this layout counts on having on each device: the weights there, and what every seat's job and every
        job the main line keeps remember at full context."""
        serving, key = made.serving, model_key(self._ref)
        if serving.plan.chosen.ms_per_token is None:  # only the weights: what a job takes there is not known beforehand
            return {name: self._told[name]["bytes"] for name in serving.table if name in self._told}
        context, whole = self._placement.get("context_tokens", 2048), Stage("", 0, self._layers)
        planned: dict[str, int] = {}
        for stage in serving.plan.chosen.stages:
            planned[stage.device] = needs(self._cap.models[(stage.device, key)][0], stage, context, serving.main_seats + self._kept())
        for name, seats in serving.helpers.items():
            planned[name] = planned.get(name, 0) + needs(self._cap.models[(name, key)][0], whole, context,
                                                         seats + (1 if self._check_share > 0 else 0))  # and the seat for checking
        if serving.guesser is not None:
            name, small = serving.guesser
            facts = self._cap.models[(name, model_key(small))][0]
            planned[name] = planned.get(name, 0) + needs(facts, Stage("", 0, facts.layers), context, 1)
        return planned

    def look(self, present: Callable[[str], object | None], expected: Sequence[str],
             instance_of: Callable[[str], str | None] = lambda name: "",
             here: Callable[[str], bool] = lambda name: True, take_new: bool = True, settle: bool = True) -> list[str]:
        """See which of the expected devices are here now, and lay the model
        out again if that changed. ``present`` gives a handle to a device
        that has come and is not known here yet, or nothing; ``instance_of``
        tells which process holds a name now, so that a device replaced by
        another under its name is taken for the new one it is; ``here``
        says at once that a device has gone, where asking the device itself
        would wait for it. Returns what happened, for whoever keeps a log.

        Devices that have gone are seen to first and the model laid out
        without them, before any newcomer is surveyed: a survey loads a
        model and can take minutes, and those already served should not
        wait for it. A device that cannot be taken is said once and not
        tried again until another process comes under its name. With
        ``take_new`` false, only departures are seen to."""
        with self._looking:
            happened = self._look(present, expected, instance_of, here, take_new, settle)
            if not happened:
                happened = self._pace()
        if self.warmth is not None:  # no request for a while: the devices let the model go
            with self._lock:
                devices = list(self._serving_agents.values())
            if self.warmth.look(devices, self._line_has_work()):
                happened = [*happened, f"{self._weights} let go: no request for {self.warmth.idle_after:.0f} s"]
        return happened

    def settle(self) -> list[str]:
        """Lay the model out over newcomers that were taken in with ``settle`` false. With several models, each
        takes every newcomer in before any is laid out over it: a survey wants the device to itself."""
        with self._looking:
            if not self._unsettled:
                return []
            self._unsettled = False
            try:
                made = self.lay_out()
                return [f"PUT OFF the new layout for what is being written: {self.put_off}" if self.put_off else "PLACED " + said(made)]
            except Exception as error:
                return [f"CANNOT SERVE: {str(error) or type(error).__name__}"]

    def again(self) -> list[str]:
        """Lay the model out once more where everything stands, and say so only if that changed anything. With several
        models this is how an earlier one learns which devices a later one's main line took, and stops being helped by them."""
        with self._looking:
            if self.made is None:
                return []
            before = said(self.made)
            try:
                now = said(self.lay_out())
            except Exception as error:
                return [f"CANNOT SERVE: {str(error) or type(error).__name__}"]
            return [] if now == before else ["PLACED " + now]

    def _look(self, present, expected, instance_of, here, take_new, settle) -> list[str]:
        happened = []

        def lay_out_again() -> None:
            before = self.put_off
            try:
                made = self.lay_out()
                if not self.put_off:
                    happened.append("PLACED " + said(made))
                elif not before:
                    happened.append(f"PUT OFF the new layout for what is being written: {self.put_off}")
            except Exception as error:
                happened.append(f"CANNOT SERVE: {str(error) or type(error).__name__}")

        # A job learns that its line is lost as soon as a device of it is given up or hung up on, which is before the
        # layout without that device stands: until it does, a job that asks is told to wait (``Carried._carry``).
        self._seen_to.clear()
        try:
            with self._lock:
                known = dict(self._agents)
            gone: set[str] = set()
            for name, agent in known.items():
                try:
                    if not here(name):
                        raise LineLost("it has no connection open here any more")
                    getattr(agent, "agent", agent).table  # asked of the device itself, not what the pool keeps for it
                    now = instance_of(name)
                    if now is not None and now != self._ids.get(name, now):
                        raise LineLost("another process came under its name")
                except Exception as error:
                    self.remove(name)
                    happened.append(f"LEFT {name} ({type(error).__name__})")
                    gone.add(name)
            if gone and self.made is not None:
                # A job talks to the first device of its line only. When a later one has gone, that first device goes on
                # waiting for it and the job waits with it, knowing nothing: until its device gives up, or, if the one
                # that went comes back in time, for good, on a line whose rows are no longer there. So every device of a
                # line that lost one is hung up on: the jobs on it learn now that their line is lost, and are carried.
                line = [name for name, _ in line_of(self.made.serving.plan)]
                if gone & set(line):
                    for name in line:
                        cut = getattr(self._serving_agents.get(name), "cut", None)
                        if name not in gone and cut is not None:
                            cut()
            if happened:
                lay_out_again()
        finally:
            self._seen_to.set()
        came = False
        for name in expected if take_new else ():  # without newcomers: for a job that waits, which a survey would hold up
            with self._lock:
                if name in self._agents:
                    continue
            agent = present(name)
            instance = instance_of(name) or ""
            if agent is None:
                self._refused = {key: why for key, why in self._refused.items() if key[0] != name}  # gone: next time it is tried anew
                self._refused_beside = {key: others for key, others in self._refused_beside.items() if key[0] != name}
                continue
            if (name, instance) in self._refused:
                beside = self._refused_beside.get((name, instance))
                if not beside.isdisjoint(self.devices()) if beside else self._clock() < self._again_at.get((name, instance), float("inf")):
                    continue
                del self._refused[(name, instance)]  # what stood in its way has gone, or it may be reachable now
            try:
                self.add(name, agent, instance)
                happened.append(f"CAME {name}")
                if name in self.without_guesser:
                    happened.append(f"  - {name} will not hold the guesser: {self.without_guesser[name]}")
                if name in self.only_guesser:
                    happened.append(f"  - {name} holds the guesser only: {self.only_guesser[name]}")
                if name in self.probed:
                    happened.append(f"  - {name} {self.probed.pop(name)}")
                if name in self.sharing:
                    happened.append(f"  - {name} serves one job at a time (not measured sharing passes: {self.sharing[name]})")
                if name in self.curves_said:
                    happened.append(f"  - {name} sharing passes: {self.curves_said.pop(name)}")
                came = True
            except Exception as error:
                self._refused[(name, instance)] = str(error) or type(error).__name__
                self._refused_beside.pop((name, instance), None)
                if isinstance(error, NotBeside):
                    self._refused_beside[(name, instance)] = error.others
                if isinstance(error, (TransportError, OSError)):  # not its answer but the way to it: tried again in a while
                    self._again_at[(name, instance)] = self._clock() + TRY_AGAIN
                else:
                    self._again_at.pop((name, instance), None)
                happened.append(f"COULD NOT TAKE {name}: {self._refused[(name, instance)]}")
        if came and settle:
            lay_out_again()
        elif came:
            self._unsettled = True
        elif not happened and self.put_off:
            lay_out_again()
        elif not happened and self._measure_later and not self._line_has_work():
            self._measure_later = False  # what was put off while the line had work
            lay_out_again()
        elif not happened and self.made is None and self.devices() and self._clock() >= self._lay_out_again_at:
            # Not served though devices are here: what stood in the way (work a device was still finishing, memory
            # not yet given back) may have passed. Tried again every so often, and said only when it comes out otherwise.
            self._lay_out_again_at = self._clock() + LAY_OUT_AGAIN_S
            before = self.why_not
            lay_out_again()
            # Otherwise: by the reason kept, not by the line's words. The line carries the layout's own error, the
            # reason kept may be said of another context than that error is (the shortest, where none is held), and
            # the two never read the same then: it was said again at every try.
            if happened and happened[-1].startswith("CANNOT SERVE: ") and self.made is None and self.why_not == before:
                happened.clear()
        return happened

    def submit(self, job: str, tokens: Sequence[int], max_tokens: int, sampling: Sampling = Sampling(),
               stop: Collection[int] = (), kind: str = "interactive", behind: int = 0, machines: Collection[str] | None = None,
               within=None, taken_for: int | None = None, caller: str = "", opening: int = 0, begins: int = 0):
        """What a queue's ``submit`` is, on the queue that stands now. If the
        line the job is being written on is lost, the job goes on over the
        layout that stands next (``Carried``).

        An interactive job is refused (``Busy``) when every seat is taken and
        the wait for one is reckoned longer than ``busy_after`` seconds: its
        caller is told when to come back, rather than kept until it gives up.
        A batch job waits however long it takes.

        ``taken_for``: the positions its length was checked against (the context now, where not said). The model may
        be laid out for fewer between that check and this, or while it is written: see ``_start``."""
        if kind != "batch" and self._busy_after > 0:
            with self._lock:
                queue = self.queue
            wait = None if queue is None else queue.expected_wait()
            if wait is not None and wait > self._busy_after:
                raise Busy(f"every seat of {self._weights} is taken, and the wait for one is reckoned at {wait:.0f} s",
                           retry_after=max(1, round(wait)))
        answer = Carried(self, job, tokens, max_tokens, sampling, stop, kind, behind, machines, within, taken_for, caller, opening, begins)
        return answer if self._carry_wait > 0 else answer.first

    @property
    def scored(self) -> int | None:
        """How many tokens the model scores, where a device that chooses within a set of them has said (the length of
        a set): the model's, whichever device said it."""
        key = model_key(self._ref)
        return next((facts.scored for (_, k), (facts, _) in list(self._cap.models.items())
                     if k == key and getattr(facts, "scored", None) is not None),
                    next((told["scored"] for told in list(self._told.values()) if told.get("scored") is not None), None))

    def chooses_within(self) -> bool:
        """Whether the layout that stands now can keep an answer to a form (its main line's last device chooses
        within a set of tokens)."""
        with self._lock:
            queue = self.queue
        return queue is not None and queue.chooses_within()

    def not_kept(self) -> tuple[int, str]:
        """How many read prompts the queue that stands could not keep, and why the last could not."""
        with self._lock:
            queue = self.queue
        return (0, "") if queue is None else (queue.not_kept, queue.not_kept_why)

    def forget_caller(self, caller: str) -> int:
        """Let go of all that is kept of this caller's conversations: it may no longer ask. How many states it was."""
        with self._lock:
            queue = self.queue
        return 0 if queue is None else queue.forget_caller(caller)

    def draws_narrowed(self) -> bool:
        """Whether the layout that stands now can draw with more than a temperature (its main line's last device
        says it does: ``Sampling.narrowed``). With no layout standing nothing can be said of it: ``LineLost``, as a
        job put in now would be told, not a no that reads as "the devices never draw so"."""
        with self._lock:
            queue = self.queue
        if queue is None:
            raise self._not_served()
        return queue.draws_narrowed()

    def _not_served(self) -> NotServed:
        """That no layout stands, with why; where machines hold their devices back for memory, that and when they look
        again, which is what whoever asks can wait for or do something about."""
        with self._lock:
            why, cause = self.why_not, self.why_not_briefly
        try:  # only where devices are what is missing: a context too long, say, no machine's memory changes
            aside = aside_briefly(self.held_machines()) if self.held_machines and (not self.devices() or self.missing) else ""
        except Exception:  # noqa: BLE001 - what the machines say cannot be had: said without it
            aside = ""
        return NotServed(f"no layout of {self._weights} stands: {why}" + (f" ({aside})" if aside else ""), cause=aside or cause)

    def _to_warm(self, made: Assembled) -> tuple[list, set[str]]:
        """The devices a layout loads the model on, and the names of those a job waits for: it is written on the main
        line (and whatever guesses for it)."""
        with self._lock:
            devices = [self._serving_agents[n] for n in made.serving.table if n in self._serving_agents]
        return devices, {name for name, _ in line_of(made.serving.plan)} | ({made.serving.guesser[0]} if made.serving.guesser else set())

    def load_ahead(self) -> str:
        """Someone is about to ask: a cold model that is laid out starts loading (``Warmth.ahead``). Returns where it
        then stands. One not laid out now (its owner has paused lending, or uses the machine, or memory is short: the
        units are taken away then, whether or not the model is loaded) is left so, and nothing is moved for it."""
        if self.warmth is None:
            return WARM
        with self._lock:
            made = self.made if self.queue is not None else None
        if made is not None and self.warmth.ahead(*self._to_warm(made)):
            return WARMING
        return self.warmth.state

    def _start(self, job: str, tokens, max_tokens, sampling, stop, kind, behind: int = 0, machines=None, within=None,
               prompt_ends: int | None = None, taken_for: int | None = None,
               caller: str = "", opening: int = 0, begins: int = 0):
        """Put a job in the queue that stands; the answer, the devices of the line it is written on, and that queue. ``taken_for``:
        how many positions the model was served for when the job's length was looked at. Where the layout that stands
        now is for fewer, the job is held to those: one with no room left to answer is refused (``TooLongNow``) before
        anything of it is read, and an answer ends where the layout's positions do."""
        with self._lock:
            queue, made, context = self.queue, self.made, self.context
        if queue is None:
            raise self._not_served()
        most = max_tokens
        if taken_for is not None and context < taken_for:
            if len(tokens) >= context:
                raise TooLongNow(len(tokens) if prompt_ends is None else prompt_ends, context)
            most = min(max_tokens, context - len(tokens))
        if self.warmth is not None:  # a cold model is loaded on its devices first, and the job waits for it
            devices, needed = self._to_warm(made)
            began = time.monotonic()
            try:
                self.warmth.asked(devices, needed)
            except Exception as error:  # noqa: BLE001 - a device that would not load: as a line lost, carried or failed as one
                raise LineLost(f"{self._weights} could not be loaded: {error}") from error
            waited = time.monotonic() - began
            if waited >= 0.05:  # this job waited for the model to load: said with who wrote it (``Carried.served_by``)
                self.load_waits[job] = waited
        key = model_key(self._ref)
        # Who wrote it is kept as the process and how it computes, not as a name: a name can be
        # another machine by the time the job is carried on.
        line = [(name, self._ids.get(name, ""), (self._cap.profiles.get((name, key)) or (None,))[0]) for name, _ in line_of(made.serving.plan)]
        try:
            answer = queue.submit(job, tokens, most, sampling, stop, kind, behind, machines,
                                  **({"within": within} if within is not None else {}),
                                  **({"prompt_ends": prompt_ends} if prompt_ends is not None else {}),
                                  **({"caller": caller} if caller else {}),
                                  **({"opening": opening} if opening else {}),
                                  **({"begins": begins} if begins else {}))
        except LineLost:
            if not self.replaced(queue):
                raise
            return self._start(job, tokens, max_tokens, sampling, stop, kind, behind, machines, within, prompt_ends, taken_for=taken_for,
                               caller=caller, opening=opening, begins=begins)
        self.working_changed()
        return answer, line, queue

    @staticmethod
    def _cannot_follow(before, after) -> str:
        """Why what the devices ``before`` wrote may not be taken for what the
        devices ``after`` would have written; empty if it may. Each is (name,
        process, how it computes) as it was when its line took the job. The
        rule is the one for handing work between devices at all
        (``tolerance.why_not``); the same process is itself."""
        for old_name, old_id, old in before:
            for new_name, new_id, new in after:
                if (old_name, old_id) != (new_name, new_id):
                    why = why_not(old, new, Within())
                    if why:
                        return f"{old_name} and {new_name}: {why}"
        return ""

    def replaced(self, queue) -> bool:
        """Whether another layout stands now than the one this queue was opened for, or none does. Under the lock, so
        that one being made has been made: its devices let go of the old one's rows before the new queue stands."""
        with self._lock:
            return self.queue is not queue

    def _forget(self, job: str) -> None:
        """Have every device here stop and forget a job, without waiting for any of them."""
        with self._lock:
            agents = list(self._agents.values())
        for agent in agents:
            try:
                agent.drop(job, stop=True)
            except Exception:
                pass  # it never had it, or it has gone too


CALLS_PUT_OFF_S = 600.0  # a call to a tool still being written after this long is not waited for any more
PUT_OFF_S = 180.0  # a layout put off this long for what is written has the line that stands start nothing more
ROOM_WAIT_S = 1.0  # a job its device had no room for is put in again after this long


class Interrupted(LineLost):
    """An answer that cannot go on: every device that serves its model has gone (most often held for its owner: paused,
    a full screen, the battery). ``held`` says which machines are held and why, as their hosts last said."""

    def __init__(self, message: str, held: dict | None = None, held_for: dict | None = None) -> None:
        super().__init__(message)
        self.held, self.held_for = dict(held or {}), dict(held_for or {})  # machine -> why in words; machine -> its code


def curve_said(timing) -> str:
    """A measured curve in one line: for each count, ms per token per job (each run's, when they were several) and
    the share of its speed alone each job keeps, the count where the doubling stopped last."""
    curve, parts = timing.curve, []
    for n in sorted(curve.ms_per_token):
        runs = sorted(timing.samples.get(n, ()))
        spread = "" if len(runs) < 2 else " (" + ", ".join(f"{ms:.1f}" for ms in runs) + ")"
        parts.append(f"{n}: {curve.ms_per_token[n]:.1f} ms{spread}, {curve.share_of_alone(n):.0%}")
    return "; ".join(parts)


PACE_EVERY_S = 15.0  # seconds between looks at the main line's pace
BUSY_OTHERWISE = 0.1  # a device that spent more of the slow stretches than this on other work of ours is not blamed
QUIET_AFTER_MOVE_S = 600.0  # after the model was moved for a slow device: moving it costs a load, so not again before this
STILL_WAITING_S = 2.0  # seconds between looks at the start while the devices that came cannot serve any model yet
LAY_OUT_AGAIN_S = 15.0  # seconds between tries at laying out a model that is not served though devices are here


class StillWriting(Exception):
    """A layout is not made now: a device writes more answers than it would have seats for."""


class NotBeside(AgentError):
    """A device cannot be taken in beside ``others``, which are here: it can be once they have gone."""

    def __init__(self, why: str, others) -> None:
        super().__init__(why)
        self.others = frozenset(others)


def no_room_here(error: Exception, waited: float | None) -> NoRoomHere:
    """What a job no device had room for is told as: the device's words without the job's name (it is no news to
    the caller), and the numbers in them, where it said them (a card's: "… to remember 4096 positions (it stands at
    2048 tokens read)"). ``waited``: for how long room was waited for; None where there was nothing to wait for."""
    said = re.sub(r"^\S+: ", "", str(error))
    positions, read = re.search(r"remember (\d+) positions", said), re.search(r"(?:stands|stood) at (\d+) tokens read", said)
    how = "and nothing else is on its devices that could give some back" if waited is None else f"within {waited:.0f} s"
    return NoRoomHere(f"no device had room for this request {how}: {said}",
                      int(positions.group(1)) if positions else None, int(read.group(1)) if read else None)


class Stretch:
    """What was done for an answer on one line: ``after`` tokens of it were already written when it came there."""

    def __init__(self, after: int) -> None:
        self.after, self.read_to = after, 0  # ``read_to``: how far its text was read, as the line said
        self.main = self.helped = 0  # tokens the main line, and a helper, wrote of it (not the one it ends on)
        self.began: str | None = None  # who wrote the first of them

    def wrote(self, by_helper: bool, ends: bool) -> None:
        self.began = self.began or ("helper" if by_helper else "main")
        if not ends:
            self.helped += by_helper
            self.main += not by_helper

    def did(self, put_in: int, reused: int, helper: str | None, line: Mapping[str, int]) -> dict[str, int]:
        """Layers times tokens, by device: ``line`` says the layers of each device of the main line; a helper holds all
        of them. The text is read by whoever wrote the first token after it; before one, as far as it was read."""
        main, helped = self.main, self.helped
        if self.began == "helper":
            helped += put_in
        else:
            main += max(0, (put_in if self.began else self.read_to) - reused)
        found = {device: layers * main for device, layers in line.items() if main}
        if helped and helper:
            found[helper] = found.get(helper, 0) + sum(line.values()) * helped
        return found


class Carried:
    """An answer that outlives the line it was being written on.

    When that line is lost (a device of it went away), the prompt and every
    token already given out are put in the layout that stands next, as a new
    job with the tokens that are still owed, and the answer goes on from
    there. Nothing given out is taken back or given twice. A choice by
    sampling depends on the seed and the position only, so it is the choice
    the first line would have made at that position, as far as the two
    lines compute alike.

    That last condition is checked: the devices of the new line must be
    ones whose work may be used for the old line's (the same rule as for a
    helper or a cut), or the answer fails as it would have without this. It
    also fails once it has been carried ``most_carries`` times, or when no
    layout takes it within ``carry_wait`` seconds of a loss. Only the loss
    of a line is answered this way, a line replaced by another layout among
    them (``Pool.replaced``); any other error is the job's own and is raised
    at once.

    While waiting, the reader gets nothing: a carried answer is later than
    the line alone would have been, by the time it takes to notice, to lay
    the model out again and to read the text so far once more."""

    def __init__(self, pool: Pool, job: str, tokens, max_tokens: int, sampling, stop, kind: str, behind: int = 0,
                 machines=None, within=None, taken_for: int | None = None,
                 caller: str = "", opening: int = 0, begins: int = 0) -> None:
        self._taken_for = pool.context if taken_for is None else taken_for
        self._caller = caller  # whose it is: also on the line it is carried to, what is kept of it is that caller's alone
        self._pool, self._job, self._tokens, self._most = pool, job, list(tokens), max_tokens
        self._opening = opening  # how many of its prompt's last tokens open the answer
        self._begins = begins  # how many of its first tokens any conversation with the same instructions and tools begins with
        self._within = within  # its calls kept to their grammar: carried on only between calls
        self._sampling, self._stop, self._kind, self._behind = sampling, frozenset(stop), kind, behind
        self._machines = machines  # where its content may go: every line it is carried to is held to it too
        self._written: list[int] = []
        self._first_at: float | None = None  # when the first token was given out
        self._closed = False
        # Its reader may close it from another thread (its caller went away) while it is being put in another line:
        # the close and the change of line are taken one at a time, so the new line's job is never left unread.
        self._switching = threading.Lock()
        self.by_helper = False  # a helper's copy wrote it
        self.helper: str | None = None  # which helper
        self.carries = 0  # how often this answer changed lines
        self.room_waits = 0  # how often it was put in again after a device had no room for it
        self.stepped_aside = 0  # how often it gave its seat up for an interactive job and was put in again
        self._room_waited = 0.0  # seconds spent so, in all
        self._refused: tuple[float, int] | None = None  # when it was last put in again for room, and how many tokens it had written then
        self.stalled = 0.0  # seconds it spent between lines
        self._name = job
        self.first, self._devices, self._queue = pool._start(job, self._tokens, max_tokens, sampling, stop, kind, behind, machines, within, taken_for=self._taken_for,
                                                              caller=caller, opening=opening, begins=begins)
        self.load_wait = pool.load_waits.pop(job, 0.0)
        self._answer = self.first
        self.most = self.first.most  # how many tokens it may write: fewer than asked where its layout has no room for them
        self._made = pool.made  # the layout it is written on (another one after a carry)
        if within is not None:
            with pool._forms_lock:
                pool._forms.add(self)
        self._tallying = threading.Lock()
        self._stretch = Stretch(0)  # what was done for it on the line it is on (``_tally``)

    def in_a_call(self, queue) -> bool:
        """Whether it is being written over ``queue`` and stands in the middle of a call to a tool, as far as it was read."""
        return (self._queue is queue and self._name in queue.writing() and self._within.open_after(list(self._written)))

    @property
    def reused(self) -> int:
        """How many tokens of the prompt were not read again where it was first put in (``Answer.reused``)."""
        return getattr(self.first, "reused", 0)

    def __iter__(self) -> Carried:
        return self

    def __next__(self) -> tuple[int, bool] | Reading:
        while True:
            if self._closed:
                raise StopIteration
            try:
                item = next(self._answer)
            except StopIteration:
                self._whole()
                raise
            except (TransportError, LineLost, NoRoom, Yielded) as error:  # its line is lost, its device has no room for it now, or it stepped aside
                try:
                    self._carry(error)
                except StopIteration:
                    self._whole()
                    raise
                except BaseException as last:
                    self._failed(last)
                    raise
                continue
            except BaseException as error:
                if not isinstance(error, (AgentError, EngineError)) or not self._pool.replaced(self._queue):
                    self._failed(error)  # the job's own error: it is not carried, and it is said
                    raise
                # Its line was replaced under it, by a device that came (the model cut anew) as well as by one that
                # went: a device still here refuses what it no longer holds, which is this line lost, not the job's fault.
                try:
                    self._carry(error)
                except StopIteration:
                    raise
                except BaseException as last:
                    self._failed(last)
                    raise
                continue
            if isinstance(item, Reading):
                self._stretch.read_to = max(self._stretch.read_to, item.done)
                if self._written:
                    continue  # carried on after it began to write: its new line reads it all again, which is not news
                return item  # how far its prompt has been read, before anything of it is written
            token, by_helper = item
            self._written.append(token)
            self._stretch.wrote(by_helper, token in self._stop)
            if self._first_at is None:
                self._first_at = self._pool._clock()
            if by_helper and not self.by_helper:
                self.helper = getattr(self._answer, "helper", None)
            self.by_helper = self.by_helper or by_helper
            if token not in self._stop:  # the token it ends on is not one it wrote, as the caller is told (``usage``)
                self._pool.counted("tokens")
            return token, by_helper

    def _tally(self) -> None:
        """Count what each device did for this answer on the line it is on, once, as it leaves that line: its end, its
        failure, its caller gone, or a carry. The layers a device holds times the tokens it read and wrote; what the line
        remembered is not read, so not counted. Each token is counted for whoever's token was used: what a helper's
        copy and the main line both computed is counted once. An answer never fails for this."""
        with self._tallying:
            stretch, self._stretch = self._stretch, Stretch(len(self._written))
        try:
            if self._made is not None:
                put_in = len(self._tokens) + stretch.after  # the text it began this line with
                self._pool.worked(stretch.did(put_in, getattr(self._answer, "reused", 0), getattr(self._answer, "helper", None),
                                              {s["device"]: s["last"] - s["first"] + 1 for s in stages_of(self._made)}))
        except Exception as error:  # noqa: BLE001 - a count for the pool's record: the answer goes on without it
            print(f"WORK of {self._job} not counted: {type(error).__name__}: {error}", flush=True)

    def _whole(self) -> None:
        """It was given out whole: to its end, to its limit, or to where the positions of a shorter layout end."""
        if self._closed:
            return
        self._closed = True
        self._tally()
        took = None if self._first_at is None else self._pool._clock() - self._first_at
        self._pool.wrote_on([name for name, _, _ in self._devices],
                            (len(self._written) - 1) / took if took and len(self._written) > 1 else None)
        self._pool._ended(self)
        self._pool.working_changed()

    def _failed(self, error: BaseException) -> None:
        self._tally()
        if not self._closed:
            self._pool.counted("failed", type(error).__name__)
            self._pool.working_changed()
        if not self._closed and self._pool.on_failed is not None:
            self._pool.on_failed(self._job, error)

    def _carry(self, error: Exception) -> None:
        """Put the answer in the layout that stands, after its line was lost or, with ``NoRoom``, after its device had no
        room for it: then nothing is lost, so the job is put in again after a moment (another job may have ended, or the
        layout may have changed), for at most ``carry_wait`` seconds of such waits in all, and that is not a carry.
        What it read over again before a refusal that followed with nothing more written is such a wait as well."""
        pool = self._pool
        # A batch job that stepped aside for an interactive one is put in again at once, behind it, and waits as long
        # as it takes: nothing has gone wrong, and the rule decides when it goes on.
        stepped = isinstance(error, Yielded)
        room = isinstance(error, NoRoom) or stepped
        if len(self._written) >= self._most or (self._written and self._written[-1] in self._stop):
            raise StopIteration  # everything owed was given out already
        if self._within is not None:
            if self._within.open_after(self._written):
                # Where a call stands is not carried to the new line, which would write the rest of it freely.
                raise LineLost(f"a call to a tool was being written when this answer had to go on elsewhere ({error})") from error
            self._within.carried(self._written)  # the new line's writing is read after it (where the thinking ended)
        if not room and self.carries >= pool._most_carries:
            raise LineLost(f"the line was lost {self.carries + 1} times while this was being written; the last time: {error}") from error
        if room and not stepped:
            # Refused because what it remembers cannot grow, having read some, with nothing else on its devices:
            # put in again it would read all of that over again and be refused where it was. (A prompt of 128K
            # tokens on a card with room for 65,536 positions was read twice, nine minutes each time, before its
            # caller heard.) It is told now.
            told = no_room_here(error, None)
            if told.positions is not None and told.read and pool._nothing_to_wait_for(self._name):
                raise told from error
        began = pool._clock()
        if room and not stepped and self._refused is not None and len(self._written) == self._refused[1]:
            # Put in again, it was refused again with nothing more written: what it read over again was waiting too.
            # (A prompt of 2,500 tokens that a card had no room for past 2,048 was read again every second of the
            # wait, a minute each time, and its caller heard nothing for as long as it stayed.)
            self._room_waited += max(0.0, began - self._refused[0])
        try:
            while not self._closed:
                if room and not stepped and self._room_waited + pool._clock() - began >= pool._carry_wait:
                    raise no_room_here(error, pool._carry_wait) from error
                if not room and pool._clock() - began >= pool._carry_wait:
                    raise LineLost(f"no layout took this job on within {pool._carry_wait:.0f} s of losing its line ({error})") from error
                if not room and not pool.devices() and pool._clock() - began >= pool._alone_wait:
                    found = pool.held_machines() if pool.held_machines else {}
                    held = {m: (h["why"] if isinstance(h, dict) else h) for m, h in found.items()}
                    codes = {m: h.get("for") for m, h in found.items() if isinstance(h, dict) and h.get("for")}
                    raise Interrupted(f"no device that serves this model is here ({error})"
                                      + (": " + "; ".join(f"{m}: {why}" for m, why in sorted(held.items())) if held else ""),
                                      held, codes) from error
                if stepped:
                    pass
                elif room:
                    time.sleep(ROOM_WAIT_S)
                elif pool.on_loss is not None and not pool.looking_now():
                    pool.on_loss()  # look now, do not wait for the next round
                else:
                    # Someone is looking already. This job may know of its loss from that very look, which gives a
                    # device up and hangs up on its line before it lays the model out without it: put in now, the
                    # job would go onto the line it just lost and lose it again. So it waits until that look has
                    # seen to those that left (not for the newcomers it may go on to take in, which can be minutes).
                    pool.departures_seen_to(max(0.0, pool._carry_wait - (pool._clock() - began)))
                try:
                    name = f"{self._job}+{self.carries + self.room_waits + self.stepped_aside + 1}"
                    answer, devices, queue = pool._start(name, [*self._tokens, *self._written], self._most - len(self._written),
                                                  self._sampling, self._stop, self._kind, self._behind, self._machines,
                                                  self._within, prompt_ends=len(self._tokens), taken_for=self._taken_for,
                                                  caller=self._caller, opening=self._opening, begins=self._begins)
                except TooLongNow:
                    if not self._written:
                        raise  # as it would be told were it sent now
                    self.most = len(self._written)  # it filled the positions there are: it ends there, as at its limit
                    raise StopIteration from None
                except LineLost as nothing_stands:
                    if room:
                        continue
                    if pool._clock() - began >= pool._carry_wait:
                        raise LineLost(f"no layout took this job on within {pool._carry_wait:.0f} s of losing its line "
                                       f"({error}): {nothing_stands}") from error
                    time.sleep(0.5)
                    continue
                why = pool._cannot_follow(self._devices, devices)
                if why:
                    answer.close()
                    raise LineLost(f"the line was lost ({error}) and the one that stands now may not carry on from it: {why}") from error
                with self._switching:
                    closed = self._closed
                    if not closed:
                        self._tally()
                        self.most = len(self._written) + answer.most
                        self._answer, self._devices, old, self._name, self._made, self._queue = answer, devices, self._name, name, pool.made, queue
                if closed:  # closed from elsewhere while this was being put in: it has no reader
                    answer.close()
                    break
                pool._forget(old)  # whatever of the old job is left on devices that are still here
                if stepped:
                    self.stepped_aside += 1
                    return
                if room:
                    self.room_waits += 1
                    return
                self.carries += 1
                pool.counted("carried")
                if pool.on_carried is not None:
                    pool.on_carried(self._job, self.carries, pool._clock() - began, str(error))
                return
            raise StopIteration
        finally:
            self.stalled += pool._clock() - began
            if room and not stepped:
                self._room_waited += pool._clock() - began
                self._refused = (pool._clock(), len(self._written))

    @property
    def served_by(self) -> dict | None:
        """Who wrote it: the layout it was last written on (each device and its layers), the helpers of that layout,
        whether a helper's copy wrote it, and how often it changed lines."""
        made = self._made
        if made is None:
            return None
        # What each computes the model in (``Engine.numerics``): two that say the same write the same.
        computes = {name: profile.precision for name, _, profile in self._devices if profile is not None}
        return {"layers": [{**s, **({"computed_as": computes[s["device"]]} if s["device"] in computes else {})} for s in stages_of(made)], "helpers": sorted(made.serving.helpers), "by_helper": self.by_helper,
                **({"helper": self.helper} if self.by_helper and self.helper else {}),
                "carries": self.carries, **({"load_ms": round(self.load_wait * 1000)} if getattr(self, "load_wait", 0) else {})}

    def close(self) -> None:
        """Stop reading: the job leaves the line, and nothing is put in another."""
        with self._switching:
            if not self._closed:
                self._tally()
            self._closed = True
            answer = self._answer
        answer.close()
        self._pool.working_changed()


class Several:
    """Several models over the same devices, each with a pool of its own,
    looked at together.

    One look does, in this order: the devices that have gone, for every
    model, each laid out again without them; then every newcomer taken in
    by every model (a survey wants the device to itself, so no model is
    laid out over a newcomer while another still has to survey it); then
    each model laid out, in the order the models were given. That order is
    also who gets room first: a later model is given what the earlier ones
    left, and none takes room back from another.

    A device on one model's main line is not made a helper or a guesser
    for another: that would make the first model later than it is alone.
    Since an earlier model is laid out before a later one has a line, every
    model is laid out once more at the end of a look in which anything
    happened."""

    def __init__(self, pools: Mapping[str, Pool], book: Book) -> None:
        self.pools, self._book, self._lock = dict(pools), book, threading.Lock()
        self._in_line: set[tuple[str, str]] = set()  # (name, process) whose table was set to what the book says when it came
        self._seen_to = threading.Event()  # as a pool's, over all of them: a device that went may be on several lines
        self._seen_to.set()
        for pool in self.pools.values():
            pool.looking_now = self._lock.locked
            pool.departures_seen_to = self._seen_to.wait

    def look(self, present: Callable[[str], object | None], expected: Callable[[], Sequence[str]],
             instance_of: Callable[[str], str | None] = lambda name: "", here: Callable[[str], bool] = lambda name: True,
             take_new: bool = True) -> list[str]:
        """``Pool.look`` for all of them; ``expected`` is asked again after the departures. Each line says which model it is about, when there is more than one."""
        def by(model: str, lines: Sequence[str]) -> list[str]:
            return [f"[{model}] {line}" if len(self.pools) > 1 else line for line in lines]

        seen: dict[str, bool] = {}

        def here_once(name: str) -> bool:  # one device, asked once a look, however many models use it
            if name not in seen:
                seen[name] = here(name)
            return seen[name]

        def once_more() -> list[str]:
            # A model laid out before another had its line may have helpers on that line. Once every
            # line stands, each is laid out again; one that nothing changed for keeps its queue.
            return [line for model, pool in self.pools.items() for line in by(model, pool.again())] if len(self.pools) > 1 else []

        with self._lock:
            happened: list[str] = []
            # Those that left first, for every model, and every model laid out without them (and once more, see above):
            # a job that lost its line to one of them waits for that, whichever model's turn told it (``Carried._carry``).
            self._seen_to.clear()
            try:
                before = {name for pool in self.pools.values() for name in pool.devices()}
                for model, pool in self.pools.items():
                    happened += by(model, pool.look(lambda name: None, (), instance_of, here_once, take_new=False))
                for name in before - {name for pool in self.pools.values() for name in pool.devices()}:
                    self._book.forget(name)  # gone for every model: nothing is recorded as being on it
                    self._in_line = {process for process in self._in_line if process[0] != name}  # and if it is back, it is asked again
                if happened:
                    happened += once_more()
            finally:
                self._seen_to.set()
            came: list[str] = []
            if take_new:
                names = expected()
                known = {name for pool in self.pools.values() for name in pool.devices()}
                back: set[str] = set()  # devices no model has: what they still hold from before is cleared, once

                for model, pool in self.pools.items():
                    def share(name: str, model: str = model):
                        agent = present(name)
                        if agent is not None and name not in known and name not in back:
                            back.add(name)
                            process = (name, instance_of(name) or "")
                            if process not in self._in_line:  # once for a process: one that is never taken in is not asked at every look
                                try:
                                    self._book.bring_in_line(name, agent)
                                    self._in_line.add(process)
                                except Exception:
                                    pass  # it cannot be reached or will not: taking it in says so, with the reason
                        return None if agent is None else self._book.share(name, agent, model)

                    came += by(model, pool.look(share, names, instance_of, here_once, settle=False))
                for model, pool in self.pools.items():
                    came += by(model, pool.settle())
            if came:
                came += once_more()
            return happened + came

    def devices(self) -> list[str]:
        return sorted({name for pool in self.pools.values() for name in pool.devices()})


TRY_AGAIN = 30.0  # seconds until a device that could not be reached when it came is tried once more
CHECKS = " (checks)"  # how the slot a helper checks answers in is named, after the model
MOST_WAYS = 300_000  # ways of laying a line out that are weighed in one go before the search is narrowed


def ways(devices: int, stages: int, places: int) -> int:
    """How many ways there are to lay a line over ``stages`` of ``devices`` with ``places`` places to cut."""
    return math.perm(devices, stages) * math.comb(places, stages - 1)


def stages_of(made: Assembled) -> list[dict]:
    """Where a layout puts the model's layers, device by device, counted from 1 and both ends included."""
    return [{"device": s.device, "first": s.first_layer + 1, "last": s.last_layer} for s in made.serving.plan.chosen.stages]


def pace_said(weights: str, stretch, stages) -> str:
    """One stretch of a main line's pace, for whoever measures it: the time between two tokens of a job written alone,
    each device's own share of it (its passes, on its own clock, without the way between), and the rest: the way
    between the devices and to here. A device of a line of one gives no share: it is the whole of it."""
    parts = "; ".join(f"{device} computes {stretch.passes[device]:.1f} ms of it" for device in stages if device in stretch.passes)
    rest = stretch.ms - sum(stretch.passes.get(device, 0.0) for device in stages) if parts else None
    return (f"PACE {weights}: a token every {stretch.ms:.1f} ms ({stretch.tokens} of them, a job alone"
            + (f"; {parts}; the rest, {rest:.1f} ms, is the way between them and to here)" if parts else ", on one device)"))


def calls_said(record) -> str:
    """A request that was given tools, as it ended: whether its calls were written within their grammar or read after,
    and with the tokens chosen under one, how many went against what the model would have written and by how much
    at most (2^-12 of a score)."""
    return (f"CALLS {record.model} {record.job}: {record.calls}, {record.tokens} tokens written, {record.outcome}; "
            f"{record.chosen_under} chosen under the grammar, {record.against} against the model's best, "
            f"{record.most_against} most against")


def said(made: Assembled) -> str:
    """A layout in one line."""
    serving = made.serving
    line = ", then ".join(f"{s.layers} layers on {s.device}" for s in serving.plan.chosen.stages)
    if serving.main_seats > 1:  # how many jobs the main line serves at once
        line += f" ({serving.main_seats} jobs at once)"
    line += f"; helpers {sorted(serving.helpers)}"
    if serving.guesser is not None and getattr(made.rule, "guesses", 0):
        line += f"; {serving.guesser[1].weights} guesses on {serving.guesser[0]}" + (", never waited for" if serving.guesser_apart else ", taking turns")
    elif serving.guesser is not None:
        line += f"; {serving.guesser[1].weights} is on {serving.guesser[0]} but nothing is guessed (see below)"
    # What each helper is used for goes with the layout every time: a helper that comes later is in none of the
    # lines said at the start.
    return line + "".join(f"\n  - {note}" for note in getattr(made, "helpers_do", ()))


def bring_up(
    agents: Mapping[str, object],
    weights: str,
    layers: int,
    prompts: Sequence[Sequence[int]],
    *,
    coordinator: str,
    rule: Dispatch,
    when: str,
    **options,
) -> tuple[Assembled, JobQueue]:
    """Survey these devices on a model, place it, and open its queue: a pool
    that is laid out once."""
    pool = Pool(weights, layers, prompts, coordinator=coordinator, rule=rule, when=lambda: when, **options)
    for name, agent in agents.items():
        pool.add(name, agent)
    return pool.lay_out(), pool.queue


def with_trips(reports: Mapping[str, dict], trips: Mapping[str, float], machine_of: Callable[[str], str | None]) -> dict:
    """The machines' reports with the round trip from here (milliseconds, the least to any of its devices) added to
    the ``network`` a machine said it has; a machine that said none is left as it said."""
    least: dict[str, float] = {}
    for device, ms in trips.items():
        machine = machine_of(device)
        if machine is not None:
            least[machine] = min(ms, least.get(machine, ms))
    return {name: ({**report, "network": {**report["network"], "round_trip_ms": round(least[name], 1)}}
                   if isinstance(report.get("network"), dict) and name in least else report)
            for name, report in reports.items()}


def where_threads_stand(most: int = 40) -> str:
    """Every thread of this process with the calls it stands in, the innermost last (``most`` of them at the most): a
    thread that waits for something that never comes shows by the call it waits in. It is said because it was asked,
    not because something failed here; its last line, ``THREADS END``, tells one said whole from one cut short."""
    try:
        names = {thread.ident: thread.name for thread in threading.enumerate()}
        frames = sorted(sys._current_frames().items(), key=lambda one: names.get(one[0], ""))
        stands = "\n".join(f"-- {names.get(ident, f'thread {ident}')}\n" + "".join(traceback.format_stack(frame, limit=most)).rstrip()
                           for ident, frame in frames)
    except Exception as e:  # noqa: BLE001 - asked of a front taken for stuck: what cannot be said must not end it another way
        return f"THREADS not said: {type(e).__name__}: {e}"
    return (f"THREADS of process {os.getpid()}, {len(frames)} of them, where each stands (said because it was asked; the innermost call last):\n"
            f"{stands}\nTHREADS END")


def asks_where_threads_stand(line: str) -> bool:
    """Whether a line written to the front's input is ``{"threads": true}``: what a host asks of a front it takes for
    stuck, before it starts it again."""
    import json

    try:
        asked = json.loads(line)
        return isinstance(asked, dict) and len(asked) == 1 and asked.get("threads") is True
    except ValueError:
        return False


def hear(lines, pools: Mapping[str, "Pool"], entry, say: Callable[[str], None], changed: Callable[[], None]) -> None:
    """Take each line written to the front's input until it ends. One that asks where the threads stand is answered
    and nothing more is done for it: a front asked that is taken for stuck, and asking its devices anything then
    could keep it from seeing its input end. Any other is a change (``said_to_front``): what came of it is said, and
    ``changed`` is called."""
    for line in lines:
        if asks_where_threads_stand(line):
            say(where_threads_stand())
            continue
        told = said_to_front(line, pools, entry)
        if told:
            say(told)
            changed()


def said_to_front(line: str, pools: Mapping[str, "Pool"], entry) -> str:
    """Do what one line written to the front's input asks, and say what came of it. ``{"context": {WEIGHTS: TOKENS}}``:
    lay that model out again for so many positions a request, with no new start, and serve it for them once that
    stands. ``{"seats": {WEIGHTS: N}}``: the same for so many requests at once. ``{"forget": [CALLER, ...]}``: let go of all that is kept of these callers' conversations, which may no
    longer ask (a member taken out of the pool), and take nothing more from them. Anything else is said not done."""
    import json

    try:
        asked = json.loads(line)
    except ValueError:
        return f"NOT DONE (not a change this front knows): {line.strip()[:200]}" if line.strip() else ""
    done = []
    for weights, tokens in (asked.get("context") or {}).items() if isinstance(asked, dict) else ():
        pool = pools.get(weights)
        if pool is None or isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
            done.append(f"NOT DONE context {weights}={tokens!r}: a model served here, and a whole number of positions above 0")
            continue
        try:
            pool.set_context(tokens)
        except Exception as error:  # noqa: BLE001 - the layout before stands, and the context it was made for
            done.append(f"NOT DONE context {weights}={tokens}: {error}; it stays at {pool.context}")
            continue
        entry.set_context(weights, *pool.offered())
        done.append(f"CONTEXT {weights}: {tokens} positions a request, laid out again: {said(pool.made)}")
    for weights, seats in (asked.get("seats") or {}).items() if isinstance(asked, dict) and isinstance(asked.get("seats"), dict) else ():
        pool = pools.get(weights)
        if pool is None or isinstance(seats, bool) or not isinstance(seats, int) or seats < 1:
            done.append(f"NOT DONE seats {weights}={seats!r}: a model served here, and a whole number of requests at once above 0")
            continue
        try:
            pool.set_seats(seats)
        except Exception as error:  # noqa: BLE001 - the layout before stands
            done.append(f"NOT DONE seats {weights}={seats}: {error}; it stays as it was")
            continue
        entry.set_context(weights, *pool.offered())  # (fewer at once may have given back the context asked)
        done.append(f"SEATS {weights}: {seats} at once, laid out again: {said(pool.made)}")
    callers = asked.get("forget") if isinstance(asked, dict) else None
    for caller in callers if isinstance(callers, list) and all(isinstance(c, str) and c for c in callers) else ():
        entry.turn_away(caller)  # first: nothing of its still on the way is kept after this
        done.append(f"FORGOT {caller}: {sum(pool.forget_caller(caller) for pool in pools.values())} kept states let go")
    return "\n".join(done) if done else f"NOT DONE (not a change this front knows): {line.strip()[:200]}"


def contexts_of(served: list[str], given: list[str], default: int) -> dict[str, int]:
    """The context of each model served: what ``--context-of WEIGHTS=TOKENS`` gives it, else ``default``."""
    contexts = dict.fromkeys(served, default)
    for one in given:
        weights, _, tokens = one.rpartition("=")
        if weights not in contexts or not tokens.isdigit() or int(tokens) < 1:
            raise ValueError(f"--context-of {one}: the name of a model served here, = the positions one of its requests may fill")
        contexts[weights] = int(tokens)
    return contexts


def seats_of(served: list[str], given: list[str], default: int | None) -> dict[str, int | None]:
    """How many requests at once each model served takes: what ``--seats-of WEIGHTS=N`` gives it (``auto``: as many as its
    devices are measured to gain from), else ``default``."""
    seats = dict.fromkeys(served, default)
    for one in given:
        weights, _, n = one.rpartition("=")
        if weights not in seats or n != "auto" and (not n.isdigit() or int(n) < 1):
            raise ValueError(f"--seats-of {one}: the name of a model served here, = how many requests at once, or auto")
        seats[weights] = None if n == "auto" else int(n)
    return seats


COMPUTE_DTYPES = ("float32", "float16", "bfloat16")


def dtypes_of(served: list[str], given: list[str]) -> dict[str, str]:
    """What each model served is computed in: what ``--compute-dtype WEIGHTS=DTYPE`` gives it, else "" (the engine's own)."""
    dtypes = dict.fromkeys(served, "")
    for one in given:
        weights, _, dtype = one.rpartition("=")
        if weights not in dtypes or dtype not in COMPUTE_DTYPES:
            raise ValueError(f"--compute-dtype {one}: the name of a model served here, = one of {', '.join(COMPUTE_DTYPES)}")
        dtypes[weights] = dtype
    return dtypes


def keep_going(stopping: threading.Event, every: float, first: Callable[[], object], then: Callable[[], object],
               name: str) -> None:
    """Run ``first``, then ``then`` every ``every`` seconds until ``stopping`` is set. A round that fails is said, with
    where it failed, and the next is run all the same: a thread that ended on one error (the meeting point not reached
    once, as a device was started again) would leave the front answering and never looking again."""
    work = first
    while True:
        try:
            work()
        except Exception:  # noqa: BLE001 - said, and the next round is run
            print(f"{name} round failed, done again in a moment:\n" + traceback.format_exc().rstrip(), flush=True)
        work = then
        if stopping.wait(every):
            return


def marked(work: Callable[[], object], mark: Callable[[], object]) -> Callable[[], None]:
    """``work``, and ``mark`` once it has ended, failed or not: a round of the watch says it went round, so a watch that
    stopped going round can be told from one that is only slow."""
    def run() -> None:
        try:
            work()
        finally:
            mark()
    return run


class Rounds:
    """When the watch over the devices last went round, as the host is told it. What the status weighs for a layout
    (``Pool.try_contexts``) is done in one round, and with several cards that may take longer than the host lets a round
    be: so each search for a layout counts as going round too (``searched``), but only on the watch's own thread, and only
    for ``longest`` seconds from the round's first search. A watch held anywhere else, by one search, or by searches
    without end, shows as it did."""

    def __init__(self, clock: Callable[[], float], longest: float = 300.0):
        self._clock, self._longest = clock, longest
        self._at: float | None = None  # None until the first round has ended
        self._watch: int | None = None
        self._searching: float | None = None  # when the first search of this round ended

    def went_round(self) -> None:
        self._at, self._watch, self._searching = self._clock(), threading.get_ident(), None

    def searched(self) -> None:
        if self._at is None or threading.get_ident() != self._watch:
            return
        now = self._clock()
        if self._searching is None:
            self._searching = now
        if now - self._searching < self._longest:
            self._at = now

    def since(self) -> float | None:
        """Seconds since it last went round."""
        return None if self._at is None else self._clock() - self._at


class OneAtATime:
    """Calls ``work`` on one thread at a time, never waiting for it: a call that comes while another runs leaves it to
    that one, which runs once more when it ends, so what was asked for is done with what is then the case. A caller
    holding a lock that ``work`` takes in turn could otherwise wait for a caller that waits for that lock."""

    def __init__(self, work: Callable[[], object]):
        self.work, self._running, self._again = work, threading.Lock(), False

    def __call__(self) -> None:
        while True:
            if not self._running.acquire(blocking=False):
                self._again = True  # the one running sees it once it has released, and runs again
                return
            try:
                self._again = False
                self.work()
            finally:
                self._running.release()
            if not self._again:
                return


def main(argv: list[str] | None = None) -> None:
    from .engines.chat import ChatCodec
    from .entry import Entry, Model, Record
    from .entry_anthropic import AnthropicMessages
    from .entry_ollama import OllamaApi
    from .entry_responses import ResponsesApi
    from .entry_http import EntryServer
    from .transport import MeetingPoint, MeetingPointClient

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the weights to serve")
    parser.add_argument("--layers", type=int, required=True, help="how many layers that model has")
    parser.add_argument("--machine", default=None, help="the machine this front runs on (the pool's driver), as the members are told it")
    parser.add_argument("--text-files", action="append", default=[], metavar="WEIGHTS=FOLDER",
                        help="where a model's text files (its tokenizer) are kept on this machine, downloaded and verified by the host "
                             "(repeatable); a model not named here has them read by its name")
    parser.add_argument("--chat-format", action="append", default=[], metavar="WEIGHTS=FORMAT",
                        help="how a model's conversations are written as tokens, where its tokenizer's chat template does not "
                             "say it (repeatable): qwen4; a model not named here is written by its template")
    parser.add_argument("--messages-temperature", type=float, default=1.0,
                        help="the temperature a request in Anthropic's format that says none is drawn at (Anthropic's "
                             "own is 1; 0 takes the best token, the same on every machine)")
    parser.add_argument("--calls-read-after", action="store_true",
                        help="write calls to tools freely and read them once written, where they would be kept to their "
                             "grammar (to set the two against each other, or if writing within a grammar goes wrong)")
    parser.add_argument("--also", action="append", default=[], metavar="WEIGHTS:LAYERS",
                        help="another model to serve over the same devices (repeatable); models get room in the order given")
    parser.add_argument("--device", action="append", default=[], help="a device to wait for before taking requests (repeatable)")
    parser.add_argument("--anyone", action="store_true",
                        help="take every device that comes with the secret, named here or not; any of them can then change the layout for all")
    parser.add_argument("--meet-port", type=int, default=0)
    parser.add_argument("--meet-bind", default="127.0.0.1")
    parser.add_argument("--http-port", type=int, default=0)
    parser.add_argument("--http-bind", default="127.0.0.1")
    parser.add_argument("--allow-non-loopback", action="store_true")
    parser.add_argument("--http-cert", default=None, help="certificate file: the HTTP entry is then HTTPS (needed to listen beyond this machine)")
    parser.add_argument("--http-key", default=None, help="the certificate's private key file")
    parser.add_argument("--wait", type=float, default=600.0, help="seconds to wait for each device to come")
    parser.add_argument("--probe", type=int, default=None, help="how deep the layer-timing probe goes, on every device; unset: half the model, or as many of %s layers as load on a device that will not load that" % ", ".join(map(str, (TRUSTED_PROBE_LAYERS, *SHALLOWER_PROBES))))
    parser.add_argument("--whole-only", action="store_true", help="never cut the model between devices")
    parser.add_argument("--link-gbps", type=float, default=1.0,
                        help="how fast data moves between devices; not measured here (0.12 was measured on one wireless network)")
    parser.add_argument("--keep", type=int, default=None,
                        help="how many answered conversations stay remembered, so the next turn is not read again (default: as many as fit beside the model, up to %d; 0: none)" % KEEP_MOST)
    parser.add_argument("--keep-common", type=int, default=KEEP_COMMON, metavar="N",
                        help="how many beginnings that new conversations share are kept besides the conversations, where "
                             "conversations are kept on a line whose jobs cannot be taken back any number of tokens "
                             "(default %d; 0: none)" % KEEP_COMMON)
    parser.add_argument("--request-log", type=pathlib.Path, metavar="FOLDER",
                        help="write a line for each request asked of the entry into a file a day in this folder: when, "
                             "the model, which way it came in, how it ended and how many tokens; nothing of what was "
                             "asked or answered (left out: nothing is written)")
    parser.add_argument("--batches-port", type=int, default=0,
                        help="the port of this machine's host, which keeps batches: the entry's /v1/files and /v1/batches "
                             "are handed to it (0: not served here)")
    parser.add_argument("--read-in", type=int, default=READ_IN,
                        help="a longer prompt is read this many positions a pass, and how far it has been read is said as it "
                             "goes; only where every device of the line reads in pieces exactly (0: in one pass)")
    parser.add_argument("--idle-after", type=float, default=IDLE_AFTER_S,
                        help="seconds after its last request when a model is let go on its devices and loaded again at the next "
                             "(0: as soon as it has answered; below 0: it stays loaded)")
    parser.add_argument("--carry-wait", type=float, default=60.0,
                        help="seconds a request whose line was lost waits for a layout to go on over; 0: it fails at once")
    parser.add_argument("--busy-after", type=float, default=BUSY_AFTER_S,
                        help="seconds an interactive request may be reckoned to wait for a seat; past it the request is "
                             "answered busy (503 with Retry-After) at once; 0: it waits however long it takes")
    parser.add_argument("--check-share", type=float, default=0.0,
                        help="the share of answers (0 to 1) that another device holding the model reads again, to see whether it would have written the same")
    parser.add_argument("--check-trust-after", type=int, default=0,
                        help="check every answer of a device until it has agreed this many times in a row, then with odds 1 / (agreements in a row), "
                             "never under --check-share; a disagreement starts every device in it again (0: --check-share of every answer)")
    parser.add_argument("--copy-patience", type=float, default=2.0,
                        help="how far a slower helper is held back from copying a waiting job: one s times slower copies only a job with "
                             "about s / this many jobs' worth of the main line's work ahead of it, since its copy could not be whole "
                             "in time otherwise (2: helpers up to twice slower copy any waiting job; 0: every helper does, however slow)")
    parser.add_argument("--give-batch", type=float, default=1.5,
                        help="batch requests may be given to a helper outright, which writes them while the main line writes others: one s "
                             "times slower is given a batch request only when enough wait ahead of it that it should end no later there, "
                             "by this margin (1.5: the jobs ahead plus two come to at least 1.5 s). Such a request can end later than on "
                             "the main line alone; batch requests are held to their average. 0: never; interactive requests never are")
    parser.add_argument("--token-budget-ms", type=float, default=50.0,
                        help="how many jobs a device takes at once is read off its measured curve: the most at which each job "
                             "writes a token within this many milliseconds (50: a reader sees no difference; serving systems set "
                             "their budget so). 0: as before, the most at which each job keeps 65%% of its speed alone")
    parser.add_argument("--helper-seats-by-curve", action="store_true",
                        help="a helper that was measured writing several jobs at once takes as many as its curve allows, as the main "
                             "line does; without it every helper takes one job at a time. Off until a device busy with many jobs at "
                             "once is no longer taken for gone: on the pool, a helper of 16 seats left its machine's units unable to "
                             "answer in time, both were dropped, and the jobs carried from them failed")
    parser.add_argument("--seats", type=int, default=None,
                        help="how many jobs the main line serves at once, as given (no measurement of the devices says it can)")
    parser.add_argument("--seats-of", action="append", default=[], metavar="WEIGHTS=N",
                        help="how many requests at once one of the models served takes, sharing passes, in place of --seats; auto: as many as is measured, and no more than leave room to keep a conversation, where any number does")
    parser.add_argument("--share-passes", action="store_true",
                        help="with --seats: those jobs share the main line's passes, where its devices' engine can")
    parser.add_argument("--guesser", help="a smaller model's weights, to write ahead for batch requests")
    parser.add_argument("--guesser-layers", type=int, help="how many layers the guesser has")
    parser.add_argument("--look-every", type=float, default=5.0, help="seconds between looks at which devices are here")
    parser.add_argument("--status-file", default=None, help="keep the pool as this front sees it in this file (for fjotur pool)")
    parser.add_argument("--capabilities-file", default=None,
                        help="keep what was measured of the devices in this file, and read it back when started: a device "
                             "process of the same build (the same code, started the same way, on the same machine) is not "
                             "measured again, which took minutes after every start")
    parser.add_argument("--alive-file", default=None,
                        help="say every few seconds in this file whether this front is moving: how long its current look at the "
                             "devices has run, and how many requests it turned away lately (for the host's watchdog)")
    parser.add_argument("--members", default=None, help="the pool's members folder: each machine comes in by its own credential")
    parser.add_argument("--meet-at", default=None, metavar="HOST:PORT",
                        help="the pool's meeting point runs as its own program there (`python -m fjotur.meet`): come to it instead of opening one")
    parser.add_argument("--accept-shared-secret", action="store_true",
                        help="with --members: still take devices on the shared secret, for machines that have no credential yet")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="the longest answer to a request that does not say; left out, an answer may run until the context ends "
                             "(a model that thinks first needs much of it)")
    parser.add_argument("--say-pace", action="store_true",
                        help="say each minute in which the main line wrote a job alone: the time between its tokens, each device's "
                             "own share of it, and the rest (the way between them); for measuring a layout")
    parser.add_argument("--context", type=int, default=2048,
                        help="positions one request may fill, the prompt and the answer together: what each seat is planned to remember, and longer prompts are refused")
    parser.add_argument("--context-of", action="append", default=[], metavar="WEIGHTS=TOKENS",
                        help="the context of one of the models served, where it is not --context's (each model is laid out by its own)")
    parser.add_argument("--compute-dtype", action="append", default=[], metavar="WEIGHTS=DTYPE",
                        help="compute one of the models served in this precision (float32, float16 or bfloat16) on every device, "
                             "instead of each engine's own: the same weights in another precision, to compare against")
    args = parser.parse_args(argv)
    if hasattr(signal, "SIGUSR1"):  # where every thread stands, to the log, when the front is sent SIGUSR1: for one that is stuck
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    if args.share_passes and not args.seats:
        parser.error("--share-passes is for --seats: without --seats jobs share passes already, as many as measured")
    if args.check_trust_after and not 0 < args.check_share <= 1:
        parser.error("--check-trust-after needs --check-share, the least share of a trusted device's answers that are still checked")
    if not args.device and not args.anyone:
        raise SystemExit("name the devices to wait for (--device), or take whoever comes (--anyone), or both")
    if bool(args.guesser) != bool(args.guesser_layers):
        raise SystemExit("--guesser and --guesser-layers go together")
    secret, key = os.environ.get(SECRET_VARIABLE, "").encode(), os.environ.get(KEY_VARIABLE, "").encode()
    members = None
    if args.meet_at:  # the meeting point is a program of its own: this front comes to it as a coordinator
        coordinator = os.environ.get("FJOTUR_COORDINATOR", "").encode()
        if not key or not coordinator:
            raise SystemExit(f"{KEY_VARIABLE} and FJOTUR_COORDINATOR must be given with --meet-at")
    elif args.members:  # each machine comes in by a credential of its own; the shared secret only while it is still taken
        from .members import Members

        members = Members(pathlib.Path(args.members), shared=secret if args.accept_shared_secret else None)
    if not args.meet_at and (not key or not (secret or members)):
        raise SystemExit(f"{KEY_VARIABLE}, and {SECRET_VARIABLE} or --members, must be given; refusing to start without them")
    if bool(args.http_cert) != bool(args.http_key):
        raise SystemExit("--http-cert and --http-key go together")
    tls = None
    if args.http_cert:
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        tls.minimum_version = ssl.TLSVersion.TLSv1_2
        tls.load_cert_chain(args.http_cert, args.http_key)
    elif not ipaddress.ip_address(args.http_bind).is_loopback:
        # Said now and not after the devices have come and been measured, which is where the entry would refuse it.
        raise SystemExit(f"refusing to open the HTTP entry on {args.http_bind} unencrypted: give --http-cert and --http-key")

    text_files = dict(given.split("=", 1) for given in args.text_files)
    chat_formats = dict(given.split("=", 1) for given in args.chat_format)
    from .engines.chat import WORDINGS
    unknown = sorted(f for f in chat_formats.values() if f not in WORDINGS)
    if unknown:
        raise SystemExit(f"--chat-format: no such format {', '.join(unknown)}; one of {', '.join(sorted(WORDINGS))}")
    served = [(args.model, args.layers), *((weights, int(layers)) for weights, _, layers in (also.rpartition(":") for also in args.also))]
    if len({weights for weights, _ in served}) < len(served):
        raise SystemExit("the same model was named twice")
    try:
        contexts = contexts_of([weights for weights, _ in served], args.context_of, args.context)
        seats_for = seats_of([weights for weights, _ in served], args.seats_of, args.seats)
        dtypes = dtypes_of([weights for weights, _ in served], args.compute_dtype)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    context_of = contexts.__getitem__
    if args.guesser in {weights for weights, _ in served}:
        raise SystemExit("a model that is served cannot also be the guesser: its rows on a device would belong to two models")

    if args.meet_at:
        host, _, port = args.meet_at.rpartition(":")
        point = MeetingPointClient((host, int(port)), coordinator, "c:front")
    else:
        point = MeetingPoint(secret, bind=args.meet_bind, port=args.meet_port, allow_non_loopback=args.allow_non_loopback,
                             reserved={"front"}, members=members)  # "front": the name requests are driven from here
    print(f"MEETING {point.address[1]}", flush=True)
    server = None
    looks: dict[int, float] = {}  # the looks at the devices running now: when each began (monotonic)
    looks_lock = threading.Lock()
    watched = Rounds(time.monotonic)

    def say_alive() -> None:  # from its own thread, but what it says is the state of the looks, not that it runs
        while True:
            with looks_lock:
                longest = time.monotonic() - min(looks.values()) if looks else 0.0
            try:
                snapshot.write(pathlib.Path(args.alive_file), {
                    "looking_for_s": round(longest, 1), "ready": server is not None,
                    # a watch that stopped going round, outside a look, shows here: the host starts the front again
                    "watched_s": None if (since := watched.since()) is None else round(since, 1),
                    "unserved_recently": server.unserved_within(120) if server is not None else 0})
            except OSError as e:
                print(f"ALIVE not written: {e}", flush=True)
            time.sleep(5)

    if args.alive_file:
        threading.Thread(target=say_alive, daemon=True).start()
    from . import capability

    measured = Capabilities()  # what was measured of the devices, shared by the pools (they share devices)
    if args.capabilities_file:
        try:
            measured = capability.loads(pathlib.Path(args.capabilities_file).read_text(encoding="utf-8"))
            print(f"MEASURED before: {len(measured.builds)} device process(es) read back from {args.capabilities_file}", flush=True)
        except FileNotFoundError:
            pass
        except (OSError, capability.UnknownFormat) as e:  # measured anew; said, not fatal
            print(f"MEASURED before: not read ({e}); every device is measured anew", flush=True)
    kept_text = [capability.dumps(measured)]

    def keep_measured() -> None:
        """What was measured, written where it is kept when it has changed (whole, then put in place)."""
        if not args.capabilities_file:
            return
        text = capability.dumps(measured)
        if text == kept_text[0]:
            return
        path = pathlib.Path(args.capabilities_file)
        try:
            part = path.with_name(f".{path.name}.part")
            write_text(part, text)
            os.replace(part, path)
            kept_text[0] = text
        except OSError as e:
            print(f"MEASURED not kept: {e}", flush=True)

    try:
        book, pools, codecs = Book(), {}, {}
        slowdowns = Slowdowns()  # a machine slowed by something else is slower for every model on it
        for weights, layers in served:
            codecs[weights] = ChatCodec(text_files.get(weights, weights),
                                        wording=WORDINGS[chat_formats[weights]]() if weights in chat_formats else None)
            prompts = [list(codecs[weights].encode(text)) for text in ("Explain why the sky is blue.", "What is a mutex?")]
            pools[weights] = Pool(
                weights, layers, prompts, coordinator="front", rule=HelpTheWaiting(patience=args.copy_patience or None, give_margin=args.give_batch or None),
                when=lambda: time.strftime("%Y-%m-%d %H:%M"), probe=args.probe, compute_dtype=dtypes[weights], peers=not args.whole_only,
                link_gbps=args.link_gbps, keep=args.keep, keep_common=args.keep_common, read_in=args.read_in, context_tokens=context_of(weights), carry_wait=args.carry_wait, busy_after=args.busy_after, book=book,
                direct=point.direct_of, idle_after=None if args.idle_after < 0 else args.idle_after,
                check_share=args.check_share,
                check_rate=Earned(args.check_share, args.check_trust_after) if args.check_trust_after else None,  # each model its own counts
                guesser=(args.guesser, args.guesser_layers) if args.guesser and weights == args.model else None,  # for the first model only
                # Without --seats, jobs share the main line's passes, as many as were measured on its device to gain from it;
                # with --seats, that many, sharing passes only with --share-passes.
                **({"main_seats": seats_for[weights]} if seats_for[weights] else {}),
                **({"batch": True} if args.share_passes or not seats_for[weights] or any(one.rpartition("=")[0] == weights for one in args.seats_of) else {}),
                **({"helpers_by_curve": True} if args.helper_seats_by_curve else {}),
                seat_rule=WithinBudget(args.token_budget_ms) if args.token_budget_ms > 0 else KeepShare(),
                capabilities=measured, slowdowns=slowdowns,
            )
        several = Several(pools, book)

        def present(name):
            return point.agent(name) if point.came(name, 0) else None

        def expected() -> list[str]:
            # Only devices that compute a model: a program unit waits at the same meeting point for command jobs, and
            # answers nothing a device of a model is asked.
            try:
                waiting = point.waiting() if args.anyone else []
            except TransportError as e:  # the meeting point not reached this once: no newcomer this look, asked again next
                print(f"WAITING not asked of the meeting point: {e}", flush=True)
                waiting = []
            names = [*args.device, *sorted(n for n in waiting if point.kind_of(n) == "model")]
            return list(dict.fromkeys([*names, *several.devices()]))

        def look_now(take_new: bool = True) -> None:
            mark = object()
            with looks_lock:
                looks[id(mark)] = time.monotonic()
            try:
                for line in several.look(present, expected, point.id_of, point.here, take_new):
                    if line.startswith("CAME ") and (machine := point.machine_of(line.split()[1])):
                        line += f" (machine {machine})"
                    print(line, flush=True)
            finally:
                with looks_lock:
                    looks.pop(id(mark), None)

        this_version = versions()

        def say_measuring() -> None:
            """Before the entry is open, the pool's view says only that its devices are measured (``Pool.measuring``):
            whatever an earlier front left there is not so any more. Nothing when nothing is measured: the view the
            open entry writes comes next."""
            if not args.status_file or not any(pool.measuring for pool in pools.values()):
                return
            empty = {"layout": None, "layers": [], "helpers": [], "helper_seats": {}, "seats": 0, "why_not": None,
                     "warmth": {"state": "cold"}, "working": False, "holds": {}}
            summary = {"models": {weights: {**empty, "devices": pool.devices(), "measuring": pool.measuring}
                                  for weights, pool in pools.items()},
                       "driver": args.machine, **this_version, "said_at": time.time()}
            try:
                snapshot.write(pathlib.Path(args.status_file), summary)
            except OSError as e:
                print(f"STATUS not written: {e}", flush=True)

        for pool in pools.values():
            pool.on_measuring = say_measuring
        for name in args.device:
            if not point.came(name, args.wait):
                raise SystemExit(f"{name} did not come within {args.wait:.0f} s"
                                 + (f"; connections turned away: {point.turned_away}" if point.turned_away else "; nothing tried to connect, or nothing got as far as saying its name"))
        look_now()
        until = time.monotonic() + args.wait
        # A device said to be here may be one that was just leaving (a unit started again: its old connection is still
        # open for a moment) and not be taken: while no model can be served and a device named is not in yet, it is
        # looked for again until the wait is over. With every one of them in, a model that does not fit is said at once.
        while (args.device and all(pool.made is None for pool in pools.values()) and set(args.device) - set(several.devices())
               and time.monotonic() < until):
            time.sleep(STILL_WAITING_S)
            look_now()
        for weights, pool in pools.items():
            if pool.made is not None:
                for line in (line for line in pool.made.rests_on if line not in pool.made.helpers_do):  # those were said with the layout
                    print(f"  - [{weights}] {line}" if len(pools) > 1 else f"  - {line}", flush=True)
        unserved = {weights: pool.why_not for weights, pool in pools.items() if pool.made is None}
        if unserved and args.device and len(unserved) == len(pools):
            raise SystemExit(f"the devices that came cannot serve: {unserved}")
        for weights, why in unserved.items():
            print(f"NOT SERVED YET {weights}: {why}; its requests are refused until devices come that can serve it", flush=True)
        ids = count()
        requests = (RequestLog(args.request_log, time.time, list(pools), lambda said: print(said, flush=True))
                    if args.request_log is not None else None)

        def on_record(record: Record) -> None:
            if record.calls:
                print(calls_said(record), flush=True)
            if requests is not None:
                requests.answered(via=record.via, model=record.model, kind=record.kind, outcome=record.outcome,
                                  prompt_tokens=record.prompt_tokens, cached_tokens=record.cached_tokens, written=record.tokens,
                                  waited_s=None if record.first_text is None else record.first_text - record.arrived,
                                  took_s=record.ended - record.arrived, thinking_ended_at=record.thinking_ended_at)

        entry = Entry({weights: Model(pool, codecs[weights], *pool.offered()) for weights, pool in pools.items()}, lambda: f"job-{next(ids)}", time.monotonic,
                      calls_within=not args.calls_read_after, on_record=on_record, tool_answers=MEASURED)
        for weights, pool in pools.items():  # what a request may fill follows the layout, and the devices' hours
            pool.on_context = lambda weights=weights, pool=pool: entry.set_context(weights, *pool.offered())
        new_seed = lambda: secrets.randbelow(2**31)  # noqa: E731
        server = EntryServer(
            entry, list(pools), key, kind="interactive", equivalence="distribution", max_tokens=args.max_tokens,
            new_seed=new_seed, clock=time.time, bind=args.http_bind, port=args.http_port,
            allow_non_loopback=args.allow_non_loopback, tls=tls,
            batches=batches_at(args.batches_port, key) if args.batches_port else None, requests=requests,
            vouches=os.environ.get("FJOTUR_COORDINATOR", "").encode() or None,  # (this run's, of the host that started this front)
            formats=[AnthropicMessages(entry, list(pools), kind="interactive", equivalence="distribution", new_seed=new_seed,
                                       temperature=args.messages_temperature),
                     OllamaApi(entry, list(pools), kind="interactive", equivalence="distribution", new_seed=new_seed,
                               clock=time.time),
                     ResponsesApi(entry, list(pools), kind="interactive", equivalence="distribution", new_seed=new_seed,
                                  clock=time.time)],
        )
        if tls is not None:
            print("ENTRY is HTTPS", flush=True)
        print(f"READY {server.address[1]}", flush=True)
        for pool in pools.values():
            pool.say_pace = args.say_pace
            pool.on_loss = lambda: look_now(take_new=False)
            pool.on_failed = lambda job, error: print(f"FAILED {job}: {type(error).__name__}: {str(error)[:200]}", flush=True)
            pool.on_carried = lambda job, times, stall, why: print(
                f"CARRIED {job}: its line was lost ({why[:80]}); it went on over another after {stall:.1f} s ({times} time(s))", flush=True)

        def checked(job, writers, checker, found) -> None:
            if found.verdict != "agree":  # two devices differ; which of them is wrong this cannot say
                print(f"CHECKED {job}: written on {', '.join(writers)}, read again by {checker}: {found}", flush=True)

        for pool in pools.values():
            pool.on_checked = checked

        def machines() -> dict:
            """What each machine's host last said of itself (by way of the meeting point), with when, and the round trip
            to it from here where it said what link it has; {} when not had."""
            if isinstance(point, MeetingPoint):
                found = point.machine_reports()
            else:
                try:
                    found = point.machine_reports()
                except TransportError:
                    return {}
            return with_trips(found, {device: ms for pool in pools.values() for device, ms in pool.trips().items()}, point.machine_of)

        def own_report() -> dict | None:
            """What this driver's host says of its machine (in its status), for the pool's page to list it like the rest."""
            if not args.status_file:
                return None
            own, _ = snapshot.read(pathlib.Path(args.status_file).with_name("status.json"))
            return own.get("report") if own and isinstance(own.get("report"), dict) else None

        def held_machines() -> dict:
            """The machines held for their owners now and why: as their hosts last said, and this machine's own host."""
            held = {}
            for name, report in machines().items():
                if report.get("held"):
                    held[name] = {"why": report["held"], "for": report.get("held_for")}
                elif isinstance(aside := report.get("aside"), dict):
                    held[name] = {"why": "short of memory", "for": "memory", **{k: aside.get(k) for k in ("back_after_s", "lacks_gib", "short", "not_started")}}
            if args.status_file:
                own, _ = snapshot.read(pathlib.Path(args.status_file).with_name("status.json"))
                if own and (own.get("yielding") or {}).get("held"):
                    aside = (own.get("report") or {}).get("aside") if own["yielding"].get("for") == "memory" else None
                    held[own.get("machine", "this machine")] = {
                        "why": own["yielding"].get("why"), "for": own["yielding"].get("for"),
                        **({k: aside.get(k) for k in ("back_after_s", "lacks_gib", "short", "not_started")} if isinstance(aside, dict) else {})}
            return held

        for pool in pools.values():
            pool.held_machines = held_machines

        this_front = secrets.token_hex(8)  # whose counts these are: they begin again with each front

        changed = threading.Event()  # a request came or ended, or more was weighed: the pool's view is said again soon (``working``)

        def _write_status() -> None:
            """The pool as this front sees it, for ``fjotur pool`` on its machine and for the members whose role may see it
            (by way of the meeting point): who is here, on which machine, and how each model is laid out. Why a device
            is not here is not known here, and not asked. Nothing in it is a path on this machine."""
            here = sorted(set(point.waiting()) | {name for pool in pools.values() for name in pool.devices()})
            tried = {weights: pool.try_contexts(most=1) if pool.made else {} for weights, pool in pools.items()}  # (first: what it finds beside is said below)
            if any(pool.made and pool.left_to_weigh for pool in pools.values()):
                changed.set()  # said again in a moment, with the next of them weighed
            summary = {
                    "devices": {name: {"machine": point.machine_of(name)} for name in here},
                    "models": {weights: {"devices": pool.devices(), "layout": said(pool.made) if pool.made else None,
                                         "layers": stages_of(pool.made) if pool.made else [],
                                         "helpers": sorted(pool.made.serving.helpers) if pool.made else [],
                                         "helper_seats": dict(pool.made.serving.helpers) if pool.made else {},
                                         "seats": pool.made.serving.main_seats if pool.made else 0,
                                         # answered conversations remembered, so the next turn is not read again; and
                                         # why not ``KEEP_MOST``, where as many as fit are kept
                                         "kept": pool.kept, "kept_common": pool.kept_common, "kept_why": pool.kept_why, "kept_if": pool.kept_if,
                                         "context_for_kept": pool.context_for_kept,
                                         # what the owner asked for, null where the pool finds it; and whether each number
                                         # they may choose would fit at the context served now, and what it would remember
                                         "seats_asked": pool.asked_seats, "seat_choices": {str(n): said for n, said in pool.seat_choices.items()} if pool.made else {},
                                         "context": pool.offered()[0],  # positions one request may fill now
                                         # what the owner asked for; where less is served now, from when it is again
                                         # (a machine lent only in its hours opens): ``Pool.offered``
                                         "context_asked": pool.asked_context,
                                         "context_back_at": pool.whole_again_at,
                                         # whether each context the owner may choose would fit here now (``Pool.try_contexts``)
                                         "contexts": {str(tokens): said for tokens, said in tried[weights].items()},
                                         "why_not": None if pool.made else pool.why_not,
                                         # whether it would be laid out without the driver's own devices: where it would not,
                                         # the driver's host does not step aside for its owner's input (``owner.Yielding``)
                                         "stands_without_driver": pool.stands_without(
                                             [name for name in pool.devices() if point.machine_of(name) == args.machine]),
                                         # a device measured before the model is served: nothing else here is current
                                         "measuring": pool.measuring,
                                         # what would make it fit: more lent by a device, or one more machine (bytes)
                                         **({"missing": pool.missing} if not pool.made and pool.missing else {}),
                                         "warmth": pool.warmth.said() if pool.warmth is not None else {"state": "warm"},
                                         # a request is being answered now (waiting, or written): what the page shows as at work
                                         "working": pool.queue is not None and not pool.queue.idle(),
                                         "holds": {n: {"loaded_gib": round(a / 2**30, 2), "planned_gib": round(b / 2**30, 2),
                                                       **({"room_gib": round(room / 2**30, 2)} if room is not None else {})}
                                                   for n, (a, b, room) in pool.holding().items()},
                                         # since this front started: for the host's usage statistics (``usage``)
                                         "served": {**pool.served, "failed": dict(pool.served["failed"])},
                                         # for the pool's record (``record``): what wrote answers whole, and what the model takes
                                         "wrote": {line: dict(found) for line, found in list(pool.wrote.items())},
                                         "whole_bytes": pool.whole_bytes(),
                                         "pace_ms": None if pool.pace_ms() is None else round(pool.pace_ms(), 1),
                                         "predicted": pool.predicted(),  # what the layout was chosen on, to hold against pace_ms
                                         # whether the model thinks before it answers: "optional", "always"; left out if not
                                         **({"thinking": codecs[weights].thinking} if codecs[weights].thinking else {}),
                                         # how hard it may be asked to think (``reasoning_effort``); left out if it is not asked
                                         **({"efforts": list(codecs[weights].efforts)} if getattr(codecs[weights], "efforts", ()) else {})}
                               for weights, pool in pools.items()},
                    # Devices counted slower than measured for now, and for how many more seconds (``pace``).
                    "slower": {name: {"factor": round(s.factor, 2), "for_s": round(s.until - time.perf_counter())}
                               for name, s in sorted(slowdowns.in_force(time.perf_counter()).items())},
                    "http_port": server.address[1], "turned_away": len(point.turned_away),
                    "machines": machines(), "driver": args.machine, **this_version, "said_at": time.time()}
            try:
                point.say_pool(summary, args.machine, own_report())
            except TransportError as e:
                print(f"POOL not said to the meeting point: {e}", flush=True)
            if not args.status_file:
                return
            try:
                # ``did`` goes to this machine's host alone, which keeps the pool's record: not to the meeting point.
                snapshot.write(pathlib.Path(args.status_file), {
                    **summary, "front": this_front, "did": {weights: dict(pool.did) for weights, pool in pools.items()}})
            except OSError as e:
                print(f"STATUS not written: {e}", flush=True)

        # Written by the looks, by a request coming or ending (``say_working``), by a model's loading as it goes
        # (``Warmth.changed``), and by a device being measured while the pool holds its lock (``Pool.on_measuring``):
        # a write never waits for another, which would wait for that lock in turn.
        write_status = OneAtATime(_write_status)

        for pool in pools.values():
            if pool.warmth is not None:
                pool.warmth.changed = write_status
            pool.on_searched = watched.searched
            pool.on_measuring = write_status  # a device that comes later, while the model is not served

        from .host import delete_files, downloads
        from .models import catalog as model_catalog

        pinned = model_catalog.shipped()
        serving = [{"name": weights, "fingerprint": pinned[weights].fingerprint if weights in pinned else None}
                   for weights in [*pools, *([args.guesser] if args.guesser else [])]]  # the guesser too: the devices need it to guess

        def say_serving() -> None:
            """Tell the meeting point what the pool serves, so that every machine's host keeps those models (said again
            every look: a meeting point started again has forgotten)."""
            deletes = delete_files.standing(pathlib.Path(args.status_file).with_name(delete_files.FILE), time.time()) if args.status_file else []
            coming = downloads.said_in(pathlib.Path(args.status_file).with_name(downloads.FILE)) if args.status_file else []
            if isinstance(point, MeetingPoint):
                point.serving, point.coming = serving, coming
                point.to_delete(deletes)
                return
            try:
                point.say_serving(serving, coming, deletes)
            except TransportError as e:
                print(f"SERVING not said to the meeting point: {e}", flush=True)

        def watch() -> None:  # devices go and come: look every few seconds, and say what changed
            told, tallies, holdings = set(), {}, {}

            def first() -> None:
                say_serving()
                write_status()

            keep_going(stopping, args.look_every, marked(first, watched.went_round),
                       marked(lambda: look_round(told, tallies, holdings), watched.went_round), "WATCH")

        def follow_hours() -> None:
            """Each pool follows the devices lent only in their hours, as every machine's host says (``Pool.follow_hours``)."""
            units = {}
            for report in [*machines().values(), own_report() or {}]:
                units.update(report.get("units") or {})
            for weights, pool in pools.items():
                for line in pool.follow_hours(units, entry.longest_open(weights), time.time()):
                    print(line, flush=True)

        def look_round(told: set, tallies: dict, holdings: dict) -> None:
            for name in point.drop_revoked():  # a machine taken out leaves at once, not when it next reconnects
                print(f"DROPPED {name}: its machine may no longer come in", flush=True)
            look_now()
            follow_hours()
            say_serving()
            write_status()
            keep_measured()
            for why in sorted(set(point.turned_away) - told):  # each reason once, when it first happens
                told.add(why)
                print(f"TURNED AWAY a connection: {why}", flush=True)
            for weights, pool in pools.items():
                held = pool.holding()
                # what each device has in memory of this model, beside what its layout counts on and what it says it holds
                said = "; ".join(f"{name} {loaded / 2**30:.2f} GiB in memory, {planned / 2**30:.2f} counted on"
                                 + (f", {room / 2**30:.2f} it holds" if room is not None else "")
                                 for name, (loaded, planned, room) in held.items())
                if held and said != holdings.get(weights):  # said again when a figure changes by 0.01 GiB
                    holdings[weights] = said
                    print(f"HOLDS {weights}: {said}", flush=True)
                counts = tuple(sorted(pool.checked.items()))
                if counts and counts != tallies.get(weights):  # said when it has changed, not for every answer
                    tallies[weights] = counts
                    print(f"CHECKS of {weights} so far: " + ", ".join(f"{verdict} {n}" for verdict, n in counts), flush=True)
                copies = tuple(pool.queue.copies.items()) if pool.queue is not None else ()
                lost, why = pool.not_kept()
                if lost and lost != tallies.get((weights, "not kept")):
                    tallies[(weights, "not kept")] = lost
                    print(f"NOT KEPT {weights}: {lost} read prompts so far had no copy made of them ({why}); the next turn reads from what was kept before it", flush=True)
                if copies and copies[0][1] and copies != tallies.get((weights, "copies")):  # what helpers wrote for jobs still in line
                    tallies[(weights, "copies")] = copies
                    print(f"COPIES of {weights} on helpers, since this layout: " + ", ".join(f"{what} {n}" for what, n in copies), flush=True)
                given = tuple(pool.queue.given.items()) if pool.queue is not None else ()
                if given and given[0][1] and given != tallies.get((weights, "given")):  # batch requests a helper wrote by itself
                    tallies[(weights, "given")] = given
                    print(f"GIVEN to helpers ({weights}), since this layout: " + ", ".join(f"{what} {n}" for what, n in given), flush=True)
                for why in sorted(set(pool.unchecked) - told):
                    told.add(why)
                    print(f"NOT CHECKED (an answer of {weights}): {why}", flush=True)

        stopping = threading.Event()
        threading.Thread(target=watch, daemon=True).start()

        def say_working() -> None:
            def said() -> None:
                changed.wait()
                time.sleep(0.2)  # what comes or ends together is said once
                changed.clear()
                write_status()

            keep_going(stopping, 0, said, said, "STATUS")

        threading.Thread(target=say_working, daemon=True).start()
        for pool in pools.values():
            pool.on_working = changed.set
            pool.others_work = lambda pool=pool: any(other._line_has_work() for other in pools.values() if other is not pool)
        # Until whoever started us closes our input or goes away; each line it writes is a change to make while running.
        hear(sys.stdin, pools, entry, lambda told: print(told, flush=True), write_status)
        print("STOPPING: standard input has ended", flush=True)
    finally:
        if server is not None:
            server.close()
        point.close()


if __name__ == "__main__":
    main()
