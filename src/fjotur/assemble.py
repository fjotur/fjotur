"""Putting a placement into effect: the one place where what placement
decided, the device agents and the queue meet.

Nothing here decides anything. It hands each device its rows of the table,
builds the lines out of the agents that placement named, and gives them to a
queue with the dispatch rule it was passed.
"""

from __future__ import annotations

import math

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace

from .capability import Capabilities, model_key
from .contract import ChunkRef, Part
from .coordinate import DraftingLine
from .dispatch import Dispatch, GuessAheadForBatch, GuessForBatch
from .jobs import JobQueue
from .place import KEEP_SHARE, MOST_DRAFTS, TIMING_ERROR, DraftCosts, KeepShare, NoPlacement, SeatRule, Serving, line_of, missing_room, most_jobs, plan_serving, whole_on
from .tolerance import Profile, Within, why_not


class NotAssembled(Exception):
    """The placement names a device nobody gave us an agent for, or the
    capability description lacks what a placement cannot be made without."""


@dataclass(frozen=True)
class Assembled:
    """A placement made from the capability description, the dispatch rule
    to run it with, and an account of what it rests on: one line per entry
    relied on (with its caveat, if it has one) and per thing that was
    missing and what was done instead. ``admitted`` is the pairs of devices
    whose work may be used for each other's unchecked. ``helpers_do`` is
    those of the lines that say what each helper is used for and when, for
    whoever tells of a layout made later, when a helper comes."""

    serving: Serving
    rule: Dispatch
    rests_on: tuple[str, ...]
    admitted: frozenset = frozenset()
    helpers_do: tuple[str, ...] = ()
    reads_in_pieces: bool = False  # every device of the main line reads a prompt in pieces exactly (``ModelFacts.pieces``)


def lent_of(live: Mapping) -> int:
    """What the owner lends a model on a device if its table were replaced, which is what placing does: what is
    lent and still free, with the model's weights it holds now."""
    return live["free_memory_bytes"] + sum(live["loaded"].values())


def own_room(live: Mapping, weights: str | None = None, context: int | None = None) -> int | None:
    """What a device says it can hold at all, for ``weights`` read ``context`` positions at a time where it says so by
    length (``device_room_by_context``: the smallest length it names that is no shorter; none such, nothing), else
    whatever the model (``device_room_bytes``); None where it says neither."""
    by_length = (live.get("device_room_by_context") or {}).get(weights) if weights is not None and context is not None else None
    if by_length:
        enough = [int(length) for length in by_length if int(length) >= context]
        return by_length[str(min(enough))] if enough else 0
    return live.get("device_room_bytes")  # not sent by a unit from before 2026-12-04


def room_of(live: Mapping) -> int:
    """What a device could give a model if its table were replaced: what is lent (``lent_of``), and no more than
    the device says it can hold at all, where it says (a card the desktop also uses has less of its own than the
    owner may lend)."""
    lent, own = lent_of(live), live.get("device_room_bytes")  # not sent by a unit from before 2026-12-04
    return lent if own is None else min(lent, own)


def plan_from(
    cap: Capabilities,
    model: ChunkRef,
    agents: Mapping[str, object],
    coordinator: str,
    rule: Dispatch,
    *,
    batch: bool = False,
    main_seats: int | None = None,
    guesser: ChunkRef | None = None,
    pass_ms: Mapping[int, float] | None = None,
    draft_ms: tuple[Mapping[int, float], float] | None = None,
    passes: Callable[[Profile], bool] = Within(),
    helpers_by_curve: bool = False,
    seat_rule: SeatRule | None = None,
    searched: Callable[[], object] = lambda: None,
    **options,
) -> Assembled:
    """Make a placement for one model out of what the capability description
    holds, for the devices we have agents for.

    ``searched`` is called after each search for a layout, those for what would
    make the model fit (``NoPlacement.missing``) included.

    Layer timings and links are needed and their absence is an error. The
    rest is optional, and what is missing is said: without a curve for the
    main line's device the line gets the seats given (one, if none); without
    measured costs for the guesser nothing is guessed. Free memory is asked
    of each device now. Nothing is assigned here.

    A guesser that cannot go beside the main line, or whose costs there were
    not measured, is put on another device that knows it and writes ahead
    without being waited for (``plan_serving``). That form is chosen for
    batch jobs only when ``pass_ms`` is given: what a pass of the main line
    costs over one token and 0, 1, ... guesses, measured on this very
    layout by the caller, since it can only be measured once the layout
    stands. Without it the guesser is placed and nothing is guessed yet.

    ``draft_ms``: where the main line's last device has the model's own
    guessing layer, what a pass costs there over 0, 1, ... guesses and what
    a draft adds to it, measured by the caller on this layout once it
    stands, as ``pass_ms`` is (``drafting``).

    With ``helpers_by_curve`` a helper takes as many jobs at once as its own curve allows (``plan_serving``'s
    ``helper_curves``); without it, one.

    Two devices are cut between, or one made the other's helper, only if
    their recorded numerics allow one's work to be used for the other's
    (``tolerance.why_not``); ``passes`` is what counts as passing the
    tolerance test. Every pair refused is said, with the reason.
    """
    notes: list[str] = []

    def rely(what: str, source) -> None:
        caveat = source.caveat()
        notes.append(f"{what} ({source.when}{'; ' + caveat if caveat else ''})")

    key = model_key(model)
    facts, too_short = [], []
    context = options.get("context_tokens", 2048)
    for name in sorted(agents):
        if (name, key) not in cap.timings:
            notes.append(f"{name} was never timed on {model.weights}: left out")
            continue
        held = cap.models[(name, key)][0] if (name, key) in cap.models else None
        if held is not None and held.positions is not None and held.positions < context:
            # Its jobs would be refused there, every one (Slot.room): said here, where it can be read, instead.
            why = f"{name} holds {model.weights} for {held.positions} positions, fewer than the {context} a request may fill here"
            notes.append(f"{why}: left out")
            too_short.append((why, held.positions))
            continue
        live = agents[name].live()
        facts.append(cap.device_facts(name, model, lent_of(live), own_room(live, model.weights, context)))
        rely(f"layer timing of {name}", cap.timings[(name, key)][1])
    if not facts:
        if too_short:
            error = NotAssembled("; ".join(why for why, _ in too_short) + " (lengthen the model's file of whole numbers, or lower the context)")
            error.file_positions = max(positions for _, positions in too_short)  # the most any file here holds
            raise error
        raise NotAssembled(f"none of these devices was timed on {model.weights}")
    for fact in facts:
        # Where the device was also measured writing the whole model alone, that is the truth the
        # layer timing only predicts: say how far apart they are.
        measured = next((cap.curves[(fact.name, model, way)][0].ms_per_token.get(1) for way in (False, True)
                         if (fact.name, model, way) in cap.curves), None)
        if measured:
            predicted = fact.ms_per_pass + fact.model.layers * fact.ms_per_layer + fact.ms_to_score
            off = predicted / measured - 1
            notes.append(f"layer timing of {fact.name} predicts {predicted:.2f} ms per token written alone; measured "
                         f"{measured:.2f} ({off:+.0%})" + ("; beyond what placement allows for" if abs(off) > TIMING_ERROR else ""))
    names = [fact.name for fact in facts]
    model_facts = facts[0].model  # layers and names are the same on every device; sizes are taken per device
    sizes = {fact.model.hidden_bytes for fact in facts}
    if len(sizes) > 1:
        notes.append("these devices hold the model in numbers of different sizes: no line is cut between two that differ")
    links = {}
    whole_only = options.get("most_devices") == 1  # then nothing is handed from device to device
    if whole_only:
        notes.append("the model is laid on one device whole: these devices are not taken to reach each other")
    for i, a in enumerate(names):
        for b in names[i + 1:] if not whole_only else ():
            if frozenset((a, b)) not in cap.links:
                raise NotAssembled(f"no link between {a} and {b} is known; placement cannot weigh a cut without it")
            links[frozenset((a, b))], source = cap.links[frozenset((a, b))]
            rely(f"link between {a} and {b}", source)

    # What was recorded about a device's numerics counts only while the device still computes that
    # way: restarted with another engine or precision, it is a device nothing is known about.
    profiles = {}
    for name in names:
        recorded, now = cap.profiles.get((name, key), (None, None)), tuple(agents[name].numerics(model))
        if recorded[0] is not None and (recorded[0].engine, recorded[0].precision) != now:
            notes.append(f"{name} was recorded computing with {recorded[0].engine} in {recorded[0].precision} and now "
                         f"says {now[0]} in {now[1]}: what was recorded about its numerics is not used")
            recorded = (None, None)
        profiles[name] = recorded
    # Requests may be driven from somewhere that is none of the devices: its links count too.
    for name in names if coordinator not in names and not whole_only else ():
        if frozenset((coordinator, name)) in cap.links:
            links[frozenset((coordinator, name))], source = cap.links[frozenset((coordinator, name))]
            rely(f"link between {coordinator} and {name}", source)
    admitted = set()
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            mine, theirs = profiles[a], profiles[b]
            reason = why_not(mine[0], theirs[0], passes)
            if reason:
                notes.append(f"{a} and {b} are not used for each other's work: {reason}")
                continue
            admitted.add(frozenset((a, b)))
            if mine[0].engine != theirs[0].engine:
                rely(f"tolerance test of {a}", mine[1])
                rely(f"tolerance test of {b}", theirs[1])
                notes.append(f"{a} ({mine[0].engine}) and {b} ({theirs[0].engine}) are used for each other's work: both "
                             f"passed the tolerance test by {passes!r}, which is a proposed threshold, not a settled one")

    seats_by = seat_rule if seat_rule is not None else KeepShare(KEEP_SHARE)
    extra = dict(options, alike=lambda a, b: a == b or frozenset((a, b)) in admitted, seat_rule=seats_by)
    guess_costs = None
    # Each device's own curve with the whole model there, the way these seats run: a device that is made a helper
    # takes as many jobs at once as its curve allows. Kept under the chunk it was measured on.
    own_curves = {device: kept for (device, chunk, way), kept in cap.curves.items()
                  if helpers_by_curve and device in names and way == batch and chunk.part == Part.whole() and model_key(chunk) == key}
    if own_curves:
        extra["helper_curves"] = {device: kept[0] for device, kept in own_curves.items()}

    # Placement first without a curve or a guesser, to learn where the main line is: a curve
    # belongs to one device, and the guesser's sizes are those of the device that would hold it.
    def fits(devices, links_) -> bool:
        try:
            plan_serving(model_facts, devices, links_, coordinator, batch=batch, main_seats=main_seats or 1, **extra)
        except (ValueError, KeyError, NoPlacement):
            return False
        finally:
            searched()
        return True

    try:
        serving = plan_serving(model_facts, facts, links, coordinator, batch=batch, main_seats=main_seats or 1, **extra)
    except NoPlacement as error:  # what would make it fit, by the same placement: for the owner's page
        raise NoPlacement(str(error), missing=lambda: missing_room(facts, links, fits, headroom=extra.get("headroom", 0.9))) from error
    finally:
        searched()
    home = serving.plan.chosen.stages[0].device if serving.plan.chosen.whole else None
    back, least_on = given_back(cap, key, serving)
    if guesser is not None and back == 0:
        # Guesses that did not hold are taken back by the next pass, on every device of the line.
        notes.append(f"nothing is guessed: {', '.join(least_on)} take{'s' if len(least_on) == 1 else ''} back none of the guesses "
                     "a pass read, and those that did not hold would have to be")
        guesser = None
    if guesser is not None:
        elsewhere = {name: cap.models[(name, model_key(guesser))][0] for name in agents
                     if name != home and (name, model_key(guesser)) in cap.models}
        if elsewhere:
            extra["guesser_on"] = elsewhere
            rooms = {}
            for name in sorted(set(elsewhere) - set(names)):  # holds the guesser and not the model: asked for its room here
                rooms[name] = room_of(agents[name].live())
            if rooms:
                extra["guesser_room"] = rooms
        beside_costed = home is not None and (home, key, model_key(guesser)) in cap.guesses
        if beside_costed and (home, model_key(guesser)) in cap.models:
            extra["guesser"] = cap.models[(home, model_key(guesser))][0]
        if not elsewhere and "guesser" not in extra:
            # Not placed at all then: a guesser that will not be used is not loaded.
            notes.append(f"no measured costs of {guesser.weights} guessing for {model.weights} beside the main line on {home}, "
                         "and no other device is known to hold it: no guessing" if home is not None and (home, model_key(guesser)) in cap.models
                         else f"nothing is known about the guesser {guesser.weights} on any device that could hold it: no guessing")
        else:
            serving = plan_serving(model_facts, facts, links, coordinator, batch=batch, main_seats=main_seats or 1, **extra)
    # Kept under the chunk it was measured on, which says the model's numbers as that device reports them.
    curve = next((kept for (device, chunk, way), kept in cap.curves.items()
                  if device == home and way == batch and chunk.part == Part.whole() and model_key(chunk) == key), None) if home else None
    way = "sharing passes" if batch else "a slot per job"
    if curve is not None:
        # Seats read off the curve need memory for what each job remembers. If the count the
        # curve gives does not fit, the next smaller one that was measured is tried.
        wanted = [main_seats] if main_seats is not None else sorted(
            (n for n in curve[0].ms_per_token if n <= most_jobs(curve[0], seats_by)), reverse=True
        )
        problems = []
        for seats in wanted:
            try:
                serving = plan_serving(model_facts, facts, links, coordinator, batch=batch, main_seats=seats,
                                       curve=curve[0], **extra)
                break
            except (ValueError, NoPlacement) as error:
                problems.append(f"{seats} seats: {error}")
        else:
            notes.append(f"the concurrency curve of {home} could not be used ({'; '.join(problems)}): "
                         f"{main_seats or 1} seat(s)")
            curve = None
    if curve is not None:
        rely(f"concurrency curve of {home}, {way}", curve[1])
        if main_seats is None:
            notes.append(f"seats read off that curve: {serving.main_seats}, {seats_by.said()}")
            if problems:
                notes.append(f"the curve allows more, but they did not fit: {'; '.join(problems)}")
    elif notes and "could not be used" in notes[-1]:
        pass
    elif main_seats is None:
        notes.append(f"no concurrency curve for the main line ({way}): one seat")
    else:
        notes.append(f"no concurrency curve for the main line ({way}): {main_seats} seats as given, unchecked")

    helpers_do = []
    for name, seats in sorted(serving.helpers.items()):
        if name in own_curves and own_curves[name][0].ms_per_token.get(seats) is not None and seats > 1:
            rely(f"concurrency curve of {name}, {way}", own_curves[name][1])
            helpers_do.append(f"{name} helps with {seats} jobs at once, read off its own curve")
    ahead_needed = getattr(rule, "ahead_needed", None)  # a rule that holds slow helpers back says how far
    for name, slower in sorted(serving.helper_slower.items()):
        if ahead_needed is None:
            break
        needed = ahead_needed(slower, serving.main_seats)
        if needed > 0:
            helpers_do.append(f"{name} writes {slower:.1f} times slower than the main line: it copies a waiting job only when at least "
                              f"{math.ceil(needed)} are ahead of it in the line (a copy with less ahead could not be whole in time)")
    to_give = getattr(rule, "ahead_needed_to_give", None)  # a rule that gives batch jobs to helpers outright says when
    for name, slower in sorted(serving.helper_slower.items()):
        needed = to_give(slower, serving.main_seats) if to_give is not None else None
        if needed is not None:
            helpers_do.append(f"{name} is given a batch job to write by itself when at least {math.ceil(needed)} are ahead of it in the line"
                              if needed > 0 else f"{name} is given any waiting batch job to write by itself")
    notes += helpers_do
    if serving.plan.narrowed:
        notes.append(f"with so many devices, lines over {', '.join(map(str, serving.plan.narrowed))} of them were weighed only over devices "
                     "chosen first by a cheaper reckoning; a better line over others may have been missed")
    back, least_on = given_back(cap, key, serving)  # (the line may have moved, laid out again with the guesser)
    if guesser is not None and serving.guesser is not None and serving.guesser_apart:
        where = serving.guesser[0]
        if pass_ms is None:
            notes.append(f"{guesser.weights} is on {where} to guess ahead, but what a pass of the main line costs with guesses "
                         "was not measured on this layout: nothing is guessed yet")
        elif len(asked := within(pass_ms, back)) < 2:
            notes.append(f"{', '.join(least_on)} on the main line take{'s' if len(least_on) == 1 else ''} back none of the guesses a pass "
                         "read: nothing is guessed")
        else:
            rule = GuessAheadForBatch(rule, asked)
            notes.append(f"batch jobs are written with {guesser.weights} on {where} writing ahead, never waited for; "
                         f"a pass checks up to {rule.guesses} guesses")
            if not serving.plan.chosen.whole:
                notes.append("a guesser on a device of a cut line was measured on one layout only (a 14B over two machines)")
    elif guesser is not None and ("guesser" in extra or "guesser_on" in extra):
        costs = cap.guesses.get((home, key, model_key(guesser))) if home else None
        if serving.guesser is None:
            notes.append("the guesser was not placed (more than one seat on the main line, or no device has room for it): no guessing")
        elif costs is None:
            notes.append(f"no measured costs of {guesser.weights} guessing for {model.weights} on {home}: no guessing")
        else:
            guess_costs = replace(costs[0], pass_ms=within(costs[0].pass_ms, back))
            rely(f"costs of {guesser.weights} guessing for {model.weights}", costs[1])
    if guess_costs is not None:
        rule = GuessForBatch(rule, guess_costs)
        notes.append(f"batch jobs are written with {rule.guesses} guesses a round" if rule.guesses
                     else "guessing is not predicted to pay: batch jobs are written plainly")
    serving = drafting(cap, key, serving, back, least_on, draft_ms, notes)
    pieces = all(cap.models[(name, key)][0].pieces if (name, key) in cap.models else False
                 for name, _ in line_of(serving.plan))
    return Assembled(serving, rule, tuple(notes), frozenset(admitted), tuple(helpers_do), pieces)


def whole_from(model: ChunkRef, layers: int, device: str, agent, told: Mapping, rule: Dispatch, context: int) -> Assembled:
    """The layout on a device that runs whole models only, alone in its pool. It was not timed: what it says of the
    model (``DeviceAgent.told_of``) and what is lent there are all that is gone by, and no speed is said."""
    reads, lent = told.get("positions"), lent_of(agent.live())
    if reads is not None and reads < context:
        error = NotAssembled(f"{device} holds {model.weights} for {reads} positions, fewer than the {context} a request may fill here (lower the context)")
        error.file_positions = reads
        raise error
    if told["bytes"] > lent:
        raise NotAssembled(f"{device} runs {model.weights} whole or not at all: that takes {told['bytes'] / 2**30:.2f} GiB, and {lent / 2**30:.2f} are lent")
    return Assembled(whole_on(device, model, layers, context), rule, (
        f"{device} runs the whole model only: nothing was timed, so no speed is known",
        "what a job remembers there is not known beforehand: one request at a time"))


def given_back(cap: Capabilities, key: tuple, serving: Serving) -> tuple[int | None, list[str]]:
    """How many guesses of a pass the main line takes back, the least of what its devices give back
    (``place.ModelFacts.gives_back``; None: any number), and the devices that give back that least."""
    backs = {name: cap.models[(name, key)][0].gives_back() for name, _ in line_of(serving.plan) if (name, key) in cap.models}
    said = [back for back in backs.values() if back is not None]
    least = min(said) if said else None
    return least, sorted(name for name, back in backs.items() if back == least) if least is not None else []


def drafting(cap: Capabilities, key, serving: Serving, back: int | None, least_on: Sequence[str],
             measured: tuple[Mapping[int, float], float] | None, notes: list[str]) -> Serving:
    """Whether the main line drafts with the model's own guessing layer, and at what cost (``Serving.drafts``). Only
    a line over several devices: a model whole on one writes there by itself, and its engine drafts for itself.
    ``measured``: what a pass costs over k guesses on this layout, and what a draft adds to it."""
    stages = serving.plan.chosen.stages
    last = cap.models.get((stages[-1].device, key))
    if len(stages) < 2 or last is None or not last[0].drafts:
        return serving
    costs, most = None, MOST_DRAFTS if back is None else min(back, MOST_DRAFTS)
    if most == 0:
        notes.append(f"{', '.join(least_on)} on the main line take{'s' if len(least_on) == 1 else ''} back none of the guesses a "
                     "pass read: the guessing layer is fed, and nothing is drafted")
    elif measured is None:
        notes.append(f"{stages[-1].device} at the end of the line has the model's own guessing layer, but what drafts cost on this "
                     "layout was not measured: every pass feeds it, nothing is drafted yet")
    elif len(asked := within(measured[0], most)) < 2:
        notes.append("what drafts cost on this layout was measured over no guesses: nothing is drafted")
    else:
        costs = DraftCosts(asked, measured[1])
        notes.append(f"jobs are written with the model's own drafts from {stages[-1].device}: a pass checks up to {costs.most}, "
                     f"each at least {costs.sure_above / 2**16:.2f} sure, {costs.draft_ms:.1f} ms a draft")
    return replace(serving, drafts=True, draft_most=most, draft_costs=costs)


def within(pass_ms: Mapping[int, float], back: int | None) -> dict[int, float]:
    """The costs of passes over no more guesses than the line takes back (``back``; None: any number)."""
    return {k: ms for k, ms in pass_ms.items() if back is None or k <= back}


def open_queue(
    serving: Serving, agents: Mapping[str, object], rule: Dispatch, ask_every: float = 30.0, keep: int = 0,
    admitted: Collection[frozenset] = (), yields: bool = False, read_in: int = 0, goes_back: int | None = None,
    keep_common: int = 0,
) -> JobQueue:
    """Assign every device its rows and return the queue that feeds them.

    Each device's whole table is replaced: this serves one model, and
    anything else a device had loaded is unloaded. If a device refuses its
    rows the error is raised as it is, and devices assigned before it keep
    what they were given. ``keep`` is how many answered jobs the main line
    goes on remembering for a later job to continue. ``admitted`` is the
    pairs of devices found to compute closely enough (``Assembled.admitted``);
    a helper that computes differently from the main line and is not among
    them is refused by the queue. ``read_in``: the queue's, for a main line
    that reads in pieces exactly (``Assembled.reads_in_pieces``). ``goes_back``: how many tokens the model's jobs
    at rest can be taken back (None: any number), which a kept job is used by (``JobQueue``). ``keep_common``: how many
    beginnings that new conversations have in common the main line keeps besides (``JobQueue``; none where nothing is
    kept or jobs can be taken back any number).
    """
    missing = sorted(set(serving.table) - set(agents))
    if missing:
        raise NotAssembled(f"no agent for {', '.join(missing)}")
    for name, rows in serving.table.items():
        agents[name].assign(rows)
    main = [(agents[name], ref) for name, ref in line_of(serving.plan)]
    if serving.drafts:
        main = DraftingLine(main)
    helpers = {
        name: ([(agents[name], next(iter(serving.table[name][0].chunks)))], seats)
        for name, seats in serving.helpers.items()
    }
    guesser = None if serving.guesser is None else (agents[serving.guesser[0]], serving.guesser[1])
    return JobQueue(rule, main, serving.main_seats, helpers, ask_every, guesser=guesser, keep=keep, admitted=admitted,
                    guesser_apart=serving.guesser_apart, slower=serving.helper_slower, yields=yields, read_in=read_in,
                    goes_back=goes_back, drafts=serving.draft_costs, keep_common=keep_common)


def update_helpers(queue: JobQueue, serving: Serving, agents: Mapping[str, object], admitted: Collection[frozenset] = ()) -> None:
    """The main line stands as it was and only the helpers have changed: give the helpers their rows and tell
    the queue that stands, which goes on with every job it has. (A new queue over the same main line would
    count its seats as free while the old one's jobs still held them.)"""
    for name in serving.helpers:
        agents[name].assign(serving.table[name])
    helpers = {name: ([(agents[name], next(iter(serving.table[name][0].chunks)))], seats) for name, seats in serving.helpers.items()}
    queue.set_helpers(helpers, serving.helper_slower, admitted)


def read_settlements(agents: Mapping[str, object], since: Mapping[str, int] | None = None) -> tuple[dict, dict, dict]:
    """Ask each device for the settlements it has not been asked for yet.
    Returns them by device, the numbers to pass as ``since`` next time, and
    how many each device no longer had."""
    records, following, missed = {}, {}, {}
    for name, agent in agents.items():
        records[name], missed[name], seq = [], 0, (since or {}).get(name, 0)
        while True:  # a device answers a page at a time, so that no reply outgrows a message
            answer = agent.settled_since(seq)
            records[name] += answer["records"]
            missed[name] += answer["missed"]
            seq = answer["next"]
            if seq >= answer["total"]:
                break
        following[name] = seq
    return records, following, missed
