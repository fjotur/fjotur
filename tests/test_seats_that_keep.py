"""A pool that was let choose serves as many requests at once as leave room for a conversation: the numbers are those of
two models' files and of an M4 Pro (their sizes, and the milliseconds each of 1, 2, 4 and 8 at once took a token)."""

import json
from types import SimpleNamespace as Of

import pytest
from fake_engine import FakeEngine

from fjotur import capability
from fjotur.agent import DeviceAgent
from fjotur.capability import Source
from fjotur.contract import ChunkRef
from fjotur.dispatch import HelpTheWaiting
from fjotur.front import Pool
from fjotur.place import Concurrency, NoPlacement, WithinBudget
from fjotur.transport import AgentServer, MeetingPoint

GIB = 2**30
KEYS, SMALL, HASHED = 6939660, 33554440, 8283148  # what a layer remembers of a request of 8,192 positions, by its kind
MODELS = {
    "4B": {"layers": 32, "layer_bytes": 112000350, "table_bytes": 636692480, "head_bytes": 636692480, "state_bytes": 1024, "hidden_bytes": 10240,
           "job_bytes": 5204738, "holds": ([KEYS] * 3 + [SMALL]) * 8},
    "35B": {"layers": 40, "layer_bytes": 438435738, "table_bytes": 573122560, "head_bytes": 577907712, "state_bytes": 512, "hidden_bytes": 32768,
            "job_bytes": 5281180, "holds": [KEYS, HASHED, KEYS, 17369096] + ([KEYS] * 3 + [17369096]) * 9},
}
# How the Mac's service is started decides how fast it writes, and that how many at once stay within 50 ms a token.
QUICK = {"4B": {1: 21.6, 2: 23.3, 4: 31.6, 8: 49.2}, "35B": {1: 26.4, 2: 34.0, 4: 52.3}}
SLOWER = {"4B": {1: 23.1, 2: 24.8, 4: 33.8, 8: 52.6}, "35B": {1: 45.0, 2: 57.0}}


class Refusing(dict):
    """A device's word on every way of keeping: no."""

    def get(self, tried, *_):
        return "no memory"


def described(model, curve):
    facts, source = MODELS[model], {"when": "then", "steady": None, "given": False}
    return capability.loads(json.dumps({
        "format": capability.READS[-1],
        "models": [{"device": "a", "weights": model, **{k: v for k, v in facts.items() if k != "holds"}, "tied": False, "quantization": "", "compute_dtype": "",
                    "version": "base", "takes_back": False, "positions": 131072, "given_back": 64, "pieces": True,
                    "holds_by_layer": {"8192": facts["holds"]}, "source": source}],
        "timings": [{"device": "a", "model": [model, "", "", "base"], "ms_per_layer": 0.6, "ms_per_pass": 0.07, "ms_to_score": 3.0, "read_ms_per_position": 0.06,
                     "source": source}],
        "curves": [{"device": "a", "chunk": [model, [0, None, True, True], "", "", "base"], "batch": True, "ms_per_token": curve, "source": source}],
        "links": [{"between": ["front", "a"], "gbps": 1.0, "round_trip_ms": 0.2, "source": source}], "guesses": [], "profiles": []}))


def chosen(model, curve, lent, **told):
    """What a pool of one device lending so many bytes serves at once and keeps, and what it says of that."""
    told = {"keep": None, **told}
    pool = Pool(model, MODELS[model]["layers"], [[1, 2]] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8192, batch=True,
                seat_rule=WithinBudget(50.0), **told)
    pool._cap = measured = described(model, curve)
    agents = {"a": Of(live=lambda: {"free_memory_bytes": int(lent), "loaded": {}}, numerics=lambda ref: ("fake", "whole"))}
    keep, common, why = pool._keep_for(measured, agents, {}, pool._placement)
    made = pool._weigh(measured, agents, None, {}, pool._placement, keep=keep, common=common)
    return made.serving.main_seats, keep, why


@pytest.mark.parametrize("way", [QUICK, SLOWER], ids=["quick", "slower"])
@pytest.mark.parametrize("model, lent, quick, slower", [
    ("4B", 6.1, (2, 0), (2, 0)),  # what a new pool lends it: not even one at once leaves room, so as many as ever
    ("4B", 7.1, (2, 1), (2, 1)),  # four at once kept none
    ("4B", 9.0, (4, 1), (4, 1)),  # eight at once, which the quicker way of starting allows, kept none
    ("35B", 21.0, (2, 1), (1, 1)),
    ("35B", 23.0, (2, 2), (1, 3)),
])
def test_as_many_at_once_as_leave_room_for_a_conversation(way, model, lent, quick, slower):
    seats, keep, why = chosen(model, way[model], lent * GIB)
    assert (seats, keep) == (quick if way is QUICK else slower), why


def test_the_pool_says_what_the_conversation_cost_it():
    assert chosen("4B", QUICK["4B"], 7.1 * GIB)[2].startswith("1 kept with 2 at once: 4, which the device gains from, leave no room for one")


@pytest.mark.parametrize("told, expected", [({"main_seats": 8}, (8, 0)), ({"main_seats": 4}, (4, 1)), ({"keep": 0}, (8, 0)), ({"keep": 1}, (4, 1))])
def test_what_the_owner_asked_for_is_left_as_it_is(told, expected):
    assert chosen("4B", QUICK["4B"], 9 * GIB, **told)[:2] == expected


def test_where_the_device_refuses_what_is_kept_as_many_are_served_as_without_it(monkeypatch):
    """A device that takes no layout with a conversation kept (it said so when it was given one): none is given up for it."""
    monkeypatch.setattr(Pool, "_keep_refused", property(lambda self: Refusing(), lambda self, value: None), raising=False)
    monkeypatch.setattr(Pool, "_keep_refused_for", property(lambda self: self._keeping_here({"a": None}, self._placement), lambda self, value: None), raising=False)
    seats, keep, why = chosen("4B", QUICK["4B"], 9 * GIB)
    assert (seats, keep) == (8, 0) and "refused by a device" in why


@pytest.mark.parametrize("lent", [0, -1, -GIB, 4 * GIB])
def test_a_device_with_no_room_is_refused_as_ever(lent):
    with pytest.raises(NoPlacement):
        chosen("4B", QUICK["4B"], lent)


@pytest.mark.parametrize("lent", [5.6 * GIB, 6.0 * GIB, 6.6 * GIB, 8.1 * GIB, 64 * GIB, 2**62])
def test_one_at_once_is_the_least_and_what_was_measured_the_most(lent):
    seats, keep, _ = chosen("4B", QUICK["4B"], lent)
    assert 1 <= seats <= max(QUICK["4B"]) and 0 <= keep <= 4


def test_with_more_room_neither_is_ever_given_up_for_nothing():
    """Over every tenth of a GiB: where a conversation is kept it stays kept with more, and none is given up that would have been kept."""
    found = [chosen("4B", QUICK["4B"], tenth / 10 * GIB)[:2] for tenth in range(56, 140)]
    kept = [keep > 0 for _, keep in found]
    assert kept == sorted(kept) and True in kept and False in kept
    seats = [n for n, keep in found if keep]
    assert seats == sorted(seats) and seats[-1] == 8


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize("curve", [
    {1: 0, 2: 0, 4: 0}, {1: -1, 2: -1, 4: -1}, {1: NAN, 2: NAN, 4: NAN}, {1: INF, 2: INF}, {}, {2: 20, 4: 30}, {0: 1, 1: 20, 2: 21, 4: 30}, {-3: 1, 1: 20, 4: 30},
    {1: 20, 2: 21, 10**9: 22}, {1: 30, 2: 20, 4: 10},
], ids=["zero", "negative", "no numbers", "endless", "empty", "not one", "none at once", "fewer than none", "a billion at once", "faster together"])
@pytest.mark.parametrize("lent", [5.6, 7.1, 9.0, 64.0])
def test_what_a_device_says_of_its_speed_never_gets_it_more_at_once_nor_less_than_one(curve, lent):
    """The curve is a device's own word. Whatever it says, the rule gives up seats at most: never more than without it, and one is left."""
    without, _, _ = chosen("4B", curve, lent * GIB, keep=0)
    seats, keep, _ = chosen("4B", curve, lent * GIB)
    assert 1 <= seats <= without and (seats == without or keep > 0)


def weighed_as(monkeypatch, found, refused=(), **told):
    """What ``_keep_for`` chooses where the layouts are ``found``: {conversations kept: (devices of the line, at once)}, the rest not fitting."""
    import fjotur.front as front

    def weigh(self, measured, agents, small, busy, placement, keep=None, common=None, one_device=False):
        if (keep or 0) not in found:
            raise NoPlacement("no room")
        line, seats = found[keep or 0]
        return Of(serving=Of(plan=line, main_seats=seats))

    monkeypatch.setattr(Pool, "_weigh", weigh)
    monkeypatch.setattr(front, "line_of", lambda plan: [(name, 1) for name in plan])
    monkeypatch.setattr(front, "said", lambda made: str(made.serving))
    pool = Pool("m", 1, [[1, 2]] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8192, batch=True, keep=None, keep_common=0, **told)
    agents = {"a": None, "b": None}
    pool._keep_refused = {(keep, 0, (("a", 1),)): "no memory" for keep in refused}
    pool._keep_refused_for = pool._keeping_here(agents, pool._placement)
    return pool._keep_for(None, agents, {}, pool._placement)[0]


@pytest.mark.parametrize("found, refused, kept", [
    ({0: ("a", 8), 1: ("a", 4), 2: ("a", 4), 3: ("a", 1)}, (), 2),  # the most at once first, then the most kept beside so many
    ({0: ("a", 8), 1: ("a", 4), 2: ("a", 2)}, (1,), 2),  # one way was refused by the device, and the other was not
    ({0: ("a", 8), 1: ("a", 4), 2: ("a", 4)}, (2,), 1),
    ({0: ("a", 8), 1: ("a", 4), 2: ("a", 2)}, (1, 2), 0),
    ({0: ("a", 8), 1: ("b", 4)}, (), 0),  # only on another device: not for this
    ({0: ("a", 8), 1: ("b", 4), 2: ("a", 2)}, (), 2),
    ({0: ("a", 8), 1: ("a", 0), 2: ("a", -4)}, (), 0),  # never none at once
])
def test_every_way_of_keeping_is_weighed_for_itself(monkeypatch, found, refused, kept):
    assert weighed_as(monkeypatch, found, refused) == kept


@pytest.mark.parametrize("seats", [9, 16, 10**9])
def test_a_layout_with_more_at_once_than_without_the_rule_is_not_the_rules(monkeypatch, seats):
    """Were placement ever to answer with more seats beside a conversation than without one, on the way to giving seats up none are gained."""
    assert weighed_as(monkeypatch, {0: ("a", 8), 1: ("a", seats)}) == 1  # as before the rule: kept beside no fewer
    assert weighed_as(monkeypatch, {0: ("a", 8), 1: ("a", seats), 2: ("a", 2)}, refused=(1,)) == 2


@pytest.mark.parametrize("told, expected", [({}, (1, 1)), ({"main_seats": 2}, (2, 0)), ({"keep": 0}, (2, 0))])
def test_the_pool_that_is_laid_out_serves_and_keeps_what_was_chosen(monkeypatch, told, expected):
    """Through a pool's own laying out, over a device that comes: it serves what was chosen, and laid out again it stays so."""
    point, engine = MeetingPoint(b"shared"), FakeEngine()
    engine.gives_back = 1
    server = AgentServer(DeviceAgent("a", engine, 1000), b"shared", allowed_weights={"m"}, join=point.address)
    pool = Pool("m", 4, [[1, 2, 3]] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8, keep_common=0, batch=True,
                seat_rule=WithinBudget(50.0), **{"keep": None, **told})

    def measured(cap, agent, weights, *_, **__):  # (what the clock says of a fake engine is another figure each time)
        cap.put_curve(Concurrency(True, {1: 10.0, 2: 12.0}, agent.name, ChunkRef(weights)), Source("then"))
        raise ValueError("nothing more to say of it")

    monkeypatch.setattr("fjotur.front.measure_sharing", measured)
    try:
        assert point.came("a", 30)
        pool.look(lambda name: point.agent(name, wait=2) if point.came(name, 0.5) else None, ["a"], point.id_of, point.here)
        assert pool.made is not None, pool.why_not
        assert (pool.made.serving.main_seats, pool.kept) == expected, pool.kept_why
        first = pool.queue
        for _ in range(3):
            pool.lay_out()
        assert pool.queue is first
    finally:
        server.close()
        point.close()


def test_how_many_layouts_one_choice_weighs_is_bounded(monkeypatch):
    """Whatever a device says it holds: none kept, then for every number of beginnings, twice, four ways of keeping."""
    from fjotur.front import KEEP_COMMON, KEEP_MOST

    asked = []
    real = Pool._weigh
    monkeypatch.setattr(Pool, "_weigh", lambda self, *a, **k: (asked.append(k), real(self, *a, **k))[1])
    assert chosen("4B", QUICK["4B"], 7.1 * GIB)[:2] == (2, 1)
    assert len(asked) <= 2 + 2 * KEEP_MOST * (KEEP_COMMON + 1)  # (the second of the 2 is the test's own)
