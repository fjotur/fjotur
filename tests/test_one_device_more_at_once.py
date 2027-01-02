"""A model that one device holds, and serves several requests at once on, is not cut over two that serve one at a time,
unless one request alone is much sooner answered so."""

import json
from types import SimpleNamespace as Of

import pytest
from test_seats_that_keep import GIB, MODELS, QUICK

from fjotur import capability
from fjotur.dispatch import HelpTheWaiting
from fjotur.front import LINE_WORTH_ONE_AT_ONCE, Pool
from fjotur.place import WithinBudget, line_of

SOURCE = {"when": "then", "steady": None, "given": False}


def described(devices, model="4B"):
    """``devices``: name -> (milliseconds a layer takes for a token written, for a position read, the curve or None)."""
    facts = {k: v for k, v in MODELS[model].items() if k != "holds"}
    return capability.loads(json.dumps({
        "format": capability.READS[-1],
        "models": [{"device": d, "weights": model, **facts, "tied": False, "quantization": "", "compute_dtype": "", "version": "base", "takes_back": False,
                    "positions": 131072, "given_back": 64, "pieces": True, "holds_by_layer": {"8192": MODELS[model]["holds"]}, "source": SOURCE} for d in devices],
        "timings": [{"device": d, "model": [model, "", "", "base"], "ms_per_layer": write, "ms_per_pass": 0.07, "ms_to_score": 0.5, "read_ms_per_position": read,
                     "source": SOURCE} for d, (write, read, _) in devices.items()],
        "curves": [{"device": d, "chunk": [model, [0, None, True, True], "", "", "base"], "batch": True, "ms_per_token": curve, "source": SOURCE}
                   for d, (_, _, curve) in devices.items() if curve],
        "links": [{"between": pair, "gbps": 1.0, "round_trip_ms": 0.2, "source": SOURCE} for pair in (["front", "a"], ["front", "b"], ["a", "b"])],
        "guesses": [], "profiles": [{"device": d, "model": [model, "", "", "base"], "engine": "fake", "precision": "whole", "suite": "", "reference": "",
                                     "measured": None, "yardstick": None, "source": SOURCE} for d in devices]}))


def pool_of(devices, lent, **told):
    pool = Pool("4B", 32, [[1, 2]] * 2, coordinator="front", rule=HelpTheWaiting(), when=lambda: "now", context_tokens=8192, batch=True,
                seat_rule=WithinBudget(50.0), **{"keep": None, "peers": True, "read_in": 512, **told})
    pool._cap = described(devices)
    agents = {d: Of(live=lambda gib=lent[d]: {"free_memory_bytes": int(gib * GIB), "loaded": {}}, numerics=lambda ref: ("fake", "whole")) for d in devices}
    return pool, agents


def laid(devices, lent, **told):
    """The devices of the line, how many at once and how many conversations kept, of a pool of ``devices`` lending ``lent`` GiB each."""
    pool, agents = pool_of(devices, lent, **told)
    keep, common, _, one = pool._choose(pool._cap, agents, {}, pool._placement)
    made = pool._weigh(pool._cap, agents, None, {}, pool._placement, keep=keep, common=common, one_device=one)
    return [name for name, _ in line_of(made.serving.plan)], made.serving.main_seats, keep


ALIKE = {"a": (0.57, 0.072, QUICK["4B"]), "b": (0.57, 0.072, QUICK["4B"])}  # as an M4 Pro was measured
MUCH_FASTER_CARD = {"a": (0.6, 0.06, QUICK["4B"]), "b": (0.05, 0.001, None)}  # reads and writes many times as fast, and has room for a part


def test_without_the_rule_two_devices_alike_are_cut_between_and_answer_one():
    pool, agents = pool_of(ALIKE, {"a": 9.0, "b": 9.0})
    made = pool._weigh(pool._cap, agents, None, {}, pool._placement, keep=0, common=0)
    assert len(line_of(made.serving.plan)) == 2 and made.serving.main_seats == 1


def test_two_devices_alike_leave_the_model_on_one_which_answers_several():
    alone = laid({"a": ALIKE["a"]}, {"a": 9.0})
    line, seats, keep = laid(ALIKE, {"a": 9.0, "b": 9.0})
    assert len(line) == 1 and (seats, keep) == alone[1:] and seats > 1


def test_a_line_that_answers_much_sooner_is_kept_though_it_takes_one():
    line, seats, _ = laid(MUCH_FASTER_CARD, {"a": 9.0, "b": 3.0})
    assert len(line) == 2 and seats == 1


def test_a_model_no_device_holds_alone_is_cut_as_ever():
    line, seats, _ = laid(ALIKE, {"a": 3.6, "b": 3.6})
    assert len(line) == 2 and seats == 1


@pytest.mark.parametrize("told", [{"main_seats": 1}, {"main_seats": 2}])
def test_a_number_the_owner_gave_decides_nothing_here(told):
    pool, agents = pool_of(ALIKE, {"a": 9.0, "b": 9.0}, **told)
    keep, common, why = pool._keep_for(pool._cap, agents, {}, pool._placement)
    assert pool._choose(pool._cap, agents, {}, pool._placement) == (keep, common, why, False)


def test_a_device_never_measured_with_several_leaves_the_line_as_it_was():
    slow = {d: (w, r, {1: 21.6}) for d, (w, r, _) in ALIKE.items()}
    pool, agents = pool_of(slow, {"a": 9.0, "b": 9.0})
    assert pool._choose(pool._cap, agents, {}, pool._placement)[3] is False


def test_several_at_once_are_not_bought_with_the_conversation_the_line_keeps():
    # lending so little each alone takes several and keeps none, and the two together keep some
    found = [(lent / 10, laid(ALIKE, {"a": lent / 10, "b": lent / 10})) for lent in range(50, 100, 3)]
    for lent, (line, seats, keep) in found:
        pool, agents = pool_of(ALIKE, {"a": lent, "b": lent})
        kept_by_the_line = pool._keep_for(pool._cap, agents, {}, pool._placement)[0]
        assert min(keep, 1) >= min(kept_by_the_line, 1), (lent, line, seats)


def test_the_share_is_two_thirds():
    assert LINE_WORTH_ONE_AT_ONCE == 2 / 3


@pytest.mark.parametrize("weighed, one", [(1.0, True), (1.49, True), (1.51, False), (float("nan"), False)])
def test_how_much_later_one_request_may_be_answered(monkeypatch, weighed, one):
    def made(names, seats, ms):
        stages = [Of(device=n, first_layer=0, layers=16) for n in names]
        return Of(serving=Of(plan=Of(chosen=Of(stages=stages, weighed=ms, ms_per_token=1.0)), main_seats=seats))

    monkeypatch.setattr("fjotur.front.line_of", lambda plan: [(s.device, None) for s in plan.chosen.stages])
    monkeypatch.setattr(Pool, "_weigh", lambda self, *a, one_device=False, **k: made(["a"], 4, weighed) if one_device else made(["a", "b"], 1, 1.0))
    monkeypatch.setattr(Pool, "_keep_for", lambda self, *a, one_device=False, **k: (1, 0, None))
    pool, agents = pool_of(ALIKE, {"a": 9.0, "b": 9.0})
    assert pool._choose(pool._cap, agents, {}, pool._placement)[3] is one


def test_a_line_within_one_computer_is_left_as_it_is():
    both = {"a": ("b",), "b": ("a",)}
    pool, agents = pool_of(ALIKE, {"a": 9.0, "b": 9.0}, direct=lambda name: both[name])
    assert pool._choose(pool._cap, agents, {}, pool._placement) == (*pool._keep_for(pool._cap, agents, {}, pool._placement), False)


def test_devices_told_not_to_be_cut_between_are_left_as_they_are():
    pool, agents = pool_of(ALIKE, {"a": 9.0, "b": 9.0}, peers=False)
    assert pool._choose(pool._cap, agents, {}, pool._placement) == (*pool._keep_for(pool._cap, agents, {}, pool._placement), False)


def test_one_that_comes_goes_and_comes_again_never_lowers_how_many_are_answered():
    first = laid({"a": ALIKE["a"]}, {"a": 9.0})[1]
    pool, both = pool_of(ALIKE, {"a": 9.0, "b": 9.0})
    for here in (["a"], ["a", "b"], ["a"], ["a", "b"]):
        agents = {name: both[name] for name in here}
        keep, common, _, one = pool._choose(pool._cap, agents, {}, pool._placement)
        made = pool._weigh(pool._cap, agents, None, {}, pool._placement, keep=keep, common=common, one_device=one)
        assert made.serving.main_seats >= first, here
