import json

import pytest

from fjotur import record as rules
from fjotur.host.record_state import RecordState, RecordUnreadable, facts_of

GIB = 2**30


def answered(model="m", machines=("a",), kinds=("mac",), per_s=None, holds=True):
    return rules.Answered(model, frozenset(machines), frozenset(kinds), per_s, holds)


def test_a_new_record_is_one_milestone_at_level_one():
    shown = rules.view(rules.started(100.0, "s"))
    assert shown["level"] == {"level": 1, "reached": 1, "from": 1, "next": 2}
    assert shown["events"] == [{"at": 100.0, "code": "installed"}] and shown["badges"] == [] and shown["tokens_written"] == 0
    assert shown["kinds"] == {"mac": 0, "nvidia": 0, "cpu": 0}


def test_no_milestone_is_the_last_and_nobody_goes_down_by_the_rules_of_before():
    """The first rules had fourteen milestones and level ten at the end; every one of them is still one."""
    record = rules.started(0.0, "s")
    machines = {f"k{i}": frozenset(k) for i, k in enumerate([{"mac"}, {"nvidia", "cpu"}, {"cpu"}, {"cpu"}, {"mac"}])}
    lines = [answered("m1", ("k0", "k1", "k2"), ("mac", "nvidia"), 9.1, holds=False), answered("m2"), answered("m3")]
    record = rules.advance(record, rules.Facts(machines, lines, 10_000_000), 5.0)
    names = rules.milestones(record)
    assert {"installed", "first_answer", "machines_2", "machines_3", "machines_5", "models_3", "tokens_10000", "tokens_100000", "tokens_10000000",
            *(f"badge_{b}" for b in rules.BADGES)} < set(names) and len(names) == len(set(names)) == 17
    assert not any(m.startswith("kind_") or m == "tokens_1000000" for m in names)  # the million is the badge
    assert rules.view(record)["level"] == {"level": 11, "reached": 17, "from": 17, "next": 20}
    assert rules.level(0) == {"level": 0, "reached": 0, "from": 0, "next": 1}
    assert [rules.level(n)["level"] for n in (4, 5, 6, 7, 13, 14, 16, 17, 20, 44)] == [3, 4, 4, 5, 9, 10, 10, 11, 12, 20]
    assert rules.reached("machines", 21) == [2, 3, 5, 10, 15, 20] and rules.reached("models", 30) == [3, 5, 10, 20, 30]
    assert rules.reached("months", 11) == [3, 6] and rules.reached("months", 40) == [3, 6, 12, 24, 36]
    assert rules.reached("tokens", 3_000_000) == [10_000, 30_000, 100_000, 300_000, 3_000_000] and rules.reached("tokens", 9_999) == []


def test_one_computer_for_three_months_is_level_six():
    record = rules.started(0.0, "s")
    for month, model in (("2026-01", "a"), ("2026-02", "b"), ("2026-05", "c")):  # two months without use in between
        record = rules.advance(record, rules.Facts({"k": frozenset({"mac"})}, [answered(model, ("k",))], 400_000, month=month, answers=3, work={"k": 9}), 1.0)
    record = rules.advance(record, rules.Facts(month="2026-06", work={"k": 9}), 2.0)  # stopped before its end: no answer that month
    assert len(rules.milestones(record)) == 9 and rules.view(record)["level"]["level"] == 6
    assert "months_3" in rules.milestones(record)


def test_three_machines_plugged_in_are_level_three_and_their_first_answer_together_level_five():
    machines = {"mini": frozenset({"mac"}), "mbp": frozenset({"mac"}), "pc": frozenset({"nvidia", "cpu"})}
    record = rules.advance(rules.started(0.0, "s"), rules.Facts(machines, []), 1.0)
    assert rules.view(record)["level"]["level"] == 3  # installed, two machines, three machines
    together = answered("m1", ("mini", "mbp", "pc"), ("mac", "nvidia"), 9.0)
    record = rules.advance(record, rules.Facts(machines, [together]), 2.0)
    assert rules.view(record)["level"]["level"] == 5  # and the first answer, written by three, of a Mac and a card


def test_badges_come_once_each_with_the_answer_that_won_them():
    record = rules.started(0.0, "s")
    record = rules.advance(record, rules.Facts({}, [answered("m1", ("a",))]), 1.0)
    assert record["badges"] == {} and record["events"][-1] == {"at": 1.0, "code": "model_first", "model": "m1", "machines": 1}
    two = answered("m1", ("a", "b"), ("mac", "nvidia"), 12.345)
    record = rules.advance(record, rules.Facts({}, [two]), 2.0)
    assert set(record["badges"]) == {"combined", "mac_nvidia"}
    assert {"at": 2.0, "code": "badge", "badge": "combined", "model": "m1", "machines": 2, "write_per_s": 12.3} in record["events"]
    again = rules.advance(record, rules.Facts({}, [two, answered("m1", ("a", "b", "c"))]), 3.0)
    assert again["badges"]["combined"] == 2.0 and again["badges"]["three"] == 3.0
    assert sum(e.get("badge") == "combined" for e in again["events"]) == 1


def test_a_mac_and_a_card_on_one_line_is_what_counts_not_what_the_machines_have():
    record = rules.advance(rules.started(0.0, "s"), rules.Facts({"a": frozenset({"mac"}), "b": frozenset({"nvidia", "cpu"})},
                                                                [answered("m", ("a", "b"), ("mac", "cpu"))]), 1.0)
    assert "mac_nvidia" not in record["badges"] and "combined" in record["badges"]


def test_a_million_tokens_is_a_badge_without_a_model():
    record = rules.advance(rules.started(0.0, "s"), rules.Facts(tokens=600_000), 1.0)
    record = rules.advance(record, rules.Facts(tokens=400_000), 2.0)
    assert record["events"][-1] == {"at": 2.0, "code": "badge", "badge": "million"}


def test_nothing_handed_in_takes_anything_away():
    record = rules.advance(rules.started(0.0, "s"), rules.Facts({"a": frozenset({"nvidia", "cpu"}), "b": frozenset({"mac"})},
                                                                [answered("m", ("a", "b"))], 50), 1.0)
    after = rules.advance(record, rules.Facts({"a": frozenset({"cpu"})}, [], -10), 2.0)
    assert after["machines"] == record["machines"] and after["tokens_written"] == 50 and after["models"] == ["m"]
    assert rules.view(after)["kinds"] == {"mac": 1, "nvidia": 1, "cpu": 1}
    joined = [e for e in after["events"] if e["code"] == "machine_joined"]
    assert sorted(e["kind"] for e in joined) == ["mac", "nvidia"]  # a machine of several kinds is said by its card


POOL = {
    "devices": {"mbp.cpu": {"machine": "mbp"}, "pc.card": {"machine": "pc"}, "pc.cpu": {"machine": "pc"}},
    "machines": {
        "mbp": {"hardware": {"mbp.cpu": {"kind": "mac", "model": "Apple M1 Pro"}}, "units": {"mbp.cpu": {"memory_bytes": 4 * GIB}}},
        "pc": {"hardware": {"pc.card": {"kind": "nvidia"}, "pc.cpu": {"kind": "cpu"}},
               "units": {"pc.card": {"memory_bytes": 10 * GIB}, "pc.cpu": {"memory_bytes": 16 * GIB}}}},
    "models": {"big": {"devices": ["mini.cpu", "pc.card", "pc.cpu"], "served": {"tokens": 300},
                       "whole_bytes": {"mini.cpu": 30 * GIB, "pc.card": 30 * GIB, "pc.cpu": 30 * GIB},
                       "wrote": {"mini.cpu,pc.card": {"answers": 2, "per_s": 9.14}}},
               "small": {"devices": ["mbp.cpu", "pc.card"], "served": {"tokens": 20},
                         "whole_bytes": {"mbp.cpu": 3 * GIB, "pc.card": 3 * GIB},
                         "wrote": {"pc.card": {"answers": 1, "per_s": None}}}}}
OWN = {"machine": "mini", "hardware": {"mini.cpu": {"kind": "mac"}}, "lent": {"mini.cpu": {"memory_bytes": 16 * GIB}}}


def test_the_pools_view_gives_machines_by_key_lines_and_whether_one_machine_holds_the_model():
    facts, last, _ = facts_of(POOL, OWN, lambda name: "#" + name, {})
    assert facts.machines == {"#mbp": {"mac"}, "#pc": {"nvidia", "cpu"}, "#mini": {"mac"}}
    assert facts.tokens == 320 and last == {"big": 300, "small": 20}
    big, small = facts.answered
    assert (big.model, big.machines, big.kinds, big.per_s, big.one_machine_holds) == ("big", {"#mini", "#pc"}, {"mac", "nvidia"}, 9.14, False)
    assert (small.machines, small.kinds, small.one_machine_holds) == ({"#pc"}, {"nvidia"}, True)
    facts, *_ = facts_of(POOL, OWN, lambda name: "#" + name, {"big": 250, "small": 40})  # the front started again: counted from 0
    assert facts.tokens == 50 + 20


def test_a_model_written_on_one_machine_or_beside_one_that_has_not_said_its_memory_is_not_a_big_one():
    # The card has not said what it lends: it is not taken to lend nothing.
    pool = {"devices": {"pc.card": {"machine": "pc"}, "mbp.cpu": {"machine": "mbp"}},
            "machines": {"pc": {"hardware": {"pc.card": {"kind": "nvidia"}}},
                         "mbp": {"hardware": {"mbp.cpu": {"kind": "mac"}}, "units": {"mbp.cpu": {"memory_bytes": 8 * GIB}}}},
            "models": {"m": {"devices": ["pc.card", "mbp.cpu"], "whole_bytes": {"pc.card": 3 * GIB, "mbp.cpu": 3 * GIB},
                             "wrote": {"pc.card": {"answers": 1}, "mbp.cpu,pc.card": {"answers": 1}}}}}
    alone, together = facts_of(pool, {}, str, {})[0].answered
    assert alone.one_machine_holds and together.one_machine_holds
    # Nothing known of any machine's memory: no badge either way.
    pool["machines"]["mbp"]["units"] = {}
    assert all(line.one_machine_holds for line in facts_of(pool, {}, str, {})[0].answered)

def test_a_driver_that_lends_nothing_is_a_machine_of_the_kind_it_could_lend():
    facts, *_ = facts_of({}, {"machine": "mini", "hardware": {}, "lent": {}, "lendable": {"cpu": {"kind": "mac"}}}, str, {})
    assert facts.machines == {"mini": {"mac"}}


def test_a_device_that_has_left_is_still_put_on_its_machine():
    pool = {"models": {"m": {"devices": [], "wrote": {"pc.card,pc.cpu": {"answers": 1}}}}}
    facts, *_ = facts_of(pool, {}, str, {})
    assert facts.answered[0].machines == {"pc"}


def test_the_record_is_kept_without_names_and_grows_across_looks(tmp_path):
    now = [1000.0]
    state = RecordState(tmp_path / "record.json", lambda: now[0], born=lambda: 500.0, salt=lambda: "pepper")
    shown = state.view(POOL, OWN)
    assert shown["since"] == 500.0 and shown["kinds"] == {"mac": 2, "nvidia": 1, "cpu": 1} and shown["tokens_written"] == 320
    assert [b["id"] for b in shown["badges"]] == ["combined", "mac_nvidia", "big_model"]
    kept = (tmp_path / "record.json").read_text()
    for name in ("mbp", "mini", "pc.card", "Apple"):
        assert name not in kept
    now[0] = 2000.0
    shown = state.view({"models": {"big": {"served": {"tokens": 310}}}}, {})  # the others left; the front still counts
    assert shown["kinds"] == {"mac": 2, "nvidia": 1, "cpu": 1} and shown["tokens_written"] == 330
    assert json.loads((tmp_path / "record.json").read_text())["salt"] == "pepper"


def test_a_record_that_cannot_be_read_is_left_as_it_is(tmp_path):
    path = tmp_path / "record.json"
    path.write_text("{not json")
    state = RecordState(path, lambda: 1.0, born=lambda: 0.0)
    with pytest.raises(RecordUnreadable):
        state.observe(POOL, OWN)
    assert path.read_text() == "{not json"


def test_the_record_is_the_drivers_and_a_supplier_does_not_see_it(tmp_path):
    from fjotur import snapshot
    from fjotur.host.actions import HostActions
    from fjotur.host.page import PageError
    from fjotur.host.plan import read_settings

    path = tmp_path / "host.toml"
    path.write_text('machine = "mbp"\njoin = "100.64.0.1:47311"\nweights = []\n')
    role = ["owner"]
    actions = HostActions(path, read_settings(path.read_text()), catalog_text=lambda: "{}", pause_file=tmp_path / "pause",
                          restart=lambda why: None, role=lambda: role[0])
    snapshot.write(tmp_path / "pool.json", {"models": {}, "via": "mini"})
    with pytest.raises(PageError) as raised:
        actions.record()
    assert (raised.value.code, raised.value.status, raised.value.more) == ("not_driver", 409, {"driver": "mini"})
    role[0] = "supplier"
    with pytest.raises(PageError) as raised:
        actions.record()
    assert (raised.value.code, raised.value.status) == ("not_allowed", 403)


def test_a_machine_is_taken_in_once_it_has_said_what_it_is():
    record = rules.advance(rules.started(0.0, "s"), rules.Facts({"a": frozenset()}), 1.0)
    assert record["machines"] == {} and [e["code"] for e in record["events"]] == ["installed"]
    record = rules.advance(record, rules.Facts({"a": frozenset({"nvidia", "cpu"})}), 2.0)
    assert record["events"][-1] == {"at": 2.0, "code": "machine_joined", "kind": "nvidia"}

def month_of(at):
    """Months of 100 seconds, from 2025-01."""
    n = int(at) // 100
    return f"{2025 + n // 12}-{n % 12 + 1:02d}"


def kept(tmp_path, now, members=None, said=None):
    return RecordState(tmp_path / "record.json", lambda: now[0], born=lambda: 0.0, salt=lambda: "pepper", month_of=month_of,
                       members=lambda: members, say=(said if said is not None else []).append)


def seen(front, did, answers=1, **more):
    return {**POOL, "front": front, "did": {"big": did},
            "models": {"big": {**POOL["models"]["big"], "wrote": {"mini.cpu,pc.card": {"answers": answers}}}}, **more}


def by_month(state, pool):
    shown = state.card(pool, OWN)
    kind = {c["id"]: c["kind"] for c in shown["computers"]}
    return {m["month"]: {kind[k]: n for k, n in m["work"].items()} for m in shown["months"]}


def test_what_each_machine_did_goes_under_the_month_it_was_seen_in(tmp_path):
    now = [10.0]
    state = kept(tmp_path, now)
    assert by_month(state, seen("f1", {"mini.cpu": 100, "pc.card": 300})) == {"2025-01": {"mac": 100, "nvidia": 300}}
    now[0] = 150.0
    assert by_month(state, seen("f1", {"mini.cpu": 160, "pc.card": 300, "pc.cpu": 7}, answers=3)) == {
        "2025-01": {"mac": 100, "nvidia": 300}, "2025-02": {"mac": 60, "nvidia": 7}}  # a machine's devices are one
    assert [m["answers"] for m in state.read()["months"].values()] == [1, 2]


def test_a_front_or_a_host_that_starts_again_loses_and_doubles_nothing(tmp_path):
    now = [10.0]
    kept(tmp_path, now).observe(seen("f1", {"mini.cpu": 100}), OWN)
    state = kept(tmp_path, now)  # the host started again, the view is still the same front's
    assert by_month(state, seen("f1", {"mini.cpu": 100})) == {"2025-01": {"mac": 100}}
    # Another front counts from nothing, and may already have counted more than the one before when it is first seen.
    assert by_month(state, seen("f2", {"mini.cpu": 150})) == {"2025-01": {"mac": 250}}
    tokens = state.read()["tokens_written"]
    # A view read before that and handed in after it is old: of the same front, or of the one before.
    assert by_month(state, seen("f2", {"mini.cpu": 120})) == {"2025-01": {"mac": 250}}
    assert by_month(state, seen("f1", {"mini.cpu": 100})) == {"2025-01": {"mac": 250}}
    assert by_month(state, seen("f2", {"mini.cpu": 151})) == {"2025-01": {"mac": 251}}
    assert state.read()["tokens_written"] == tokens


def test_a_machine_that_left_keeps_its_place_and_goes_on_under_it_when_it_comes_back(tmp_path):
    now = [10.0]
    kept(tmp_path, now, {"mbp", "pc"}).observe(seen("f1", {"mini.cpu": 5, "pc.card": 5}), OWN)
    before = kept(tmp_path, now, {"mbp", "pc"}).card({}, OWN)["computers"]
    assert [c["left"] for c in before] == [None] * 3 and {c["joined"] for c in before} == {"2025-01"}
    now[0] = 250.0
    gone = kept(tmp_path, now, {"mbp"}).card({}, OWN)["computers"]
    assert [c["id"] for c in gone] == [c["id"] for c in before]
    assert {c["kind"]: c["left"] for c in gone if c["left"]} == {"nvidia": "2025-03"}
    assert kept(tmp_path, now, None).card({}, OWN)["computers"] == gone  # not known who belongs: nothing changes
    now[0] = 450.0
    assert kept(tmp_path, now, {"mbp", "pc"}).card({}, OWN)["computers"] == before
    now[0] = 550.0
    kept(tmp_path, now, {"mbp"}).observe({}, OWN)
    went = [e for e in kept(tmp_path, now, {"mbp"}).read()["events"] if e["code"] == "machine_left"]
    assert went == [{"at": 250.0, "code": "machine_left", "kind": "nvidia", "months": 3},
                    {"at": 550.0, "code": "machine_left", "kind": "nvidia"}]  # it was away in between: not said how long


def test_the_card_says_sizes_the_largest_public_model_and_the_name(tmp_path):
    pool = seen("f1", {"mini.cpu": 5})
    pool["machines"] = {"pc": {"hardware": {"pc.card": {"kind": "nvidia", "model": "NVIDIA GeForce RTX 4070 Ti", "memory_total_bytes": 12282 * 2**20},
                                            "pc.cpu": {"kind": "cpu", "model": "AMD Ryzen 5", "memory_total_bytes": 64 * GIB}}}}
    own = {**OWN, "hardware": {"mini.cpu": {"kind": "mac", "model": "Apple M4 Pro", "memory_total_bytes": 32 * GIB}}}
    state = kept(tmp_path, [120.0])
    state.name("深夜食堂")
    shown = state.card(pool, own, {"big": 9})
    assert shown["rules"] == 2
    assert (shown["name"], shown["since_month"], shown["this_month"]) == ("深夜食堂", "2025-01", "2025-02")
    assert {c["kind"]: c["tier_gb"] for c in shown["computers"]} == {"mac": 32, "nvidia": 12} and shown["memory_tier_gb"] == 44
    assert {c["kind"]: c["model"] for c in shown["computers"]} == {"mac": "Apple M4 Pro", "nvidia": "NVIDIA GeForce RTX 4070 Ti"}
    assert [c["model"] for c in state.card({}, {})["computers"]] == [None, None]  # neither says it now
    assert "Apple" not in (tmp_path / "record.json").read_text() and "Apple" not in json.dumps(state.backup(pool, own))
    assert shown["largest_model"] == "big" and state.card(pool, own)["largest_model"] is None  # not a public one: not named
    state.name(None)
    assert state.card(pool, own)["name"] is None
    assert [rules.two_digits(n) for n in (0, 7, 99, 100, 12_345_678, 10**15)] == [0, 7, 99, 100, 12_000_000, 10**15]


def test_a_damaged_record_is_put_aside_and_goes_on_from_the_copy(tmp_path):
    now, said = [10.0], []
    path = tmp_path / "record.json"
    state = kept(tmp_path, now, said=said)
    state.observe(seen("f1", {"mini.cpu": 100}), OWN)
    state.observe(seen("f1", {"mini.cpu": 200}), OWN)  # the copy is of before this
    for damage in (b"", b"\xff\xfe\x00", b"{", b"[]", json.dumps({**state.read(), "months": {"2025-01": 3}}).encode()):
        now[0] += 1
        path.write_bytes(damage)
        assert by_month(kept(tmp_path, now, said=said), seen("f1", {"mini.cpu": 200})) == {"2025-01": {"mac": 200}}
        assert (tmp_path / f"record-damaged-{int(now[0])}.json").read_bytes() == damage
    assert len(said) == 5
    path.unlink()
    assert by_month(kept(tmp_path, now), seen("f1", {"mini.cpu": 200})) == {"2025-01": {"mac": 200}}


def test_a_later_versions_record_is_left_alone_even_beside_a_copy(tmp_path):
    state = kept(tmp_path, [10.0])
    state.observe(seen("f1", {"mini.cpu": 1}), OWN)
    state.observe(seen("f1", {"mini.cpu": 2}), OWN)
    later = json.dumps({**state.read(), "version": rules.VERSION + 1})
    (tmp_path / "record.json").write_text(later)
    with pytest.raises(RecordUnreadable):
        state.observe(seen("f1", {"mini.cpu": 3}), OWN)
    assert (tmp_path / "record.json").read_text() == later


def test_a_record_of_before_the_months_were_kept_goes_on_and_a_clock_not_set_yet_goes_under_its_first_month(tmp_path):
    now = [310.0]
    old = {k: v for k, v in kept(tmp_path, now).observe(POOL, OWN).items() if k not in ("months", "computers", "last_front", "sizes", "origin")}
    old["since"] = 200.0
    (tmp_path / "record.json").write_text(json.dumps(old))
    now[0] = 0.0
    shown = kept(tmp_path, now).card(seen("f1", {"mini.cpu": 9}), OWN)
    state = kept(tmp_path, now, set())
    assert [c["left"] for c in state.card({}, OWN)["computers"]].count(None) == 1
    assert [m["month"] for m in shown["months"]] == ["2025-03"] and {c["joined"] for c in shown["computers"]} == {"2025-04"}


def test_a_machine_found_gone_when_this_is_first_kept_is_no_event(tmp_path):
    old = {k: v for k, v in kept(tmp_path, [10.0]).observe(POOL, OWN).items() if k not in ("months", "computers", "last_front", "sizes", "origin")}
    (tmp_path / "record.json").write_text(json.dumps(old))
    found = kept(tmp_path, [510.0], set()).observe({}, OWN)
    assert [c.get("left") for c in found["computers"].values()].count("2025-06") == 2
    assert not [e for e in found["events"] if e["code"] == "machine_left"]


def test_a_milestone_of_tokens_is_dated_from_when_that_is_kept_and_not_before(tmp_path):
    now = [10.0]
    state = kept(tmp_path, now)
    old = {k: v for k, v in state.observe({**POOL, "models": {"big": {"served": {"tokens": 40_000}}}}, OWN).items() if k not in ("reached", "undated")}
    (tmp_path / "record.json").write_text(json.dumps(old))
    now[0] = 310.0
    shown = {m["id"]: m["on"] for m in state.card({"models": {"big": {"served": {"tokens": 120_000}}}}, OWN)["milestones"]}
    assert shown == {"installed": "2025-01", "machines_2": "2025-01", "machines_3": "2025-01", "tokens_10000": None, "tokens_30000": None, "tokens_100000": None}
    now[0] = 410.0
    shown = {m["id"]: m["on"] for m in state.card({"models": {"big": {"served": {"tokens": 320_000}}}}, OWN)["milestones"]}
    assert shown["tokens_300000"] == "2025-05" and shown["tokens_100000"] is None
