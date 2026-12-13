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


def test_there_are_fourteen_milestones_and_all_of_them_is_the_top_level():
    record = rules.started(0.0, "s")
    machines = {f"k{i}": frozenset(k) for i, k in enumerate([{"mac"}, {"nvidia", "cpu"}, {"cpu"}, {"cpu"}, {"mac"}])}
    lines = [answered("m1", ("k0", "k1", "k2"), ("mac", "nvidia"), 9.1, holds=False), answered("m2"), answered("m3")]
    record = rules.advance(record, rules.Facts(machines, lines, 10_000_000), 5.0)
    assert len(rules.milestones(record)) == 14 and not any(m.startswith("kind_") for m in rules.milestones(record))
    assert rules.view(record)["level"] == {"level": 10, "reached": 14, "from": 14, "next": None}
    assert rules.level(0) == {"level": 0, "reached": 0, "from": 0, "next": 1}
    assert [rules.level(n)["level"] for n in (4, 5, 6, 7, 13, 14)] == [3, 4, 4, 5, 9, 10]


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
    facts, last = facts_of(POOL, OWN, lambda name: "#" + name, {})
    assert facts.machines == {"#mbp": {"mac"}, "#pc": {"nvidia", "cpu"}, "#mini": {"mac"}}
    assert facts.tokens == 320 and last == {"big": 300, "small": 20}
    big, small = facts.answered
    assert (big.model, big.machines, big.kinds, big.per_s, big.one_machine_holds) == ("big", {"#mini", "#pc"}, {"mac", "nvidia"}, 9.14, False)
    assert (small.machines, small.kinds, small.one_machine_holds) == ({"#pc"}, {"nvidia"}, True)
    facts, _ = facts_of(POOL, OWN, lambda name: "#" + name, {"big": 250, "small": 40})  # the front started again: counted from 0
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
    facts, _ = facts_of({}, {"machine": "mini", "hardware": {}, "lent": {}, "lendable": {"cpu": {"kind": "mac"}}}, str, {})
    assert facts.machines == {"mini": {"mac"}}


def test_a_device_that_has_left_is_still_put_on_its_machine():
    pool = {"models": {"m": {"devices": [], "wrote": {"pc.card,pc.cpu": {"answers": 1}}}}}
    facts, _ = facts_of(pool, {}, str, {})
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
