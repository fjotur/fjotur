"""The public device catalog is made of totals: one entry per combination, never a report as it was sent."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("site_aggregate", Path(__file__).resolve().parent.parent / "site" / "aggregate.py")
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)

MAC = {"kind": "mac", "model": "Apple M4 Pro", "memory_gb": 64}
CARD = {"kind": "nvidia", "model": "RTX 4070 Ti", "memory_gb": 12}
HELPER = {"kind": "cpu", "model": "16 threads", "memory_gb": 32, "helper": True}


def report(devices, model="Qwen/Qwen2.5-14B-Instruct", speed=10.0, answer="a", date="2026-12-10", nickname=None, revision="r1", fjotur="1.2.0"):
    return {"devices": devices, "test": {"model": model, "revision": revision}, "fjotur": fjotur, "speed": {"write_tokens_per_s": speed},
            "answer_sha256": answer, "date": date, "nickname": nickname}


def test_one_entry_per_combination_whatever_the_order_and_without_helpers():
    out = agg.aggregate([report([MAC, CARD]), report([CARD, MAC, HELPER], speed=14.0), report([MAC])])
    keys = [c["key"] for c in out["combos"]]
    assert keys == ["Apple M4 Pro · 64 GB + RTX 4070 Ti · 12 GB", "Apple M4 Pro · 64 GB"]
    both = out["combos"][0]
    assert both["reports"] == 2
    assert both["models"][0]["write_per_s"] == 12.0  # the median, not either report's own
    assert all(d.get("helper") is None for d in both["devices"]) and len(both["devices"]) == 2


def test_only_the_discoverers_nickname_and_the_first_date_are_kept():
    out = agg.aggregate([report([MAC, CARD], date="2026-12-12", nickname="later"), report([MAC, CARD], date="2026-12-10T08:00", nickname="first")])
    c = out["combos"][0]
    assert c["discoverer"] == "first" and c["since"] == "2026-12-10"
    assert "later" not in str(out)


def test_answers_are_compared_only_within_one_model_file_and_version():
    out = agg.aggregate([
        report([MAC, CARD], answer="a"), report([MAC], answer="a"), report([MAC], answer="b"), report([MAC], answer="a"),
        report([CARD], answer="z", revision="r2"),  # another file: its own answer, not a difference
    ])
    by = {c["key"]: c for c in out["combos"]}
    assert by["Apple M4 Pro · 64 GB"]["same_answer"] is False
    assert by["Apple M4 Pro · 64 GB + RTX 4070 Ti · 12 GB"]["same_answer"] is True
    assert by["RTX 4070 Ti · 12 GB"]["same_answer"] is True


def test_the_largest_model_a_combination_ran_comes_first():
    out = agg.aggregate([report([MAC], model="Qwen/Qwen2.5-1.5B-Instruct"), report([MAC], model="Qwen/Qwen2.5-14B-Instruct")])
    assert out["combos"][0]["largest"] == "Qwen/Qwen2.5-14B-Instruct"


def test_the_wanted_list_is_kept_and_the_format_says_its_version():
    out = agg.aggregate([], ["Apple M4"])
    assert out == {"v": 2, "combos": [], "wanted": ["Apple M4"]}
