"""Usage statistics: the reports as they would be sent, the owner's choice, and this week's tallies."""

import json

import pytest

from fjotur.host.page import PageError
from fjotur.host.usage_state import UsageState, week_of
from fjotur.usage import COMMON, VERSION, Facts, class_of, reports

GIB = 2**30
MINI = {"cpu": {"kind": "mac", "model": "Apple M4 Pro", "memory_total_bytes": 64 * GIB, "threads": 14}}
PC = {"pc.card": {"kind": "nvidia", "model": "NVIDIA GeForce RTX 4070 Ti", "memory_total_bytes": 12 * GIB - 2**28},
      "pc.cpu": {"kind": "cpu", "model": "12th Gen Intel(R) Core(TM) i7-12700K", "memory_total_bytes": 64 * GIB}}
LAPTOP = {"mbp.cpu": {"kind": "mac", "model": "Apple M1 Pro", "memory_total_bytes": 16 * GIB}}


def test_a_machine_is_said_as_a_coarse_class_and_a_rare_combination_as_other():
    assert class_of(MINI) == "apple-m-64gb" and class_of(PC) == "nvidia-12gb" and class_of(LAPTOP) == "apple-m-16gb"
    assert class_of({"x.cpu": {"kind": "cpu", "memory_total_bytes": 31 * GIB}}) == "x86-32gb"  # a machine says a little less
    assert class_of({}) is None
    common = reports(Facts(True, "1.4.0", "macOS", machines=[MINI, PC]), COMMON, set())[0]
    rare = reports(Facts(True, "1.4.0", "macOS", machines=[MINI, PC, LAPTOP]), COMMON, set())[0]
    assert common == {"topic": "pool", "body": {"machines": "2+", "classes": ["apple-m-64gb", "nvidia-12gb"]}}
    assert rare == {"topic": "pool", "body": {"machines": "2+", "classes": "other"}}


def test_the_drivers_reports_say_ranges_and_only_a_model_on_the_catalogue_by_name():
    facts = Facts(True, "1.4.0", "macOS", machines=[MINI], weeks=3.2, tokens_week=45_000, model="Qwen/Qwen2.5-1.5B-Instruct",
                  tokens_per_s=101.0, carried=True, errors={"NoRoom": 2, "LineLost": 0})
    pool, use, models, problems = reports(facts, COMMON, {"Qwen/Qwen2.5-1.5B-Instruct"})
    assert use["body"] == {"machines": "1", "weeks": "2-4", "used_this_week": True, "tokens_this_week": "10k-100k"}
    assert models["body"] == {"machines": "1", "model": "Qwen/Qwen2.5-1.5B-Instruct", "tokens_per_second": "50+", "carried": True}
    assert problems["body"] == {"version": "1.4.0", "os": "macOS", "errors": {"NoRoom": 2}}
    own = reports(Facts(True, "1.4.0", "macOS", machines=[MINI], model="someone/their-own-finetune"), COMMON, {"Qwen/Qwen2.5-1.5B-Instruct"})
    assert own[2]["body"]["model"] == "other" and own[1]["body"]["used_this_week"] is None  # what is not known is not guessed


def test_a_machine_that_is_not_the_driver_says_only_its_own_problems():
    said = reports(Facts(False, "1.4.0", "Windows"), COMMON, set())
    assert [r["topic"] for r in said] == ["problems"]


def test_the_weeks_tally_adds_what_the_front_counted_since_the_last_look_and_starts_again_each_week(tmp_path):
    now = [1_796_000_000.0]
    state = UsageState(tmp_path / "usage.json", lambda: now[0])
    state.observe({"m": {"tokens": 100, "carried": 0, "failed": {"NoRoom": 1}}})
    data = state.observe({"m": {"tokens": 250, "carried": 1, "failed": {"NoRoom": 1}}})
    assert data["tally"] == {"tokens": 250, "carried": 1, "failed": {"NoRoom": 1}}
    data = state.observe({"m": {"tokens": 30, "carried": 0, "failed": {}}})  # the front started again: it counts from 0
    assert data["tally"]["tokens"] == 280
    now[0] += 7 * 86400
    assert week_of(now[0]) != data["week"] and state.read()["tally"] == {"tokens": 0, "carried": 0, "failed": {}}
    assert state.read()["choice"] == "unasked" and state.choose("share", VERSION)["choice"] == "share"
    with pytest.raises(ValueError):
        state.choose("maybe", VERSION)


def test_on_the_driver_the_page_gets_the_reports_from_the_pools_view_and_the_choice_is_kept(tmp_path):
    from test_host_page import actions_on

    actions, path = actions_on(tmp_path, [])
    pool = {"machines": {"pc": {"hardware": PC, "os": "Windows 11"}},
            "models": {"Qwen/Qwen2.5-1.5B-Instruct": {"served": {"tokens": 1234, "carried": 0, "failed": {}}, "pace_ms": 9.9}}}
    (tmp_path / "pool.json").write_text(json.dumps(pool))
    got = actions.usage()
    assert got["version"] == VERSION and got["choice"] == "unasked" and got["chosen_version"] is None and got["sent"] == []
    topics = {r["topic"]: r["body"] for r in got["preview"]}
    assert topics["pool"] == {"machines": "1", "classes": ["nvidia-12gb"]}
    assert topics["use"]["tokens_this_week"] == "1-10k" and topics["models"]["tokens_per_second"] == "50+"
    from fjotur.app import VERSION as ours

    assert topics["problems"]["version"] == ours != "unknown"  # read from the source where the package is not installed
    said = json.dumps(got["preview"])
    assert "pc" not in said.replace("pool", "").replace("tokens_per_second", "") and "RTX" not in said and "Intel" not in said
    with pytest.raises(PageError) as stale:
        actions.set_usage({"choice": "share", "version": VERSION + 1})
    assert stale.value.code == "stale_version" and stale.value.status == 409
    with pytest.raises(PageError):
        actions.set_usage({"choice": "share"})
    assert actions.set_usage({"choice": "no", "version": VERSION})["choice"] == "no"
    assert actions.usage()["chosen_version"] == VERSION


def test_without_a_service_that_takes_the_reports_the_page_is_not_asked_whether_to_share(tmp_path):
    from test_host_page import actions_on, ask_page_as

    actions, _ = actions_on(tmp_path, [])
    assert actions.usage_to is None  # as the host starts it today
    for method, body in (("GET", None), ("PUT", {"choice": "share", "version": VERSION})):
        status, raw = ask_page_as(actions, tmp_path, method, "/api/usage", body)
        assert status == 404 and json.loads(raw)["code"] == "not_found"
    assert actions.usage_state.read()["choice"] == "unasked"  # nothing was chosen through it
    actions.usage_to = "https://reports.example"  # once there is one, the page asks as before
    assert ask_page_as(actions, tmp_path, "GET", "/api/usage")[0] == 200
    status, raw = ask_page_as(actions, tmp_path, "PUT", "/api/usage", {"choice": "no", "version": VERSION})
    assert status == 200 and json.loads(raw)["choice"] == "no"
