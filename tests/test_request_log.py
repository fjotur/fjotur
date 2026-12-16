"""The request log: a line for each request the entry is asked, answered or turned away, with its time, model, way in,
outcome and counts of tokens, and nothing of what was asked or answered or of who asked."""
import datetime
import http.client
import json
import time
from contextlib import contextmanager

from fake_engine import FakeEngine
from test_entry_http import KEY, WHOLE, Chat

from fjotur.agent import DeviceAgent
from fjotur.contract import Slot
from fjotur.dispatch import HelpTheWaiting
from fjotur.entry import Entry, Model
from fjotur.entry_anthropic import AnthropicMessages
from fjotur.entry_http import EntryServer
from fjotur.jobs import JobQueue
from fjotur.request_log import CALLER_HEADER, RequestLog, via_of

NOON = datetime.datetime(2026, 12, 17, 12, 0, 0).timestamp()
MARK = "PELICAN-7731"  # said by a caller in every way it can: none of it may reach the log


def lines(folder):
    return [json.loads(line) for path in sorted(folder.glob("*.jsonl")) for line in path.read_text().splitlines()]


def test_a_request_answered_is_one_line_of_its_time_model_way_in_outcome_and_counts(tmp_path):
    log = RequestLog(tmp_path, lambda: NOON, ["m"], print)
    log.answered(via="anthropic", model="m", kind="interactive", outcome="done", prompt_tokens=1200, cached_tokens=1116,
                 written=40, waited_s=2.345, took_s=6.0)
    assert lines(tmp_path) == [{"at": "2026-12-17T11:59:54", "via": "anthropic", "model": "m", "kind": "interactive",
                                "outcome": "done", "prompt": 1200, "cached": 1116, "written": 40, "waited_s": 2.35,
                                "took_s": 6.0}]
    assert [p.name for p in tmp_path.iterdir()] == ["2026-12-17.jsonl"]


def test_a_request_turned_away_says_why_in_a_word_and_names_only_a_model_served_here(tmp_path):
    log = RequestLog(tmp_path, lambda: NOON, ["m"], print)
    log.refused(via="openai", why="busy", model="m")
    log.refused(via="openai", why="too_long", model=MARK)
    log.refused(via=MARK, why=MARK)
    assert [(l["via"], l["model"], l["outcome"], l["why"]) for l in lines(tmp_path)] == [
        ("openai", "m", "refused", "busy"), ("openai", None, "refused", "too_long"), ("other", None, "refused", "refused")]


def test_only_this_programs_own_callers_are_told_apart_by_what_they_say_of_themselves():
    assert via_of("asks", "openai") == "asks" and via_of("batch", "openai") == "batch" and via_of("check", "anthropic") == "check"
    assert via_of(MARK, "responses") == "responses" and via_of(None, "ollama") == "ollama"


def test_a_file_a_day_and_the_days_past_what_is_kept_are_deleted_when_a_new_day_begins(tmp_path):
    now = [NOON]
    log = RequestLog(tmp_path, lambda: now[0], ["m"], print, keep_days=2)
    for day in range(4):
        now[0] = NOON + day * 86400
        log.refused(via="openai", why="busy")
    (tmp_path / "notes.jsonl").write_text("not one of ours\n")
    now[0] = NOON + 4 * 86400
    log.refused(via="openai", why="busy")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["2026-12-19.jsonl", "2026-12-20.jsonl", "2026-12-21.jsonl",
                                                          "notes.jsonl"]


def test_a_log_that_cannot_be_written_says_so_once_and_never_fails_the_request(tmp_path):
    blocked = tmp_path / "requests"
    blocked.write_text("a file where the folder would be")
    said = []
    log = RequestLog(blocked, lambda: NOON, ["m"], said.append)
    for _ in range(3):
        log.refused(via="openai", why="busy")
    assert len(said) == 1 and "REQUEST LOG not written" in said[0]


@contextmanager
def logged(folder, seats=1):
    agent = DeviceAgent("m", FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    line = JobQueue(HelpTheWaiting(), [(agent, WHOLE)], seats)
    log = RequestLog(folder, time.time, ["m"], print)
    ids = iter(f"job-{n}" for n in range(1000))

    def on_record(record):
        log.answered(via=record.via, model=record.model, kind=record.kind, outcome=record.outcome,
                     prompt_tokens=record.prompt_tokens, cached_tokens=record.cached_tokens, written=record.tokens,
                     waited_s=None if record.first_text is None else record.first_text - record.arrived,
                     took_s=record.ended - record.arrived)

    entry = Entry({"m": Model(line, Chat(), 64)}, lambda: next(ids), time.monotonic, on_record=on_record)
    server = EntryServer(entry, ["m"], KEY, kind="interactive", equivalence="distribution", max_tokens=6,
                         new_seed=lambda: 4242, clock=time.time, requests=log,
                         formats=[AnthropicMessages(entry, ["m"], kind="interactive", equivalence="distribution",
                                                    new_seed=lambda: 4242)])
    try:
        yield server
    finally:
        server.close()


def post(server, path, body, **headers):
    link = http.client.HTTPConnection(*server.address, timeout=10)
    link.request("POST", path, json.dumps(body).encode(), {"Authorization": "Bearer " + KEY.decode(), **headers})
    response = link.getresponse()
    response.read()
    link.close()
    return response.status


def test_each_request_through_the_entry_is_logged_with_its_way_in_and_nothing_a_caller_said(tmp_path):
    asked = [{"role": "user", "content": f"hello {MARK}"}]
    tools = [{"type": "function", "function": {"name": MARK, "parameters": {"type": "object"}}}]
    with logged(tmp_path) as server:
        assert post(server, "/v1/chat/completions", {"model": "m", "messages": asked, "max_tokens": 5}) == 200
        assert post(server, "/v1/chat/completions", {"model": "m", "messages": asked, "max_tokens": 5},
                    **{CALLER_HEADER: "asks", "User-Agent": MARK}) == 200
        assert post(server, "/v1/messages", {"model": "m", "max_tokens": 5, "messages": asked},
                    **{CALLER_HEADER: MARK}) == 200
        assert post(server, "/v1/chat/completions", {"model": MARK, "messages": asked}) == 400
        assert post(server, "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "x" * 80}]}) == 400
        assert post(server, "/v1/chat/completions", {"model": "m", "messages": asked, "tools": tools, MARK: 1}) == 400
        link = http.client.HTTPConnection(*server.address, timeout=10)
        link.request("POST", "/v1/chat/completions", b"{}", {"Authorization": "Bearer wrong"})
        assert link.getresponse().status == 401
        link.close()
    found = lines(tmp_path)
    assert [(l["via"], l["model"], l["outcome"], l.get("why")) for l in found] == [
        ("openai", "m", "done", None), ("asks", "m", "done", None), ("anthropic", "m", "done", None),
        ("openai", None, "refused", "refused"), ("openai", "m", "refused", "too_long"), ("openai", None, "refused", "invalid"),
        ("openai", None, "refused", "key")]
    assert all(l["prompt"] > 0 and l["written"] == 5 and l["took_s"] >= l["waited_s"] >= 0 for l in found[:3])
    written = "".join(path.read_text() for path in tmp_path.glob("*.jsonl"))
    assert MARK not in written and "job-" not in written and "hello" not in written


def test_the_list_of_models_and_counting_are_not_requests_for_an_answer(tmp_path):
    with logged(tmp_path) as server:
        assert post(server, "/v1/fjotur/count", {"requests": [{"model": "nope", "messages": []}]}) == 200
        assert post(server, "/v1/models", {}) == 404
        assert post(server, "/v1/messages/count_tokens", {"model": "nope", "messages": []}) >= 400  # another format's count
    assert lines(tmp_path) == []
