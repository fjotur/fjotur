import io
import json
import subprocess
import sys
import threading
import time

import pytest

from fjotur.mcp import Server, ToolFailed, Tools, models_view, pool_view


class FakeHost:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def call(self, method, path, body=None, timeout=None):
        self.calls.append((method, path, body))
        for (m, prefix), answer in self.routes.items():
            if m == method and path.startswith(prefix):
                return answer(path, body) if callable(answer) else answer
        raise ToolFailed("not_found", f"nothing at {path}")


class FakeDesk:
    def __init__(self):
        self.submitted = []

    def submit(self, caller, job):
        self.submitted.append((caller, job))
        return {"job": f"{caller}/{job['key']}", "key": job["key"], "state": "received"}

    def status(self, caller, which, full=False):
        return [{"key": which, "state": "running"}]

    def result(self, caller, key):
        return {"key": key, "state": "done", "outputs": {"scores": {"path": "/somewhere/out/scores", "bytes": 3}}}

    def cancel(self, caller, key):
        return {"key": key, "cancel": "asked"}

    def listed(self, caller):
        return [{"job_id": "train-1", "state": "done", "group": None, "created_at": 10.0}]


ANSWER = {"text": "Tokyo", "model": "o/m", "finish_reason": "stop"}


def test_ask_model_starts_an_ask_on_the_host_waits_for_it_and_gives_its_answer():
    states = iter(["running", "done"])
    host = FakeHost({("POST", "/api/asks"): {"job_id": "ask-aaaaaaaaaaaa", "state": "queued"},
                     ("GET", "/api/asks/ask-aaaaaaaaaaaa/result"): ANSWER,
                     ("GET", "/api/asks/ask-aaaaaaaaaaaa"): lambda path, body: {"state": next(states)}})
    tools = Tools(host, FakeDesk(), "research-project")
    assert tools.call("ask_model", {"model": "o/m", "prompt": "Capital of Japan?", "timeout_seconds": 10}) == ANSWER
    assert host.calls[0] == ("POST", "/api/asks", {"model": "o/m", "prompt": "Capital of Japan?", "max_tokens": 1024})  # timeout stays here; the limit is this tool's own


def test_an_ask_that_runs_past_its_timeout_goes_on_and_says_how_to_get_it():
    now = [0.0]
    host = FakeHost({("POST", "/api/asks"): {"job_id": "ask-bbbbbbbbbbbb"},
                     ("GET", "/api/asks/ask-bbbbbbbbbbbb"): lambda path, body: now.__setitem__(0, now[0] + 60) or {"state": "running"}})
    tools = Tools(host, FakeDesk(), "owner", clock=lambda: now[0])
    with pytest.raises(ToolFailed) as raised:
        tools.call("ask_model", {"model": "o/m", "prompt": "write a lot", "timeout_seconds": 100})
    body = raised.value.body()
    assert body["code"] == "timeout" and body["job_id"] == "ask-bbbbbbbbbbbb" and "job_result" in body["next"]
    for bad in ({"model": "o/m", "prompt": "x", "timeout_seconds": 900}, {"model": "o/m", "prompt": "x", "timeout_seconds": 0}):
        with pytest.raises(ToolFailed) as raised:
            tools.call("ask_model", bad)
        assert raised.value.code == "bad_request"


def test_one_set_of_job_tools_for_asks_and_command_jobs_with_the_former_names_kept():
    host = FakeHost({("POST", "/api/asks"): {"job_id": "ask-cccccccccccc", "state": "queued"},
                     ("GET", "/api/asks/ask-cccccccccccc/result"): {**ANSWER, "text": "abcdefghij"},
                     ("GET", "/api/asks/ask-cccccccccccc"): {"state": "done"},
                     ("GET", "/api/asks"): {"jobs": [{"job_id": "ask-cccccccccccc", "state": "done", "created_at": 20.0, "model": "o/m"}]},
                     ("DELETE", "/api/asks/ask-cccccccccccc"): {"state": "cancelled"}})
    desk = FakeDesk()
    tools = Tools(host, desk, "research-project")
    assert tools.call("start_job", {"ask": {"model": "o/m", "prompt": "x"}})["job_id"] == "ask-cccccccccccc"
    assert tools.call("start_job", {"command": {"key": "train-1"}})["state"] == "received"
    assert tools.call("submit_job", {"job": json.dumps([{"key": "train-2"}])})[0]["key"] == "train-2"  # as research-project calls it today
    assert [c for c, _ in desk.submitted] == ["research-project", "research-project"]
    part = tools.call("job_result", {"job_id": "ask-cccccccccccc", "from_char": 2, "max_chars": 3})
    assert part["text"] == "cde" and part["total_chars"] == 10
    assert tools.call("job_result", {"key": "train-1"})["outputs"]["scores"]["path"] == "/somewhere/out/scores"
    assert tools.call("job_status", {"which": "train-1"})[0]["state"] == "running"
    assert tools.call("cancel_job", {"job_id": "ask-cccccccccccc"})["state"] == "cancelled"
    listed = tools.call("list_jobs", {})["jobs"]
    assert [(j["job_id"], j["kind"]) for j in listed] == [("ask-cccccccccccc", "ask"), ("train-1", "command")]
    with pytest.raises(ToolFailed) as raised:
        tools.call("start_job", {"command": {"key": "ask-dddddddddddd"}})  # a key that would read as an ask
    assert raised.value.code == "bad_request"
    with pytest.raises(ToolFailed) as raised:
        tools.call("read_key", {})
    assert raised.value.code == "bad_request" and "ask_model" in raised.value.next_step


def test_what_an_agent_sees_of_the_pool_and_its_models_has_codes_and_no_paths():
    status = {"machine": "mini", "role": "owner", "lent": {}, "processes": {}, "yielding": {"held": False, "for": None}, "paused": False,
              "models_folder": "/Users/someone/fjotur/models"}
    pool = {"driver": "mini", "age_s": 2.0, "devices": {"pc.card": {}},
            "machines": {"pc": {"held_for": None, "paused": False, "units": {"pc.card": {"state": "running", "memory_bytes": 10 * 2**30}}},
                         "mbp": {"held_for": "input", "paused": False, "units": {"mbp.cpu": {"state": "held", "memory_bytes": 2**30}}}},
            "models": {"o/m": {"layers": [{"device": "pc.card", "first": 1, "last": 28}], "helpers": ["pc.cpu"], "seats": 8}}}
    view = pool_view(status, pool)
    assert view["machines"]["pc"]["state"] == "online" and view["machines"]["mbp"]["state"] == "yielded"
    assert view["machines"]["mbp"]["held_for"] == "input" and view["models"]["o/m"]["layers"][0]["last"] == 28
    assert "/Users/" not in json.dumps(view)
    catalog = {"models": {"o/m": {"layers": 28, "whole": {"sha256": "3680d0ca4103" + "0" * 52, "size": 5}},
                          "o/big": {"layers": 48, "whole": {"sha256": "5" * 64, "size": 9}}}}
    models = {m["name"]: m for m in models_view(catalog, pool)}
    assert models["o/m"]["state"] == "ready" and models["o/m"]["revision"] == "3680d0ca4103"
    assert models["o/big"]["state"] == "not_downloaded" and models["o/big"]["why_not"]


def lines_of(out):
    return [json.loads(line) for line in out.getvalue().splitlines()]


def test_a_slow_call_holds_up_nothing_and_a_refusal_is_a_tool_error_with_its_code():
    gate = threading.Event()

    class Slow:
        def call(self, name, arguments):
            if name == "slow":
                gate.wait(5)
                return {"done": True}
            raise ToolFailed("unknown_model", "no model x", "call list_models", available=["o/m"])

    out = io.StringIO()
    server = Server(Slow(), out)
    server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "slow", "arguments": {}}})
    server.handle({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "other", "arguments": {}}})
    time.sleep(0.2)
    said = {m["id"]: m for m in lines_of(out)}
    assert 2 in said and 1 not in said  # the ping was answered while the slow call ran
    refusal = json.loads(said[3]["result"]["content"][0]["text"])
    assert said[3]["result"]["isError"] and refusal["code"] == "unknown_model" and refusal["available"] == ["o/m"] and refusal["next"]
    gate.set()
    time.sleep(0.2)
    assert {m["id"] for m in lines_of(out)} == {1, 2, 3}


def test_told_to_drain_it_takes_no_new_call_and_ends_once_the_ones_it_has_are_answered():
    gate = threading.Event()

    class Slow:
        def call(self, name, arguments):
            gate.wait(5)
            return {"ok": True}

    out = io.StringIO()
    server = Server(Slow(), out)
    requests = [{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "slow"}},
                {"jsonrpc": "2.0", "method": "notifications/brunna/drain", "params": {"v": 1}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "slow"}}]
    ended = threading.Thread(target=server.serve, args=([json.dumps(r) for r in requests],))
    ended.start()
    time.sleep(0.2)
    assert ended.is_alive()  # still answering the call it had
    gate.set()
    ended.join(5)
    assert not ended.is_alive() and [m["id"] for m in lines_of(out)] == [1]  # the call after the drain was never taken


def test_started_by_brunna_without_a_caller_nothing_is_done_in_no_ones_name():
    out = io.StringIO()
    server = Server(None, out, refusal="the caller is not known (brunna named none)")
    server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "get_pool"}})
    time.sleep(0.1)
    reply = lines_of(out)[0]
    assert reply["result"]["isError"] and json.loads(reply["result"]["content"][0]["text"])["code"] == "not_allowed"


def test_as_a_program_it_answers_initialize_quickly_and_its_output_is_the_protocol_only(tmp_path):
    settings = tmp_path / "host.toml"
    settings.write_text('machine = "m"\njoin = "h:1"\nweights = []\n')
    requests = "".join(json.dumps(r) + "\n" for r in (
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "claude-code"}}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_pool", "arguments": {}}}))
    began = time.monotonic()
    done = subprocess.run([sys.executable, "-m", "fjotur.mcp", "--settings", str(settings)], input=requests,
                          capture_output=True, text=True, timeout=60, cwd=tmp_path)
    took = time.monotonic() - began
    replies = [json.loads(line) for line in done.stdout.splitlines()]  # every line is a message
    assert [r["id"] for r in replies] == [1, 2, 3] and took < 20
    assert {t["name"] for t in replies[1]["result"]["tools"]} >= {"get_pool", "ask_model", "start_job", "submit_job"}
    assert all(len(f"mcp__brunna__fjotur__{t['name']}") <= 64 for t in replies[1]["result"]["tools"])
    failed = json.loads(replies[2]["result"]["content"][0]["text"])  # no host runs here: said, with what to do
    assert replies[2]["result"]["isError"] and failed["code"] == "failed" and failed["next"]


def test_started_by_brunna_where_no_host_is_named_it_still_answers_and_says_what_is_missing(tmp_path):
    requests = "".join(json.dumps(r) + "\n" for r in (
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_pool", "arguments": {}}}))
    done = subprocess.run([sys.executable, "-m", "fjotur.mcp", "--caller-from", "brunna"], input=requests, capture_output=True,
                          text=True, timeout=60, cwd=tmp_path, env={"PATH": "/usr/bin:/bin", "BRUNNA_CALLER": "research-project",
                                                                     "PYTHONPATH": str(__import__("pathlib").Path(__file__).parents[1] / "src")})
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3] and replies[1]["result"]["tools"]
    said = json.loads(replies[2]["result"]["content"][0]["text"])
    assert replies[2]["result"]["isError"] and "mcp.local.toml" in said["error"] and said["code"] == "failed"


def test_a_retired_model_is_listed_only_where_the_pool_serves_it():
    listed = {"models": {"o/old": {"layers": 2, "retired": {"instead": "o/new"}}, "o/new": {"layers": 2}}}
    assert [m["name"] for m in models_view(listed, None)] == ["o/new"]
    assert [m["name"] for m in models_view(listed, {"models": {"o/old": {"layers": 2}}})] == ["o/new", "o/old"]
