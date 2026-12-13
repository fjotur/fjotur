"""Ollama's API over the same entry, on a line of devices that need no model."""

import http.client
import json
import time
from contextlib import contextmanager

from fake_engine import FakeEngine
from test_entry_anthropic import Seen
from test_entry_http import CUT_SHORT, Chat, CutShort, Scripted, one_device_writes

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Slot
from fjotur.dispatch import HelpTheWaiting
from fjotur.entry import Entry, Model
from fjotur.entry_http import EntryServer
from fjotur.entry_ollama import VERSION, OllamaApi
from fjotur.jobs import JobQueue

WHOLE = ChunkRef("m")
KEY = b"test-key"
HELLO = [{"role": "user", "content": "hello"}]
COLD = {"temperature": 0}


@contextmanager
def serving(engine=None, codec=None, context=2048):
    agent = DeviceAgent("m", engine or FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    line = JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1)
    ids = iter(f"job-{n}" for n in range(1000))
    entry = Entry({"m": Model(line, codec or Seen(), context)}, lambda: next(ids), time.monotonic)
    times = iter(range(1_700_000_000, 1_800_000_000))
    ollama = OllamaApi(entry, ["m"], kind="interactive", equivalence="distribution", new_seed=lambda: 4242,
                       clock=lambda: float(next(times)))
    server = EntryServer(entry, ["m"], KEY, kind="interactive", equivalence="distribution", max_tokens=None,
                         new_seed=lambda: 4242, clock=lambda: 1_700_000_000.0, formats=[ollama])
    try:
        yield server
    finally:
        server.close()


def call(server, path, body=None, *, key=KEY):
    link = http.client.HTTPConnection(*server.address, timeout=10)
    headers = {"Authorization": "Bearer " + key.decode()} if key else {}
    link.request("POST" if body is not None else "GET", path, json.dumps(body).encode() if body is not None else None, headers)
    response = link.getresponse()
    raw = response.read()
    link.close()
    return response.status, response.getheader("Content-Type"), raw


def lines(raw: bytes) -> list[dict]:
    return [json.loads(line) for line in raw.decode().splitlines() if line.strip()]


def test_a_chat_streams_a_json_line_a_piece_and_ends_with_a_done_line_that_counts_and_times_it():
    with serving() as server:
        status, kind, raw = call(server, "/api/chat", {"model": "m:latest", "messages": HELLO, "options": {**COLD, "num_predict": 9}})
        _, text = one_device_writes(HELLO, 9, Chat())
        said = lines(raw)
        assert status == 200 and kind == "application/x-ndjson"
        assert all(not s["done"] and s["model"] == "m:latest" and s["message"]["role"] == "assistant" for s in said[:-1])
        assert "".join(s["message"]["content"] for s in said) == text
        last = said[-1]
        assert last["done"] and last["done_reason"] == "length" and last["message"]["content"] == ""
        assert last["prompt_eval_count"] == len(Chat().encode(HELLO)) and last["eval_count"] == 9
        assert last["total_duration"] == last["prompt_eval_duration"] + last["eval_duration"] > 0
        assert last["created_at"].endswith("Z")


def test_a_chat_answered_whole_and_a_prompt_generated_say_the_same():
    with serving() as server:
        whole = json.loads(call(server, "/api/chat", {"model": "m", "messages": HELLO, "stream": False,
                                                      "options": {**COLD, "num_predict": 5}})[2])
        assert whole["done"] and whole["message"]["content"] == one_device_writes(HELLO, 5, Chat())[1]
        made = json.loads(call(server, "/api/generate", {"model": "m", "prompt": "hello", "stream": False,
                                                         "options": {**COLD, "num_predict": 5}})[2])
        assert made["response"] == whole["message"]["content"] and made["done_reason"] == "length" and "context" not in made


def test_the_models_their_version_and_what_one_is_are_said_as_ollama_says_them():
    with serving(context=4096) as server:
        tags = json.loads(call(server, "/api/tags")[2])["models"]
        assert [(m["name"], m["model"]) for m in tags] == [("m:latest", "m:latest")] and "details" in tags[0]
        assert json.loads(call(server, "/api/ps")[2])["models"][0]["context_length"] == 4096
        assert json.loads(call(server, "/api/version")[2]) == {"version": VERSION}
        shown = json.loads(call(server, "/api/show", {"model": "m"})[2])
        assert shown["model_info"]["fjotur.context_length"] == 4096 and "tools" in shown["capabilities"]


def test_the_key_is_asked_for_as_on_every_path():
    with serving() as server:
        status, _, raw = call(server, "/api/tags", key=b"")
        assert status == 401 and json.loads(raw) == {"error": "missing or wrong key"}


def test_a_call_comes_back_with_its_arguments_an_object_and_its_answer_goes_on_as_a_tool_s_message():
    script = 'Let me look. <tool_call>\n{"name": "get_weather", "arguments": {"city": "Taipei"}}\n</tool_call>'
    codec = Scripted(script)
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    with serving(codec=codec) as server:
        body = json.loads(call(server, "/api/chat", {"model": "m", "messages": HELLO, "tools": tools, "stream": False,
                                                     "options": {**COLD, "num_predict": len(script)}})[2])
        message = body["message"]
        assert message["content"] == "Let me look. " and codec.tools[0]["function"]["name"] == "get_weather"
        assert message["tool_calls"] == [{"function": {"name": "get_weather", "arguments": {"city": "Taipei"}}}]
        streamed = lines(call(server, "/api/chat", {"model": "m", "messages": HELLO, "tools": tools,
                                                    "options": {**COLD, "num_predict": len(script)}})[2])
        assert [c for s in streamed for c in s["message"].get("tool_calls", [])] == message["tool_calls"]
        talk = [*HELLO, message, {"role": "tool", "content": "20 C", "tool_name": "get_weather"}]
        assert call(server, "/api/chat", {"model": "m", "messages": talk, "tools": tools, "stream": False,
                                          "options": {**COLD, "num_predict": 3}})[0] == 200


def test_a_conversation_is_read_as_the_entry_takes_it_images_said_to_have_been_there():
    codec = Seen()
    with serving(codec=codec) as server:
        talk = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "what is this?", "images": ["aGk="]},
                {"role": "assistant", "content": "a cat", "thinking": "it has whiskers"}, {"role": "user", "content": "sure?"}]
        assert call(server, "/api/chat", {"model": "m", "messages": talk, "stream": False, "options": {**COLD, "num_predict": 2}})[0] == 200
        assert codec.prompt[1]["content"].startswith("[An image here") and codec.prompt[2]["reasoning_content"] == "it has whiskers"


def test_what_tools_send_that_changes_nothing_is_taken_and_what_would_change_the_answer_is_refused():
    with serving() as server:
        asked = {"model": "m", "messages": HELLO, "stream": False, "keep_alive": "5m", "metadata": {"chat": 1},
                 "options": {**COLD, "num_predict": 2, "num_ctx": 8192, "num_thread": 4, "repeat_penalty": 1}}
        assert call(server, "/api/chat", asked)[0] == 200
        for wrong in ({"format": "json"}, {"options": {"mirostat": 2}}, {"options": {"repeat_penalty": 1.1}}, {"options": {"nope": 1}}):
            status, _, raw = call(server, "/api/chat", {**asked, **wrong})
            assert status == 400 and set(json.loads(raw)) == {"error"}, wrong
        assert call(server, "/api/generate", {"model": "m", "prompt": "hi", "raw": True})[0] == 400


def test_an_empty_request_only_loads_the_model_and_what_is_not_built_says_so():
    with serving() as server:
        loaded = json.loads(call(server, "/api/generate", {"model": "m"})[2])
        assert loaded["done"] and loaded["done_reason"] == "load" and loaded["response"] == ""
        assert json.loads(call(server, "/api/chat", {"model": "m", "messages": []})[2])["done_reason"] == "load"
        assert call(server, "/api/pull", {"model": "llama3"})[0] == 501
        assert call(server, "/api/embed", {"model": "m", "input": "hi"})[0] == 501
        assert call(server, "/api/chat")[0] == 405  # a GET where a POST is taken


def test_an_answer_that_cannot_go_on_ends_in_an_error_line_no_done_line_and_no_end_of_its_chunks():
    with serving(CutShort()) as server:
        link = http.client.HTTPConnection(*server.address, timeout=10)
        link.request("POST", "/api/chat", json.dumps({"model": "m", "messages": HELLO, "options": COLD}).encode(),
                     {"Authorization": "Bearer " + KEY.decode()})
        try:
            link.getresponse().read()
            raise AssertionError("the stream ended as a whole one does")
        except http.client.IncompleteRead as cut:  # so a tool that passes the error line by still sees it cut short
            said = lines(cut.partial)
        assert not any(s.get("done") for s in said) and CUT_SHORT["why"] in said[-1]["error"]
        assert "".join(s["message"]["content"] for s in said[:-1]) == one_device_writes(HELLO, 3, Chat())[1]
        status, _, raw = call(server, "/api/chat", {"model": "m", "messages": HELLO, "stream": False, "options": COLD})
        assert status == 503 and CUT_SHORT["why"] in json.loads(raw)["error"]
