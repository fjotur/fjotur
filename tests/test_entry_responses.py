"""OpenAI's Responses format over the same entry, on a line of devices that need no model."""

import http.client
import json
import time
from contextlib import contextmanager

from fake_engine import FakeEngine, Stepped
from test_entry_anthropic import Seen, events, leave_while_reading
from test_entry_http import Chat, Scripted, one_device_writes

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Slot
from fjotur.dispatch import HelpTheWaiting
from fjotur.entry import Entry, Model
from fjotur.entry_http import EntryServer
from fjotur.entry_responses import ResponsesApi
from fjotur.jobs import JobQueue, LineLost

WHOLE = ChunkRef("m")
KEY = b"test-key"
HELLO = [{"role": "user", "content": "hello"}]
CALL = '<tool_call>\n{"name": "goals.create_goal", "arguments": {"objective": "ship"}}\n</tool_call>'
TOOLS = [{"type": "function", "name": "exec_command", "description": "Runs a command.",
          "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}},
         {"type": "namespace", "name": "goals", "description": "Goals.",
          "tools": [{"type": "function", "name": "create_goal", "description": "Makes one.", "parameters": {"type": "object"}}]},
         {"type": "web_search", "external_web_access": False}]


@contextmanager
def serving(engine=None, codec=None, context=2048, keep=0):
    agent = DeviceAgent("m", engine or FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    line = JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1, keep=keep, **({"keep_least": 1} if keep else {}))
    ids = iter(f"job-{n}" for n in range(1000))
    entry = Entry({"m": Model(line, codec or Seen(), context)}, lambda: next(ids), time.monotonic)
    api = ResponsesApi(entry, ["m"], kind="interactive", equivalence="distribution", new_seed=lambda: 4242,
                       clock=lambda: 1_700_000_000.0)
    server = EntryServer(entry, ["m"], KEY, kind="interactive", equivalence="distribution", max_tokens=6,
                         new_seed=lambda: 4242, clock=lambda: 1_700_000_000.0, formats=[api])
    try:
        yield server, entry, agent
    finally:
        server.close()


def call(server, body, *, path="/v1/responses", method="POST", key=KEY):
    link = http.client.HTTPConnection(*server.address, timeout=10)
    link.request(method, path, json.dumps(body).encode() if body is not None else None,
                 {"Authorization": "Bearer " + key.decode(), "Content-Type": "application/json"})
    response = link.getresponse()
    raw = response.read()
    link.close()
    return response.status, raw


def test_a_request_is_answered_whole_with_what_one_device_writes_and_its_whole_prompt_in_its_usage():
    with serving() as (server, _, _):
        status, raw = call(server, {"model": "gpt-5-codex", "input": "hello", "max_output_tokens": 9})
        body = json.loads(raw)
        _, text = one_device_writes(HELLO, 9, Chat())
        assert status == 200 and body["object"] == "response" and body["id"] == "resp_job-0"
        assert body["model"] == "gpt-5-codex" and body["created_at"] == 1_700_000_000  # any name: one model is served
        [message] = body["output"]
        assert message["type"] == "message" and message["role"] == "assistant"
        assert message["content"] == [{"type": "output_text", "text": text, "annotations": []}] and body["output_text"] == text
        assert body["status"] == "incomplete" and body["incomplete_details"] == {"reason": "max_output_tokens"}
        assert body["usage"] == {"input_tokens": 7, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 9,
                                 "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 16}


def test_a_stream_gives_the_same_text_in_numbered_events_and_ends_with_the_whole_response():
    with serving(keep=2) as (server, _, _):
        whole = json.loads(call(server, {"model": "m", "input": HELLO, "max_output_tokens": 9})[1])
        said = events(call(server, {"model": "m", "input": HELLO, "max_output_tokens": 9, "stream": True})[1])
        kinds = [k for k, _ in said]
        assert kinds[:5] == ["response.created", "response.in_progress", "response.output_item.added",
                             "response.content_part.added", "response.output_text.delta"]
        assert kinds[-4:] == ["response.output_text.done", "response.content_part.done", "response.output_item.done",
                              "response.incomplete"]
        assert [d["sequence_number"] for _, d in said] == list(range(len(said)))
        assert "".join(d["delta"] for k, d in said if k == "response.output_text.delta") == whole["output_text"]
        end = said[-1][1]["response"]
        assert end["output"][0]["content"][0]["text"] == whole["output_text"]
        # The same prompt again: all but its last token was kept. The prompt is still said whole.
        assert end["usage"]["input_tokens"] == 7 and end["usage"]["input_tokens_details"]["cached_tokens"] == 6


def test_a_call_to_a_namespaced_function_comes_back_with_its_namespace_and_goes_on_as_a_tool_s_message():
    codec = Scripted("Sure. " + CALL)
    with serving(codec=codec) as (server, _, _):
        asked = {"model": "m", "input": HELLO, "tools": TOOLS, "max_output_tokens": 200}
        body = json.loads(call(server, asked)[1])
        assert [t["function"]["name"] for t in codec.tools] == ["exec_command", "goals.create_goal"]
        assert codec.tools[1]["function"]["description"] == "Goals. Makes one."
        message, made = body["output"]
        assert message["content"][0]["text"] == "Sure. " and body["status"] == "completed"
        assert made["type"] == "function_call" and made["name"] == "create_goal" and made["namespace"] == "goals"
        assert json.loads(made["arguments"]) == {"objective": "ship"} and body["tools_not_run"] == ["web_search"]
        said = events(call(server, {**asked, "stream": True})[1])
        added = [d["item"] for k, d in said if k == "response.output_item.added"]
        assert [i["type"] for i in added] == ["message", "function_call"] and added[1]["namespace"] == "goals"
        assert [d["arguments"] for k, d in said if k == "response.function_call_arguments.done"] == [made["arguments"]]
        assert said[-1][0] == "response.completed"
        goes_on = [*HELLO, {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "hm"}]},
                   *body["output"], {"type": "function_call_output", "call_id": made["call_id"], "output": "made"}]
        assert call(server, {**asked, "input": goes_on, "max_output_tokens": 3})[0] == 200


def test_items_are_read_as_the_entry_takes_them():
    codec = Seen()
    given = [{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "be careful"}]},
             {"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": "data:"},
                                                             {"type": "input_text", "text": "what is this"}]},
             {"type": "reasoning", "summary": [{"type": "summary_text", "text": "think"}], "encrypted_content": None},
             {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Let me look."}]},
             {"type": "function_call", "call_id": "c1", "name": "create_goal", "namespace": "goals", "arguments": "{}"},
             {"type": "function_call", "call_id": "c2", "name": "exec_command", "arguments": '{"cmd": "ls"}'},
             {"type": "function_call_output", "call_id": "c1", "output": "ok"},
             {"type": "function_call_output", "call_id": "c2", "output": [{"type": "input_text", "text": "a.py"}]}]
    with serving(codec=codec) as (server, _, _):
        assert call(server, {"model": "m", "instructions": "You code.", "input": given, "tools": TOOLS,
                             "max_output_tokens": 2})[0] == 200
        system, user, assistant, first, second = codec.prompt
        assert system == {"role": "system", "content": "You code.\n\nbe careful"}
        assert user == {"role": "user", "content": "[An image here, which this model does not read]what is this"}
        assert assistant["content"] == "Let me look." and assistant["reasoning_content"] == "think"
        assert [c["function"]["name"] for c in assistant["tool_calls"]] == ["goals.create_goal", "exec_command"]
        assert first == {"role": "tool", "tool_call_id": "c1", "content": "ok"} and second["content"] == "a.py"


def test_system_text_is_one_message_at_the_start_whatever_the_client_sends():
    says = lambda role, text: {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}  # noqa: E731
    thought = {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": "hm"}]}
    for instructions, given, expected in (
            ("You code.", [says("developer", "a"), says("system", "b"), says("user", "hi")], [("system", "You code.\n\na\n\nb"), ("user", "hi")]),
            (None, [says("developer", "a"), says("user", "hi")], [("system", "a"), ("user", "hi")]),
            # one that comes later stays where it is, and what was said before it begins as it did
            ("You code.", [says("user", "hi"), says("assistant", "yes"), says("developer", "now ask first"), says("user", "go on")],
             [("system", "You code."), ("user", "hi"), ("assistant", "yes"), ("user", "now ask first"), ("user", "go on")]),
            (None, [thought, says("developer", "a"), says("assistant", "yes"), says("user", "hi")], [("user", "a"), ("assistant", "yes"), ("user", "hi")])):
        codec = Seen()
        with serving(codec=codec) as (server, _, _):
            asked = {"model": "m", "input": given, "max_output_tokens": 2, **({"instructions": instructions} if instructions else {})}
            assert call(server, asked)[0] == 200
            assert [(m["role"], m["content"]) for m in codec.prompt] == expected


def test_what_codex_sends_with_every_request_is_taken_and_what_needs_a_kept_response_is_refused():
    with serving() as (server, _, _):
        codex = {"model": "m", "input": HELLO, "stream": True, "store": False, "include": ["reasoning.encrypted_content"],
                 "prompt_cache_key": "k", "client_metadata": {"turn_id": "t"}, "parallel_tool_calls": True,
                 "reasoning": {"summary": "auto"}, "tool_choice": "auto", "tools": TOOLS}
        assert call(server, codex)[0] == 200
        for bad, said in (({"previous_response_id": "resp_1"}, "not kept here"), ({"background": True}, "background"),
                          ({"text": {"format": {"type": "json_schema"}}}, "format"), ({"modalities": []}, "modalities"),
                          ({"tools": [{"type": "custom", "name": "apply_patch"}]}, "custom tool"),
                          ({"input": [{"type": "item_reference", "id": "x"}]}, "item_reference")):
            status, raw = call(server, {"model": "m", "input": HELLO, **bad})
            body = json.loads(raw)
            assert status == 400 and said in body["error"]["message"] and body["error"]["type"] == "invalid_request_error"
        status, raw = call(server, None, path="/v1/responses/resp_job-0", method="GET")
        assert status == 404 and "not kept" in json.loads(raw)["error"]["message"]
        status, raw = call(server, {"model": "m", "input": HELLO}, key=b"wrong")
        assert status == 401 and json.loads(raw)["error"]["code"] == "invalid_api_key"


def test_a_long_prompt_is_a_full_window_and_no_layout_standing_an_overload():
    with serving(context=8) as (server, _, _):
        status, raw = call(server, {"model": "m", "input": "a long question"})
        assert status == 400 and json.loads(raw)["error"]["code"] == "context_length_exceeded"
    api = ResponsesApi(None, ["m"], kind="interactive", equivalence="distribution", new_seed=lambda: 1, clock=time.time)
    status, body = api.error(503, "this model cannot take work right now", "server_error", why=LineLost("gone"))
    assert status == 503 and body["error"]["code"] == "server_is_overloaded"


def test_tokens_are_counted_with_the_tools_and_one_call_only_is_given_where_asked():
    codec = Scripted(CALL + CALL)
    with serving(codec=codec) as (server, entry, _):
        status, raw = call(server, {"model": "m", "input": HELLO, "tools": TOOLS}, path="/v1/responses/input_tokens")
        assert status == 200 and json.loads(raw)["object"] == "response.input_tokens" and len(codec.tools) == 2
        body = json.loads(call(server, {"model": "m", "input": HELLO, "tools": TOOLS, "max_output_tokens": 300,
                                        "parallel_tool_calls": False})[1])
        assert [i["type"] for i in body["output"]] == ["function_call"] and body["parallel_tool_calls"] is False


def test_a_stream_whose_prompt_takes_long_to_read_begins_and_is_kept_alive(monkeypatch):
    from fjotur import entry_http

    monkeypatch.setattr(entry_http, "WATCH_EVERY", 0.05)
    monkeypatch.setattr(entry_http, "KEEP_ALIVE", 0.1)
    engine = Stepped()
    with serving(engine=engine) as (server, _, _):
        link = leave_while_reading(server, {"model": "m", "max_output_tokens": 6, "input": HELLO, "stream": True},
                                   "/v1/responses")
        link.settimeout(10)
        assert engine.waiting.wait(10)
        seen = b""
        while b"keep-alive" not in seen:
            seen += link.recv(4096)
        assert b"200 OK" in seen and b"event: response.created" in seen  # begun before the first piece
        engine.let(1000)
        while not seen.endswith(b"0\r\n\r\n"):
            seen += link.recv(4096)
        link.close()
        kinds = [line[7:] for line in seen.decode().split("\n") if line.startswith("event: ")]
        assert kinds.count("response.created") == 1 and kinds[-1] == "response.incomplete"
        numbers = [json.loads(line[6:])["sequence_number"] for line in seen.decode().split("\n") if line.startswith("data: ")]
        assert numbers == list(range(len(numbers)))


def test_a_conversation_no_device_had_room_for_is_a_full_window_with_why_whole_and_in_a_stream():
    from test_entry_http import NoRoomAtAll

    with serving(NoRoomAtAll()) as (server, _, _):
        status, raw = call(server, {"model": "m", "input": "hello"})
        said = json.loads(raw)["error"]
        assert status == 400 and said["code"] == "context_length_exceeded" and said["type"] == "invalid_request_error"
        # one sentence for the person to read (Codex shows it as it is); the device's reckoning beside it
        assert said["message"].endswith("no device had room to remember 4096 positions for this request (it stopped after reading 2048 tokens of it)")
        assert "memory of its own" in json.loads(raw)["interrupted"]["why"]
        status, raw = call(server, {"model": "m", "input": "hello", "stream": True})
        [failed] = [data for kind, data in events(raw) if kind == "response.failed"]
        error = failed["response"]["error"]
        # what Codex reads as a full window: it tells its person to start anew or clear earlier history
        assert status == 200 and error["code"] == "context_length_exceeded" and "remember 4096 positions" in error["message"]
        assert "memory of its own" not in error["message"] and failed["response"]["interrupted"]["no_room"]["read"] == 2048
