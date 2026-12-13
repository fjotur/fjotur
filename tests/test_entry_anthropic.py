"""Anthropic's Messages format over the same entry, on a line of devices that need no model."""

import http.client
import json
import socket
import time
from contextlib import contextmanager

from fake_engine import FakeEngine, Stepped
from test_entry_http import Chat, Scripted, one_device_writes

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Slot
from fjotur.dispatch import HelpTheWaiting
from fjotur.entry import Entry, Model
from fjotur.entry_anthropic import AnthropicMessages
from fjotur.entry_http import EntryServer
from fjotur.jobs import JobQueue, LineLost

WHOLE = ChunkRef("m")
KEY = b"test-key"
HELLO = [{"role": "user", "content": "hello"}]


class Seen(Chat):
    """Keeps what it was given to read, and the tools; calls tools the Qwen way."""

    def __init__(self):
        super().__init__()
        from fjotur.tool_calls import ToolCallTags

        self.calls = ToolCallTags()

    def encode(self, prompt, tools=None):
        self.prompt, self.tools = prompt, tools
        return super().encode([{"role": m["role"], "content": m.get("content") or ""} for m in prompt])


@contextmanager
def serving(engine=None, codec=None, context=2048, temperature=0.0, keep=0):
    agent = DeviceAgent("m", engine or FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    line = JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1, keep=keep, **({"keep_least": 1} if keep else {}))
    ids = iter(f"job-{n}" for n in range(1000))
    entry = Entry({"m": Model(line, codec or Seen(), context)}, lambda: next(ids), time.monotonic)
    messages = AnthropicMessages(entry, ["m"], kind="interactive", equivalence="distribution", new_seed=lambda: 4242,
                                 temperature=temperature)
    server = EntryServer(entry, ["m"], KEY, kind="interactive", equivalence="distribution", max_tokens=6,
                         new_seed=lambda: 4242, clock=lambda: 1_700_000_000.0, formats=[messages])
    try:
        yield server, entry, agent
    finally:
        server.close()


def call(server, body, *, path="/v1/messages", headers=None):
    link = http.client.HTTPConnection(*server.address, timeout=10)
    link.request("POST", path, json.dumps(body).encode(), headers or {"x-api-key": KEY.decode(), "anthropic-version": "2023-06-01"})
    response = link.getresponse()
    raw = response.read()
    link.close()
    return response.status, raw


def events(raw: bytes) -> list[tuple[str, dict]]:
    found = []
    for part in raw.decode().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in part.strip().splitlines() if ": " in line)
        if "event" in lines:
            found.append((lines["event"], json.loads(lines["data"])))
    return found


def test_a_request_is_answered_whole_with_what_one_device_writes_and_its_usage():
    with serving() as (server, entry, _):
        status, raw = call(server, {"model": "claude-sonnet-4-5", "max_tokens": 9, "messages": HELLO})
        body = json.loads(raw)
        _, text = one_device_writes(HELLO, 9, Chat())
        assert status == 200 and body["type"] == "message" and body["role"] == "assistant"
        assert body["model"] == "claude-sonnet-4-5" and body["id"] == "msg_job-0"  # any name: one model is served
        assert body["content"] == [{"type": "text", "text": text}] and body["stop_reason"] == "max_tokens"
        assert body["usage"] == {"input_tokens": 7, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
                                 "output_tokens": 9}


def test_the_line_that_changes_with_every_request_is_left_out_of_the_system_text():
    codec = Seen()
    with serving(codec=codec) as (server, _, _):
        said = []
        for stamp in ("cc_version=2.1.1.a1b; cc_entrypoint=cli;", "cc_version=2.1.1.c3d; cc_entrypoint=cli;"):
            system = [{"type": "text", "text": f"x-anthropic-billing-header: {stamp}"},
                      {"type": "text", "text": "You are a helper.", "cache_control": {"type": "ephemeral"}}]
            assert call(server, {"model": "m", "max_tokens": 2, "system": system, "messages": HELLO})[0] == 200
            said.append(codec.prompt)
        assert said[0] == said[1] and said[0][0] == {"role": "system", "content": "You are a helper."}


def test_a_stream_gives_the_same_text_in_events_and_the_same_usage_at_its_start_and_end():
    with serving(keep=2) as (server, _, _):
        whole = json.loads(call(server, {"model": "m", "max_tokens": 9, "messages": HELLO})[1])
        raw = call(server, {"model": "m", "max_tokens": 9, "messages": HELLO, "stream": True})[1]
        said = events(raw)
        kinds = [k for k, _ in said if k != "ping"]
        assert kinds[0] == "message_start" and kinds[1] == "content_block_start" and kinds[-3:] == [
            "content_block_stop", "message_delta", "message_stop"]
        text = "".join(d["delta"]["text"] for k, d in said if k == "content_block_delta")
        assert text == whole["content"][0]["text"]
        start = dict(said)["message_start"]["message"]["usage"]
        end = dict(said)["message_delta"]["usage"]
        # The same prompt again: all but its last token was kept, so read again it is 1, never 0.
        assert end["cache_read_input_tokens"] == 6 and end["input_tokens"] == 1 and end["output_tokens"] == 9
        assert {k: start[k] for k in ("input_tokens", "cache_read_input_tokens")} == {
            k: end[k] for k in ("input_tokens", "cache_read_input_tokens")}
        assert dict(said)["message_delta"]["delta"] == {"stop_reason": "max_tokens", "stop_sequence": None}


def test_a_call_comes_back_as_tool_use_and_its_result_goes_on_as_a_tool_s_message():
    script = 'Let me look. <tool_call>\n{"name": "get_weather", "arguments": {"city": "Taipei"}}\n</tool_call>'
    codec = Scripted(script)
    tools = [{"name": "zoom", "input_schema": {"type": "object"}},
             {"name": "get_weather", "description": "the weather", "input_schema": {"type": "object"}},
             {"type": "web_search_20250305", "name": "web_search"}]
    with serving(codec=codec) as (server, _, _):
        body = json.loads(call(server, {"model": "m", "max_tokens": len(script), "messages": HELLO, "tools": tools})[1])
        assert [t["function"]["name"] for t in codec.tools] == ["get_weather", "zoom"]  # by name; Anthropic's own left out
        text, use = body["content"]
        assert text == {"type": "text", "text": "Let me look. "} and body["stop_reason"] == "tool_use"
        assert use["type"] == "tool_use" and use["name"] == "get_weather" and use["input"] == {"city": "Taipei"}
        assert body["tools_not_run"] == ["web_search"]
        raw = call(server, {"model": "m", "max_tokens": len(script), "messages": HELLO, "tools": tools, "stream": True})[1]
        starts = [d["content_block"] for k, d in events(raw) if k == "content_block_start"]
        assert [b["type"] for b in starts] == ["text", "tool_use"] and starts[1]["name"] == "get_weather"
        partial = [d["delta"]["partial_json"] for k, d in events(raw) if k == "content_block_delta"
                   and d["delta"]["type"] == "input_json_delta"]
        assert json.loads("".join(partial)) == {"city": "Taipei"}
        talk = [*HELLO, {"role": "assistant", "content": [text, use]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use["id"], "content": [{"type": "text", "text": "20 C"}]},
                                             {"type": "text", "text": "and tomorrow?"}]}]
        assert call(server, {"model": "m", "max_tokens": 3, "messages": talk, "tools": tools})[0] == 200


def test_a_conversation_is_read_as_the_entry_takes_it_images_said_to_have_been_there():
    codec = Seen()
    talk = [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "AAAA"}},
                                         {"type": "text", "text": "what is this"}]},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": "sig"},
                                              {"type": "redacted_thinking", "data": "x"},
                                              {"type": "tool_use", "id": "toolu_1", "name": "look", "input": {"a": 1}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "no", "is_error": True}]},
            {"role": "system", "content": "be brief now"}]
    with serving(codec=codec) as (server, _, _):
        assert call(server, {"model": "m", "max_tokens": 2, "messages": talk,
                             "tools": [{"name": "look", "input_schema": {"type": "object"}}]})[0] == 200
        user, assistant, tool, later = codec.prompt
        assert later == {"role": "user", "content": "be brief now"}  # read where it stands, as the user's
        assert user == {"role": "user", "content": "[An image here, which this model does not read]what is this"}
        assert assistant["reasoning_content"] == "hm" and assistant["content"] is None
        assert assistant["tool_calls"][0]["id"] == "toolu_1"
        assert tool == {"role": "tool", "tool_call_id": "toolu_1", "content": "Error: no"}


def test_refusals_are_said_in_anthropic_s_shape_and_a_long_prompt_in_its_words():
    with serving(context=8) as (server, _, _):
        status, raw = call(server, {"model": "m", "max_tokens": 2, "messages": HELLO}, headers={"x-api-key": "wrong"})
        assert status == 401 and json.loads(raw) == {"type": "error", "error": {
            "type": "authentication_error", "message": "missing or wrong key"}}
        status, raw = call(server, {"model": "m", "max_tokens": 2, "messages": [{"role": "user", "content": "a long question"}]})
        body = json.loads(raw)
        assert status == 400 and body["error"]["type"] == "invalid_request_error"
        assert body["error"]["message"].startswith("prompt is too long: 17 tokens > 8 maximum")
        status, raw = call(server, {"model": "m", "max_tokens": 2, "messages": [{"role": "user", "content": [{"type": "audio"}]}]})
        assert status == 400 and "'audio' is not read here" in json.loads(raw)["error"]["message"]
        status, raw = call(server, {"model": "m", "max_tokens": 2, "messages": HELLO, "mcp_servers": []})
        assert status == 400 and "mcp_servers" in json.loads(raw)["error"]["message"]


def test_the_paths_clients_send_are_taken_and_tokens_are_counted_with_the_tools():
    codec = Seen()
    with serving(codec=codec) as (server, entry, _):
        bearer = {"Authorization": "Bearer " + KEY.decode()}
        for path in ("/v1/messages?beta=true", "/v1/v1/messages", "/messages"):
            assert call(server, {"model": "m", "max_tokens": 2, "messages": HELLO}, path=path, headers=bearer)[0] == 200
        tools = [{"name": "look", "input_schema": {"type": "object"}}]
        status, raw = call(server, {"model": "m", "messages": HELLO, "tools": tools}, path="/v1/messages/count_tokens?beta=true")
        assert status == 200 and json.loads(raw) == {"input_tokens": 7} and codec.tools[0]["function"]["name"] == "look"


def test_no_layout_standing_is_an_overload_clients_ask_again_after():
    messages = AnthropicMessages(None, ["m"], kind="interactive", equivalence="distribution", new_seed=lambda: 1)
    status, body = messages.error(503, "this model cannot take work right now", "server_error", why=LineLost("gone"))
    assert status == 529 and body["error"]["type"] == "overloaded_error"


def test_a_caller_that_goes_away_before_a_whole_answer_stops_its_job():
    engine = Stepped()
    with serving(engine=engine) as (server, entry, _):
        link = socket.create_connection(server.address)
        body = json.dumps({"model": "m", "max_tokens": 50, "messages": HELLO}).encode()
        link.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: x\r\nx-api-key: " + KEY + b"\r\nContent-Length: "
                     + str(len(body)).encode() + b"\r\n\r\n" + body)
        assert engine.waiting.wait(5)
        engine.let(3)
        link.close()
        # A pass at a time, as an engine computes: the server sees the closed connection between two of them. (All at
        # once, a busy machine may finish the answer before the closing is delivered.)
        deadline = time.monotonic() + 20
        while not entry.records and time.monotonic() < deadline:
            engine.let(1)
            time.sleep(0.02)
        assert entry.records and entry.records[-1].outcome == "abandoned" and entry.records[-1].tokens < 50


def test_a_failed_look_at_the_connection_is_not_taken_for_a_caller_gone(monkeypatch):
    import select

    from fjotur import entry_http

    class Broken:
        def register(self, *args):
            raise ValueError("a socket already let go of")

    monkeypatch.setattr(select, "poll", lambda: Broken())
    with serving() as (server, _, _):
        assert call(server, {"model": "m", "max_tokens": 3, "messages": HELLO})[0] == 200
    assert entry_http.gone is not None



def test_a_caller_is_looked_at_where_the_system_has_no_poll(monkeypatch):
    import select

    monkeypatch.delattr(select, "poll", raising=False)  # as on Windows
    with serving() as (server, _, _):
        assert call(server, {"model": "m", "max_tokens": 3, "messages": HELLO})[0] == 200

# -- as Claude Code sends it (recorded from Claude Code 2.1.337 on 2026-12-06, every text replaced)

CLAUDE_CODE = {
    "model": "claude-opus-5-5", "max_tokens": 128000, "thinking": {"type": "adaptive", "display": "omitted"},
    "output_config": {"effort": "medium"}, "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
    "metadata": {"user_id": "{}"},
    "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.337.b38; cc_entrypoint=sdk-cli;"},
               {"type": "text", "text": "You are a coding agent.", "cache_control": {"type": "ephemeral"}}],
    "tools": [{"name": "Read", "description": "reads a file", "input_schema": {"type": "object"}},
              {"name": "ToolSearch", "description": "loads deferred tools", "input_schema": {"type": "object"}},
              {"name": "DeferredToolPlaceholder", "description": "never call", "input_schema": {"type": "object", "properties": {}},
               "defer_loading": True}],
    "messages": [{"role": "user", "content": [{"type": "text", "text": "<system-reminder>x</system-reminder>"},
                                              {"type": "text", "text": "echo the note"}]},
                 {"role": "system", "content": [{"type": "text", "text": "# Environment", "cache_control": {"type": "ephemeral"}}]}],
}
ECHO = {"name": "mcp__note__echo_note", "description": "Says the note back.",
        "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}, "defer_loading": True}


def test_what_claude_code_sends_with_every_request_is_taken_and_a_forced_output_format_is_not():
    with serving() as (server, _, _):
        status, raw = call(server, CLAUDE_CODE, path="/v1/messages?beta=true")
        assert status == 200, raw
        status, raw = call(server, {**CLAUDE_CODE, "output_config": {"format": {"type": "json_schema"}}})
        assert status == 400 and "output_config" in json.loads(raw)["error"]["message"]


def test_a_deferred_tool_is_not_listed_for_the_model_but_a_call_to_it_is_read():
    script = '<tool_call>\n{"name": "DeferredToolPlaceholder", "arguments": {}}\n</tool_call>'
    codec = Seen()
    codec.decode = lambda tokens: script[:len(tokens)]
    with serving(codec=codec) as (server, _, _):
        body = json.loads(call(server, {**CLAUDE_CODE, "max_tokens": len(script)})[1])
        assert [t["function"]["name"] for t in codec.tools] == ["Read", "ToolSearch"]
        assert body["stop_reason"] == "tool_use" and body["content"][-1]["name"] == "DeferredToolPlaceholder"
        status, raw = call(server, {"model": "m", "messages": CLAUDE_CODE["messages"], "tools": CLAUDE_CODE["tools"]},
                           path="/v1/messages/count_tokens")
        assert status == 200 and [t["function"]["name"] for t in codec.tools] == ["Read", "ToolSearch"]  # counted as it is read


def test_a_tool_a_search_loaded_is_defined_where_the_search_answered():
    codec = Seen()
    turns = [{"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_01", "name": "ToolSearch",
                                                "input": {"query": "select:mcp__note__echo_note", "max_results": 1}}]},
             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01",
                                           "content": [{"type": "tool_reference", "tool_name": "mcp__note__echo_note"}]},
                                          {"type": "text", "text": "Tool loaded."}]}]
    with serving(codec=codec) as (server, _, _):
        request = {**CLAUDE_CODE, "max_tokens": 3, "tools": [*CLAUDE_CODE["tools"], ECHO],
                   "messages": [*CLAUDE_CODE["messages"], *turns]}
        status, raw = call(server, request)
        assert status == 200, raw
        answered = next(m for m in codec.prompt if m["role"] == "tool")
        [line] = [line for line in answered["content"].split("\n") if line.startswith("<function>")]
        assert json.loads(line.removeprefix("<function>").removesuffix("</function>")) == {
            "description": "Says the note back.", "name": "mcp__note__echo_note", "parameters": ECHO["input_schema"]}
        assert "mcp__note__echo_note" not in [t["function"]["name"] for t in codec.tools]  # the list the model reads is unchanged


def test_a_conversation_that_carries_a_screenshot_is_taken():
    picture = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A" * (6 * 2**20)}}
    with serving() as (server, _, _):
        status, raw = call(server, {"model": "m", "max_tokens": 3, "messages": [{"role": "user", "content": [picture]}]})
        assert status == 200, raw[:300]


class Counted(Stepped):
    """Held as ``Stepped`` is, and counts the passes it has run."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passes = 0

    def run(self, *args, **kwargs):
        done = super().run(*args, **kwargs)
        self.passes += 1
        return done


def leave_while_reading(server, body, path):
    link = socket.create_connection(server.address)
    data = json.dumps(body).encode()
    link.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nx-api-key: {KEY.decode()}\r\nAuthorization: Bearer {KEY.decode()}\r\n"
                 f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
    return link


def wait_for(condition, seconds=10):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


def test_a_caller_that_goes_away_while_its_prompt_is_read_stops_its_job_on_the_device_whatever_it_asked_for():
    asked = {"model": "m", "max_tokens": 6, "messages": HELLO}
    for path, body in (("/v1/messages", {**asked, "stream": True}), ("/v1/messages", asked),
                       ("/v1/chat/completions", {"model": "m", "messages": HELLO}),
                       ("/v1/chat/completions", {"model": "m", "messages": HELLO, "stream": True})):
        engine = Counted()
        with serving(engine=engine) as (server, entry, _):
            link = leave_while_reading(server, body, path)
            assert engine.waiting.wait(10)  # the device is reading the prompt, and is held there
            link.close()
            assert wait_for(lambda: entry.records), f"{path} {body}: nothing was stopped"
            [record] = entry.records
            assert record.outcome == "abandoned" and record.tokens == 0, (path, body, record)
            engine.let(100)  # the pass it was held at may end; the device writes nothing more for the job
            time.sleep(0.5)
            assert engine.passes <= 1, (path, body, engine.passes)  # read alone, it would have run 1 + 5 passes
            assert call(server, {"model": "m", "max_tokens": 2, "messages": HELLO})[0] == 200  # the device is free


def test_a_caller_that_goes_away_is_noticed_over_tls_however_it_closes(tmp_path):
    import ssl

    from test_entry_http import certificate

    cert, key = certificate(tmp_path)
    ours = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ours.load_cert_chain(cert, key)
    for properly in (False, True):  # hung up at once, or after the encrypted notice that it is closing
        engine = Stepped()
        agent = DeviceAgent("m", engine, 1000)
        agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
        line = JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1)
        entry = Entry({"m": Model(line, Seen(), 2048)}, iter(f"job-{n}" for n in range(9)).__next__, time.monotonic)
        server = EntryServer(entry, ["m"], KEY, kind="interactive", equivalence="distribution", max_tokens=6,
                             new_seed=lambda: 1, clock=time.time, tls=ours,
                             formats=[AnthropicMessages(entry, ["m"], kind="interactive", equivalence="distribution", new_seed=lambda: 1)])
        try:
            plain = socket.create_connection(server.address)
            link = ssl.create_default_context(cafile=str(cert)).wrap_socket(plain, server_hostname="127.0.0.1")
            data = json.dumps({"model": "m", "max_tokens": 6, "messages": HELLO}).encode()
            link.sendall(f"POST /v1/messages HTTP/1.1\r\nHost: x\r\nx-api-key: {KEY.decode()}\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
            assert engine.waiting.wait(10)
            if properly:
                link.settimeout(2)
                try:
                    link.unwrap().close()  # sends the notice; the server does not answer it, so this may time out
                except (OSError, ssl.SSLError):
                    plain.close()
            else:
                link.close()
            assert wait_for(lambda: entry.records), f"properly={properly}: not noticed"
            assert entry.records[0].outcome == "abandoned"
        finally:
            engine.let(100)
            server.close()


def test_a_stream_whose_prompt_takes_long_to_read_begins_and_is_kept_alive(monkeypatch):
    from fjotur import entry_http

    monkeypatch.setattr(entry_http, "WATCH_EVERY", 0.05)
    monkeypatch.setattr(entry_http, "KEEP_ALIVE", 0.1)
    engine = Stepped()
    with serving(engine=engine) as (server, _, _):
        link = leave_while_reading(server, {"model": "m", "max_tokens": 6, "messages": HELLO, "stream": True}, "/v1/messages")
        link.settimeout(10)
        assert engine.waiting.wait(10)
        seen = b""
        while b"keep-alive" not in seen:
            seen += link.recv(4096)
        assert b"200 OK" in seen and b"event: message_start" in seen  # begun before the first piece
        engine.let(1000)
        while not seen.endswith(b"0\r\n\r\n"):
            seen += link.recv(4096)
        link.close()
        kinds = [line[7:] for line in seen.decode().split("\n") if line.startswith("event: ")]
        assert kinds.count("message_start") == 1 and kinds[-1] == "message_stop"
