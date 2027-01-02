"""``fjotur connect``: a coding tool's settings worked out from what the entry says, written into the tool's own file
without touching the rest of it, and checked by sending what the tool would, to a real entry on the loopback address."""

import json
import os
import stat
import time
import tomllib
from contextlib import contextmanager
from fractions import Fraction

import pytest
from fake_engine import FakeEngine
from test_entry_anthropic import KEY
from test_entry_http import Scripted

from fjotur import app
from fjotur.agent import DeviceAgent
from fjotur.connect import TOOLS, ClaudeCode, Codex, OpenCode, Target, _toml_render, context_of, post_to, run, write
from fjotur.contract import ChunkRef, Slot
from fjotur.dispatch import HelpTheWaiting
from fjotur.entry import Entry, Model
from fjotur.entry_anthropic import AnthropicMessages
from fjotur.entry_http import EntryServer
from fjotur.entry_ollama import OllamaApi
from fjotur.entry_responses import ResponsesApi
from fjotur.jobs import JobQueue
from fjotur.tool_answers import Lengths


@contextmanager
def serving(codec, context):
    """An entry that speaks each format a tool sends: OpenAI's chat completions and Responses, and Anthropic's; and
    Ollama's, by which it says how long the model may be."""
    agent = DeviceAgent("m", FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({ChunkRef("m")}))])
    line = JobQueue(HelpTheWaiting(), [(agent, ChunkRef("m"))], 1)
    ids = iter(f"job-{n}" for n in range(1000))
    entry = Entry({"m": Model(line, codec, context)}, lambda: next(ids), time.monotonic)
    said = {"kind": "interactive", "equivalence": "distribution", "new_seed": lambda: 4242}
    server = EntryServer(entry, ["m"], KEY, max_tokens=6, clock=time.time, **said,
                         formats=[AnthropicMessages(entry, ["m"], **said), ResponsesApi(entry, ["m"], clock=time.time, **said),
                                  OllamaApi(entry, ["m"], clock=time.time, **said)])
    try:
        yield server, entry, agent
    finally:
        server.close()

CALL = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Taipei"}}\n</tool_call>'


def test_the_answers_a_tool_may_ask_for_are_an_eighth_of_the_window_and_never_under_4096():
    assert Target("u", "k", "m", 32768).output == 4096
    assert Target("u", "k", "m", 131072).output == 16384
    assert Target("u", "k", "m", 131072).prompt_room == 131072 - 16384
    assert Target("u", "k", "m", 2048).output == 1024  # never more than half the window


def test_claude_code_on_a_window_it_cannot_work_in_is_told_so_and_its_check_fails(tmp_path):
    target = Target("http://x", "k", "m", 2048)
    assert any("too small for Claude Code" in line for line in ClaudeCode().notes(target))
    said = []
    code = run(ClaudeCode(), target, said.append, do_write=False, do_check=True,
               post=lambda path, body, headers: (500, b"not sent"), home=tmp_path, environ={})
    assert code == 1 and "check: window: failed, 2048 positions; Claude Code needs at least 8192" in said


def test_claude_code_is_told_the_pools_model_for_every_name_and_the_window_and_on_a_small_one_its_few_tools():
    env = ClaudeCode().settings(Target("http://127.0.0.1:8000", "k", "qwen", 32768))["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8000" and env["ANTHROPIC_AUTH_TOKEN"] == "k"
    assert {env[n] for n in env if n.endswith("_MODEL")} == {"qwen"}
    assert (env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], env["CLAUDE_CODE_SIMPLE"]) == ("32768", "4096", "1")
    assert "CLAUDE_CODE_SIMPLE" not in ClaudeCode().settings(Target("u", "k", "qwen", 131072))["env"]


@pytest.mark.parametrize(("context", "output", "compacts", "room"), [
    (8192, 1024, False, 4168),     # its compaction would run every turn here: off, and answers kept short
    (16384, 2048, False, 11336),
    (32768, 4096, True, 25672),    # it compacts at about 15,700, with room past its own prompt
])
def test_claude_code_compacts_only_where_it_leaves_room_and_otherwise_keeps_its_answers_short(context, output, compacts, room):
    tool, target = ClaudeCode(), Target("u", "k", "qwen", context)
    env = tool.settings(target)["env"]
    assert (tool.output(target), tool.compacts(target), tool.room(target)) == (output, compacts, room)
    assert env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == str(output) and ("DISABLE_AUTO_COMPACT" in env) == (not compacts)
    assert any(f"ends at about {room}" in line for line in tool.notes(target)) == (not compacts)


def test_writing_merges_into_what_is_there_keeps_the_file_as_it_was_and_is_for_its_owner_only(tmp_path):
    path = tmp_path / ".claude" / "settings.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"permissions": {"allow": ["Bash(ls)"]}, "env": {"MY_OWN": "1", "ANTHROPIC_MODEL": "old"}}))
    backup = write(ClaudeCode(), Target("http://127.0.0.1:1", "secret", "qwen", 65536), path, clock=lambda: 0)
    now = json.loads(path.read_text())
    assert now["permissions"] == {"allow": ["Bash(ls)"]} and now["env"]["MY_OWN"] == "1" and now["env"]["ANTHROPIC_MODEL"] == "qwen"
    assert json.loads(backup.read_text())["env"]["ANTHROPIC_MODEL"] == "old"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600 == stat.S_IMODE(os.stat(backup).st_mode)
    fresh = tmp_path / "opencode" / "opencode.json"  # none there before: written, with nothing to keep
    assert write(OpenCode(), Target("http://127.0.0.1:1", "secret", "qwen", 65536), fresh) is None
    made = json.loads(fresh.read_text())
    assert made["model"] == "fjotur/qwen" and made["provider"]["fjotur"]["options"]["baseURL"] == "http://127.0.0.1:1/v1"
    assert made["provider"]["fjotur"]["models"]["qwen"]["limit"] == {"context": 65536, "input": 65536, "output": 8192}


def test_opencode_compacts_a_wide_window_one_answer_before_its_end_and_a_small_one_sooner():
    """By its own rule (1.19.6, session/overflow.ts): once a turn's tokens reach ``input`` less the smaller of 20,000 and
    the longest answer."""
    for context, at in ((8192, 6144), (16384, 12288), (40960, 30720), (49152, 43008), (65536, 57344), (131072, 114688), (262144, 229376)):
        limit = OpenCode().settings(Target("u", "k", "qwen", context))["provider"]["fjotur"]["models"]["qwen"]["limit"]
        compacts = limit["input"] - min(20_000, limit["output"])
        assert compacts == at and limit["input"] <= context == limit["context"]
        assert compacts + limit["output"] <= context  # the answer after a turn just under it still has its whole room


def test_opencode_is_told_the_answers_length_measured_for_the_model_and_the_others_the_usual_one(monkeypatch):
    model, lengths = "a-measured-one", Lengths(of_window=Fraction(1, 4), of_answer=None)
    monkeypatch.setattr("fjotur.connect.MEASURED", {model: lengths})
    limits = lambda tool, context, name=model: tool.settings(Target("u", "k", name, context))["provider"]["fjotur"]["models"][name]["limit"]  # noqa: E731
    for context in (49152, 65536, 131072):
        limit = limits(OpenCode(), context)
        assert limit["output"] == max(lengths.answer(context), Target("u", "k", model, context).output)
        compacts = limit["input"] - min(20_000, limit["output"])
        assert compacts + limit["output"] <= context and compacts >= context // 2
    assert limits(OpenCode(), 8192) == limits(OpenCode(), 8192, "qwen")  # a small window is as it was
    assert limits(OpenCode(), 65536, "qwen")["output"] == 8192
    assert ClaudeCode().output(Target("u", "k", model, 65536)) == 8192  # not measured with it


def test_opencode_on_a_small_window_gets_an_agent_of_its_own_with_a_short_prompt_and_few_tools_as_its_default():
    tool, target = OpenCode(), Target("u", "k", "qwen", 8192)
    made = tool.settings(target)
    assert made["provider"]["fjotur"]["models"]["qwen"]["limit"] == {"context": 8192, "input": 7168, "output": 1024}
    agent = made["agent"]["fjotur"]
    assert made["default_agent"] == "fjotur" and agent["model"] == "fjotur/qwen" and agent["mode"] == "primary"
    assert agent["tools"] == {"task": False, "todowrite": False, "webfetch": False, "skill": False}
    assert len(agent["prompt"]) < 300
    assert any("agent 'fjotur'" in line for line in tool.notes(target))
    wide = tool.settings(Target("u", "k", "qwen", 65536))
    assert "agent" not in wide and "default_agent" not in wide
    assert not any("agent 'fjotur'" in line for line in tool.notes(Target("u", "k", "qwen", 65536)))


def test_opencode_keeps_the_owners_agents_and_takes_its_own_out_when_the_window_grows():
    tool = OpenCode()
    mine = {"agent": {"review": {"mode": "subagent"}}, "default_agent": "build", "theme": "dark"}
    small = tool.merged(mine, Target("u", "k", "qwen", 8192))
    assert small["agent"].keys() == {"review", "fjotur"} and small["default_agent"] == "fjotur" and small["theme"] == "dark"
    grown = tool.merged(small, Target("u", "k", "qwen", 131072))
    assert grown["agent"] == {"review": {"mode": "subagent"}} and "default_agent" not in grown
    assert "agent" not in tool.merged({"agent": {"fjotur": {}}}, Target("u", "k", "qwen", 131072))
    assert tool.merged({"default_agent": "plan"}, Target("u", "k", "qwen", 131072))["default_agent"] == "plan"


def test_codex_gets_a_profile_of_its_own_and_its_own_settings_are_not_touched(tmp_path):
    tool, target = Codex(), Target("http://127.0.0.1:1", "secret", "qwen", 8192)
    own = tmp_path / "codex" / "config.toml"
    own.parent.mkdir()
    own.write_text('# mine\nmodel = "gpt-5"\n')
    path = tool.path(tmp_path, {"CODEX_HOME": str(own.parent)})
    assert path == own.parent / "fjotur.config.toml" and tool.path(tmp_path, {}) == tmp_path / ".codex" / "fjotur.config.toml"
    assert write(tool, target, path) is None
    made = tomllib.loads(path.read_text())
    assert made == tool.settings(target) and own.read_text() == '# mine\nmodel = "gpt-5"\n'
    assert made["model_providers"]["fjotur"] == {"name": "Fjotur pool", "base_url": "http://127.0.0.1:1/v1",
                                                 "experimental_bearer_token": "secret", "wire_api": "responses"}
    assert (made["model_context_window"], made["model_auto_compact_token_limit"]) == (8192, 7168)
    assert made["agents"] == {"enabled": False} and made["features"]["goals"] is False and made["web_search"] == "disabled"
    assert (path.parent / made["model_instructions_file"]).read_text().startswith("You are a coding agent")
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    wide = tool.settings(Target("u", "k", "qwen", 131072))
    assert {"features", "agents", "model_instructions_file", "web_search"}.isdisjoint(wide)
    assert any("codex --profile fjotur" in line for line in tool.notes(target))


def test_after_writing_it_says_how_to_go_back_where_the_tools_own_default_changed(tmp_path):
    said = []
    post = lambda path, body, headers: (500, b"not sent")  # noqa: E731
    settings = tmp_path / ".claude" / "settings.json"
    assert run(ClaudeCode(), Target("u", "k", "m", 65536), said.append, do_write=True, do_check=False, post=post,
               home=tmp_path, environ={}) == 0
    assert f"From now on `claude` uses the pool. To go back to your own settings: rm {settings}" in said
    said.clear()
    assert run(ClaudeCode(), Target("u", "k", "m", 65536), said.append, do_write=True, do_check=False, post=post,
               home=tmp_path, environ={}, clock=lambda: 0) == 0
    [back] = [line for line in said if line.startswith("From now on")]
    kept = next(tmp_path.glob(".claude/settings.json.before-fjotur-*"))
    assert back.endswith(f"cp {kept} {settings}")
    said.clear()
    assert run(Codex(), Target("u", "k", "m", 65536), said.append, do_write=True, do_check=False, post=post,
               home=tmp_path, environ={}) == 0
    assert not any(line.startswith("From now on") for line in said)  # its own profile: its default is as it was


def test_settings_written_as_toml_read_back_the_same():
    settings = {"a": "say \"hi\"\n", "b": 3, "c": True, "t": {"x": "y", "inner": {"z": False}}, "only": {"in": {"k": 1}}}
    assert tomllib.loads(_toml_render(settings)) == settings


def test_a_file_that_is_not_json_is_left_as_it_is(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{ not json")
    with pytest.raises(RuntimeError, match="not JSON"):
        write(ClaudeCode(), Target("u", "k", "m", 4096), path)
    assert path.read_text() == "{ not json" and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_the_check_sends_a_question_and_a_call_the_tools_way_to_a_real_entry(tool, tmp_path):
    codec = Scripted(CALL)
    with serving(codec=codec, context=8192) as (server, _, _):
        url = "http://%s:%d" % server.address
        post = post_to(url, timeout=10)
        assert context_of("m", KEY.decode(), post) == 8192
        with pytest.raises(RuntimeError, match="is this the pool's API"):  # another program at that address
            context_of("m", KEY.decode(), lambda path, body, headers: (200, b"<html>"))
        said = []
        code = run(TOOLS[tool], Target(url, KEY.decode(), "m", 8192), said.append, do_write=False, do_check=True, post=post,
                   home=tmp_path, environ={})
        assert code == 0, said
        checks = [line for line in said if line.startswith("check: ")]
        assert checks[0].startswith("check: question: 200") and checks[1] == 'check: tool call: called get_weather with {"city": "Taipei"}'
        assert KEY.decode() not in "\n".join(said)  # the key is not printed
        assert not list(tmp_path.iterdir())  # nothing written without --write


def test_a_check_that_fails_says_so_and_the_command_fails(tmp_path):
    def refusing(path, body, headers):
        return 400, b'{"type":"error","error":{"type":"invalid_request_error","message":"no"}}'

    said = []
    code = run(ClaudeCode(), Target("http://x", "k", "m", 4096), said.append, do_write=False, do_check=True, post=refusing,
               home=tmp_path, environ={})
    assert code == 1 and any(": failed, 400" in line for line in said)


BROKEN = {  # a stream that began, wrote part of an answer, and ended in an error event
    "claude-code": b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"rea"}}\n\n'
                   b'event: error\ndata: {"type":"error","error":{"type":"api_error","message":"interrupted"}}\n\n',
    "opencode": b'data: {"choices":[{"index":0,"delta":{"content":"rea"}}]}\n\n'
                b'data: {"error":{"type":"interrupted","message":"interrupted"},"interrupted":true}\n\n',
    "codex": b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"rea"}\n\n'
             b'event: response.failed\ndata: {"type":"response.failed","response":{"status":"failed",'
             b'"error":{"code":"server_error","message":"interrupted"}}}\n\n',
}


@pytest.mark.parametrize("tool", sorted(TOOLS))
def test_a_stream_that_ends_in_an_error_is_a_failed_check_not_half_an_answer(tool, tmp_path):
    said = []
    code = run(TOOLS[tool], Target("http://x", "k", "m", 8192), said.append, do_write=False, do_check=True,
               post=lambda path, body, headers: (200, BROKEN[tool]), home=tmp_path, environ={})
    checks = [line for line in said if line.startswith("check: ")]
    assert code == 1 and len(checks) == 2 and all("failed, the stream ended in an error" in line for line in checks), said
    assert all("interrupted" in line for line in checks)


def test_the_command_finds_the_entry_its_key_and_its_model_from_this_machines_settings(tmp_path):
    (tmp_path / "key").write_text("the-key\n")
    asked = []

    def entry(path, body, headers):
        asked.append((path, headers["Authorization"]))
        return 200, json.dumps({"model_info": {"fjotur.context_length": 8192}}).encode()

    said = []
    code = app.connect(["claude-code"], {"front": {"http_port": 9, "model": "qwen"}, "key_file": "key"}, tmp_path,
                       {"models": {"qwen": {}}}, said.append, {}, tmp_path, lambda: 0, post=entry)
    assert code == 0 and asked == [("/api/show", "Bearer the-key")]
    assert said[0] == "claude-code → qwen at http://127.0.0.1:9 (window 8192, answers up to 1024)"
    several = app.connect(["opencode"], {"front": {"http_port": 9, "model": "a"}, "key_file": "key"}, tmp_path,
                          {"models": {"a": {}, "b": {}}}, said.append, {}, tmp_path, lambda: 0, post=entry)
    assert several == 2 and "--model" in said[-1]
    assert app.connect(["vim"], {"front": {"http_port": 9}}, tmp_path, None, said.append, {}, tmp_path, lambda: 0) == 2
    assert app.connect(["opencode", "--model", "c"], {"front": {"http_port": 9, "model": "a"}, "key_file": "key"}, tmp_path,
                       {"models": {"a": {}, "b": {}}}, said.append, {}, tmp_path, lambda: 0, post=entry) == 2
    assert said[-1] == "the pool does not serve c; it serves a, b"


def test_on_another_machine_than_the_driver_it_is_that_machine_s_own_address_and_key(tmp_path):
    said, asked = [], []

    def entry(path, body, headers):
        asked.append((path, headers["Authorization"]))
        return 200, json.dumps({"model_info": {"fjotur.context_length": 8192}}).encode()

    def connected(pool, own_entry):
        return app.connect(["claude-code"], {"join": "driver.example:47311"}, tmp_path, pool, said.append, {}, tmp_path, lambda: 0,
                           post=entry, own_entry=own_entry)

    own = {"url": "http://127.0.0.1:47312/v1", "key": "own-key"}
    assert connected({"models": {"qwen": {}}}, lambda: own) == 0 and asked == [("/api/show", "Bearer own-key")]
    assert said[0].startswith("claude-code → qwen at http://127.0.0.1:47312 (window 8192")
    assert connected(None, lambda: own) == 2 and "has not said yet which models" in said[-1]

    def none():
        raise RuntimeError("the API is off for this machine: turn it on for it on the pool's driver")

    assert connected({"models": {"qwen": {}}}, none) == 2
    assert said[-1] == "the pool's API is not on this machine: the API is off for this machine: turn it on for it on the pool's driver"


def test_where_the_pool_remembers_no_conversation_the_command_says_every_turn_is_read_whole_and_what_would_keep_one(tmp_path):
    """A coding tool sends its whole conversation with every turn. On a pool that keeps no answered conversation
    each turn then waits for all of it to be read again (one 3,868-token second turn: 21 s, against under a second
    where the conversation was kept), and whoever sets the tool up is the one who needs to know, with a way out."""
    from fjotur.connect import read_whole_each_turn

    why = "no conversation is kept at 65536 tokens, so every turn of one is read whole again: the card has no room for one"
    laid = {"layout": "24 layers on pc.card", "kept": 0, "kept_why": why,
            "contexts": {"65536": {"fits": True, "seats": 1, "kept": 0}, "32768": {"fits": True, "seats": 1, "kept": 1},
                         "16384": {"fits": True, "seats": 2, "kept": 4}, "131072": {"fits": False, "why": "no"}}}
    said = read_whole_each_turn(laid)
    assert said == (f"This pool remembers no conversation between turns ({why}). A coding tool sends its whole conversation with every turn, "
                    "so each turn waits for all of it to be read again. At a context of 32768 it would keep 1: choose 32768 as its length on the driver's Models page (`fjotur open`).")
    none = read_whole_each_turn({**laid, "contexts": {"65536": {"fits": True, "kept": 0}}})
    assert none.endswith("No context the pool offers would keep one on these devices.")
    assert read_whole_each_turn({**laid, "kept": 2}) is None  # it keeps some
    assert read_whole_each_turn({**laid, "layout": None}) is None  # not laid out now: nothing can be said of what it keeps
    assert read_whole_each_turn({}) is None and read_whole_each_turn(None) is None  # nothing known of the pool here

    # through the command: said with the tool's own notes, and not where the pool keeps the conversation
    (tmp_path / "key").write_text("the-key\n")
    entry = lambda path, body, headers: (200, json.dumps({"model_info": {"fjotur.context_length": 65536}}).encode())  # noqa: E731
    settings = {"front": {"http_port": 9, "model": "qwen"}, "key_file": "key"}
    for model, told in ((laid, True), ({**laid, "kept": 1}, False), ({}, False)):
        lines = []
        assert app.connect(["claude-code"], settings, tmp_path, {"models": {"qwen": model}}, lines.append, {}, tmp_path, lambda: 0, post=entry) == 0
        assert (f"- {said}" in lines) == told and any("remembers no conversation" in line for line in lines) == told, lines

