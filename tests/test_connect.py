"""``fjotur connect``: a coding tool's settings worked out from what the entry says, written into the tool's own file
without touching the rest of it, and checked by sending what the tool would, to a real entry on the loopback address."""

import json
import os
import stat

import pytest
from test_entry_anthropic import KEY, serving  # both formats, OpenAI's and Anthropic's
from test_entry_http import Scripted

from fjotur import app
from fjotur.connect import TOOLS, ClaudeCode, OpenCode, Target, context_of, post_to, run, write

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
    assert made["provider"]["fjotur"]["models"]["qwen"]["limit"] == {"context": 65536, "input": 65536 - 8192, "output": 8192}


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
        return 200, json.dumps({"counts": [{"prompt_tokens": 3, "context": 8192}]}).encode()

    said = []
    code = app.connect(["claude-code"], {"front": {"http_port": 9, "model": "qwen"}, "key_file": "key"}, tmp_path,
                       {"models": {"qwen": {}}}, said.append, {}, tmp_path, lambda: 0, post=entry)
    assert code == 0 and asked == [("/v1/fjotur/count", "Bearer the-key")]
    assert said[0] == "claude-code → qwen at http://127.0.0.1:9 (window 8192, answers up to 1024)"
    several = app.connect(["opencode"], {"front": {"http_port": 9, "model": "a"}, "key_file": "key"}, tmp_path,
                          {"models": {"a": {}, "b": {}}}, said.append, {}, tmp_path, lambda: 0, post=entry)
    assert several == 2 and "--model" in said[-1]
    assert app.connect(["vim"], {"front": {"http_port": 9}}, tmp_path, None, said.append, {}, tmp_path, lambda: 0) == 2
