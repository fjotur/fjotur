"""How long a model may think, as each format's requests say it: held to, and said back."""

import http.client
import json
from contextlib import contextmanager
from fractions import Fraction

import pytest
from test_thinking_limit import SAID, CallsToo, Thinks, an_entry, spelled, written_after, PROMPT

from fjotur.entry_anthropic import AnthropicMessages
from fjotur.entry_http import EntryServer
from fjotur.entry_responses import ResponsesApi
from fjotur.tool_answers import LEAST, Lengths

ASK = [{"role": "user", "content": "?"}]


@contextmanager
def serving(codec=None, **more):
    entry = an_entry(codec or Thinks(), **more)
    said = {"kind": "interactive", "equivalence": "distribution", "new_seed": lambda: 1}
    server = EntryServer(entry, ["m"], b"k", max_tokens=None, clock=lambda: 0.0, **said, formats=[
        AnthropicMessages(entry, ["m"], temperature=0.0, **said), ResponsesApi(entry, ["m"], temperature=0.0, clock=lambda: 0.0, **said)])
    try:
        yield server, entry
    finally:
        server.close()


def call(server, path, **body):
    link = http.client.HTTPConnection(*server.address, timeout=10)
    link.request("POST", path, json.dumps({"model": "m", **body}).encode(), {"Authorization": "Bearer k"})
    answer = link.getresponse()
    status, raw = answer.status, answer.read().decode()
    link.close()
    return status, raw


def thought_by(raw, stream):
    if not stream:
        return "".join(block["thinking"] for block in json.loads(raw)["content"] if block["type"] == "thinking")
    events = [json.loads(line[len("data: "):]) for line in raw.splitlines() if line.startswith("data: ")]
    return "".join(e["delta"]["thinking"] for e in events if e.get("delta", {}).get("type") == "thinking_delta")


@pytest.mark.parametrize("stream", [False, True])
def test_anthropics_budget_is_the_most_the_thinking_may_be(stream):
    with serving() as (server, entry):
        status, raw = call(server, "/v1/messages", max_tokens=40, messages=ASK, stream=stream, thinking={"type": "enabled", "budget_tokens": 12})
        assert status == 200 and thought_by(raw, stream) == spelled([*written_after(PROMPT, 12), *SAID])
        assert entry.records[-1].thinking_ended_at == 12
        # As it was: a budget as large as the answer's limit or one less (tools send such), none, and one the model chooses itself.
        for thinking in ({"type": "enabled", "budget_tokens": 40}, {"type": "enabled", "budget_tokens": 39}, {"type": "enabled", "budget_tokens": 32000}, {"type": "enabled"}, {"type": "adaptive"}):
            status, raw = call(server, "/v1/messages", max_tokens=40, messages=ASK, stream=stream, thinking=thinking)
            assert status == 200 and thought_by(raw, stream) == spelled(written_after(PROMPT, 40)), thinking
            assert entry.records[-1].thinking_ended_at is None


@pytest.mark.parametrize(("limit", "budget", "held"), [
    (8192, 8191, None), (8192, 7169, None), (8192, 7168, 7168), (8192, 4095, 4095), (8192, 0, 0), (32000, 31999, None), (32000, 30976, 30976), (400, 350, 350), (400, 351, None)])
def test_a_budget_is_no_budget_where_it_leaves_next_to_nothing_for_the_answer(limit, budget, held):
    assert AnthropicMessages._budget({"thinking": {"type": "enabled", "budget_tokens": budget}}, limit) == held


@pytest.mark.parametrize("budget", [-1, 12.5, True, "12"])
def test_a_budget_that_is_none_is_refused_by_its_name(budget):
    with serving() as (server, _):
        status, raw = call(server, "/v1/messages", max_tokens=40, messages=ASK, thinking={"type": "enabled", "budget_tokens": budget})
        assert status == 400 and "budget_tokens" in json.loads(raw)["error"]["message"]


def usage_of(raw):
    said = [json.loads(line[len("data: "):]) for line in raw.splitlines() if line.startswith("data: {")] or [json.loads(raw)]
    [usage] = [u for s in said if (u := s.get("usage") or (s.get("response") or {}).get("usage"))]
    return usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}


CHAT = ("/v1/chat/completions", {"max_tokens": 40, "messages": ASK, "chat_template_kwargs": {"enable_thinking": True}})
RESPONSES = ("/v1/responses", {"max_output_tokens": 40, "input": "?", "reasoning": {"effort": "high"}})


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(("path", "body"), [CHAT, RESPONSES])
def test_a_request_of_openais_formats_says_how_long_it_may_think_and_is_told_where_it_was_ended(path, body, stream):
    with serving() as (server, entry):
        for budget, ended in ((12, 12), (0, 0), (-1, None), (None, None), (39, None)):
            status, raw = call(server, path, stream=stream, thinking_token_budget=budget, **body)
            assert status == 200 and entry.records[-1].thinking_ended_at == ended, budget
            assert usage_of(raw).get("thinking_ended_at") == ended, raw
        without, raw = call(server, path, stream=stream, **body)
        assert without == 200 and "thinking_ended_at" not in raw
        for budget in (-2, 1.5, True, "12"):
            status, raw = call(server, path, stream=stream, thinking_token_budget=budget, **body)
            assert status == 400 and "thinking_token_budget" in json.loads(raw)["error"]["message"]


@pytest.mark.parametrize(("path", "body", "tool"), [
    (CHAT[0], {**CHAT[1], "max_tokens": LEAST}, {"type": "function", "function": {"name": "set", "parameters": {"type": "object", "properties": {}}}}),
    (RESPONSES[0], {**RESPONSES[1], "max_output_tokens": LEAST}, {"type": "function", "name": "set", "parameters": {"type": "object", "properties": {}}})])
def test_no_limit_asked_for_is_none_also_where_the_model_has_a_usual_one_for_tools(path, body, tool):
    usual = {"m": Lengths(of_window=Fraction(1, 4), of_answer=Fraction(1, 2))}
    with serving(CallsToo(), tool_answers=usual) as (server, entry):
        for asked, ended in (({}, LEAST // 2), ({"thinking_token_budget": None}, LEAST // 2), ({"thinking_token_budget": -1}, None), ({"thinking_token_budget": 12}, 12)):
            status, raw = call(server, path, tools=[tool], **asked, **body)
            assert status == 200 and entry.records[-1].thinking_ended_at == ended, (asked, raw)
        assert call(server, path, **body)[0] == 200 and entry.records[-1].thinking_ended_at is None  # no tools: nothing is usual


def test_the_thinking_written_for_the_model_is_given_and_counted():
    with serving() as (server, _):
        said = json.loads(call(server, CHAT[0], thinking_token_budget=12, **CHAT[1])[1])
        assert said["choices"][0]["message"]["reasoning_content"] == spelled([*written_after(PROMPT, 12), *SAID])
        assert said["usage"]["completion_tokens"] == 40
        assert said["usage"]["completion_tokens_details"] == {"reasoning_tokens": 12 + len(SAID), "thinking_ended_at": 12}
        assert said["choices"][0]["message"]["content"] and said["choices"][0]["finish_reason"] == "length"
