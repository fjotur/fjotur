"""Muse Glimmer's conversations: its messages told apart by whom they are to, and its calls read back.

The first tests take a tokenizer made here, with its marks. The last take the model's own tokenizer and chat template
where this machine has them (they are not kept with the tests), and set what is read back against what the template
writes."""

import glob
import json
import os

import pytest

from fjotur import thinking, tool_calls
from fjotur.entry import Calls, CallsAt, Entry, Reply, Thought
from fjotur.thinking import ANSWER, THINKING, Addressed
from fjotur.tool_calls import AddressedCalls

MARKS = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
TEMPLATE = '<atem:function_calls>\n<atem:invoke name="'


def encode(text, marks=MARKS):
    """Each mark a token of its own (from 0x110000 on, past every character), every other character its code."""
    out, at = [], 0
    while at < len(text):
        mark = next((m for m in marks if text.startswith(m, at)), None)
        out.append(0x110000 + marks.index(mark) if mark else ord(text[at]))
        at += len(mark or "x")
    return out


def decode(tokens, marks=MARKS):
    return "".join(marks[t - 0x110000] if t >= 0x110000 else chr(t) for t in tokens)


def call(name, *parameters):
    return (f'<atem:function_calls>\n<atem:invoke name="{name}">\n'
            + "".join(f'<atem:parameter name="{key}">{value}</atem:parameter>\n' for key, value in parameters)
            + "</atem:invoke>\n</atem:function_calls>")


def tool(name, **properties):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": properties}}}


def arguments_of(made):
    return made["function"]["name"], json.loads(made["function"]["arguments"])


def test_a_message_to_itself_is_thinking_and_every_other_is_the_answer():
    format_ = Addressed.found(encode, decode)
    prompt = encode("<|start|>user<|message|>Hi<|eot|><|start|>assistant")
    assert format_.thinks(prompt) and format_.answer_after() == set(encode("<|eom|>"))
    sorting, parts = format_.sorting(prompt), {THINKING: [], ANSWER: []}
    for token in encode(" to=self<|message|>to=user? Hm.<|eom|><|start|>assistant to=commentary<|message|>I look. <|eom|>"
                        "<|start|>assistant to=user<|message|>Done, to=self.<|eot|>"):
        kind = sorting.sort(token)
        if kind is not None:
            parts[kind].append(token)
    assert decode(parts[THINKING]) == "to=user? Hm." and decode(parts[ANSWER]) == "I look. Done, to=self."


def test_its_ways_are_found_by_its_marks_and_its_template_and_not_for_another_model():
    def found(marks, formats, **more):
        ways = (kind.found(lambda text: encode(text, marks), lambda tokens: decode(tokens, marks), **more) for kind in formats)
        return [type(way).__name__ for way in ways if way]

    assert found(MARKS, thinking.FORMATS) == ["Addressed"] and found(MARKS, tool_calls.FORMATS, template=TEMPLATE) == ["AddressedCalls"]
    assert found(MARKS, tool_calls.FORMATS) == []  # (nothing in a tokenizer says how it calls: only the template does)
    harmony = ["<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|constrain|>", "<|call|>"]
    assert found(harmony, thinking.FORMATS) == ["Harmony"]


def test_calls_are_read_by_the_types_their_schemas_give():
    tools = [tool("f", text={"type": "string"}, n={"type": "integer"}, list={"type": "array"})]
    (made,) = AddressedCalls().read(call("f", ("text", "  12\n<b> & </atem:parameter> x\n"), ("n", "12"), ("list", '["a", {"b": null}]'), ("unsaid", "true")), tools)
    assert arguments_of(made) == ("f", {"text": "  12\n<b> & </atem:parameter> x\n", "n": 12, "list": ["a", {"b": None}], "unsaid": True})
    (made,) = AddressedCalls().read(call("f", ("n", "twelve")), tools)
    assert arguments_of(made) == ("f", {"n": "twelve"})  # (not what it should be: given as it was written)
    (made,) = AddressedCalls().read(call("a&amp;b", ("&quot;k&quot;", "&amp;")), [tool("a&b", **{'"k"': {"type": "string"}})])
    assert arguments_of(made) == ("a&b", {'"k"': "&amp;"})  # (names are escaped, values are not)


def test_several_calls_follow_one_another_and_what_is_not_calls_is_not_read():
    calls = AddressedCalls()
    assert [arguments_of(c) for c in calls.read(call("f") + call("g", ("x", "1")))] == [("f", {}), ("g", {"x": 1})]
    assert calls.start("I look. " + call("f")) == len("I look. ") and calls.start("<atem:invoke") == -1
    for text in (call("f") + " and so on", call("f")[:-5], call("f").replace("</atem:invoke>", "stray</atem:invoke>"), "<atem:function_calls></atem:function_calls>"):
        assert calls.read(text) is None


FOLDERS = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*/"))
TOOLS = [tool("get_weather", city={"type": "string"}, days={"type": "integer"}, detail={"type": "object"}, tags={"type": "array"})]
ARGUMENTS = {"city": ' Taipei, "north" <b> & {x}\n', "days": 2, "detail": {"hourly": True, "none": None}, "tags": ["a", 1.5, False]}
ASKED = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Taipei?"}]


@pytest.fixture(scope="module")
def codec():
    if not FOLDERS or not os.path.exists(os.path.join(FOLDERS[0], "tokenizer.json")):
        pytest.skip("Muse Glimmer 1.5's tokenizer and chat template are not on this machine")
    pytest.importorskip("transformers")
    from fjotur.engines.chat import ChatCodec

    return ChatCodec(FOLDERS[0])


class Given:
    """Tokens as a device would give them."""

    def __init__(self, tokens):
        self._tokens = iter([(token, False) for token in tokens])

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._tokens)

    def close(self):
        pass


def given_for(codec, turn):
    """What the front gives of a turn of the model's, written as the template writes it: thinking, text, calls."""
    prompt = list(codec.encode(ASKED, tools=TOOLS))
    whole = codec._tokenizer.apply_chat_template([*ASKED, turn], add_generation_prompt=False, tools=TOOLS)
    whole = list(whole if isinstance(whole, list) else whole["input_ids"])
    assert whole[:len(prompt)] == prompt and whole[-1] in codec.end_tokens
    about = {"job": "job-0", "model": "m", "kind": "interactive", "equivalence": "distribution", "prompt_tokens": 1, "arrived": 0.0, "max_tokens": 500}
    reply = Reply(Entry({}, lambda: "job-0", lambda: 0.0), Given(whole[len(prompt):]), codec, about, sorting=codec.sorting(prompt))
    pieces = list(CallsAt(reply, codec.calls, TOOLS))
    return ("".join(p.text for p in pieces if isinstance(p, Thought)), "".join(p for p in pieces if isinstance(p, str)),
            [arguments_of(c) for p in pieces if isinstance(p, Calls) for c in p.calls])


def test_the_real_tokenizer_has_its_ways_and_ends_where_its_settings_say(codec):
    assert (type(codec.format).__name__, type(codec.calls).__name__, codec.thinking) == ("Addressed", "AddressedCalls", "always")
    assert sorted(codec.end_tokens) == [200001, 200008]  # <|end_of_text|>, <|eot|>: not <|eom|>, after which the turn goes on
    tokens = list(codec.encode(ASKED, tools=TOOLS))
    assert codec.decode(tokens).endswith("<|start|>assistant") and tokens.count(200000) == 1 and tokens[0] == 200000


def test_it_is_asked_how_hard_to_think_in_the_words_its_template_takes(codec):
    assert codec.efforts == ("low", "medium", "high", "xhigh")
    said = {effort: codec.decode(codec.encode("Hi", effort=effort)) for effort in (None, *codec.efforts)}
    assert [f"Reasoning strength: {n}." in said[effort] for effort, n in zip(codec.efforts, (8, 32, 256, 512))] == [True] * 4
    assert said[None] == said["xhigh"]  # (the template's own default)


def test_the_front_gives_the_thinking_the_text_and_the_calls_of_a_turn_the_template_wrote(codec):
    made = [{"id": f"c{i}", "type": "function", "function": {"name": "get_weather", "arguments": a}} for i, a in enumerate((ARGUMENTS, {"city": "B"}))]
    turn = {"role": "assistant", "content": "Let me look.", "reasoning_content": "The tool knows.", "tool_calls": made}
    assert given_for(codec, turn) == ("The tool knows.", "Let me look.", [("get_weather", ARGUMENTS), ("get_weather", {"city": "B"})])
    assert given_for(codec, {"role": "assistant", "content": "Sunny, 中文。", "reasoning_content": "Easy."}) == ("Easy.", "Sunny, 中文。", [])


def test_a_tools_answer_goes_back_to_it_named_by_its_call(codec):
    made = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "A"})}}
    text = codec.decode(codec.encode([*ASKED, {"role": "assistant", "content": None, "tool_calls": [made]},
                                      {"role": "tool", "tool_call_id": "c1", "content": "Sunny"}], tools=TOOLS))
    assert '<|start|>tool get_weather<|message|><tool_output name="get_weather">\nSunny\n</tool_output><|eot|><|start|>assistant' in text
