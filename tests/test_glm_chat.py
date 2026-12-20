"""GLM's calls: read back, and written within their grammar, which lets be written what is read back.

The last tests take the model's own tokenizer and chat template where this machine has them (they are not kept with
the tests), and set what is read back against what the template writes."""

import glob
import json
import os
import random

import pytest

from fjotur import thinking, tool_calls
from fjotur.call_grammar import Json, KeyValueGrammar, Masks, ended, feed
from fjotur.thinking import ANSWER, THINKING
from fjotur.tool_calls import KeyValueTags

OPEN, CLOSE, KEY, KEY_ENDS, VALUE, ENDS = SPECIAL = ["<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"]


def tool(name, properties=None, required=()):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": properties or {}, "required": list(required)}}}


TOOLS = [
    tool("write_file", {"path": {"type": "string"}, "lines": {"type": "integer"}, "ratio": {"type": "number"}}, ["path"]),
    tool("write", {"mode": {"type": "string", "enum": ["fast", "fast < slow"]}, "level": {"enum": [1, 12, None]}, "all": {"type": "boolean"}, "tags": {"type": "array"},
                   "more": {"type": "object"}, "where": {"type": "string", "pattern": r"^(mini|pc):[^ ]+/$"}}),
    {"type": "function", "function": {"name": "now"}},
]
WORDS = ["write", "_file", "path", "true", "12", "-3.5", "mini", ":x/", "\n\n", "</", "<arg", "<b>", "}]"]


def call(name, *pairs):
    """What is written after the mark that opens a call."""
    return name + "".join(f"{KEY}{k}{KEY_ENDS}{VALUE}{v}{ENDS}" for k, v in pairs) + CLOSE


def table():
    marks = [*SPECIAL, "<|user|>"]
    tokens = [bytes((b,)) for b in range(256)] + [w.encode() for w in WORDS] + [s.encode() for s in marks] + [None]
    special = frozenset(range(256 + len(WORDS), 256 + len(WORDS) + len(marks)))
    return tokens, special, Masks(tokens, special, len(tokens) + 5)


def allowed(mask, t):
    return bool(mask[t >> 3] >> (t & 7) & 1)


def after(text):
    g = KeyValueGrammar(TOOLS)
    return feed(g, g.begin(), text.encode())


def arguments_of(made):
    return made["function"]["name"], json.loads(made["function"]["arguments"])


def read(written):
    (made,) = KeyValueTags().read(OPEN + written, TOOLS)
    return arguments_of(made)


WHOLE = {
    call("now"): ("now", {}),
    call("write_file", ("lines", "-3"), ("path", f" a <b> {CLOSE} </arg\n\n中"), ("ratio", "1.5e-3")): ("write_file", {"lines": -3, "path": f" a <b> {CLOSE} </arg\n\n中", "ratio": 0.0015}),
    call("write", ("mode", "fast < slow"), ("level", "12"), ("all", "false"), ("where", "pc:a<b/")): ("write", {"mode": "fast < slow", "level": 12, "all": False, "where": "pc:a<b/"}),
    call("write", ("level", "null"), ("tags", f'[1, "{ENDS}", {{}}]'), ("more", '{"a": [true]}')): ("write", {"level": None, "tags": [1, ENDS, {}], "more": {"a": [True]}}),
}


@pytest.mark.parametrize("written", WHOLE)
def test_a_whole_call_is_written_and_reads_back_as_it_was_meant(written):
    assert ended(after(written)) and read(written) == WHOLE[written]


@pytest.mark.parametrize("written", [
    "nobody", "\nnow", "now" + KEY, "write_file" + CLOSE, call("write_file", ("lines", "1")), "write_file" + KEY + "size", call("write_file", ("path", "a"), ("path", "b")),
    call("write", ("mode", "slow")), call("write", ("all", "yes")), call("write", ("tags", "1")), call("write", ("where", "pc:a")), call("write", ("level", "2")),
    call("write_file", ("path", "a"), ("lines", "1.")), "write" + KEY + "all" + KEY_ENDS + "\n"])
def test_what_would_not_read_back_or_is_not_what_the_tools_take_cannot_be_written(written):
    assert after(written) is None


def test_the_masks_are_what_trying_every_token_gives_and_let_a_value_be_ended_by_its_mark():
    tokens, special, masks = table()
    g = KeyValueGrammar(TOOLS)
    for written in WHOLE:
        state = g.begin()
        for byte in written.encode():
            mask = masks.allowed(g, state)
            assert any(mask)
            for t, spelled in enumerate(tokens):
                fits = spelled is not None and feed(g, state, spelled) is not None and (t not in special or state.phase.takes(spelled))
                assert allowed(mask, t) == fits, (state, spelled)
            state = feed(g, state, bytes((byte,)))
    of = {spelled: t for t, spelled in enumerate(tokens)}
    for text in ("write_file<arg_key>path</arg_key><arg_value>a", "write_file<arg_key>lines</arg_key><arg_value>1", "write<arg_key>where</arg_key><arg_value>pc:a/"):
        mask = masks.allowed(g, after(text))
        assert [m for m in [*SPECIAL, "<|user|>"] if allowed(mask, of[m.encode()])] == [ENDS], text


def test_several_calls_follow_one_another_and_what_is_not_calls_is_not_read():
    calls = KeyValueTags()
    both = calls.read(OPEN + call("now") + "\n" + OPEN + call("f", ("n", "12"), ("s", "x y")), TOOLS)
    assert [arguments_of(c) for c in both] == [("now", {}), ("f", {"n": 12, "s": "x y"})]
    for text in (OPEN + call("now") + " and so on", OPEN + call("now")[:-3], OPEN + '{"name": "now", "arguments": {}}' + CLOSE, OPEN + "now" + KEY + "a" + KEY_ENDS + CLOSE, ""):
        assert calls.read(text, TOOLS) is None


def test_its_way_is_told_from_the_others_with_the_same_marks_by_its_template():
    def found(template):
        ways = (kind.found(lambda text: [1] if text in SPECIAL else list(text), lambda tokens: OPEN if tokens == [1] else "", template=template) for kind in (KeyValueTags,))
        return [way for way in ways if way]

    assert not found("<tool_call>{json}") and tool_calls.FORMATS.index(KeyValueTags) < tool_calls.FORMATS.index(tool_calls.ToolCallTags)


FOLDERS = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--zai-org--GLM-4.7-Flash/snapshots/*/"))
ARGUMENTS = {"path": ' Taipei, "north" <b> & {x}\n', "lines": 2}
ASKED = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Write it."}]


@pytest.fixture(scope="module")
def codec():
    if not FOLDERS or not os.path.exists(os.path.join(FOLDERS[0], "tokenizer.json")):
        pytest.skip("GLM-4.7-Flash's tokenizer and chat template are not on this machine")
    pytest.importorskip("transformers")
    from fjotur.engines.chat import ChatCodec

    return ChatCodec(FOLDERS[0])


def test_the_real_tokenizer_has_its_ways_and_what_its_template_writes_reads_back(codec):
    assert (type(codec.format), type(codec.calls), codec.thinking) == (thinking.ThinkTags, KeyValueTags, "optional")
    assert sorted(codec.end_tokens) == [154820, 154827, 154829]  # <|endoftext|>, <|user|>, <|observation|>
    assert codec.decode(codec.encode("Hi")) == "[gMASK]<sop><|user|>Hi<|assistant|><think>"
    assert codec.decode(codec.encode("Hi", thinking=False)) == "[gMASK]<sop><|user|>Hi<|assistant|></think>"
    prompt = list(codec.encode(ASKED, tools=TOOLS))
    made = [{"id": f"c{i}", "type": "function", "function": {"name": "write_file", "arguments": a}} for i, a in enumerate((ARGUMENTS, {"path": "B"}))]
    turn = {"role": "assistant", "content": "I write.", "reasoning_content": "A tool does.", "tool_calls": made}
    whole = codec._tokenizer.apply_chat_template([*ASKED, turn], add_generation_prompt=False, tools=TOOLS)
    whole = list(whole if isinstance(whole, list) else whole["input_ids"])
    assert whole[:len(prompt)] == prompt
    sorting, parts = codec.sorting(prompt), {THINKING: [], ANSWER: []}
    for token in whole[len(prompt):]:
        kind = sorting.sort(token)
        if kind is not None:
            parts[kind].append(token)
    said = codec.decode(parts[ANSWER])
    at = codec.calls.start(said)
    assert (codec.decode(parts[THINKING]), said[:at]) == ("A tool does.", "I write.")
    assert [arguments_of(c) for c in codec.calls.read(said[at:], TOOLS)] == [("write_file", ARGUMENTS), ("write_file", {"path": "B"})]
    g, spelled = KeyValueGrammar(TOOLS), codec.spelled()[0]
    masks, state = Masks(spelled, codec.spelled()[1], len(spelled)), None
    for token in parts[ANSWER]:  # the template's own calls are within the grammar, token by token
        if state is None:
            state = g.begin() if spelled[token] == OPEN.encode() else None
            continue
        assert allowed(masks.allowed(g, state), token), (state, spelled[token])
        state = feed(g, state, spelled[token])
        state = None if ended(state) else state
    assert state is None


def test_calls_drawn_at_random_from_the_real_vocabulary_read_back(codec):
    spelled, special = codec.spelled()
    masks, g, rng = Masks(spelled, special, len(spelled)), KeyValueGrammar(TOOLS), random.Random(7)
    endings = [e.encode() for e in (ENDS, "/" + ENDS, "x/" + ENDS, ":x/" + ENDS, "1" + ENDS, CLOSE)]
    for _ in range(40):
        state, written = g.begin(), b""
        while not ended(state):
            ending = None
            if len(written) > 250 and isinstance(state.phase, Json) and state.at[0]:  # out of the string it is in, then of the last bracket
                ending = {"q": b'"', "e": b"n"}.get(state.at[1], {"{": b"}", "[": b"]"}[state.at[0][-1]])
            elif len(written) > 250:
                ending = next((e for e in endings if feed(g, state, e) is not None), None)
            if ending is None:
                mask = masks.allowed(g, state)
                fits = [i * 8 + b for i, byte in enumerate(mask) if byte for b in range(8) if byte >> b & 1]
                assert fits, (state, written)
                ending = spelled[rng.choice(fits) if len(written) <= 250 else min(fits, key=lambda t: len(spelled[t]))]
            state, written = feed(g, state, ending), written + ending
            assert len(written) < 5000, written[-200:]
        name, arguments = read(written.decode("utf-8", "replace"))
        schema = next(t["function"] for t in TOOLS if t["function"]["name"] == name).get("parameters", {})
        assert set(schema.get("required", ())) <= set(arguments) <= set(schema.get("properties", {}))
        # (A list or an object is held to its brackets alone, as in Qwen's calls: what is not JSON reads as text.)
        kinds = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": (list, dict, str), "object": (list, dict, str)}
        for key, value in arguments.items():
            said = schema["properties"][key]
            assert value in said["enum"] if "enum" in said else isinstance(value, kinds[said["type"]]), (key, value)
