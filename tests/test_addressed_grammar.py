"""Muse Glimmer's calls written within their grammar: what it lets be written is what ``AddressedCalls`` reads back.

The last test takes the model's own tokenizer where this machine has it (it is not kept with the tests)."""

import glob
import json
import os
import random

import pytest

from fjotur.call_grammar import AddressedGrammar, CallsWithin, Json, Masks, ended, feed
from fjotur.thinking import Addressed
from fjotur.tool_calls import AddressedCalls

START, MESSAGE, EOM, EOT = SPECIAL = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"]
ENDS, CLOSE = "</atem:parameter>", "</atem:invoke>\n</atem:function_calls>"


def tool(name, properties=None, required=()):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": properties or {}, "required": list(required)}}}


TOOLS = [
    tool("write_file", {"path": {"type": "string"}, "lines": {"type": "integer"}, "ratio": {"type": "number"}}, ["path"]),
    tool("write", {"mode": {"type": "string", "enum": ["fast", "fast < slow"]}, "level": {"enum": [1, 12, None]}, "all": {"type": "boolean"}, "tags": {"type": "array"},
                   "more": {"type": "object"}, "where": {"type": "string", "pattern": r"^(mini|pc):[^ ]+/$"}}),
    {"type": "function", "function": {"name": "now"}},
]
WORDS = ["assistant", " to=", "write_file", "self", "<atem:", "parameter", ' name="', "path", '">', "</", "</atem", ":parameter>", "\n</", "true", "12", "-3.5", "mini", ":x/", "\n\n", "<b>"]


def parameters(*pairs):
    return "".join(f'<atem:parameter name="{k}">{v}{ENDS}\n' for k, v in pairs)


def message(name, *pairs):
    return f'assistant to={name}{MESSAGE}<atem:function_calls>\n<atem:invoke name="{name}">\n' + parameters(*pairs) + CLOSE


def table():
    tokens = [bytes((b,)) for b in range(256)] + [w.encode() for w in WORDS] + [s.encode() for s in SPECIAL] + [None]
    special = frozenset(range(256 + len(WORDS), 256 + len(WORDS) + len(SPECIAL)))
    return tokens, special, Masks(tokens, special, len(tokens) + 5)


def allowed(mask, t):
    return bool(mask[t >> 3] >> (t & 7) & 1)


def after(text, required=False):
    g = AddressedGrammar(TOOLS)
    return feed(g, g.begin(required), text.encode())


def read(written):
    (call,) = AddressedCalls().read(written.partition(MESSAGE)[2], TOOLS)
    return call["function"]["name"], json.loads(call["function"]["arguments"])


WHOLE = {
    message("now"): ("now", {}),
    message("write_file", ("lines", "-3"), ("path", f' a <b> {CLOSE} </atem:param\n\n中'), ("ratio", "1.5e-3")):
        ("write_file", {"lines": -3, "path": f" a <b> {CLOSE} </atem:param\n\n中", "ratio": 0.0015}),
    message("write", ("mode", "fast < slow"), ("level", "12"), ("all", "false"), ("where", "pc:a<b/")): ("write", {"mode": "fast < slow", "level": 12, "all": False, "where": "pc:a<b/"}),
    message("write", ("level", "null"), ("tags", f'[1, "{ENDS}", {{}}]'), ("more", '{"a": [true]}')): ("write", {"level": None, "tags": [1, ENDS, {}], "more": {"a": [True]}}),
}


@pytest.mark.parametrize("written", WHOLE)
def test_a_whole_call_is_written_and_reads_back_as_it_was_meant(written):
    assert ended(after(written)) and ended(after(written, required=True)) and read(written) == WHOLE[written]


def test_a_message_to_no_tool_is_the_models_own_and_none_where_a_call_is_required():
    for whom in ("self", "user", "commentary"):
        assert ended(after(f"assistant to={whom}{MESSAGE}")) and after(f"assistant to={whom}", required=True) is None


@pytest.mark.parametrize("written", [
    "assistant to=nobody", "user", "assistant to=now\n", message("now")[:-len(CLOSE)] + "<atem:parameter", message("write_file")[:-len(CLOSE)] + "</atem:invoke>",
    message("write_file", ("lines", "1."))[:-len(CLOSE)], message("write_file", ("size", "1")), message("write_file", ("path", "a"), ("path", "b")), message("write", ("mode", "slow")),
    message("write", ("all", "yes")), message("write", ("tags", "1")), message("write", ("where", "pc:a")), message("write", ("where", "disk:a/")), message("write", ("level", "2"))])
def test_what_would_not_read_back_or_is_not_what_the_tools_take_cannot_be_written(written):
    assert after(written) is None


def test_the_masks_are_what_trying_every_token_gives_and_never_empty():
    tokens, special, masks = table()
    g = AddressedGrammar(TOOLS)
    for written in WHOLE:
        state = g.begin()
        for byte in written.encode():
            mask = masks.allowed(g, state)
            assert any(mask)
            for t, spelled in enumerate(tokens):
                fits = spelled is not None and feed(g, state, spelled) is not None and (t not in special or state.phase.takes(spelled))
                assert allowed(mask, t) == fits, (state, spelled)
            state = feed(g, state, bytes((byte,)))


def test_tools_it_cannot_write_make_no_grammar():
    with pytest.raises(ValueError, match="someone else"):
        AddressedGrammar([tool("self")])
    with pytest.raises(ValueError, match="cannot be written"):
        AddressedGrammar([tool("f", {"x": {"enum": [f"a{ENDS}"]}})])


def within(must):
    tokens, special, masks = table()
    of = {spelled: t for t, spelled in enumerate(tokens)}
    marks = {m: of[m.encode()] for m in SPECIAL}
    format_ = Addressed(marks, lambda ts: b"".join(tokens[t] for t in ts).decode())

    def encoded(text):
        out = []
        while text:
            mark = next((m for m in SPECIAL if text.startswith(m)), None)
            out += [marks[mark]] if mark else list(text[0].encode())
            text = text[len(mark or "x"):]
        return out

    return CallsWithin(AddressedGrammar(TOOLS), masks, marks[START], lambda: format_.sorting([]), must=must, thinks=True, closes=format_.answer_after(), reserve=10,
                       ends_text=[marks[EOM]]), encoded, marks


def test_every_message_it_opens_is_held_to_a_head_and_a_required_call_comes_after_the_thinking_or_the_text():
    free, encoded, marks = within(must=False)
    assert free.forced([], 100) is None and free.begin(encoded(" to=self<|message|>Hm.")) is None
    state = free.begin(encoded(" to=self<|message|>Hm.<|eom|><|start|>"))
    assert feed(free.grammar, state, b"assistant to=user") is not None

    thought, text = encoded(" to=self<|message|>Hm."), encoded(" to=user<|message|>No.")
    held, _, _ = within(must=True)
    assert held.forced([], 100) is None and held.forced(thought, 100) is None
    assert held.forced([*thought, marks[EOM]], 100) == [marks[START]]  # the thinking is over: the call
    assert held.forced(thought, 10) == held.instead(thought, marks[EOT]) == [marks[EOM], marks[START]]  # (no room for more; ending in the thinking)
    assert held.instead(text, marks[EOT]) == [marks[EOM], marks[START]]  # it would end without a call: its message is ended first
    state = held.begin([*text, marks[EOM], marks[START]])
    assert feed(held.grammar, state, b"assistant to=user") is None and not held.pending
    assert feed(held.grammar, held.begin([*text, marks[EOM], marks[START]]), b"assistant to=user") is not None  # one was required, not every message


FOLDERS = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots/*/"))


def test_calls_drawn_at_random_from_the_real_vocabulary_read_back():
    if not FOLDERS or not os.path.exists(os.path.join(FOLDERS[0], "tokenizer.json")):
        pytest.skip("Muse Glimmer 1.5's tokenizer is not on this machine")
    pytest.importorskip("transformers")
    from fjotur.engines.chat import ChatCodec

    codec = ChatCodec(FOLDERS[0])
    spelled, special = codec.spelled()
    masks, g, rng = Masks(spelled, special, len(spelled)), AddressedGrammar(TOOLS), random.Random(7)
    endings = [e.encode() for e in (ENDS + "\n", "/" + ENDS + "\n", "x/" + ENDS + "\n", ":x/" + ENDS + "\n", "1" + ENDS + "\n", CLOSE)]
    for _ in range(40):
        state, written, tokens = g.begin(required=True), b"", 0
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
            state, written, tokens = feed(g, state, ending), written + ending, tokens + 1
            assert len(written) < 5000, written[-200:]
        name, arguments = read(written.decode("utf-8", "replace"))
        schema = next(t["function"] for t in TOOLS if t["function"]["name"] == name).get("parameters", {})
        assert set(schema.get("required", ())) <= set(arguments) <= set(schema.get("properties", {}))
        # (A list or an object is held to its brackets alone, here as in Qwen's calls: what is not JSON reads as text.)
        kinds = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": (list, dict, str), "object": (list, dict, str)}
        for key, value in arguments.items():
            said = schema["properties"][key]
            assert value in said["enum"] if "enum" in said else isinstance(value, kinds[said["type"]]), (key, value)
