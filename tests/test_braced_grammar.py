"""Gemma 4's calls written within their grammar: what it lets be written is what ``BracedCalls`` reads back.

The last tests take the model's own tokenizer where this machine has it (it is not kept with the tests)."""

import glob
import json
import os
import random

import pytest

from fjotur.call_grammar import BracedGrammar, Masks, ended, feed
from fjotur.tool_calls import BracedCalls

OPEN, QUOTE, CLOSE = "<|tool_call>", '<|"|>', "<tool_call|>"


def tool(name, properties=None, required=()):
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": properties or {}, "required": list(required)}}}


TOOLS = [
    tool("write_file", {"path": {"type": "string"}, "lines": {"type": "integer"}, "ratio": {"type": "number"}}, ["path"]),
    tool("write", {"mode": {"type": "string", "enum": ["fast", "fast, then slow}"]}, "level": {"enum": [1, 12, None, {"a b": [True]}]}, "all": {"type": "boolean"},
                   "tags": {"type": "array"}, "more": {"type": "object"}, "any": {}, "maybe": {"type": ["integer", "null"]}, "left": {"type": "string", "nullable": True},
                   "where": {"type": "string", "pattern": r"^(mini|pc):[^ ]+/$"}, "has": {"pattern": r"\{in\}"}}),
    {"type": "function", "function": {"name": "now"}},
]
SPECIAL = [OPEN, CLOSE, QUOTE, "<turn|>"]
WORDS = ["call:", "write_file", "write{", "path", ":", ",", "}", "{", "[", "]", "},", "]}", "<|", '"|>', "true", "null", "12", "-3.5", " a, b", "mini", ":x/", "{in}", "\n\n", "<tool"]


def table():
    tokens = [bytes((b,)) for b in range(256)] + [w.encode() for w in WORDS] + [s.encode() for s in SPECIAL] + [None]
    special = frozenset(range(256 + len(WORDS), 256 + len(WORDS) + len(SPECIAL)))
    return tokens, special, Masks(tokens, special, len(tokens) + 5)


def allowed(mask, t):
    return bool(mask[t >> 3] >> (t & 7) & 1)


def after(text):
    g = BracedGrammar(TOOLS)
    return feed(g, g.begin(), text.encode())


def read(written):
    (call,) = BracedCalls().read(OPEN + written, TOOLS)
    return call["function"]["name"], json.loads(call["function"]["arguments"])


WHOLE = {
    "call:now{}" + CLOSE: ("now", {}),
    "call:write{}" + CLOSE: ("write", {}),
    f'call:write_file{{lines:-3,path:{QUOTE}a, "b" {{x:1}}] <|tool 中{QUOTE},ratio:1.5e-3}}{CLOSE}': ("write_file", {"lines": -3, "path": 'a, "b" {x:1}] <|tool 中', "ratio": 0.0015}),
    f"call:write{{mode:{QUOTE}fast, then slow}}{QUOTE},level:12,maybe:null,left:null}}{CLOSE}": ("write", {"mode": "fast, then slow}", "level": 12, "maybe": None, "left": None}),
    f"call:write{{level:{{{QUOTE}a b{QUOTE}:[true]}},all:false}}{CLOSE}": ("write", {"level": {"a b": [True]}, "all": False}),
    f"call:write{{more:{{a:{{}},{QUOTE}b:c d{QUOTE}:[[],1,{QUOTE}{QUOTE},{{k:null}}]}},tags:[-0.5,true]}}{CLOSE}":
        ("write", {"more": {"a": {}, "b:c d": [[], 1, "", {"k": None}]}, "tags": [-0.5, True]}),
    f"call:write{{any:{QUOTE}x{QUOTE},where:{QUOTE}pc:a/b/{QUOTE},has:{QUOTE}< {{in}} <|{QUOTE}}}{CLOSE}": ("write", {"any": "x", "where": "pc:a/b/", "has": "< {in} <|"}),
}


@pytest.mark.parametrize("written", WHOLE)
def test_a_whole_call_is_written_and_reads_back_as_it_was_meant(written):
    assert ended(after(written)) and read(written) == WHOLE[written]


@pytest.mark.parametrize("written", [
    "call:read", "call:write_file{}", "call:write_file{lines:1}", "call:write_file{size:", "call: write", "call:write{,",
    "call:write_file{lines:1,lines:", "call:write_file{lines:1.", "call:write_file{lines:01", "call:write_file{lines:,", "call:write_file{lines:-}",
    f"call:write_file{{lines:{QUOTE}", "call:write_file{path:1", "call:write_file{path:a", f"call:write_file{{path:{QUOTE}a{QUOTE},}}", f"call:write_file{{path:{QUOTE}a{QUOTE} ",
    f"call:write{{mode:{QUOTE}slow", "call:write{level:2", "call:write{all:yes", "call:write{all:null", "call:write{tags:{", "call:write{more:[", "call:write{maybe:1.5",
    "call:write{tags:[,", "call:write{tags:[1,]", "call:write{tags:[1}", "call:write{tags:[1 ", "call:write{more:{a}", "call:write{more:{a:}", "call:write{more:{:1",
    "call:write{more:{a:1,}", f"call:write{{more:{{{QUOTE}{QUOTE}", f"call:write{{more:{{{QUOTE}a,", "call:write{more:{a b", f"call:write{{more:{{{QUOTE}a{QUOTE},",
    f"call:write{{where:{QUOTE}disk:", f"call:write{{where:{QUOTE}pc:a{QUOTE}", f"call:write{{has:{QUOTE}in{QUOTE}", "call:write{has:1", "call:now{a", "call:now{}<tool_response|>"])
def test_what_would_not_read_back_or_is_not_what_the_tools_take_cannot_be_written(written):
    assert after(written) is None


def test_the_masks_are_what_trying_every_token_gives_and_never_empty():
    tokens, special, masks = table()
    g = BracedGrammar(TOOLS)
    for written in WHOLE:
        state = g.begin()
        for byte in written.encode():
            mask = masks.allowed(g, state)
            assert any(mask)
            for t, spelled in enumerate(tokens):
                fits = spelled is not None and feed(g, state, spelled) is not None and (t not in special or state.phase.takes(spelled))
                assert allowed(mask, t) == fits, (state, spelled)
            state = feed(g, state, bytes((byte,)))


def test_in_a_string_the_model_may_write_the_mark_that_ends_it_and_no_other_of_its_marks():
    tokens, special, masks = table()
    g = BracedGrammar(TOOLS)
    of = {spelled: t for t, spelled in enumerate(tokens)}
    for text in (f"call:write_file{{path:{QUOTE}a", f"call:write{{tags:[{QUOTE}a", f"call:write{{where:{QUOTE}pc:a/", f"call:write{{more:{{{QUOTE}a"):
        mask = masks.allowed(g, feed(g, g.begin(), text.encode()))
        assert [m for m in SPECIAL if allowed(mask, of[m.encode()])] == [QUOTE], text
    mask = masks.allowed(g, feed(g, g.begin(), f"call:write{{where:{QUOTE}pc:a".encode()))
    assert not any(allowed(mask, of[m.encode()]) for m in SPECIAL)  # the pattern wants its "/" first


def test_a_choice_the_notation_cannot_write_makes_no_grammar():
    for value in (f"a{QUOTE}b", {"a,b": 1}, {"": 1}):
        with pytest.raises(ValueError, match="cannot be written"):
            BracedGrammar([tool("f", {"x": {"enum": [value]}})])


def test_a_pattern_not_read_here_is_said():
    assert BracedGrammar([tool("f", {"x": {"type": "string", "pattern": "(?=x)"}})]).loose == ("f.x",)


ENDINGS = [e.encode() for e in (QUOTE, "{in}" + QUOTE, "/" + QUOTE, "x/" + QUOTE, ":x/" + QUOTE, "}", "]", ",", ":1", "1")]


def walked(masks, g, rng, most):
    """A call written by choosing at random among what is allowed; once it is long, by the first of ``ENDINGS`` that
    fits, else by the shortest token that does."""
    state, written = g.begin(), b""
    while not ended(state):
        ending = next((e for e in ENDINGS if feed(g, state, e) is not None), None) if len(written) >= most else None
        if ending is None:
            mask = masks.allowed(g, state)
            drawn = (rng.randrange(len(masks.tokens)) for _ in range(2000))
            chosen = next((t for t in drawn if allowed(mask, t)), None) if len(written) < most else None
            if chosen is None:
                fits = [i * 8 + b for i, byte in enumerate(mask) if byte for b in range(8) if byte >> b & 1]
                assert fits, (state, written)
                chosen = rng.choice(fits) if len(written) < most else min(fits, key=lambda t: len(masks.tokens[t]))
            ending = masks.tokens[chosen]
        state = feed(g, state, ending)
        written += ending
        assert len(written) < 50 * most, written[-200:]
    return written


def reads_back(written):
    (call,) = BracedCalls().read(OPEN + written.decode("utf-8", "replace"), TOOLS)
    name = call["function"]["name"]
    arguments, parameters = json.loads(call["function"]["arguments"]), next(t["function"] for t in TOOLS if t["function"]["name"] == name).get("parameters", {})
    assert set(parameters.get("required", ())) <= set(arguments) <= set(parameters.get("properties", {}))
    kinds = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict}
    for key, value in arguments.items():
        schema = parameters["properties"][key]
        if "enum" in schema:
            assert value in schema["enum"]
        elif isinstance(schema.get("type"), str) and not (value is None and schema.get("nullable")):
            assert isinstance(value, kinds[schema["type"]]), (key, value)


def test_whatever_is_chosen_among_what_is_allowed_reads_back():
    _, _, masks = table()
    g, rng = BracedGrammar(TOOLS), random.Random(7)
    for _ in range(300):
        reads_back(walked(masks, g, rng, 60))


FOLDERS = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--gemma-4-31B-it/snapshots/*/"))


@pytest.fixture(scope="module")
def codec():
    if not FOLDERS or not os.path.exists(os.path.join(FOLDERS[0], "tokenizer.json")):
        pytest.skip("Gemma 4's tokenizer is not on this machine")
    pytest.importorskip("transformers")
    from fjotur.engines.chat import ChatCodec

    return ChatCodec(FOLDERS[0])


def test_a_call_the_models_own_template_writes_is_within_the_grammar_token_by_token(codec):
    spelled, special = codec.spelled()
    masks = Masks(spelled, special, len(spelled))
    g = BracedGrammar(TOOLS)
    for name, arguments in WHOLE.values():
        messages = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {"name": name, "arguments": arguments}}]}]
        tokens = list(codec._render(messages, None, TOOLS))
        if any(not k.isidentifier() for v in arguments.values() if isinstance(v, dict) for k in v):
            continue  # (the template writes every key bare, one with a blank or a colon in it too)
        state = g.begin()
        for token in tokens[tokens.index(spelled.index(OPEN.encode())) + 1:]:
            assert allowed(masks.allowed(g, state), token), (spelled[token], state)
            state = feed(g, state, spelled[token])
            if ended(state):
                break
        assert ended(state), name


def test_whatever_is_chosen_from_the_real_vocabulary_reads_back(codec):
    spelled, special = codec.spelled()
    masks = Masks(spelled, special, len(spelled))
    g, rng = BracedGrammar(TOOLS), random.Random(11)
    for _ in range(int(os.environ.get("FJOTUR_WALKS", "5"))):
        written = walked(masks, g, rng, 200)
        reads_back(written)
