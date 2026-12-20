import json
import random

from fjotur.call_grammar import FunctionGrammar, Masks, Text, ended, feed
from fjotur.tool_calls import FunctionTags

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "parameters": {
        "type": "object", "required": ["path"],
        "properties": {"path": {"type": "string"}, "start": {"type": "integer"}, "lines": {"type": "integer"}}}}},
    {"type": "function", "function": {"name": "read", "parameters": {
        "type": "object", "properties": {"mode": {"type": "string", "enum": ["fast", "slow"]}, "ratio": {"type": "number"},
                                         "all": {"type": "boolean"}, "tags": {"type": "array"}}}}},
    {"type": "function", "function": {"name": "now"}},
]

SPECIAL = ["<tool_call>", "</tool_call>", "<|im_end|>"]
WORDS = ["\n<function=", "read_file", "read", ">\n", "<parameter=", "path", "</parameter>", "\n</parameter>\n", "</function>",
         "\n</", "src/a.py", " world", "12", "-3", "true", "</", "function", "parameter", "{\"a\": [1, \"]\"]}", "\n\n"]


def table():
    tokens = [bytes((b,)) for b in range(256)] + [w.encode() for w in WORDS] + [s.encode() for s in SPECIAL] + [None]
    special = frozenset(range(256 + len(WORDS), 256 + len(WORDS) + len(SPECIAL)))
    return tokens, special, Masks(tokens, special, len(tokens) + 5)


def ids(tokens):
    return {t: i for i, t in enumerate(tokens) if t is not None}


def allowed(mask, t):
    return bool(mask[t >> 3] >> (t & 7) & 1)


def write(grammar, masks, tokens, pieces):
    """Writes the pieces token by token (a piece that is a token of its own as that token, else byte by byte),
    each checked against the mask of the state it is written in; the state after."""
    by = ids(tokens)
    state = grammar.begin()
    for piece in pieces:
        chosen = [by[piece.encode()]] if piece.encode() in by else [by[bytes((b,))] for b in piece.encode()]
        for t in chosen:
            mask = masks.allowed(grammar, state)
            assert allowed(mask, t), (piece, tokens[t], state)
            state = feed(grammar, state, tokens[t])
            assert state is not None
    return state


def test_a_call_written_within_the_grammar_reads_back_with_its_values_typed():
    tokens, special, masks = table()
    g = FunctionGrammar(TOOLS)
    pieces = ["\n<function=", "read_file", ">\n", "<parameter=", "start", ">\n", "-3", "\n", "</parameter>\n",
              "<parameter=", "path", ">\n", "src/a.py", "\n</parameter>\n", "</function>\n", "</tool_call>"]
    state = write(g, masks, tokens, pieces)
    assert ended(state)
    text = "<tool_call>" + "".join(pieces)
    calls = FunctionTags().read(text, TOOLS)
    assert [c["function"]["name"] for c in calls] == ["read_file"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"start": -3, "path": "src/a.py"}


def test_names_parameters_and_their_order_are_held_to_the_request():
    tokens, special, masks = table()
    g = FunctionGrammar(TOOLS)
    by = ids(tokens)
    s = feed(g, g.begin(), b"\n<function=")
    assert feed(g, s, b"write>") is None  # no such function
    assert feed(g, s, b"read>\n") is not None and feed(g, s, b"read_file>\n") is not None
    s = feed(g, s, b"read_file>\n")
    assert feed(g, s, b"</function>") is None  # path is required
    assert feed(g, s, b"<parameter=size>") is None  # not in the schema
    s = feed(g, s, b"<parameter=lines>\n7\n</parameter>\n")
    assert feed(g, s, b"<parameter=lines>") is None  # once only
    assert feed(g, s, b"<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>") is not None
    tool_call_close = by[b"</tool_call>"]
    assert not allowed(masks.allowed(g, s), tool_call_close)


def test_each_type_takes_only_its_values():
    g = FunctionGrammar(TOOLS)
    lines = feed(g, g.begin(), b"\n<function=read_file>\n<parameter=lines>\n")
    for good in (b"0\n", b"-12\n", b"7\n"):
        assert feed(g, lines, good + b"</parameter>\n") is not None, good
    for bad in (b"01", b"1.5", b"1e3", b"x", b"-", b"\n"):
        assert feed(g, lines, bad + b"\n</parameter>\n") is None, bad
    read = feed(g, g.begin(), b"\n<function=read>\n")
    assert feed(g, read, b"<parameter=ratio>\n-0.25e+3\n</parameter>\n") is not None
    assert feed(g, read, b"<parameter=ratio>\n.5\n") is None
    assert feed(g, read, b"<parameter=all>\ntrue\n</parameter>\n") is not None
    assert feed(g, read, b"<parameter=all>\nyes") is None
    assert feed(g, read, b"<parameter=mode>\nslow\n</parameter>\n") is not None
    assert feed(g, read, b"<parameter=mode>\nmedium") is None
    assert feed(g, read, b'<parameter=tags>\n["a]", {"b": []}]\n</parameter>\n') is not None
    assert feed(g, read, b"<parameter=tags>\n[}") is None
    assert feed(g, read, b"<parameter=tags>\n7") is None
    done = feed(g, read, b'<parameter=tags>\n["x"]\n</parameter>\n</function>\n</tool_call>')
    calls = FunctionTags().read('<tool_call>\n<function=read>\n<parameter=tags>\n["x"]\n</parameter>\n</function>\n</tool_call>', TOOLS)
    assert ended(done) and json.loads(calls[0]["function"]["arguments"]) == {"tags": ["x"]}


def test_a_string_value_cannot_hold_what_the_reader_would_take_for_its_end():
    tokens, special, masks = table()
    g = FunctionGrammar(TOOLS)
    path = feed(g, g.begin(), b"\n<function=read_file>\n<parameter=path>\n")
    assert feed(g, path, b"a < b </par") is not None
    assert feed(g, path, b"x</function>") is None
    assert feed(g, path, b"x</parameter>y") is None  # the value has ended: only its new line may follow
    ended_value = feed(g, path, b"x\n</parameter>\n</function>\n</tool_call>")
    assert ended(ended_value)
    by = ids(tokens)
    mask = masks.allowed(g, path)
    assert not allowed(mask, by[b"<|im_end|>"]) and not allowed(mask, by[b"<tool_call>"])  # the model's marks: never in a value
    assert allowed(mask, by[b" world"]) and allowed(mask, by[b"\n</parameter>\n"])
    assert not allowed(mask, by[b"</function>"])


def test_the_masks_are_what_trying_every_token_gives():
    tokens, special, masks = table()
    g = FunctionGrammar(TOOLS)
    text = (b"\n<function=read_file>\n<parameter=path>\na </par</x\n</parameter>\n<parameter=start>\n12\n</parameter>\n"
            b"</function>\n</tool_call>")
    rng = random.Random(3)
    state = g.begin()
    for byte in text:
        mask = masks.allowed(g, state)
        for t, spelled in enumerate(tokens):
            if spelled is None:
                assert not allowed(mask, t)
                continue
            fits = feed(g, state, spelled) is not None and (t not in special or state.phase.takes(spelled))
            assert allowed(mask, t) == fits, (state, spelled)
        for t in rng.sample(range(len(tokens), masks.size), 2):
            assert not allowed(mask, t)  # scored, but spelling nothing
        state = feed(g, state, bytes((byte,)))
    assert ended(state)


def test_where_one_token_alone_fits_it_is_said():
    tokens, special, masks = table()
    g = FunctionGrammar([{"type": "function", "function": {"name": "now"}}])
    state = feed(g, g.begin(), b"\n<function=now>\n</function>\n")
    assert masks.only(g, state) is None  # "</tool_call>" spelled as itself, or byte by byte from "<"
    single = Masks([b"\n<function=", b"now>\n", b"</function>\n", b"</tool_call>", b"x"], frozenset({3}), 8)
    s = g.begin()
    assert single.only(g, s) == 0
    assert single.only(g, feed(g, s, b"\n<function=")) == 1


def test_one_tokenizers_sets_serve_requests_with_other_tools_each_its_own():
    tokens = [bytes((b,)) for b in range(256)] + [b"path>", b"file_path>"]
    masks = Masks(tokens, frozenset(), len(tokens))
    one = FunctionGrammar([{"type": "function", "function": {"name": "read", "parameters": {"properties": {"path": {"type": "string"}}}}}])
    other = FunctionGrammar([{"type": "function", "function": {"name": "read", "parameters": {"properties": {"file_path": {"type": "string"}}}}}])
    for g, fits, not_ in ((one, 256, 257), (other, 257, 256), (one, 256, 257)):
        state = feed(g, g.begin(), b"\n<function=read>\n<parameter=")
        mask = masks.allowed(g, state)
        assert allowed(mask, fits) and not allowed(mask, not_)
    assert one.key != other.key


def test_calls_within_tell_the_thinking_apart_across_a_carry():
    from fjotur.call_grammar import CallsWithin

    class Sorter:  # token 1 opens the thinking, 2 closes it
        def __init__(self):
            self.thinking = False

        def sort(self, token):
            if token in (1, 2):
                self.thinking = token == 1
                return None
            return "thinking" if self.thinking else "answer"

    tokens = [bytes((b,)) for b in range(256)] + [b"<tool_call>"]
    masks = Masks(tokens, frozenset({256}), 257)
    within = CallsWithin(FunctionGrammar(TOOLS), masks, 256, Sorter)
    assert within.begin([1, 65, 256]) is None  # in the thinking
    assert within.begin([1, 65, 2, 66, 256]) is not None
    within.carried([1, 65, 2, 66])  # the thinking ended before the answer went on elsewhere
    assert within.begin([67, 256]) is not None
    assert within.open_after([1, 2, 256, ord("\n")]) and not within.open_after([1, 256, ord("\n")])


def test_the_masks_in_a_json_value_are_what_trying_every_token_gives():
    tokens, special, masks = table()
    g = FunctionGrammar(TOOLS)
    text = b'\n<function=read>\n<parameter=tags>\n[{"a": [1, "]\\\\\\"x"]}, "<", {}]\n</parameter>\n</function>\n</tool_call>'
    state = g.begin()
    for byte in text:
        mask = masks.allowed(g, state)
        for t, spelled in enumerate(tokens):
            fits = spelled is not None and feed(g, state, spelled) is not None and (t not in special or state.phase.takes(spelled))
            assert allowed(mask, t) == fits, (state, spelled)
        state = feed(g, state, bytes((byte,)))
        assert state is not None, bytes((byte,))
    assert ended(state)


PLAN = [{"type": "function", "function": {"name": "hand_in_plan", "parameters": {
    "type": "object", "required": ["command", "outputs"], "properties": {
        "command": {"type": "string", "pattern": r"\{input\}.*\{output\}|\{output\}.*\{input\}"},
        "outputs": {"type": "string", "pattern": r"^(mini|pc|macbook):[^ ]+/$"},
        "note": {"type": "string", "pattern": r"(?=x)"},
        "empty": {"type": "string", "pattern": r"^$"}}}}}]
PLAN_WORDS = ["{input}", "{output}", "mini", ":scores/", "/\n</parameter>\n", "python s.py ", "</parameter>", "\xc3"]


def plan_table():
    words = WORDS + PLAN_WORDS
    tokens = [bytes((b,)) for b in range(256)] + [w.encode("latin-1") if w == "\xc3" else w.encode() for w in words] + \
        [s.encode() for s in SPECIAL] + [None]
    special = frozenset(range(256 + len(words), 256 + len(words) + len(SPECIAL)))
    return tokens, special, Masks(tokens, special, len(tokens) + 5)


def test_a_string_with_a_pattern_is_written_within_it_and_reads_back_as_written():
    tokens, special, masks = plan_table()
    g = FunctionGrammar(PLAN)
    pieces = ["\n<function=", "hand_in_plan", ">\n", "<parameter=", "command", ">\n", "python s.py ", "{input}", " > ",
              "{output}", "\n", "</parameter>\n", "<parameter=", "outputs", ">\n", "mini", ":scores/", "\n</parameter>\n",
              "<parameter=", "empty", ">\n", "\n", "</parameter>\n", "</function>\n", "</tool_call>"]
    state = write(g, masks, tokens, pieces)
    assert ended(state)
    calls = FunctionTags().read("<tool_call>" + "".join(pieces), PLAN)
    assert json.loads(calls[0]["function"]["arguments"]) == {
        "command": "python s.py {input} > {output}", "outputs": "mini:scores/", "empty": ""}


def test_a_pattern_keeps_out_what_does_not_match_it_and_the_format_s_closing_marks():
    tokens, special, masks = plan_table()
    g = FunctionGrammar(PLAN)
    command = feed(g, g.begin(), b"\n<function=hand_in_plan>\n<parameter=command>\n")
    assert feed(g, command, b"python s.py {input}\n") is None  # no {output}: it cannot end yet
    assert feed(g, command, b"{input} {output}\n</parameter>\n") is not None
    assert feed(g, command, b"{input} </parameter> {output}") is None
    assert feed(g, command, b"{input} </function> {output}") is None
    outputs = feed(g, g.begin(), b"\n<function=hand_in_plan>\n<parameter=outputs>\n")
    assert feed(g, outputs, b"disk:") is None and feed(g, outputs, b"mini:a b") is None
    by = ids(tokens)
    mask = masks.allowed(g, feed(g, outputs, b"mini:scores"))
    assert allowed(mask, by[b"/\n</parameter>\n"])  # a token that ends the value and goes on past it
    assert not allowed(mask, by[b"\n</parameter>\n"])  # the value does not end with "/" yet


def test_a_character_cut_across_tokens_is_written_within_a_pattern():
    tokens, special, masks = plan_table()
    g = FunctionGrammar([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "w": {"type": "string", "pattern": "^é+$"}}}}}])
    value = feed(g, g.begin(), b"\n<function=f>\n<parameter=w>\n")
    by = ids(tokens)
    assert allowed(masks.allowed(g, value), by[b"\xc3"])
    half = feed(g, value, b"\xc3")
    mask = masks.allowed(g, half)
    assert allowed(mask, by[b"\xa9"]) and not allowed(mask, by[b"e"]) and not allowed(mask, by[b"\n"])


def test_the_masks_in_a_patterned_value_are_what_trying_every_token_gives_and_never_empty():
    tokens, special, masks = plan_table()
    g = FunctionGrammar(PLAN)
    text = (b"\n<function=hand_in_plan>\n<parameter=command>\na {output} b </par {input}\n</parameter>\n"
            b"<parameter=outputs>\npc:x/y/\n</parameter>\n</function>\n</tool_call>")
    state = g.begin()
    for byte in text:
        mask = masks.allowed(g, state)
        assert any(mask)
        for t, spelled in enumerate(tokens):
            if spelled is None:
                continue
            fits = feed(g, state, spelled) is not None and (t not in special or state.phase.takes(spelled))
            assert allowed(mask, t) == fits, (state, spelled)
        state = feed(g, state, bytes((byte,)))
    assert ended(state)


def test_a_pattern_not_read_here_is_written_as_any_string_and_said():
    g = FunctionGrammar(PLAN)
    assert g.loose == ("hand_in_plan.note",)
    note = feed(g, g.begin(), b"\n<function=hand_in_plan>\n<parameter=note>\n")
    assert isinstance(note.phase, Text)


def test_a_required_call_is_opened_where_the_answer_begins_until_one_is_begun():
    from fjotur.call_grammar import CallsWithin
    from fjotur.thinking import ThinkTags
    tokens, special, masks = table()
    by = ids(tokens)
    opening, think, unthink, end = by[b"<tool_call>"], 5, 6, by[b"<|im_end|>"]
    tags = ThinkTags(think, unthink, lambda t: False)
    thinking_prompt, plain_prompt = [1, think], [1, 2]
    g = FunctionGrammar(TOOLS)

    def calls(prompt, must=True, reserve=0):
        return CallsWithin(g, masks, opening, lambda: tags.sorting(prompt), must=must, thinks=tags.thinks(prompt),
                           closes=frozenset({unthink}), reserve=reserve)

    plain = calls(plain_prompt)
    assert plain.forced([], 50) == [opening] and plain.forced([], 50) == [opening]  # a job started again: again
    assert plain.begin([opening]) is not None and plain.forced([], 50) is None and not plain.pending
    thinking = calls(thinking_prompt)
    assert thinking.forced([], 50) is None and thinking.checks == {unthink}
    assert thinking.forced([7, 8], 50) is None  # still thinking, with room
    assert thinking.forced([7, unthink], 50) == [opening] and thinking.pending
    assert thinking.begin([7, unthink, opening]) is not None and thinking.checks == frozenset()


def test_a_required_call_takes_the_place_of_an_end_or_of_an_opening_in_the_thinking_and_is_given_room():
    from fjotur.call_grammar import CallsWithin
    from fjotur.thinking import ThinkTags
    tokens, special, masks = table()
    by = ids(tokens)
    opening, think, unthink, end = by[b"<tool_call>"], 5, 6, by[b"<|im_end|>"]
    tags = ThinkTags(think, unthink, lambda t: False)
    g = FunctionGrammar(TOOLS)

    def calls(must=True, reserve=10):
        return CallsWithin(g, masks, opening, lambda: tags.sorting([1, think]), must=must, thinks=True,
                           closes=frozenset({unthink}), reserve=reserve)

    required = calls()
    assert required.instead([7, 8], end) == [unthink, opening]  # it would end while thinking: the thinking is closed
    assert required.instead([7, 8], opening) == [unthink, opening]  # it opens a call while thinking: the same
    assert required.instead([7, unthink, 9], opening) is None  # opened in the answer: its own
    assert required.instead([7, unthink, 9], end) == [opening]  # it would end its answer without a call
    assert required.forced([7, 8], 11) is None and required.forced([7, 8], 10) == [unthink, opening]  # room kept
    assert calls(must=False).instead([7, 8], end) is None and calls(must=False).reserve == 0
    began = calls()
    began.begin([7, unthink, opening])
    assert began.instead([7, unthink, opening, 9], end) is None  # one was begun: the model ends as it likes
