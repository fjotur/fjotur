"""Calls to tools written within their grammar, from the entry down to a device that chooses within a set."""

import json

import pytest

from fake_engine import Choosing, FakeEngine, choice

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Slot
from fjotur.dispatch import HelpTheWaiting
from fjotur.entry import Calls, Entry, Model, Refused
from fjotur.jobs import JobQueue
from fjotur.thinking import ThinkTags
from fjotur.tool_calls import FunctionTags

WHOLE = ChunkRef("m")
PROMPT = "set it"
TOOLS = [{"type": "function", "function": {"name": "set", "parameters": {
    "type": "object", "required": ["mode"], "properties": {"mode": {"type": "string", "enum": ["fast", "slow"]}}}}}]


class Spelled:
    """A tokenizer whose only spelled tokens are the pieces of one call (each a token of its own), the call's marks
    special; the fake model's first token is the opening one."""

    WORDS = ["\n<function=", "set>\n", "<parameter=", "mode>\n", "fast\n", "slow\n", "</parameter>\n", "</function>\n"]

    def __init__(self):
        first = choice([ord(c) for c in PROMPT])
        ids = [i for i in range(500, 1000) if i != first]
        self.spellings = {first: b"<tool_call>", **{i: w.encode() for i, w in zip(ids, self.WORDS)}}
        close, end = ids[len(self.WORDS)], ids[len(self.WORDS) + 1]
        self.spellings[close], self.spellings[end] = b"</tool_call>", b"<|im_end|>"
        self.special = frozenset({first, close, end})
        self.end_tokens = frozenset({end})
        self.calls = FunctionTags()

    def encode(self, prompt, tools=None):
        return [ord(c) for c in prompt]

    def decode(self, tokens):
        return b"".join(self.spellings.get(t, b"") for t in tokens).decode()

    def spelled(self):
        return [self.spellings.get(i) for i in range(1000)], self.special


def an_entry(engine, **options):
    agent = DeviceAgent("m", engine, 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    ids = iter(f"job-{n}" for n in range(1000))
    return Entry({"m": Model(JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1), Spelled(), 2048)}, lambda: next(ids), lambda: 0.0,
                 **options)


def ask(entry, n):
    return list(entry.submit("m", PROMPT, kind="interactive", equivalence="distribution", max_tokens=n, tools=TOOLS))


def test_a_call_is_written_within_its_grammar_and_comes_back_as_a_call():
    entry = an_entry(Choosing())
    pieces = ask(entry, 9)  # the opening, eight pieces of the call, its close
    calls = [p for p in pieces if isinstance(p, Calls)]
    assert len(calls) == 1 and [p for p in pieces if isinstance(p, str) and p] == []
    call = calls[0].calls[0]["function"]
    assert call["name"] == "set" and json.loads(call["arguments"])["mode"] in ("fast", "slow")
    record = entry.records[-1]
    assert record.calls == "within" and record.chosen_under == 1  # every other piece was the only one allowed


def test_a_call_cut_by_the_limit_is_given_neither_as_a_call_nor_as_text():
    entry = an_entry(Choosing())
    assert [p for p in ask(entry, 5) if isinstance(p, Calls) or (isinstance(p, str) and p)] == []
    assert entry.records[-1].calls == "within"


def test_where_the_device_does_not_choose_within_a_set_the_calls_are_read_once_written_and_the_record_says_so():
    entry = an_entry(FakeEngine())
    ask(entry, 3)
    assert entry.records[-1].calls == "read after" and entry.records[-1].chosen_under == 0


def test_what_the_model_writes_after_its_calls_is_text_and_a_call_cut_after_them_is_not_given():
    from fjotur.entry import CallsAt

    class Reply:
        def __init__(self, pieces, limit):
            self.pieces, self.hit_the_limit = iter(pieces), limit

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.pieces)

    call = "<tool_call>\n<function=set>\n<parameter=mode>\nfast\n</parameter>\n</function>\n</tool_call>"
    after = list(CallsAt(Reply(["Sure. ", call, "\nDone."], False), FunctionTags(), TOOLS, kept=True))
    assert after[0] == "Sure. " and isinstance(after[1], Calls) and after[2:] == ["Done."]
    cut = list(CallsAt(Reply([call, "\n<tool_call>\n<function=se"], True), FunctionTags(), TOOLS, kept=True))
    assert len(cut) == 1 and isinstance(cut[0], Calls)
    assert list(CallsAt(Reply(["<tool_call>\n<function=se"], True), FunctionTags(), TOOLS, kept=True)) == []
    # One more closing mark after a complete call is the model's own writing too, whether or not it was cut there.
    for limit in (True, False):
        stray = list(CallsAt(Reply([call, "</tool_call>mode>"], limit), FunctionTags(), TOOLS, kept=True))
        assert [c["function"] for c in stray[0].calls] == [c["function"] for c in cut[0].calls] and stray[1:] == ["</tool_call>mode>"]
    assert list(CallsAt(Reply(["<tool_call>\n<function=se"], False), FunctionTags(), TOOLS)) == ["<tool_call>\n<function=se"]


def test_calls_may_be_read_once_written_where_they_could_be_kept_to_their_grammar():
    entry = an_entry(Choosing(), calls_within=False)
    ask(entry, 9)
    assert entry.records[-1].calls == "read after" and entry.records[-1].chosen_under == 0


def test_whoever_asks_is_told_of_each_record_as_it_ends_and_the_front_says_a_call_in_a_line():
    from fjotur.front import calls_said

    told = []
    entry = an_entry(Choosing(), on_record=told.append)
    ask(entry, 9)
    assert told == entry.records
    line = calls_said(told[-1])
    assert line.startswith("CALLS m job-") and "within" in line and "1 chosen under the grammar" in line


def test_a_front_that_runs_long_keeps_only_the_latest_records(monkeypatch):
    import fjotur.entry

    monkeypatch.setattr(fjotur.entry, "KEPT_RECORDS", 2)
    entry = an_entry(Choosing())
    for _ in range(5):
        ask(entry, 3)
    assert 2 <= len(entry.records) <= 4 and entry.records[-1].job == "job-4"


def test_the_record_says_which_parameters_have_a_pattern_not_held_to():
    entry = an_entry(Choosing())
    loose = [{"type": "function", "function": {"name": "set", "parameters": {
        "type": "object", "required": ["mode"], "properties": {"mode": {"type": "string", "enum": ["fast", "slow"]},
                                                               "why": {"type": "string", "pattern": r"(?<=a)b"}}}}}]
    list(entry.submit("m", PROMPT, kind="interactive", equivalence="distribution", max_tokens=3, tools=loose))
    assert entry.records[-1].calls == "within (pattern not held: set.why)"


class TwoTools(Spelled):
    """Spells the calls of two functions, ``set`` and ``get``, each with a ``mode``; the model's own first token is
    no longer the opening, so by itself it does not call; its thinking is opened by the prompt where the prompt
    ends with "?" (``format``: its tags, ids 990 and 991)."""

    WORDS = [*Spelled.WORDS, "get>\n"]
    OPENING = 997

    def __init__(self):
        super().__init__()
        first = next(t for t, s in self.spellings.items() if s == b"<tool_call>")
        self.spellings[self.OPENING] = self.spellings.pop(first)  # the model's own first token spells nothing now
        self.special = (self.special - {first}) | {self.OPENING}
        self.format = ThinkTags(990, 991, lambda t: False)

    def encode(self, prompt, tools=None):
        return [ord(c) for c in prompt.rstrip("?")] + ([990] if prompt.endswith("?") else [])

    def sorting(self, prompt):
        return self.format.sorting(prompt)


BOTH = [*TOOLS, {"type": "function", "function": {"name": "get", "parameters": {
    "type": "object", "required": ["mode"], "properties": {"mode": {"type": "string", "enum": ["fast", "slow"]}}}}}]


def two_tools_entry(**options):
    agent = DeviceAgent("m", Choosing(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    ids = iter(f"job-{n}" for n in range(1000))
    return Entry({"m": Model(JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1), TwoTools(), 2048)}, lambda: next(ids),
                 lambda: 0.0, **options)


def called(entry, prompt="set it", **asked):
    pieces = list(entry.submit("m", prompt, kind="interactive", equivalence="distribution", max_tokens=12, tools=BOTH,
                               **asked))
    return [c["function"]["name"] for p in pieces if isinstance(p, Calls) for c in p.calls]


def test_a_required_call_is_written_where_the_model_would_not_call_and_a_named_one_is_that_function():
    entry = two_tools_entry()
    assert called(entry) == []  # by itself the model does not call
    assert called(entry, tool_choice="required") in (["set"], ["get"])
    assert entry.records[-1].calls == "within, a call required"
    for name in ("set", "get"):
        assert called(entry, tool_choice={"type": "function", "function": {"name": name}}) == [name]
        assert entry.records[-1].calls == f"within, {name} required"


def test_a_required_call_waits_for_the_thinking_and_where_it_does_not_close_is_given_room_before_the_limit():
    entry = two_tools_entry()
    reply = entry.submit("m", "set it?", kind="interactive", equivalence="distribution", max_tokens=40, tools=BOTH,
                         tool_choice="required")
    pieces = list(reply)
    # The thinking, opened by the prompt, never closes by itself here: with half of the forty left, it is closed for
    # the model and the call written in the room kept for it.
    assert [c["function"]["name"] for p in pieces if isinstance(p, Calls) for c in p.calls] in (["set"], ["get"])
    assert reply.thought_tokens == 20
    assert "<tool_call>" not in "".join(p if isinstance(p, str) else getattr(p, "text", "") for p in pieces)  # none in the thinking


def test_a_required_call_is_refused_where_it_cannot_be_written():
    entry = two_tools_entry()
    with pytest.raises(Refused, match="not among the tools"):
        called(entry, tool_choice={"type": "function", "function": {"name": "put"}})
    with pytest.raises(Refused, match="a call cannot be required here"):
        called(two_tools_entry(calls_within=False), tool_choice="required")


class SpelledAsGemma(Spelled):
    """The same with Gemma 4's call, its strings' marks special too."""

    WORDS = ["call:", "set{", "mode:", "fast", "slow", "}"]

    def __init__(self):
        from fjotur.tool_calls import BracedCalls

        super().__init__()
        opens, close = (next(t for t, s in self.spellings.items() if s == mark) for mark in (b"<tool_call>", b"</tool_call>"))
        quote = next(i for i in range(500, 1000) if i not in self.spellings)
        self.spellings.update({opens: b"<|tool_call>", close: b"<tool_call|>", quote: b'<|"|>'})
        self.special = self.special | {quote}
        self.calls = BracedCalls()


@pytest.mark.parametrize("choice_of_tool", ["auto", "required"])
def test_gemmas_call_is_written_within_its_grammar_and_comes_back_as_a_call(choice_of_tool):
    agent = DeviceAgent("m", Choosing(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    entry = Entry({"m": Model(JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1), SpelledAsGemma(), 2048)}, lambda: "job-0", lambda: 0.0)
    pieces = list(entry.submit("m", PROMPT, kind="interactive", equivalence="distribution", max_tokens=9, tools=TOOLS, tool_choice=choice_of_tool))
    (calls,) = [p for p in pieces if isinstance(p, Calls)]
    call = calls.calls[0]["function"]
    assert call["name"] == "set" and json.loads(call["arguments"])["mode"] in ("fast", "slow")
    assert entry.records[-1].calls.startswith("within") and entry.records[-1].chosen_under == 1


class SpelledAsMuse(Spelled):
    """The same with Muse Glimmer's messages: the model's own first token is said in a message's head, so by itself it
    never calls; a call is a message to the tool."""

    WORDS = ["assistant to=", "set", '<atem:function_calls>\n<atem:invoke name="', '">\n', '<atem:parameter name="', "mode", '">', "fast", "slow",
             "</atem:parameter>", "\n", "</atem:invoke>\n</atem:function_calls>"]

    def __init__(self):
        from fjotur.thinking import Addressed
        from fjotur.tool_calls import AddressedCalls

        super().__init__()
        first = next(t for t, s in self.spellings.items() if s == b"<tool_call>")
        close = next(t for t, s in self.spellings.items() if s == b"</tool_call>")
        for t in (first, close):
            del self.spellings[t]
        marks = dict(zip(("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"), (996, 997, 998, 999)))
        self.spellings.update({t: mark.encode() for mark, t in marks.items()})
        self.special = (self.special - {first, close}) | frozenset(marks.values())
        self.format, self.calls = Addressed(marks, self.decode), AddressedCalls()

    def sorting(self, prompt):
        return self.format.sorting(prompt)


def test_a_required_call_of_muses_is_a_message_to_the_tool():
    agent = DeviceAgent("m", Choosing(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    entry = Entry({"m": Model(JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1), SpelledAsMuse(), 2048)}, lambda: "job-0", lambda: 0.0)
    pieces = list(entry.submit("m", PROMPT, kind="interactive", equivalence="distribution", max_tokens=60, tools=TOOLS, tool_choice="required"))
    (calls,) = [p for p in pieces if isinstance(p, Calls)]
    call = calls.calls[0]["function"]
    assert call["name"] == "set" and json.loads(call["arguments"])["mode"] in ("fast", "slow")
    assert entry.records[-1].calls == "within, a call required" and not "".join(p for p in pieces if isinstance(p, str)).strip()
