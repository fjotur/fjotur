"""A thinking ended for the model once it has run to the length its request gave it."""

import json
from fractions import Fraction

import pytest

from fake_engine import Choosing, FakeEngine, choice

from fjotur.agent import DeviceAgent
from fjotur.call_grammar import CallsWithin
from fjotur.contract import ChunkRef, Part, Slot
from fjotur.coordinate import generate
from fjotur.dispatch import HelpTheWaiting
from fjotur.entry import NO_LIMIT, Calls, Entry, Model, Refused, Thought
from fjotur.jobs import JobQueue
from fjotur.thinking import ThinkTags
from fjotur.thinking_limit import CLOSING, ThinkingWithin
from fjotur.tool_answers import LEAST, MEASURED, Lengths
from fjotur.tool_calls import FunctionTags

WHOLE = ChunkRef("m")
FRONT, BACK = ChunkRef("m", Part(0, 2, True, False)), ChunkRef("m", Part(2, None, False, True))
OPEN, CLOSE = 5001, 5002  # the fake model writes tokens under 1000: it closes its thinking only where ``closes`` is one
PROMPT = [7, 8, OPEN]
SAID = [6000 + n for n in range(len(CLOSING.split()))]
TOOLS = [{"type": "function", "function": {"name": "set", "parameters": {
    "type": "object", "required": ["mode"], "properties": {"mode": {"type": "string", "enum": ["fast", "slow"]}}}}}]


def written_after(history, n):
    """What the fake model writes by itself."""
    history, out = list(history), []
    for _ in range(n):
        out.append(choice(history))
        history.append(out[-1])
    return out


class Thinks:
    end_tokens = frozenset({9999})
    thinking = "optional"

    def __init__(self, closes=CLOSE):
        self.format = ThinkTags(OPEN, closes, lambda token: False)

    def encode(self, prompt, thinking=None, tools=None):
        return PROMPT if thinking is not False else [*PROMPT, self.format.closes]

    def plain(self, text):
        return SAID if text == CLOSING else pytest.fail(text)

    def decode(self, tokens):
        return "".join(f"{t} " for t in tokens)

    def sorting(self, prompt):
        return self.format.sorting(prompt)


class CallsToo(Thinks):
    """Its one call's pieces are tokens of their own."""

    WORDS = ["<tool_call>", "\n<function=", "set>\n", "<parameter=", "mode>\n", "fast\n", "slow\n", "</parameter>\n",
             "</function>\n", "</tool_call>"]

    def __init__(self):
        super().__init__()
        self.spellings = dict(zip(range(100, 200), (w.encode() for w in self.WORDS)))
        self.calls = FunctionTags()

    def decode(self, tokens):
        return b"".join(self.spellings.get(t, b"") for t in tokens).decode()

    def spelled(self):
        return [self.spellings.get(i) for i in range(1000)], frozenset({100, 109})


def an_entry(codec, engine=None, **more):
    agent = DeviceAgent("m", engine or FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    ids = iter(f"job-{n}" for n in range(1000))
    return Entry({"m": Model(JobQueue(HelpTheWaiting(), [(agent, WHOLE)], 1), codec, 2048)}, lambda: next(ids), lambda: 0.0, **more)


def ask(entry, n, **more):
    reply = entry.submit("m", "?", kind="interactive", equivalence="distribution", max_tokens=n, **more)
    pieces = list(reply)
    thought = "".join(p.text for p in pieces if isinstance(p, Thought))
    return reply, thought, "".join(p for p in pieces if isinstance(p, str)), [p for p in pieces if isinstance(p, Calls)]


def spelled(tokens):
    return "".join(f"{t} " for t in tokens)


def test_a_thinking_that_runs_to_its_length_is_ended_and_the_model_goes_on_with_its_answer():
    entry = an_entry(Thinks())  # its device does not choose within a set of tokens, and need not
    reply, thought, answer, _ = ask(entry, 40, thinking_limit=12)
    free = written_after(PROMPT, 12)
    assert thought == spelled([*free, *SAID])  # what was written for it is given, as its thinking, and counted
    rest = 40 - 12 - len(SAID) - 1
    assert answer == spelled(written_after([*PROMPT, *free, *SAID, CLOSE], rest))
    assert reply.tokens == 40 and reply.thought_tokens == 12 + len(SAID)
    assert reply.thinking_ended_at == entry.records[-1].thinking_ended_at == 12


def test_a_thinking_held_to_nothing_is_ended_before_it_begins():
    reply, thought, answer, _ = ask(an_entry(Thinks()), 20, thinking_limit=0)
    assert thought == spelled(SAID) and answer and reply.thinking_ended_at == 0


def test_a_thinking_the_model_ends_by_itself_is_as_without_a_length():
    closes = written_after(PROMPT, 6)[-1]
    free = ask(an_entry(Thinks(closes)), 30)
    for limit in (5, 6, 12):  # five tokens and the mark: at 5 it has not been written yet
        held = ask(an_entry(Thinks(closes)), 30, thinking_limit=limit)
        assert (held[1:] == free[1:]) == (limit > 5) and (held[0].thinking_ended_at is None) == (limit > 5)


@pytest.mark.parametrize("more", [{}, {"thinking_limit": 30}, {"thinking_limit": 29 - len(SAID)}, {"thinking_limit": 5000}])
def test_with_no_length_or_one_that_leaves_no_answer_all_is_the_models_own(more):
    entry = an_entry(Thinks())
    reply, thought, answer, _ = ask(entry, 30, **more)
    assert thought == spelled(written_after(PROMPT, 30)) and answer == ""
    assert reply.thinking_ended_at is None and entry.records[-1].thinking_ended_at is None


def test_the_answers_limit_may_be_met_just_after_the_thinking_is_ended():
    reply, thought, answer, _ = ask(an_entry(Thinks()), 30, thinking_limit=28 - len(SAID))
    assert reply.tokens == 30 and len(answer.split()) == 1 and reply.thinking_ended_at == 28 - len(SAID) and reply.hit_the_limit


def test_a_length_is_nothing_to_a_model_that_does_not_think_or_is_asked_not_to():
    class Plain(Thinks):
        thinking = format = None

        def __init__(self):
            pass

        def encode(self, prompt):
            return [7, 8]

        def sorting(self, prompt):
            return None

    free, held = ask(an_entry(Plain()), 20), ask(an_entry(Plain()), 20, thinking_limit=3)
    assert free[1:] == held[1:] and held[0].thinking_ended_at is None
    free, held = ask(an_entry(Thinks()), 20, thinking=False), ask(an_entry(Thinks()), 20, thinking=False, thinking_limit=3)
    assert free[1:] == held[1:] and held[0].thinking_ended_at is None
    with pytest.raises(Refused):
        ask(an_entry(Thinks()), 20, thinking_limit=-2)


def test_a_call_that_is_required_begins_where_the_thinking_was_ended():
    entry = an_entry(CallsToo(), Choosing())
    reply, _, text, calls = ask(entry, 60, thinking_limit=12, tools=TOOLS, tool_choice="required")
    assert calls[0].calls[0]["function"]["name"] == "set" and json.loads(calls[0].calls[0]["function"]["arguments"])
    assert reply.thinking_ended_at == 12 and entry.records[-1].chosen_under == 1
    # not required, the same tools: the thinking is ended, and what comes after it is the model's own
    reply, *_ = ask(an_entry(CallsToo(), Choosing()), 60, thinking_limit=12, tools=TOOLS)
    assert reply.thinking_ended_at == 12 and reply.tokens == 60


@pytest.mark.parametrize("thinks", [True, False])
def test_what_ends_the_thinking_and_opens_a_required_call_always_fits_in_what_is_left(thinks):
    """The two are written as one: did they not fit, none of it would be, and the answer would end in its thinking."""
    tags = ThinkTags(OPEN, CLOSE, lambda token: False)
    prompt, limit, closing = PROMPT if thinks else [7, 8], 60, [*SAID, CLOSE]
    for reserve in (0, 5, 20):
        for most in range(limit):
            if not ThinkingWithin.fits(most, closing, limit):
                continue
            for wrote in range(limit):  # also far past where it is asked: gone on on another line, say
                calls = CallsWithin(None, None, 100, lambda: tags.sorting(prompt), must=True, thinks=thinks, closes=frozenset({CLOSE}), reserve=reserve)
                within = ThinkingWithin(most, closing, limit, thinks, lambda: tags.sorting(prompt), calls)
                written = [1] * wrote if thinks else [OPEN, *[1] * wrote][:wrote]
                given = within.forced(written, limit - wrote) or []
                if limit - wrote > 1:  # (with one token left there is room for no call, whoever ends the thinking)
                    assert len(given) <= limit - wrote, (reserve, most, wrote)
                if within.ended_at is not None:
                    assert given[-2:] == [CLOSE, 100]


@pytest.mark.parametrize("limit", [0, 1, 6])
def test_a_model_that_opens_its_thinking_itself_is_held_to_the_length_too(limit):
    opens = choice([7, 8])
    codec = Thinks()
    codec.format, codec.encode = ThinkTags(opens, CLOSE, lambda token: False), lambda prompt, **_: [7, 8]
    reply, thought, answer, _ = ask(an_entry(codec), 40, thinking_limit=limit)
    # Whether it thinks is known once it has written its first token: the mark, which is counted.
    assert reply.thinking_ended_at == max(limit, 1) and thought.endswith(spelled(SAID)) and answer
    codec.format = ThinkTags(OPEN, CLOSE, lambda token: False)  # and one that answers at once is left alone
    reply, thought, answer, _ = ask(an_entry(codec), 40, thinking_limit=limit)
    assert reply.thinking_ended_at is None and not thought and answer == spelled(written_after([7, 8], 40))


def test_with_tools_the_length_usual_for_the_model_holds_where_the_request_says_none():
    usual = {"m": Lengths(Fraction(1, 4), Fraction(1, 2))}
    ended = lambda n, **more: ask(an_entry(CallsToo(), tool_answers=usual), n, **more)[0].thinking_ended_at  # noqa: E731
    assert ended(LEAST, tools=TOOLS) == LEAST // 2
    assert ended(LEAST, tools=TOOLS, thinking_limit=12) == 12  # the request's own, shorter or longer
    assert ended(LEAST, tools=TOOLS, thinking_limit=LEAST - 100) == LEAST - 100
    assert ended(LEAST, tools=TOOLS, thinking_limit=NO_LIMIT) is None  # and none, where it says so
    assert ended(LEAST) is None  # a plain question
    assert ended(LEAST - 1, tools=TOOLS) is None  # too short an answer to be divided
    assert ended(LEAST, tools=TOOLS, thinking=False) is None
    assert ask(an_entry(CallsToo(), tool_answers={"another": usual["m"]}), LEAST, tools=TOOLS)[0].thinking_ended_at is None
    assert ask(an_entry(CallsToo()), LEAST, tools=TOOLS)[0].thinking_ended_at is None


def test_a_length_measured_with_one_api_is_not_usual_for_the_others():
    usual = {"m": Lengths(Fraction(1, 4), Fraction(1, 2), by=frozenset({"openai"}))}
    ended = lambda via, **more: ask(an_entry(CallsToo(), tool_answers=usual), LEAST, tools=TOOLS, via=via, **more)[0].thinking_ended_at  # noqa: E731
    assert ended("openai") == LEAST // 2 and ended("anthropic") is ended("responses") is ended("") is None
    assert ended("anthropic", thinking_limit=12) == 12  # a request's own holds whichever it came by
    for lengths in MEASURED.values():
        assert lengths.thinking(8192, "anthropic") is None  # Claude Code's: not measured


def test_the_usual_lengths_leave_an_answer_room_on_every_window():
    for lengths in MEASURED.values():
        for context in (2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144):
            answer = lengths.answer(context)
            thinking = lengths.thinking(answer, "openai")
            assert answer <= context // 2 and (thinking is None or thinking + 64 < answer)
    assert Lengths(Fraction(1, 4), None).thinking(16384, "openai") is None
    assert Lengths(Fraction(1, 8), Fraction(3, 4)).thinking(8192, "openai") == 6144


def held(limit, most=12):
    tags = ThinkTags(OPEN, CLOSE, lambda token: False)
    return ThinkingWithin(most, [*SAID, CLOSE], limit, True, lambda: tags.sorting(PROMPT))


def line(*refs):
    out = []
    for n, ref in enumerate(refs):
        agent = DeviceAgent(f"d{n}", FakeEngine(), 1000)
        agent.assign([Slot("0", 4, None, frozenset({ref}))])
        out.append((agent, ref))
    return out


@pytest.mark.parametrize("lost_after", [1, 5, 11, 12, 13, 12 + len(SAID), 13 + len(SAID), 14 + len(SAID), 30])
def test_an_answer_that_goes_on_on_another_line_has_its_thinking_ended_once(lost_after):
    whole = list(generate(line(WHOLE), "j", PROMPT, 40, within=held(40)))
    assert whole == list(generate(line(FRONT, BACK), "j", PROMPT, 40, within=held(40)))  # over two devices the same
    within, got = held(40), []
    for token in generate(line(WHOLE), "j", PROMPT, 40, within=within):
        got.append(token)
        if len(got) == lost_after:
            break
    within.carried(got)
    got += generate(line(FRONT, BACK), "j+1", [*PROMPT, *got], 40 - len(got), within=within)
    assert len(got) == 40 and got.count(CLOSE) == 1
    if not 12 < lost_after <= 12 + len(SAID):  # lost while the sentence was being given out, it is said again whole
        assert got == whole and within.ended_at == 12
    else:
        assert within.ended_at == lost_after


def test_the_request_log_says_where_a_thinking_was_ended_and_only_then(tmp_path):
    from fjotur.request_log import RequestLog

    log = RequestLog(tmp_path, lambda: 1_700_000_000.0, ["m"], print)
    about = dict(via="openai", model="m", kind="interactive", outcome="done", prompt_tokens=3, cached_tokens=0, written=40,
                 waited_s=1.0, took_s=2.0)
    log.answered(**about)
    log.answered(**about, thinking_ended_at=12)
    first, second = (json.loads(said) for file in tmp_path.iterdir() for said in file.read_text().splitlines())
    assert "thinking_ended_at" not in first and second["thinking_ended_at"] == 12
