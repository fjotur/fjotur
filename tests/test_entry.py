"""The entry, over a line of devices that need no model."""

import pytest
from fake_engine import FakeEngine, Stepped

from fjotur.agent import DeviceAgent
from fjotur.contract import ChunkRef, Slot
from fjotur.coordinate import generate
from fjotur.dispatch import HelpTheWaiting
from fjotur.entry import Entry, Model, Refused
from fjotur.jobs import JobQueue, LineLost

WHOLE = ChunkRef("m")


class Letters:
    """Every character of the prompt is a token. A token decodes to one
    letter, except that 3 is the first half of a two-token character."""

    end_tokens = frozenset()

    def encode(self, prompt):
        return [ord(c) for c in prompt]

    def decode(self, tokens):
        text, half = "", False
        for token in tokens:
            if half:
                text, half = text + "é", False
            elif token % 7 == 3:
                half = True
            else:
                text += chr(ord("a") + token % 26)
        return text + ("�" if half else "")


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 1.0
        return self.now


def device(name, engine=None):
    agent = DeviceAgent(name, engine or FakeEngine(), 1000)
    agent.assign([Slot("0", 1, None, frozenset({WHOLE}))])
    return agent


def an_entry(main_engine=None, helper=True, codec=None, context=2048):
    helpers = {"h": ([(device("h"), WHOLE)], 1)} if helper else {}
    line = JobQueue(HelpTheWaiting(), [(device("m", main_engine), WHOLE)], 1, helpers)
    ids = iter(f"job-{n}" for n in range(1000))
    return Entry({"m": Model(line, codec or Letters(), context)}, lambda: next(ids), Clock())


def what_one_device_writes(prompt, n, codec=None):
    codec = codec or Letters()
    tokens = list(generate([(device("ref"), WHOLE)], "ref", codec.encode(prompt), n, stop=codec.end_tokens))
    return tokens, codec.decode([t for t in tokens if t not in codec.end_tokens])


def ask(entry, prompt="hello", n=12, kind="interactive"):
    return entry.submit("m", prompt, kind=kind, equivalence="distribution", max_tokens=n)


def test_text_goes_in_and_the_same_text_as_one_device_comes_out_in_pieces():
    entry = an_entry()
    reply = ask(entry)
    pieces = list(reply)
    tokens, text = what_one_device_writes("hello", 12)
    assert "".join(pieces) == text and "�" not in text and "é" in text
    assert all(pieces) and len(pieces) < len(tokens)  # half a character is never shown by itself
    (record,) = entry.records
    assert (record.job, record.model, record.kind, record.equivalence) == ("job-0", "m", "interactive", "distribution")
    assert (record.prompt_tokens, record.tokens, record.outcome, record.by_helper) == (5, 12, "done", False)
    assert record.arrived < record.first_text < record.ended


def test_an_answer_ends_where_the_model_ends_it_and_the_end_token_is_not_shown():
    tokens, _ = what_one_device_writes("hello", 12)

    class Ending(Letters):
        end_tokens = frozenset({tokens[5]})

    expected_tokens, expected = what_one_device_writes("hello", 12, Ending())
    assert len(expected_tokens) < 12
    entry = an_entry(codec=Ending())
    assert "".join(ask(entry)) == expected
    assert entry.records[0].tokens == len(expected_tokens) - 1


def test_a_request_that_waits_is_answered_by_the_helper_and_the_record_says_so():
    main = Stepped()
    entry = an_entry(main)
    first, second = ask(entry, "first"), ask(entry, "second")
    assert "".join(second) == what_one_device_writes("second", 12)[1]
    main.let(12)
    assert "".join(first) == what_one_device_writes("first", 12)[1]
    by_job = {record.job: record for record in entry.records}
    assert by_job["job-1"].by_helper is True and by_job["job-0"].by_helper is False
    assert by_job["job-1"].ended < by_job["job-0"].ended  # the later request was answered first


def test_what_cannot_be_taken_is_refused_before_anything_is_started():
    entry = an_entry()
    for bad in (
        dict(model="other"),
        dict(prompt=""),
        dict(max_tokens=0),
        dict(kind="urgent"),
        dict(equivalence="exact"),
    ):
        request = dict(model="m", prompt="hi", kind="batch", equivalence="quality", max_tokens=4) | bad
        with pytest.raises(Refused):
            entry.submit(request.pop("model"), request.pop("prompt"), **request)
    with pytest.raises(NotImplementedError, match="training is not built"):
        entry.submit("m", "hi", kind="training", equivalence="quality", max_tokens=4)
    assert entry.records == []
    assert "".join(entry.submit("m", "hi", kind="batch", equivalence="quality", max_tokens=4))  # batch is served


def test_the_caller_never_names_the_job_so_two_requests_cannot_collide():
    entry = an_entry(helper=False)
    replies = [ask(entry, "same prompt") for _ in range(3)]
    assert len({reply.job for reply in replies}) == 3
    assert len({"".join(reply) for reply in replies}) == 1


def test_walking_away_and_failing_are_both_recorded():
    main = Stepped()
    entry = an_entry(main, helper=False)
    reply, waiting = ask(entry), ask(entry, "next")
    main.let(2)
    next(reply)
    reply.close()
    main.let(1 + 12)
    assert "".join(waiting) == what_one_device_writes("next", 12)[1]
    assert [record.outcome for record in entry.records] == ["abandoned", "done"]

    class Broken(FakeEngine):
        def run(self, *args, **kwargs):
            raise RuntimeError("the engine fell over")

    entry = an_entry(Broken(), helper=False)
    with pytest.raises(RuntimeError, match="fell over"):
        list(ask(entry))
    assert entry.records[0].outcome == "failed" and entry.records[0].by_helper is None


def test_a_line_that_has_lost_its_seats_refuses_at_the_entry_and_the_record_says_failed():
    class Unreachable:
        def __init__(self, agent):
            self._agent, self.name = agent, agent.name

        def __getattr__(self, name):
            return getattr(self._agent, name)

        def idle(self, *args, **kwargs):
            raise ConnectionError("no route to the device")

    main = Stepped()
    line = JobQueue(HelpTheWaiting(), [(Unreachable(device("m", main)), WHOLE)], 1)
    ids = iter(f"job-{n}" for n in range(10))
    entry = Entry({"m": Model(line, Letters(), 2048)}, lambda: next(ids), Clock())
    first, waiting = ask(entry, n=3), ask(entry, n=3)
    main.let(3)
    assert "".join(first)
    with pytest.raises(LineLost):
        list(waiting)
    with pytest.raises(LineLost):
        ask(entry)
    assert [record.outcome for record in entry.records] == ["done", "failed"]


def test_text_that_changes_after_it_was_shown_fails_instead_of_being_patched():
    class Rewrites(Letters):
        def decode(self, tokens):
            text = super().decode(tokens).replace("\ufffd", "")
            return text if len(tokens) < 4 else "X" + text[1:]  # the fourth token changes the first letter

    entry = an_entry(codec=Rewrites())
    reply = ask(entry, n=6)
    with pytest.raises(ValueError, match="no longer starts with the text already given"):
        list(reply)
    assert entry.records[0].outcome == "failed"



def test_a_prompt_that_leaves_no_room_for_an_answer_is_refused_before_any_device_is_asked():
    entry = an_entry(context=5)
    with pytest.raises(Refused, match="the prompt is 5 tokens; 'm' is served here for at most 5"):
        ask(entry, "hello")
    assert entry.records == []


def test_a_model_served_for_less_until_a_machine_opens_says_how_much_and_from_when_and_open_requests_are_counted():
    from fjotur.entry import said_at

    entry = an_entry(context=2048)
    reply = ask(entry, "hello", n=100)  # open until it is read to its end: 5 positions of prompt, up to 100 of answer
    assert entry.longest_open("m") == 105
    entry.set_context("m", 5, back=(2048, 1797465600.0))
    with pytest.raises(Refused, match="served here for at most 5, the prompt and the answer together; for up to 2048 "
                                      "again from 20.."):
        ask(entry, "hello")
    assert said_at(1797465600.0).endswith(")") and "(UTC" in said_at(1797465600.0)
    list(reply)
    assert entry.longest_open("m") == 0


def test_an_answer_that_would_not_fit_is_cut_where_the_context_ends_and_says_it_hit_its_limit():
    entry = an_entry(context=8)
    reply = ask(entry, "hello", n=12)
    text = "".join(reply)
    assert reply.hit_the_limit and entry.records[0].tokens == 3 and entry.records[0].max_tokens == 3
    assert text == what_one_device_writes("hello", 3)[1]
    fits = an_entry(context=8)
    "".join(ask(fits, "hello", n=2))
    assert fits.records[0].max_tokens == 2 and fits.records[0].tokens == 2  # an answer that fits keeps the limit it asked


class Said:
    """A reply's tokens as given, without a line of devices: each a token and whether a helper wrote it."""

    def __init__(self, tokens):
        self._tokens = iter([(token, False) for token in tokens])

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._tokens)

    def close(self):
        pass


ABOUT = {"job": "job-0", "model": "m", "kind": "interactive", "equivalence": "distribution", "prompt_tokens": 1,
         "arrived": 0.0, "max_tokens": 50}


def reply_of(tokens, thinking=False, sorting=None):
    """A reply of ``tokens`` with thinking between 100 and 101 (not the half character's token: 100 % 7 == 2), the
    prompt having opened it already if ``thinking``."""
    from fjotur.entry import Reply
    from fjotur.thinking import ThinkTags

    entry = Entry({}, lambda: "job-0", Clock())
    sorting = sorting or ThinkTags(100, 101, lambda token: token == ord(" ")).sorting([5, 100, ord(" ")] if thinking else [5])
    return entry, Reply(entry, Said(tokens), Letters(), dict(ABOUT), sorting=sorting)


def test_thinking_comes_apart_from_the_answer_whether_the_prompt_or_the_model_opened_it():
    from fjotur.entry import Thought

    for opened_by_prompt in (True, False):
        tokens = [0, 3, 10, 1, 101, 2, 4] if opened_by_prompt else [100, 0, 3, 10, 1, 101, 2, 4]
        entry, reply = reply_of(tokens, thinking=opened_by_prompt)
        given = list(reply)
        thought = "".join(p.text for p in given if isinstance(p, Thought))
        answer = "".join(p for p in given if isinstance(p, str))
        assert thought == "aéb" and answer == "ce"  # the half character waited for its other half, inside the thinking
        assert given.index(next(p for p in given if isinstance(p, str))) > max(i for i, p in enumerate(given) if isinstance(p, Thought))
        assert reply.tokens == len(tokens) and entry.records[0].tokens == len(tokens) and entry.records[0].outcome == "done"
        assert entry.records[0].first_text is not None


def test_a_mark_in_the_middle_of_an_answer_is_text_and_a_model_without_marks_has_no_thinking():
    from fjotur.entry import Thought

    _, reply = reply_of([0, 100, 1])  # opening the thinking after the answer has begun: it is part of the answer
    assert all(isinstance(p, str) for p in reply)
    _, reply = reply_of([0, 101, 1])  # closing it when it was never open: the same
    assert all(isinstance(p, str) for p in reply)
    from fjotur.entry import Reply

    entry = Entry({}, lambda: "job-0", Clock())
    assert not any(isinstance(p, Thought) for p in Reply(entry, Said([100, 0, 101, 1]), Letters(), dict(ABOUT)))


def test_harmony_channels_give_analysis_as_thinking_and_final_as_the_answer():
    from fjotur.entry import Thought
    from fjotur.thinking import Harmony

    marks = dict(zip(Harmony.MARKS, (200, 201, 202, 203, 204)))
    names = {300: "analysis", 301: "final", 302: "assistant", 303: " json"}
    decode = lambda tokens: "".join(names[t] for t in tokens)  # noqa: E731 - only the channel names are decoded by it
    harmony = Harmony(marks, decode)
    written = [201, 300, 202, 0, 3, 10, 203,            # <|channel|>analysis<|message|> thinking <|end|>
               200, 302, 201, 301, 204, 303, 202, 2, 4]  # <|start|>assistant<|channel|>final<|constrain|> json<|message|> answer
    _, reply = reply_of(written, sorting=harmony.sorting([5]))
    given = list(reply)
    assert "".join(p.text for p in given if isinstance(p, Thought)) == "aé"
    assert "".join(p for p in given if isinstance(p, str)) == "ce"
    assert reply.tokens == len(written) and harmony.thinks([5])


def test_harmony_messages_to_a_tool_come_back_as_calls_with_the_tools_named_and_their_arguments():
    from fjotur.entry import Calls, Thought
    from fjotur.thinking import Harmony

    marks = dict(zip(Harmony.MARKS, (200, 201, 202, 203, 204)))
    words = {300: "analysis", 301: "commentary", 302: "assistant", 303: " json", 304: " to=functions.get_weather",
             305: "commentary to=functions.get_time", 0: "{", 1: "}", 2: "\"a\":1", 3: "hmm"}
    decode = lambda tokens: "".join(words.get(t, "") for t in tokens)  # noqa: E731

    class Words(Letters):
        def decode(self, tokens):
            return decode(tokens)

    harmony = Harmony(marks, decode)
    written = [201, 300, 202, 3, 203,                       # thinking on analysis
               200, 302, 304, 201, 301, 303, 202, 0, 2, 1,  # <|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>{"a":1}
               200, 302, 201, 305, 204, 303, 202, 0, 1]     # the recipient in the channel: get_time, {}
    from fjotur.entry import Reply

    entry = Entry({}, lambda: "job-0", Clock())
    given = list(Reply(entry, Said(written), Words(), dict(ABOUT), sorting=harmony.sorting([5])))
    [calls] = [p for p in given if isinstance(p, Calls)]
    assert [(c["function"]["name"], c["function"]["arguments"]) for c in calls.calls] == [("get_weather", '{"a":1}'), ("get_time", "{}")]
    assert not [p for p in given if isinstance(p, str)] and [p for p in given if isinstance(p, Thought)]


def test_a_conversation_or_a_tool_of_the_wrong_shape_is_refused_in_words_not_with_a_mistake():
    asks = dict(kind="batch", equivalence="quality", max_tokens=4)
    call = {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    turns = lambda made, answer: [{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "tool_calls": [made]},  # noqa: E731
                                  {"role": "tool", "content": "1", **answer}]
    for bad in ([], {}, 5):
        with pytest.raises(Refused, match="are text"):
            an_entry().submit("m", turns({**call, "id": bad}, {}), **asks)
        with pytest.raises(Refused, match="are text"):
            an_entry().submit("m", turns(call, {"tool_call_id": bad}), **asks)
    with pytest.raises(Refused, match="a function with its name"):
        an_entry().submit("m", turns({**call, "function": 5}, {}), **asks)
    with pytest.raises(Refused, match="list of functions"):
        an_entry().submit("m", "x", tools=[{"type": "function", "function": 5}], **asks)
    for parameters in (5, [1], {"properties": 5}, {"properties": ["a"]}):
        with pytest.raises(Refused, match="JSON schema of an object"):
            an_entry().submit("m", "x", tools=[{"type": "function", "function": {"name": "f", "parameters": parameters}}], **asks)


def test_a_line_that_says_how_long_it_is_laid_out_for_is_told_what_a_request_was_taken_for_and_a_cut_answer_hit_its_limit():
    given = {}

    class Laid:
        context = 16

        def submit(self, job, tokens, max_tokens, sampling, **options):
            given.update(options, max_tokens=max_tokens)
            answer = iter([(11, False)])
            return type("Cut", (), {"__iter__": lambda s: s, "__next__": lambda s: next(answer), "most": 1, "close": lambda s: None})()

    entry = Entry({"m": Model(Laid(), Letters(), 64)}, lambda: "job", Clock())
    reply = entry.submit("m", "abc", max_tokens=20, kind="interactive", equivalence="distribution")
    assert given["taken_for"] == 64 and given["max_tokens"] == 20  # what it was looked at against, not what stands now
    assert "".join(reply) == "l" and reply.hit_the_limit


def test_the_line_is_told_what_any_conversation_with_the_same_instructions_begins_with_where_the_codec_knows():
    class Begins(Letters):
        def encode(self, prompt):
            return [ord(c) for c in prompt]

        def begins(self, prompt, tokens):
            assert list(tokens) == self.encode(prompt)
            return 1

    for codec, told in ((Begins(), {"begins": 1}), (Letters(), {})):
        entry, given = an_entry(codec=codec), []
        line = entry._models["m"].line
        submit = line.submit
        line.submit = lambda *args, **more: given.append(more) or submit(*args, **more)
        list(entry.submit("m", "hey", kind="interactive", equivalence="distribution", max_tokens=2))
        assert {key: value for key, value in given[0].items() if key == "begins"} == told


def test_the_line_is_told_how_much_of_a_prompt_opens_its_answer_where_the_codec_knows():
    class Opens(Letters):
        thinking, asked = "optional", []

        def encode(self, prompt, thinking=None):
            return [ord(c) for c in prompt] + [7, 8]

        def opening(self, tokens, thinking=None):
            self.asked.append((list(tokens), thinking))
            return 2

    for codec, told in ((Opens(), {"opening": 2}), (Letters(), {})):
        entry, given = an_entry(codec=codec), []
        line = entry._models["m"].line
        submit = line.submit
        line.submit = lambda *args, **more: given.append(more) or submit(*args, **more)
        list(entry.submit("m", "hey", kind="interactive", equivalence="distribution", max_tokens=2, **({"thinking": False} if told else {})))
        assert {key: value for key, value in given[0].items() if key == "opening"} == told
    assert Opens.asked == [([*map(ord, "hey"), 7, 8], False)]
