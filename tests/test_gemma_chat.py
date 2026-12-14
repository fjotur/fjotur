"""Gemma 4's conversations: its thinking told from its answer, its calls read back, its tokens spelled as bytes.

The first tests take a tokenizer made here, with Gemma's marks. The last take the model's own tokenizer and chat
template where this machine has them (they are not kept with the tests), and set what is read back against what the
template writes."""

import glob
import json
import os

import pytest

from fjotur import thinking, tool_calls
from fjotur.engines.chat import TemplateWording, byte_level, spaces_marked, spelling_of
from fjotur.thinking import ANSWER, THINKING, ChannelMarks
from fjotur.tool_calls import BracedCalls

MARKS = ["<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", '<|"|>', "<|tool_response>", "<tool_response|>", "<|turn>", "<turn|>"]


def encode(text, marks=MARKS):
    """Each mark a token of its own (1000 on), "thought" one token (900) as in the model's vocabulary, every other
    character its code."""
    out, at = [], 0
    while at < len(text):
        mark = next((m for m in marks if text.startswith(m, at)), None)
        if mark:
            out.append(1000 + marks.index(mark))
            at += len(mark)
        elif text.startswith("thought", at):
            out.append(900)
            at += len("thought")
        else:
            out.append(ord(text[at]))
            at += 1
    return out


def decode(tokens, marks=MARKS):
    return "".join(marks[t - 1000] if t >= 1000 else "thought" if t == 900 else chr(t) for t in tokens)


def sorted_apart(format_, prompt, written):
    """What is written after ``prompt``, as the thinking and the answer its tokens are sorted into."""
    sorting, parts = format_.sorting(encode(prompt)), {THINKING: [], ANSWER: []}
    for token in encode(written):
        kind = sorting.sort(token)
        if kind is not None:
            parts[kind].append(token)
    return decode(parts[THINKING]), decode(parts[ANSWER])


def test_thinking_is_told_from_the_answer_however_the_prompt_ends():
    """The three ways a prompt of Gemma's template ends: thinking asked for (the model opens the channel itself),
    not asked for (a channel opened and closed already), and asked for after a tool's answer (opened by the prompt,
    its name written). The channel's name is part of the mark."""
    marks = ChannelMarks.found(encode, decode)
    asked = "<|turn>user\nHi<turn|>\n<|turn>model\n"
    assert not marks.thinks(encode(asked))
    assert sorted_apart(marks, asked, "<|channel>thought\nLet me see.\n<channel|>Hello.") == ("Let me see.\n", "Hello.")
    assert sorted_apart(marks, asked, "Hello, no thinking.") == ("", "Hello, no thinking.")
    not_asked = asked + "<|channel>thought\n<channel|>"
    assert not marks.thinks(encode(not_asked)) and sorted_apart(marks, not_asked, "Hello.") == ("", "Hello.")
    after_a_tool = asked + "<|tool_call>call:f{}<tool_call|><|tool_response>response:f{value:1}<tool_response|><|channel>thought\n"
    assert marks.thinks(encode(after_a_tool))
    assert sorted_apart(marks, after_a_tool, "It says 1.\n<channel|>One.") == ("It says 1.\n", "One.")
    assert marks.answer_after() == {encode("<channel|>")[0]}


def test_a_channels_name_cut_anywhere_is_still_a_mark_and_thinking_may_come_twice():
    marks = ChannelMarks.found(encode, decode)
    cut_in_the_name = "<|turn>model\n<|channel>thou"  # (a prompt that ends inside the name: what follows finishes it)
    assert marks.thinks(encode(cut_in_the_name)) and sorted_apart(marks, cut_in_the_name, "ght\nHm.<channel|>Yes.") == ("Hm.", "Yes.")
    twice = "<|channel>thought\nA<channel|>one<|channel>thought\nB<channel|>two"
    assert sorted_apart(marks, "<|turn>model\n", twice) == ("AB", "onetwo")
    assert sorted_apart(marks, "<|turn>model\n", "<channel|>stray close") == ("", "stray close")


def test_which_way_a_model_thinks_and_calls_is_found_from_the_marks_its_tokenizer_has():
    """Gemma's marks are not harmony's (``<|channel|>``) nor the think tags, and a tokenizer with those has not
    Gemma's: each tokenizer finds its own way and no other."""
    def found(marks, formats):
        return [type(f).__name__ for f in (kind.found(lambda text: encode(text, marks), lambda tokens: decode(tokens, marks)) for kind in formats) if f]

    harmony = ["<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|constrain|>", "<|call|>"]
    tags = ["<think>", "</think>", "<tool_call>", "</tool_call>"]
    assert found(MARKS, thinking.FORMATS) == ["ChannelMarks"] and found(MARKS, tool_calls.FORMATS) == ["BracedCalls"]
    assert found(harmony, thinking.FORMATS) == ["Harmony"] and found(harmony, tool_calls.FORMATS) == ["HarmonyCalls"]
    assert found(tags, thinking.FORMATS) == ["ThinkTags"] and found(tags, tool_calls.FORMATS) == ["ToolCallTags"]
    assert found(MARKS[:1], thinking.FORMATS) == [] and found(MARKS[2:4], tool_calls.FORMATS) == []  # (one mark without the others)


def arguments_of(call):
    return call["function"]["name"], json.loads(call["function"]["arguments"])


def test_a_call_is_read_back_with_each_value_as_it_is_written():
    """Strings stand between their marks with nothing escaped, so braces, commas, colons and quotes in one are its
    text; a number, true, false and null are written bare; objects and lists hold any of these."""
    calls = BracedCalls()
    written = ('<|tool_call>call:get_weather{city:<|"|>Taipei, "north" {x:1}]<|"|>,days:2,detail:{hourly:true,none:null,deep:{a:[]}},'
               'empty:{},ratio:-1.5e-3,tags:[<|"|>a<|"|>,1.5,false,[<|"|><|"|>]]}<tool_call|>')
    said = "I will look it up." + written
    start = calls.start(said)
    assert said[:start] == "I will look it up."
    (call,) = calls.read(said[start:])
    assert arguments_of(call) == ("get_weather", {"city": 'Taipei, "north" {x:1}]', "days": 2, "detail": {"hourly": True, "none": None, "deep": {"a": []}},
                                  "empty": {}, "ratio": -0.0015, "tags": ["a", 1.5, False, [""]]})
    assert call["type"] == "function" and call["id"].startswith("call_")
    assert arguments_of(calls.read("<|tool_call>call:now{}<tool_call|>")[0]) == ("now", {})
    assert arguments_of(calls.read('<|tool_call>call:f{<|"|>a key<|"|>:1,when:tomorrow}<tool_call|>')[0]) == ("f", {"a key": 1, "when": "tomorrow"})


def test_several_calls_and_the_mark_the_writing_stops_at_and_what_is_not_a_call():
    calls = BracedCalls()
    two = '<|tool_call>call:a{x:1}<tool_call|><|tool_call>call:b{y:<|"|>z<|"|>}<tool_call|>'
    assert [arguments_of(c) for c in calls.read(two)] == [("a", {"x": 1}), ("b", {"y": "z"})]
    assert [arguments_of(c) for c in calls.read(two + "<|tool_response>")] == [("a", {"x": 1}), ("b", {"y": "z"})]
    assert [arguments_of(c) for c in calls.read(" \n" + two.replace("<tool_call|><|tool_call>", "<tool_call|>\n<|tool_call>") + "\n")] == [("a", {"x": 1}), ("b", {"y": "z"})]
    assert calls.start("no call here") == -1 and calls.ends == ("<|tool_response>",)
    for not_calls in (two + "and then text",                                   # something besides calls after the first
                      '<|tool_call>call:a{x:<|"|>never closed}<tool_call|>',     # a string without its end
                      "<|tool_call>call:a{x:1}",                               # a call without its end
                      "<|tool_call>call:a{x:1<tool_call|>",                    # an object without its end
                      "<|tool_call>call:a{x:}<tool_call|>", "<|tool_call>call:a{:1}<tool_call|>", "<|tool_call>call:a{x:1,}<tool_call|>",
                      "<|tool_call>call:a{x:[1,}<tool_call|>", "<|tool_call>call:{x:1}<tool_call|>", "<|tool_call>a{x:1}<tool_call|>", "<|tool_call>response:get{x:1}<tool_call|>", ""):
        assert calls.read(not_calls) is None, not_calls


def test_pieces_with_a_mark_for_the_space_spell_their_bytes():
    # "▁" is the space; "<0xE6>" one byte no piece holds; a special token spells its text, whatever that looks like
    spelled, special = spaces_marked(["▁Hello", "▁▁", "\n", "日", "<0xE6>", "<0x9g>", "<|tool_call>", None, "<0x41>"], frozenset({6, 8, 99}))
    assert spelled == [b" Hello", b"  ", b"\n", "日".encode(), b"\xe6", b"<0x9g>", b"<|tool_call>", None, b"<0x41>"] and special == {6, 8}


def test_which_way_pieces_spell_bytes_is_said_by_the_tokenizers_decoder():
    gemma = {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]}
    assert spelling_of({"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}) is byte_level
    assert spelling_of(gemma) is spaces_marked
    # a sentencepiece decoder takes a text's first space off: a piece's bytes would depend on where it stands
    for neither in (None, {"type": "Metaspace", "replacement": "▁"}, {"type": "Sequence", "decoders": gemma["decoders"] + [{"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
                    {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "_"}, "content": " "}, {"type": "ByteFallback"}, {"type": "Fuse"}]}):
        assert spelling_of(neither) is None


def test_what_a_template_refuses_in_its_own_words_is_what_a_wording_cannot_write():
    TemplateError = pytest.importorskip("jinja2").exceptions.TemplateError  # (it comes with the front's other needs)

    class Refusing:
        def apply_chat_template(self, messages, **asked):
            raise TemplateError("arguments must be a JSON object")

    with pytest.raises(ValueError, match="does not write this conversation: arguments must be a JSON object"):
        TemplateWording().render(Refusing(), [{"role": "user", "content": "x"}], None)


# ---- with the model's own files, where this machine has them

FOLDERS = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--gemma-4-31B-it/snapshots/*/"))
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
ARGUMENTS = {"city": 'Taipei, "north" {x:1}]', "days": 2, "detail": {"hourly": True, "none": None}, "tags": ["a", 1.5, False]}
ASKED = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Taipei?"}]


@pytest.fixture(scope="module")
def codec():
    if not FOLDERS or not os.path.exists(os.path.join(FOLDERS[0], "tokenizer.json")):
        pytest.skip("Gemma 4's tokenizer and chat template are not on this machine")
    pytest.importorskip("transformers")
    from fjotur.engines.chat import ChatCodec

    return ChatCodec(FOLDERS[0])


def written_after(codec, prompt, messages, **asked):
    """What the template writes of the last message, a turn of the model's: the tokens after ``prompt``."""
    whole = codec._tokenizer.apply_chat_template(messages, add_generation_prompt=False, **asked)
    whole = list(whole if isinstance(whole, list) else whole["input_ids"])
    assert whole[:len(prompt)] == list(prompt)
    return whole[len(prompt):]


def apart(codec, prompt, written):
    sorting, parts = codec.sorting(prompt), {THINKING: [], ANSWER: []}
    for token in written:
        if token in codec.end_tokens:
            break  # (the writing stops there)
        kind = sorting.sort(token)
        if kind is not None:
            parts[kind].append(token)
    return codec.decode(parts[THINKING]), codec.decode(parts[ANSWER])


def test_the_real_tokenizer_has_gemmas_ways_and_ends_where_its_settings_say(codec):
    assert (type(codec.format).__name__, type(codec.calls).__name__, codec.thinking) == ("ChannelMarks", "BracedCalls", "optional")
    assert sorted(codec.end_tokens) == [1, 50, 106]  # <eos>, <|tool_response>, <turn|>
    assert codec.decode(codec.encode("Hi", thinking=True)).endswith("<|turn>model\n")
    assert codec.decode(codec.encode("Hi", thinking=False)).endswith("<|turn>model\n<|channel>thought\n<channel|>")
    assert codec.encode("Hi") == codec.encode("Hi", thinking=False)  # (left to itself the template asks for none)
    for tokens in (codec.encode("Hi"), codec.encode(ASKED, thinking=True, tools=TOOLS)):
        assert tokens[0] == 2 and list(tokens).count(2) == 1  # one <bos>: the template writes it, and the tokenizer adds none


def test_thinking_and_calls_are_read_back_as_the_template_writes_them(codec):
    """A turn of the model's with thinking and a call, written by the template itself after the prompt it would
    have been asked with: the thinking is the thinking, the call the call, every value as it was."""
    prompt = codec.encode(ASKED, thinking=True, tools=TOOLS)
    turn = {"role": "assistant", "content": "", "reasoning_content": "I should call the tool: it is {not} mine to guess.",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": ARGUMENTS}},
                           {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "高雄"}}}]}
    written = written_after(codec, prompt, [*ASKED, turn], enable_thinking=True, tools=TOOLS)
    assert written[-1] in codec.end_tokens and codec.decode(written[-1:]) == "<|tool_response>"  # where the model stops for the answer
    thought, answer = apart(codec, prompt, written)
    assert thought.strip() == turn["reasoning_content"]
    start = codec.calls.start(answer)
    assert start == 0
    for text in (answer, answer + codec.decode(written[-1:])):  # (with or without the mark the writing stopped at)
        assert [arguments_of(c) for c in codec.calls.read(text[start:], TOOLS)] == [("get_weather", ARGUMENTS), ("get_weather", {"city": "高雄"})]


def test_thinking_and_an_answer_are_read_back_and_after_a_tools_answer_the_prompt_has_opened_the_thinking(codec):
    prompt = codec.encode(ASKED, thinking=True)
    turn = {"role": "assistant", "content": "21 degrees, rain.", "reasoning_content": "Short answer."}
    thought, answer = apart(codec, prompt, written_after(codec, prompt, [*ASKED, turn], enable_thinking=True))
    assert (thought.strip(), answer) == ("Short answer.", "21 degrees, rain.")
    called = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Taipei"})}}]}
    answered = [*ASKED, called, {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 21}'}]
    after = codec.encode(answered, thinking=True, tools=TOOLS)
    assert codec.decode(after).endswith('<|tool_response>response:get_weather{value:<|"|>{"temp": 21}<|"|>}<tool_response|><|channel>thought\n')
    assert codec.format.thinks(after) and not codec.format.thinks(prompt)
    sorting = codec.sorting(after)
    kinds = [sorting.sort(token) for token in codec._tokenizer.encode("It says 21.<channel|>21 degrees.", add_special_tokens=False)]
    assert kinds[0] == THINKING and kinds[-1] == ANSWER and kinds.count(None) == 1
    assert not codec.format.thinks(codec.encode(answered, thinking=False, tools=TOOLS))


def test_arguments_the_template_does_not_take_are_refused_in_words(codec):
    called = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "not an object"}}]}
    with pytest.raises(ValueError, match="does not write this conversation"):
        codec.encode([*ASKED, called, {"role": "tool", "tool_call_id": "c1", "content": "1"}], tools=TOOLS)


def test_every_token_of_the_real_vocabulary_spells_what_the_tokenizer_decodes_it_to(codec):
    """Each token alone; texts with blanks of every kind and other scripts; and tokens drawn at random, a few
    together: the bytes of a piece do not depend on where it stands."""
    import random

    spelled, special = codec.spelled()
    tokenizer = codec._tokenizer
    assert len(spelled) == len(tokenizer) == 262144 and {1, 50, 106} <= special
    assert not [t for t in range(len(spelled)) if t not in special and spelled[t].decode("utf-8", "replace") != tokenizer.decode([t])]
    for text in ("Hello  world\n\n  indented\tTab", "日本語と中文，emoji 🙂", "x = {'a': [1, 2.5e-3], \"b\": None}  # code", " leading", "trailing  ", "é — “q”  "):
        tokens = tokenizer.encode(text, add_special_tokens=False)
        assert b"".join(spelled[t] for t in tokens).decode() == text
    drawn = random.Random(3)
    whole = [t for t in range(len(spelled)) if t not in special and not (len(spelled[t]) == 1 and spelled[t][0] >= 0x80)]  # (not half a character)
    for _ in range(500):
        tokens = [drawn.choice(whole) for _ in range(drawn.randint(1, 12))]
        assert b"".join(spelled[t] for t in tokens).decode("utf-8", "replace") == tokenizer.decode(tokens)


def test_the_front_gives_the_thinking_the_text_and_the_calls_of_a_turn_the_template_wrote(codec):
    """Through the front's own reading of a reply: the tokens of a turn as the template writes it, given as a device
    would give them, come out as the thinking, then the calls."""
    from fjotur.entry import Calls, CallsAt, Entry, Reply, Thought

    class Given:
        def __init__(self, tokens):
            self._tokens = iter([(token, False) for token in tokens])

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._tokens)

        def close(self):
            pass

    about = {"job": "job-0", "model": "m", "kind": "interactive", "equivalence": "distribution", "prompt_tokens": 1, "arrived": 0.0, "max_tokens": 500}
    prompt = codec.encode(ASKED, thinking=True, tools=TOOLS)
    turn = {"role": "assistant", "content": "", "reasoning_content": "The tool knows.",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": ARGUMENTS}}]}
    written = written_after(codec, prompt, [*ASKED, turn], enable_thinking=True, tools=TOOLS)
    assert written[-1] in codec.end_tokens
    reply = Reply(Entry({}, lambda: "job-0", lambda: 0.0), Given(written[:-1]), codec, about, sorting=codec.sorting(prompt))
    given = list(CallsAt(reply, codec.calls, TOOLS))
    assert "".join(p.text for p in given if isinstance(p, Thought)).strip() == "The tool knows."
    assert not "".join(p for p in given if isinstance(p, str)).strip()
    (calls,) = [p for p in given if isinstance(p, Calls)]
    assert [arguments_of(c) for c in calls.calls] == [("get_weather", ARGUMENTS)]
