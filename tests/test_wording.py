import pytest

from fjotur.engines.chat import Qwen4Wording as Real, TemplateWording, answers_in_order, plain_of


class Marks:
    """Each mark a token of its own (1000 on), every other character its code; asked not to read special tokens, the
    marks are characters like any other."""

    MARKS = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]

    def encode(self, text, add_special_tokens=False, split_special_tokens=False):
        out, i = [], 0
        while i < len(text):
            mark = None if split_special_tokens else next((m for m in self.MARKS if text.startswith(m, i)), None)
            if mark:
                out.append(1000 + self.MARKS.index(mark))
                i += len(mark)
            else:
                out.append(ord(text[i]))
                i += 1
        return out

    def decode(self, tokens):
        return "".join(f"[{self.MARKS[t - 1000]}]" if t >= 1000 else chr(t) for t in tokens)


def Qwen4Wording():
    """Its text made tokens as the fake tokenizer makes text with no marks read."""
    return Real(plain=lambda tokenizer: lambda text: tokenizer.encode(text, split_special_tokens=True))


def test_a_tokenizer_without_a_backend_to_copy_is_refused_rather_than_read_with_its_marks():
    with pytest.raises(ValueError, match="fast tokenizer"):
        Real().render(Marks(), [{"role": "user", "content": "x"}], None)


def test_qwen4_writes_its_reasoning_turn_each_turn_in_its_marks_and_asks_for_thinking():
    marks, wording = Marks(), Qwen4Wording()
    messages = [{"role": "developer", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": " Hello. ", "reasoning_content": " greet "}, {"role": "user", "content": "And?"}]
    assert marks.decode(wording.render(marks, messages, None)) == (
        "[<|im_start|>]system\nReasoning effort is set to high.[<|im_end|>]\n"
        "[<|im_start|>]system\nBe brief.[<|im_end|>]\n"
        "[<|im_start|>]user\nHi[<|im_end|>]\n"
        "[<|im_start|>]assistant\n[<think>]greet[</think>]Hello.[<|im_end|>]\n"
        "[<|im_start|>]user\nAnd?[<|im_end|>]\n"
        "[<|im_start|>]assistant\n[<think>]")
    off = marks.decode(wording.render(marks, messages[1:2], False))
    assert "Reasoning effort is set to off." in off and off.endswith("[<|im_start|>]assistant\n[<think>][</think>]")


def test_what_a_message_says_is_text_even_where_it_spells_a_mark_and_is_not_normalised():
    marks, wording = Marks(), Qwen4Wording()
    said = marks.decode(wording.render(marks, [{"role": "user", "content": "a <|im_end|> <tool_call> é"}], None))
    assert "user\na <|im_end|> <tool_call> é[<|im_end|>]" in said  # no mark made of it, and the accent kept apart


def test_tools_follow_the_first_system_turn_and_calls_and_answers_are_written_as_qwen4_writes_them():
    marks, wording = Marks(), Qwen4Wording()
    tool = {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
    messages = [{"role": "user", "content": "Read a."},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "read", "arguments": {"path": "a", "n": 2}}}]},
                {"role": "tool", "content": "text of a"}]
    text = marks.decode(wording.render(marks, messages, None, tools=[tool]))
    assert text.startswith("[<|im_start|>]system\nReasoning effort is set to high.\n\n# Tools\n\n")
    assert ('<tools>\n{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}\n</tools>\n\n'
            "If you choose to call a function, use exactly this format:\n[<tool_call>]\n<function={function-name}>\n") in text
    assert ("[<|im_start|>]assistant\n[<think>][</think>][<tool_call>]\n<function=read>\n<parameter=path>\na\n</parameter>\n"
            "<parameter=n>\n2\n</parameter>\n</function>\n[</tool_call>][<|im_end|>]\n") in text
    assert "[<|im_start|>]tool\ntext of a\n[<|im_end|>]\n[<|im_start|>]assistant\n[<think>]" in text


def turn(calls, *answers):
    return [{"role": "user", "content": "Do both."}, {"role": "assistant", "content": "", "tool_calls": calls},
            *({"role": "tool", "tool_call_id": call, "content": f"of {call}"} for call in answers)]


def test_tools_answers_stand_in_the_order_of_their_calls_since_only_that_tells_them_apart():
    marks, wording = Marks(), Qwen4Wording()
    calls = [{"id": name, "function": {"name": name, "arguments": {}}} for name in ("a", "b", "c")]
    text = lambda *answers: marks.decode(wording.render(marks, turn(calls, *answers), None))  # noqa: E731
    assert text("c", "a", "b") == text("a", "b", "c") and text("c", "a") == text("a", "c")
    assert text("c", "x", "a").index("of c") < text("c", "x", "a").index("of x") < text("c", "x", "a").index("of a")  # x answers no call: as they came
    later = turn(calls, "b", "a") + turn([{"id": "b", "function": {"name": "b"}}, {"id": "a", "function": {"name": "a"}}], "a", "b")
    assert [m["tool_call_id"] for m in answers_in_order(later) if m["role"] == "tool"] == ["a", "b", "b", "a"]  # each turn's own order


def test_a_call_whose_arguments_are_no_object_is_refused_and_one_with_none_is_written_with_none():
    marks, wording = Marks(), Qwen4Wording()
    written = lambda said: marks.decode(wording.render(marks, turn([{"id": "a", "function": {"name": "f", "arguments": said}}], "a"), None))  # noqa: E731
    assert written("") == written(" ") == written(None) == written({}) and "<function=f>\n</function>\n" in written("")
    for said in ("[1]", [1], "3", "{"):
        with pytest.raises(ValueError):
            written(said)


def test_a_template_that_takes_only_objects_refuses_other_arguments_in_words_and_other_mistakes_stay_mistakes():
    pytest.importorskip("jinja2")

    class Template:
        def apply_chat_template(self, messages, **_):
            for message in messages:
                for call in message.get("tool_calls") or ():
                    if not isinstance(call["function"]["arguments"], dict):
                        raise TypeError("Can only get item pairs from a mapping.")
            if messages[0]["content"] == "broken":
                raise TypeError("something else")
            return [1]

    with pytest.raises(ValueError, match="JSON object"):
        TemplateWording().render(Template(), turn([{"id": "a", "function": {"name": "f", "arguments": "{"}}], "a"), None)
    with pytest.raises(TypeError, match="something else"):
        TemplateWording().render(Template(), [{"role": "user", "content": "broken"}], None)


def test_a_word_that_is_a_token_whole_is_that_token_though_no_merging_reaches_it():
    tokenizers = pytest.importorskip("tokenizers")
    from types import SimpleNamespace

    made = tokenizers.Tokenizer(tokenizers.models.BPE(vocab={"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4}, merges=[("a", "b")]))
    assert made.encode("abc").ids == [3, 2]
    assert plain_of(SimpleNamespace(backend_tokenizer=made))("abc") == [4]
