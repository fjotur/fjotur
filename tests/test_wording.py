from fjotur.engines.chat import Qwen4Wording as Real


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
    import pytest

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
