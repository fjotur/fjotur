"""How many of a prompt's last tokens open the answer (``ChatCodec.opening``): a prompt kept to go on from is kept as it
stood before them. The last tests take models' own tokenizers where this machine has them."""

import glob
import os
import threading

import pytest

from fjotur.engines.chat import ChatCodec

STARTS, ENDS, LINE, THINK, NO_THINK = 1, 2, 3, 4, 5
ROLES = {"system": 10, "user": 11, "assistant": 12, "tool": 13}


class Marked:
    """A format as Qwen's: a mark, the role, a line, the text, a mark, a line."""

    takes_tools = takes_effort = True

    def __init__(self, refuses_two=False, says_turn=True):
        self.refuses_two, self.says_turn, self.rendered = refuses_two, says_turn, 0

    def render(self, tokenizer, messages, thinking, tools=None, effort=None):
        self.rendered += 1
        if self.refuses_two and any(a["role"] == b["role"] for a, b in zip(messages, messages[1:])):
            raise ValueError("roles must alternate")
        tokens = [99] * len(tools or ())
        for message in messages:
            tokens += [STARTS, ROLES[message["role"]], LINE, *(1000 + ord(c) for c in message["content"]), ENDS, LINE]
        return tokens + ([STARTS, ROLES["assistant"], LINE, NO_THINK if thinking is False else THINK] if self.says_turn else [])


def codec(wording):
    made = ChatCodec.__new__(ChatCodec)
    made._wording, made._tokenizer, made._opens, made._begun, made._begun_lock = wording, None, {}, {}, threading.Lock()
    return made


@pytest.mark.parametrize("asked", [{}, {"thinking": False}, {"tools": [{}]}, {"effort": "low"}])
def test_what_opens_the_answer_is_what_another_message_would_not_have_there(asked):
    """All but the mark that begins any message, which is there whatever comes next."""
    of = codec(Marked())
    said = [{"role": "user", "content": "what is it"}, {"role": "tool", "content": "42"}]
    tokens = of.encode(said, **asked)
    opening = of.opening(tokens, **asked)
    assert opening == 3
    more = of.encode([*said, {"role": "user", "content": "sum it up"}], **asked)
    assert more[:len(tokens) - opening] == tokens[:-opening] and more[:len(tokens) - opening + 1] != tokens[:len(tokens) - opening + 1]


def test_it_is_found_once_for_each_way_of_asking():
    wording = Marked()
    of = codec(wording)
    tokens = of.encode("a long one")
    for _ in range(3):
        assert of.opening(tokens) == 3
    assert wording.rendered == 3  # the prompt, and the two it is found by
    assert of.opening(of.encode("a long one", False), False) == 3
    assert of.opening(tokens, False) == 0  # these marks do not end what was asked otherwise


@pytest.mark.parametrize("wording", [Marked(refuses_two=True), Marked(says_turn=False)])
def test_a_format_that_does_not_show_it_opens_with_nothing_known(wording):
    of = codec(wording)
    assert of.opening(of.encode("a")) == 0


@pytest.mark.parametrize("asked", [{}, {"thinking": False}, {"tools": [{}, {}]}, {"effort": "low"}])
def test_what_any_conversation_begins_with_is_all_before_the_users_first_word(asked):
    of = codec(Marked())
    told = {"role": "system", "content": "be brief"}
    one, other = ([told, {"role": "user", "content": said}, *more] for said, more in (("what is it", [{"role": "assistant", "content": "42"}, {"role": "user", "content": "sure?"}]), ("why", [])))
    first, second = of.encode(one, **asked), of.encode(other, **asked)
    begins = of.begins(one, first, **asked)
    assert begins == of.begins(other, second, **asked) and first[:begins] == second[:begins]
    assert begins == len(asked.get("tools", ())) + 3 + len("be brief") + 2 + 3  # the tools, the whole system message, and the marks of the user's
    assert of.begins([{"role": "system", "content": "be long"}, one[1]], first, **asked) == 0  # not what these tokens begin with


def test_what_a_conversation_begins_with_is_written_out_once_for_the_same_instructions_and_none_where_it_cannot_be_told():
    wording = Marked()
    of = codec(wording)
    said = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "a"}]
    tokens = of.encode(said)
    for _ in range(3):
        assert of.begins(said, tokens) > 0
    assert wording.rendered == 3
    assert of.begins("a", of.encode("a")) == 3  # with no instructions, the marks alone: fewer than any line keeps
    for n in range(20):
        of.begins([{"role": "system", "content": str(n)}], tokens)
    assert len(of._begun) == 8  # it does not grow
    assert of.begins([{"role": "assistant", "content": "x"}, said[1]], tokens) == 0


def test_what_conversations_begin_with_is_asked_by_many_requests_at_once():
    """Each request is written by a thread of its own: one that found another's change half made failed."""
    from concurrent.futures import ThreadPoolExecutor

    of = codec(Marked())
    asked = [[{"role": "system", "content": str(n)}, {"role": "user", "content": "a"}] for n in range(30)]
    tokens = [of.encode(said) for said in asked]
    with ThreadPoolExecutor(16) as pool:
        found = list(pool.map(lambda n: of.begins(asked[n % 30], tokens[n % 30]), range(6000)))
    assert found == [found[n % 30] for n in range(6000)] and min(found) > 0 and len(of._begun) <= 8


FOLDERS = [folder for name in ("*Qwen*", "*gpt-oss*", "*GLM*", "*gemma*", "*Llama*")
           for folder in glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{name}/snapshots/*/"))
           if os.path.exists(folder + "tokenizer_config.json")]


@pytest.mark.parametrize("folder", FOLDERS, ids=lambda f: f.split("models--")[1].split("/")[0])
def test_with_a_model_s_own_tokenizer_a_kept_prompt_is_begun_with_by_the_next_whatever_it_says(folder):
    pytest.importorskip("transformers")
    try:
        of = ChatCodec(folder)
    except (ValueError, OSError) as why:
        pytest.skip(str(why)[:80])
    first = [{"role": "user", "content": "What is the capital of Iceland?"}]
    tokens = list(of.encode(first))
    opening = of.opening(tokens)
    if not opening:
        pytest.skip("its format does not show it")
    assert opening < 40
    for after in ([{"role": "user", "content": "No, sum up."}], [{"role": "assistant", "content": "Reykjavik."}, {"role": "user", "content": "And of Norway?"}]):
        try:
            onward = list(of.encode([*first, *after]))
        except ValueError:
            continue
        assert onward[:len(tokens) - opening] == tokens[:-opening]
    tools = [{"type": "function", "function": {"name": "read", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
    told = [{"role": "system", "content": "You are a careful assistant. " * 20}]
    try:
        one, two = ([*told, {"role": "user", "content": said}] for said in ("Read a.txt", "What is 7 times 8?"))
        a, b = (list(of.encode(said, tools=tools)) for said in (one, two))
    except ValueError:
        return
    begins = of.begins(one, a, tools=tools)
    assert begins > 100 and a[:begins] == b[:begins] and begins == of.begins(two, b, tools=tools)
