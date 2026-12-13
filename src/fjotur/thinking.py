"""Telling a model's thinking from its answer, token by token, as it writes.

Models mark their thinking in different ways: the Qwen and DeepSeek families
put it between ``<think>`` and ``</think>``; gpt-oss writes messages on
channels (harmony), its thinking on "analysis" and its answer on "final".
Each way is a ``Format``; a model's codec finds the one its tokenizer has,
and makes a ``Sorting`` for each answer, which says of every token written
whether it is thinking, answer, or a mark that is neither.

Only tokens that are one token of the model's own count as marks: text that
merely spells a mark out (an answer quoting ``</think>``) stays text.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Protocol

THINKING, ANSWER, CALL = "thinking", "answer", "call"  # CALL: a call to a tool, whose text is its arguments


class Sorting(Protocol):
    def sort(self, token: int) -> str | None:
        """``THINKING``, ``ANSWER``, ``CALL`` (a message to a tool: its arguments; ``recipient`` names the tool and
        ``message`` counts the messages, so that two calls are told apart), or ``None`` for a mark."""
        ...


class Format(Protocol):
    def thinks(self, prompt: Sequence[int]) -> bool:
        """Whether an answer to ``prompt`` begins with thinking, whatever the model does."""
        ...

    def sorting(self, prompt: Sequence[int]) -> Sorting:
        """For one answer to ``prompt`` (whose end may already have opened the thinking)."""
        ...

    def answer_after(self) -> frozenset[int] | None:
        """The tokens that close the thinking, after which the answer begins; None where it is not closed by a
        token of its own."""
        ...


def one_token(encode: Callable[[str], Sequence[int]], mark: str) -> int | None:
    found = list(encode(mark))
    return found[0] if len(found) == 1 else None


class ThinkTags:
    """Thinking between an opening and a closing tag, at the start of the answer: opened by the model, or already by
    the prompt's template."""

    def __init__(self, opens: int, closes: int, blank: Callable[[int], bool]) -> None:
        """``blank``: whether a token is only white space (a prompt may end in a line break after the tag)."""
        self.opens, self.closes, self._blank = opens, closes, blank

    @classmethod
    def found(cls, encode: Callable[[str], Sequence[int]], decode: Callable[[Sequence[int]], str],
              marks: tuple[str, str] = ("<think>", "</think>")) -> ThinkTags | None:
        opens, closes = (one_token(encode, mark) for mark in marks)
        if opens is None or closes is None:
            return None
        return cls(opens, closes, lambda token: not decode([token]).strip())

    def thinks(self, prompt: Sequence[int]) -> bool:
        """Whether the prompt's last token that is not blank opens the thinking."""
        for token in reversed(prompt):
            if not self._blank(token):
                return token == self.opens
        return False

    def sorting(self, prompt: Sequence[int]) -> Sorting:
        return _Tagged(self, self.thinks(prompt))

    def answer_after(self) -> frozenset[int]:
        return frozenset({self.closes})


class _Tagged:
    def __init__(self, tags: ThinkTags, inside: bool) -> None:
        self._tags, self._inside, self._begun = tags, inside, False

    def sort(self, token: int) -> str | None:
        begun, self._begun = self._begun, True
        if token == self._tags.opens and not self._inside and not begun:
            self._inside = True  # the model opened it itself, before anything else
            return None
        if token == self._tags.closes and self._inside:
            self._inside = False
            return None
        return THINKING if self._inside else ANSWER


class Harmony:
    """gpt-oss's messages: each ``<|start|>`` role ``<|channel|>`` name ``<|message|>`` text ``<|end|>``. The
    prompt ends where the assistant's role has been given. Text on the "final" channel is the answer; on any other
    ("analysis", "commentary"), thinking; a message addressed ``to=functions.<name>`` (in its role or its channel) is
    a call to that tool, its text the arguments."""

    MARKS = ("<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|constrain|>")

    def __init__(self, marks: dict[str, int], decode: Callable[[Sequence[int]], str]) -> None:
        self._marks, self._decode = marks, decode

    @classmethod
    def found(cls, encode: Callable[[str], Sequence[int]], decode: Callable[[Sequence[int]], str]) -> Harmony | None:
        marks = {mark: one_token(encode, mark) for mark in cls.MARKS}
        if any(token is None for token in marks.values()):
            return None
        return cls(marks, decode)

    def thinks(self, prompt: Sequence[int]) -> bool:
        return True  # it reasons before every answer; how much is asked of it, not whether

    def sorting(self, prompt: Sequence[int]) -> Sorting:
        return _Channels(self._marks, self._decode)

    def answer_after(self) -> None:
        return None  # its answer is a channel, opened by a header of several tokens


class _Channels:
    def __init__(self, marks: dict[str, int], decode: Callable[[Sequence[int]], str]) -> None:
        self._by_token = {token: mark for mark, token in marks.items()}
        self._decode = decode
        self._part, self._head, self._name, self._kind = "head", [], [], THINKING
        self.recipient, self.message = None, 0

    def sort(self, token: int) -> str | None:
        mark = self._by_token.get(token)
        if mark == "<|start|>":
            self._part, self._head = "head", []
        elif mark == "<|channel|>":
            self._part, self._name = "channel", []
        elif mark == "<|message|>":
            self._part, self.message = "text", self.message + 1
            called = re.search(r"to=functions\.([^\s<]+)", self._decode(self._head) + " " + self._decode(self._name))
            self.recipient = called.group(1) if called else None
            self._kind = (CALL if called else ANSWER if self._decode(self._name).strip().split(" ")[0] == "final" else THINKING)
        elif mark == "<|end|>":
            self._part = "between"
        elif mark is None and self._part == "text":
            return self._kind
        elif mark is None and self._part == "channel":
            self._name.append(token)
        elif mark is None and self._part == "head":
            self._head.append(token)  # the role, and whom the message is to
        return None  # a mark, or part of a message's head (its role, its channel, a constraint)


FORMATS = (Harmony, ThinkTags)  # tried in this order: a tokenizer with harmony's marks may spell <think> too
