"""How a model writes a call to one of the tools it was given, and how it is read back into OpenAI's ``tool_calls``.

Models write calls in their own ways: Qwen2.5's (and Hermes') put a JSON object between ``<tool_call>`` and
``</tool_call>``; Qwen3.6's and later put ``<function=name>`` and a ``<parameter=name>`` block a parameter there
instead (a string as it is, anything else as JSON); gpt-oss writes Harmony's channels. Each way is a ``CallFormat``; the codec finds which one its
tokenizer has (``found``), as it finds how the model marks its thinking. A model with none is not given tools: a
request with ``tools`` is refused for it, rather than its calls given back as text.
"""

from __future__ import annotations

import json
import re
import secrets
from collections.abc import Callable, Sequence
from typing import Protocol


class CallFormat(Protocol):
    """A format may also have ``grammar(tools)``: what a call may be once its opening token is written, for writing it
    within that (``call_grammar``). One without is read once written."""

    opening: str  # what a call begins with: text that may be the start of it is held back until it is known
    ends: tuple[str, ...]  # marks that end an answer that calls (the writing stops there)

    def start(self, text: str) -> int:
        """Where in the answer the first call begins, or -1: what comes before is said to the user."""
        ...

    def read(self, text: str, tools: Sequence[dict] = ()) -> list[dict] | None:
        """The calls in what follows ``start``, as OpenAI gives them, or None when they cannot be read. ``tools``: those
        the request gave, whose schemas say what type a parameter is where the call does not."""
        ...


def call_of(name: str, arguments) -> dict:
    return {"id": f"call_{secrets.token_hex(12)}", "type": "function",
            "function": {"name": name, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)}}


class HarmonyCalls:
    """gpt-oss's: a message on the commentary channel ``to=functions.<name>``, its text the arguments, ended by
    ``<|call|>``. Its marks are tokens the answer's text never holds, so the calls are told apart where the thinking
    is (``thinking.Harmony``, as ``CALL``), not here: here there is nothing to find in the text. ``<|call|>`` ends
    the answer (``ends``): the tool's answer is the caller's to give."""

    opening = ""
    ends = ("<|call|>",)

    @classmethod
    def found(cls, encode: Callable[[str], Sequence[int]], decode: Callable[[Sequence[int]], str],
              template: str = "") -> HarmonyCalls | None:
        if all(len(encode(mark)) == 1 for mark in ("<|call|>", "<|channel|>", "<|message|>")):
            return cls()
        return None

    def start(self, text: str) -> int:
        return -1

    def read(self, text: str, tools: Sequence[dict] = ()) -> list[dict] | None:
        return None


class FunctionTags:
    """``<tool_call>``, ``<function=name>``, then each parameter as ``<parameter=name>``, its value on the lines after,
    ``</parameter>``; ``</function>``, ``</tool_call>`` (Qwen3.6, Qwen4). A string is written as it is, anything else
    as JSON, so a value is read back by the type the tool's schema gives it: a string as it stands, anything else as
    JSON (as written, where that is not JSON). Found where the tokenizer has the call's marks as tokens of their own
    and the model's template writes ``<function=`` (what tells it from ``ToolCallTags``, whose marks are the same)."""

    OPEN, CLOSE = "<tool_call>", "</tool_call>"
    opening = OPEN
    ends = ()
    _CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
    _PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)

    @classmethod
    def found(cls, encode: Callable[[str], Sequence[int]], decode: Callable[[Sequence[int]], str],
              template: str = "") -> FunctionTags | None:
        if "<function=" in template and ToolCallTags.found(encode, decode):
            return cls()
        return None

    def start(self, text: str) -> int:
        return text.find(self.OPEN)

    def grammar(self, tools: Sequence[dict]):
        """What a call may be, byte by byte, once ``OPEN`` is written (``call_grammar``): what ``read`` reads back."""
        from .call_grammar import FunctionGrammar
        return FunctionGrammar(tools)

    def read(self, text: str, tools: Sequence[dict] = ()) -> list[dict] | None:
        if self._CALL.sub("", text).strip():
            return None  # something besides calls after the first: not read as calls
        types = {(t.get("function") or {}).get("name"): ((t.get("function") or {}).get("parameters") or {}).get("properties") or {}
                 for t in tools}
        calls = []
        for name, body in self._CALL.findall(text):
            name = name.strip()
            if self._PARAMETER.sub("", body).strip():
                return None
            arguments = {}
            for parameter, value in self._PARAMETER.findall(body):
                parameter = parameter.strip()
                kind = (types.get(name, {}).get(parameter) or {}).get("type")
                if kind == "string" or kind is None and not _json(value)[0]:
                    arguments[parameter] = value
                else:
                    ok, read = _json(value)
                    arguments[parameter] = read if ok else value
            calls.append(call_of(name, arguments))
        return calls or None


def _json(text: str) -> tuple[bool, object]:
    try:
        return True, json.loads(text)
    except ValueError:
        return False, None


class ToolCallTags:
    """A JSON object ``{"name", "arguments"}`` between ``<tool_call>`` and ``</tool_call>``, one a call (Qwen, Hermes)."""

    OPEN, CLOSE = "<tool_call>", "</tool_call>"
    opening = OPEN
    ends = ()
    _ONE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)

    @classmethod
    def found(cls, encode: Callable[[str], Sequence[int]], decode: Callable[[Sequence[int]], str],
              template: str = "") -> ToolCallTags | None:
        """This way, where the tokenizer has both marks as tokens of their own."""
        if all(len(encode(mark)) == 1 and decode(encode(mark)) == mark for mark in (cls.OPEN, cls.CLOSE)):
            return cls()
        return None

    def start(self, text: str) -> int:
        return text.find(self.OPEN)

    def read(self, text: str, tools: Sequence[dict] = ()) -> list[dict] | None:
        rest = self._ONE.sub("", text).strip()
        if rest:
            return None  # something besides calls after the first: not read as calls
        calls = []
        for body in self._ONE.findall(text):
            try:
                said = json.loads(body)
            except json.JSONDecodeError:
                return None
            if not isinstance(said, dict) or not isinstance(said.get("name"), str):
                return None
            calls.append(call_of(said["name"], said.get("arguments", {})))
        return calls or None


FORMATS = (HarmonyCalls, FunctionTags, ToolCallTags)  # tried in this order: FunctionTags uses ToolCallTags' marks too


def arguments_as_objects(messages: list[dict]) -> list[dict]:
    """Messages as the templates take them: an earlier call's arguments, which OpenAI sends as JSON text, as the
    object they say (a template writes them out itself; text would be written as a string in a string)."""
    shown = []
    for m in messages:
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                function = dict(c.get("function") or {})
                if isinstance(function.get("arguments"), str):
                    try:
                        function["arguments"] = json.loads(function["arguments"])
                    except json.JSONDecodeError:
                        pass  # left as given: the model wrote it so
                calls.append({**c, "function": function})
            m = {**m, "tool_calls": calls, "content": m.get("content") or ""}
        shown.append(m)
    return shown
