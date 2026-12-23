"""How a model writes a call to one of the tools it was given, and how it is read back into OpenAI's ``tool_calls``.

Models write calls in their own ways: Qwen2.5's (and Hermes') put a JSON object between ``<tool_call>`` and
``</tool_call>``; Qwen3.6's and later put ``<function=name>`` and a ``<parameter=name>`` block a parameter there
instead (a string as it is, anything else as JSON); gpt-oss writes Harmony's channels; Gemma 4 writes ``call:name{…}`` between marks of its
own, its arguments in a notation that is not JSON; GLM writes
``<tool_call>name`` and a key and a value tag a parameter; Muse Glimmer writes tags that are plain text, a message a call. Each way is a ``CallFormat``; the codec finds which one its
tokenizer has (``found``), as it finds how the model marks its thinking. A model with none is not given tools: a
request with ``tools`` is refused for it, rather than its calls given back as text.
"""

from __future__ import annotations

import html
import json
import re
import secrets
from collections.abc import Callable, Sequence
from typing import Protocol


class CallFormat(Protocol):
    """A format may also have ``grammar(tools)``: what a call may be once its opening token is written, for writing it
    within that (``call_grammar``). One without is read once written. Where the grammar begins at another token than
    ``opening``, ``begins`` is its text; and ``ends_text`` is the mark that ends the answer's text where a call cannot
    stand right after it."""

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
        types = _parameters_of(tools)
        calls = []
        for name, body in self._CALL.findall(text):
            name = name.strip()
            if self._PARAMETER.sub("", body).strip():
                return None
            arguments = {}
            for parameter, value in self._PARAMETER.findall(body):
                parameter = parameter.strip()
                arguments[parameter] = _of_type(types.get(name, {}).get(parameter), value)
            calls.append(call_of(name, arguments))
        return calls or None


def _parameters_of(tools: Sequence[dict]) -> dict[str, dict]:
    """Each tool's parameters and their schemas, by the tool's name; none where what it gives for them is no object."""
    found = {}
    for tool in tools:
        function = tool.get("function") or {}
        said = function.get("parameters")
        properties = said.get("properties") if isinstance(said, dict) else None
        found[function.get("name")] = properties if isinstance(properties, dict) else {}
    return found


def _of_type(schema, value: str):
    """A value written as it is where it is a string and as JSON where it is not, read by the type its schema gives
    (the first it names besides null, as the makers' own readers take it): as written, too, where it is not the JSON it
    should be. ``null`` is nothing wherever the schema allows that. ``True``, ``False`` and ``None`` are read where no
    string is meant: some models' templates write Python's words."""
    kinds = _types_of(schema)
    kind = next((k for k in kinds if k != "null"), None)
    if "null" in kinds and value == "null":
        return None
    if kind == "string":
        return value
    if kind == "boolean" and value in ("True", "False"):
        return value == "True"
    if "null" in kinds and value == "None":
        return None
    ok, read = _json(value)
    return read if ok else value


def _types_of(schema) -> list[str]:
    """The types a schema lets a value have, in the order it names them: by its ``type`` (one, or a list), by those of
    the schemas it is any or one of, or by the values it lists; none where it says none of these."""
    if not isinstance(schema, dict):
        return []
    said = schema.get("type")
    kinds = [said] if isinstance(said, str) else [k for k in said if isinstance(k, str)] if isinstance(said, list) else []
    if not kinds:
        choices = next((c for c in (schema.get("anyOf"), schema.get("oneOf")) if isinstance(c, list)), [])
        kinds = [k for each in choices for k in _types_of(each)]
    if not kinds and isinstance(schema.get("enum"), list):
        kinds = ["null"] if None in schema["enum"] else []
        if all(isinstance(v, str) for v in schema["enum"] if v is not None):
            kinds.append("string")
    return [*kinds, "null"] if schema.get("nullable") is True else kinds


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


class KeyValueTags:
    """GLM's (4.5 to 4.7): ``<tool_call>NAME``, then each parameter as ``<arg_key>KEY</arg_key><arg_value>VALUE</arg_value>``,
    then ``</tool_call>``, one after another. A string is written as it is, anything else as JSON, so a value is read by
    the type its schema gives. Found where the call's marks are tokens of their own and the model's template writes
    ``<arg_key>`` (what tells it from ``ToolCallTags``, whose outer marks are the same)."""

    OPEN, CLOSE = "<tool_call>", "</tool_call>"
    opening = OPEN
    ends = ()
    _OPENS = re.compile(r"\s*<tool_call>\s*([^<\s]+)\s*")
    _PARAMETER = re.compile(r"<arg_key>\s*([^<]+?)\s*</arg_key>\s*<arg_value>(.*?)</arg_value>\s*(?=<arg_key>|</tool_call>)", re.S)

    @classmethod
    def found(cls, encode: Callable[[str], Sequence[int]], decode: Callable[[Sequence[int]], str],
              template: str = "") -> KeyValueTags | None:
        return cls() if "<arg_key>" in template and ToolCallTags.found(encode, decode) else None

    def start(self, text: str) -> int:
        return text.find(self.OPEN)

    def grammar(self, tools: Sequence[dict]):
        """What a call may be, byte by byte, once ``OPEN`` is written (``call_grammar``): what ``read`` reads back."""
        from .call_grammar import KeyValueGrammar
        return KeyValueGrammar(tools)

    def read(self, text: str, tools: Sequence[dict] = ()) -> list[dict] | None:
        types, calls, at = _parameters_of(tools), [], 0
        while text[at:].strip():
            opened = self._OPENS.match(text, at)
            if not opened:
                return None  # something besides calls after the first: not read as calls
            name, at, arguments = opened.group(1), opened.end(), {}
            while written := self._PARAMETER.match(text, at):
                key, at = written.group(1), written.end()
                arguments[key] = _of_type(types.get(name, {}).get(key), written.group(2))
            if not text.startswith(self.CLOSE, at):
                return None
            at += len(self.CLOSE)
            calls.append(call_of(name, arguments))
        return calls or None


class BracedCalls:
    """Gemma 4's: ``<|tool_call>call:NAME{key:value,…}<tool_call|>``, one after another, then ``<|tool_response>``,
    where the model stops for the tool's answer (``ends``). The arguments are not JSON: a key is written bare; a
    string stands between two ``<|"|>`` marks as it is, with nothing in it escaped (so it may hold braces, commas,
    colons and quotes); an object is ``{key:value,…}``, a list ``[value,…]``; and a number, ``true``, ``false`` or
    ``null`` is written bare. How a value is written says its type, so the tools' schemas are not needed to read
    it. Found where the tokenizer has each of these marks as a token of its own."""

    OPEN, CLOSE, QUOTE, WAITS = "<|tool_call>", "<tool_call|>", '<|"|>', "<|tool_response>"
    opening = OPEN
    ends = (WAITS,)

    @classmethod
    def found(cls, encode: Callable[[str], Sequence[int]], decode: Callable[[Sequence[int]], str],
              template: str = "") -> BracedCalls | None:
        if all(len(encode(mark)) == 1 and decode(encode(mark)) == mark for mark in (cls.OPEN, cls.CLOSE, cls.QUOTE, cls.WAITS)):
            return cls()
        return None

    def start(self, text: str) -> int:
        return text.find(self.OPEN)

    def grammar(self, tools: Sequence[dict]):
        """What a call may be, byte by byte, once ``OPEN`` is written (``call_grammar``): what ``read`` reads back."""
        from .call_grammar import BracedGrammar
        return BracedGrammar(tools)

    def read(self, text: str, tools: Sequence[dict] = ()) -> list[dict] | None:
        calls, at = [], 0
        while True:
            at = _past_blanks(text, at)
            if text.startswith(self.WAITS, at):  # (where the writing stopped, if that mark is given with the text)
                at += len(self.WAITS)
                continue
            if at == len(text):
                return calls or None
            if not text.startswith(self.OPEN, at):
                return None  # something besides calls after the first: not read as calls
            at = _past_blanks(text, at + len(self.OPEN))
            brace = text.find("{", at)
            if not text.startswith("call:", at) or brace < 0:
                return None
            name = text[at + len("call:"):brace].strip()
            read = self._value(text, brace)
            if not name or read is None:
                return None
            arguments, at = read
            at = _past_blanks(text, at)
            if not text.startswith(self.CLOSE, at):
                return None
            at += len(self.CLOSE)
            calls.append(call_of(name, arguments))

    def _value(self, text: str, at: int) -> tuple[object, int] | None:
        """The value written from ``at`` and where it ends, or None where none is written there."""
        at = _past_blanks(text, at)
        if text.startswith(self.QUOTE, at):
            end = text.find(self.QUOTE, at + len(self.QUOTE))
            return None if end < 0 else (text[at + len(self.QUOTE):end], end + len(self.QUOTE))
        if text.startswith("{", at):
            return self._listed(text, at + 1, "}", keyed=True)
        if text.startswith("[", at):
            return self._listed(text, at + 1, "]", keyed=False)
        end = at
        while end < len(text) and text[end] not in ",}]" and not text.startswith("<|", end):
            end += 1
        bare = text[at:end].strip()
        if not bare or end == len(text):
            return None
        ok, read = _json(bare)
        return (read if ok else bare), end  # (what is neither a string in its marks nor JSON is kept as written)

    def _listed(self, text: str, at: int, closing: str, keyed: bool) -> tuple[object, int] | None:
        """An object's members (``keyed``) or a list's items from ``at``, up to their closing mark."""
        out: dict | list = {} if keyed else []
        at = _past_blanks(text, at)
        if text.startswith(closing, at):
            return out, at + 1
        while True:
            if keyed:
                at = _past_blanks(text, at)
                if text.startswith(self.QUOTE, at):  # (the template writes a key bare; one in a string's marks is read too)
                    end = text.find(self.QUOTE, at + len(self.QUOTE))
                    key, colon = (None, -1) if end < 0 else (text[at + len(self.QUOTE):end], _past_blanks(text, end + len(self.QUOTE)))
                else:
                    colon = text.find(":", at)
                    key = text[at:colon].strip() if colon >= 0 else None
                if not key or not text.startswith(":", colon) or any(c in key for c in "{}[],") or self.QUOTE in key:
                    return None
                at = colon + 1
            read = self._value(text, at)
            if read is None:
                return None
            value, at = read
            if keyed:
                out[key] = value
            else:
                out.append(value)
            at = _past_blanks(text, at)
            if text.startswith(closing, at):
                return out, at + 1
            if not text.startswith(",", at):
                return None
            at += 1


class AddressedCalls:
    """Muse Glimmer's: a message to the tool (``thinking.Addressed``), its text ``<atem:function_calls>``, then
    ``<atem:invoke name="NAME">`` with each parameter as ``<atem:parameter name="KEY">value</atem:parameter>``, then
    ``</atem:invoke>`` and ``</atem:function_calls>``: one call a message, several calls several messages, whose texts
    follow one another here. A string is written as it is, its spaces and line breaks its own, anything else as JSON;
    names are escaped as in an attribute, values are not (so a value ends at the closing tag that another parameter or
    the call's end follows). The tags are plain text to the tokenizer, not tokens of their own: found where the model's
    template writes them. A call's grammar begins at the mark that opens its message (``begins``)."""

    OPEN, CLOSE = "<atem:function_calls>", "</atem:function_calls>"
    opening = OPEN
    ends = ()
    begins, ends_text = "<|start|>", "<|eom|>"
    _OPENS = re.compile(r'\s*<atem:function_calls>\s*<atem:invoke name="([^"\n]+)">')
    _PARAMETER = re.compile(r'\s*<atem:parameter name="([^"\n]+)">(.*?)</atem:parameter>(?=\s*(?:<atem:parameter name="|</atem:invoke>))', re.S)
    _CLOSES = re.compile(r"\s*</atem:invoke>\s*</atem:function_calls>\s*")

    @classmethod
    def found(cls, encode: Callable[[str], Sequence[int]], decode: Callable[[Sequence[int]], str],
              template: str = "") -> AddressedCalls | None:
        return cls() if cls.OPEN in template and '<atem:invoke name="' in template else None

    def start(self, text: str) -> int:
        return text.find(self.OPEN)

    def grammar(self, tools: Sequence[dict]):
        """What a message may be, byte by byte, once ``begins`` is written (``call_grammar``): where it is a call, what
        ``read`` reads back."""
        from .call_grammar import AddressedGrammar
        return AddressedGrammar(tools)

    def read(self, text: str, tools: Sequence[dict] = ()) -> list[dict] | None:
        types, calls, at = _parameters_of(tools), [], 0
        while at < len(text):
            opened = self._OPENS.match(text, at)
            if not opened:
                return None  # something besides calls after the first: not read as calls
            name, at, arguments = html.unescape(opened.group(1)), opened.end(), {}
            while written := self._PARAMETER.match(text, at):
                key, at = html.unescape(written.group(1)), written.end()
                arguments[key] = _of_type(types.get(name, {}).get(key), written.group(2))
            closed = self._CLOSES.match(text, at)
            if not closed:
                return None
            at = closed.end()
            calls.append(call_of(name, arguments))
        return calls or None


def _past_blanks(text: str, at: int) -> int:
    while at < len(text) and text[at].isspace():
        at += 1
    return at


# Tried in this order: FunctionTags and KeyValueTags use ToolCallTags' marks too. (Gemma's marks are its own.)
FORMATS = (HarmonyCalls, FunctionTags, KeyValueTags, ToolCallTags, BracedCalls, AddressedCalls)


def arguments_as_objects(messages: list[dict]) -> list[dict]:
    """Messages as the templates take them: an earlier call's arguments, which OpenAI sends as JSON text, as the
    object they say (a template writes them out itself; text would be written as a string in a string). A call given
    none, or only blanks, has an empty object: that is how a call with nothing to say is sent by some."""
    shown = []
    for m in messages:
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                function = dict(c.get("function") or {})
                said = function.get("arguments")
                if said is None or isinstance(said, str) and not said.strip():
                    function["arguments"] = {}
                elif isinstance(said, str):
                    try:
                        function["arguments"] = json.loads(said)
                    except json.JSONDecodeError:
                        pass  # left as given: the model wrote it so
                calls.append({**c, "function": function})
            m = {**m, "tool_calls": calls, "content": m.get("content") or ""}
        shown.append(m)
    return shown
