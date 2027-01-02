"""Writing a call to a tool within its grammar: at each step, the tokens that keep what is written a call its format
reads back (``tool_calls``), with a function the request gave and the parameters its schema has.

A grammar works on bytes, not text: a token may hold part of a character. What is written is cut into phases (a fixed
piece of the format, a choice among names, a value of one type), each a small machine of its own whose state does not
depend on the call around it. So which tokens stay inside a phase from a given point is worked out once for that point
and kept (``Masks``), whatever call it is part of; only the few tokens that run past the phase's end are tried against
what follows. A call's state is (phase, where in it, the call so far)."""

from __future__ import annotations

import functools
import json
import re
from collections import OrderedDict
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from .byte_pattern import BytePattern, Unsupported

_TEXT_LOUD, _JSON_LOUD, _QUOTED_LOUD = re.compile(rb"<"), re.compile(rb'[\[\]{}"]'), re.compile(rb'["\\]')

GRAMMAR_VERSION = 5  # 2: a string's schema pattern is held to; 3: Gemma 4's calls too; 4: Muse Glimmer's; 5: GLM's


class Phase(Protocol):
    def takes(self, mark: bytes) -> bool:
        """Whether ``mark``, one of the model's own (a special token), may be written in it where its bytes fit: any in
        a fixed piece of the format; in a value, text of the caller's own, none but what the format ends it with."""
        ...

    def first(self) -> Hashable:
        """Where the phase begins."""
        ...

    def step(self, at: Hashable, byte: int) -> Hashable | None:
        """Where it is after one more byte, or None where the byte cannot come here."""
        ...

    def done(self, at: Hashable) -> bool:
        """Whether the phase is over: the next byte belongs to what follows."""
        ...

    def quiet(self, at: Hashable) -> re.Pattern | None:
        """Where most bytes change nothing: the bytes that may (a token without any stays inside, where it is), or
        None."""
        ...


@dataclass(frozen=True)
class Literal:
    """A fixed piece of the format."""

    text: bytes

    def takes(self, mark: bytes) -> bool:
        return True

    def first(self) -> int:
        return 0

    def step(self, at: int, byte: int) -> int | None:
        return at + 1 if at < len(self.text) and self.text[at] == byte else None

    def done(self, at: int) -> bool:
        return at == len(self.text)

    def quiet(self, at: int) -> None:
        return None


@dataclass(frozen=True)
class Choice:
    """One of a few pieces, none the start of another (each ends in what cannot be in a name: ``>`` or a new line)."""

    options: tuple[bytes, ...]

    def takes(self, mark: bytes) -> bool:
        return True

    def first(self) -> bytes:
        return b""

    def step(self, at: bytes, byte: int) -> bytes | None:
        longer = at + bytes((byte,))
        return longer if any(o.startswith(longer) for o in self.options) else None

    def done(self, at: bytes) -> bool:
        return at in self.options

    def quiet(self, at: bytes) -> None:
        return None


@dataclass(frozen=True)
class Text:
    """A string value, as it stands: any text but the format's closing marks, which the reader would take for the end
    (``never``: ``</function>``; b"" where none is) or for the value's end (``ends``: ``</parameter>``, which is how it
    ends here). Where it is: how much of one of the marks has just been written."""

    ends: bytes = b"</parameter>"
    never: bytes = b"</function>"

    def takes(self, mark: bytes) -> bool:
        return mark == self.ends  # (where the closing tag is a token of the model's own)

    def first(self) -> bytes:
        return b""

    def step(self, at: bytes, byte: int) -> bytes | None:
        if at == self.ends:
            return None  # over
        longer = at + bytes((byte,))
        if longer == self.never:
            return None
        if self.ends.startswith(longer) or self.never.startswith(longer):
            return longer
        return b"<" if byte == 0x3C else b""  # the marks hold "<" only at their start

    def done(self, at: bytes) -> bool:
        return at == self.ends

    def quiet(self, at: bytes) -> re.Pattern | None:
        return _TEXT_LOUD if at == b"" else None  # away from any closing mark, only "<" begins one


_DIGIT, _NONZERO = frozenset(b"0123456789"), frozenset(b"123456789")
_NUMBER_MOVES = {  # where a JSON number is -> ((the bytes that may come, where they lead), …)
    "start": ((b"-", "sign"), (b"0", "zero"), (_NONZERO, "int")),
    "sign": ((b"0", "zero"), (_NONZERO, "int")),
    "zero": ((b".", "dot"), (b"eE", "e")),
    "int": ((_DIGIT, "int"), (b".", "dot"), (b"eE", "e")),
    "dot": ((_DIGIT, "frac"),),
    "frac": ((_DIGIT, "frac"), (b"eE", "e")),
    "e": ((b"+-", "esign"), (_DIGIT, "exp")),
    "esign": ((_DIGIT, "exp"),),
    "exp": ((_DIGIT, "exp"),),
}
_NUMBER_COMPLETE = frozenset({"zero", "int", "frac", "exp"})  # where what is written is a number already


def _number(at: str, byte: int, whole: bool) -> str | None:
    """Where a JSON number (``whole``: one with neither a fraction nor an exponent) is after one more byte of it."""
    for allowed, then in _NUMBER_MOVES[at]:
        if byte in allowed and not (whole and then in ("dot", "e")):
            return then
    return None


@dataclass(frozen=True)
class Number:
    """A JSON number (``integer``: whole only), ended by the new line before ``</parameter>`` (``last``: the byte that ends it)."""

    whole: bool
    last: int = 0x0A

    def takes(self, mark: bytes) -> bool:
        return mark[0] == self.last  # (a closing tag that is a token of the model's own: what follows says which)

    def first(self) -> str:
        return "start"

    def step(self, at: str, byte: int) -> str | None:
        if at == "end":
            return None
        return "end" if byte == self.last and at in _NUMBER_COMPLETE else _number(at, byte, self.whole)

    def done(self, at: str) -> bool:
        return at == "end"

    def quiet(self, at: str) -> None:
        return None


@dataclass(frozen=True)
class Patterned:
    """A string value held to its schema's ``pattern`` (``byte_pattern``), ended by the new line before
    ``</parameter>``; never holding the format's closing marks, as ``Text``. Where it is: where the pattern's machine
    is (None once the value is over) and how much of a closing mark has just been written. The same for the same
    pattern, whatever request it came in."""

    pattern: str

    def takes(self, mark: bytes) -> bool:
        return False

    def first(self) -> tuple[frozenset | None, bytes]:
        return BytePattern.of(self.pattern).start, b""

    def step(self, at: tuple[frozenset | None, bytes], byte: int) -> tuple[frozenset | None, bytes] | None:
        machine, mark = at
        if machine is None:
            return None
        if byte == 0x0A:
            return (None, b"") if BytePattern.of(self.pattern).accepts(machine) else None
        moved = BytePattern.of(self.pattern).step(machine, byte)
        if moved is None:
            return None
        longer = mark + bytes((byte,))
        if longer in (Text.ends, Text.never):
            return None
        if Text.ends.startswith(longer) or Text.never.startswith(longer):
            return moved, longer
        return moved, (b"<" if byte == 0x3C else b"")

    def done(self, at: tuple[frozenset | None, bytes]) -> bool:
        return at[0] is None

    def quiet(self, at: tuple[frozenset | None, bytes]) -> re.Pattern | None:
        machine, mark = at
        if machine is None or mark:
            return None
        return _loud(BytePattern.of(self.pattern), machine)


@functools.lru_cache(maxsize=4096)
def _loud(pattern: BytePattern, machine: frozenset) -> re.Pattern | None:
    """The bytes that move ``pattern`` away from ``machine``, with the new line and "<" (which may begin a closing
    mark), as a class; None where every byte does (a token is then tried byte by byte anyway)."""
    staying = pattern.staying(machine) - {0x0A, 0x3C}
    if not staying:
        return None
    return re.compile(b"[" + b"".join(re.escape(bytes((b,))) for b in range(256) if b not in staying) + b"]")


@dataclass(frozen=True)
class Json:
    """An ``object`` or ``array``: balanced brackets with JSON strings in them (not yet held to the schema's own
    shape). Where it is: the brackets open, and "" outside a string, "q" in one, "e" after a backslash in one, "x"
    once the last bracket is closed."""

    _PAIRS = {ord("}"): "{", ord("]"): "["}

    def takes(self, mark: bytes) -> bool:
        return False

    def first(self) -> tuple[str, str]:
        return "", ""

    def step(self, at: tuple[str, str], byte: int) -> tuple[str, str] | None:
        stack, mode = at
        if mode == "x":
            return None
        if not stack:
            return (chr(byte), "") if byte in b"{[" else None
        if mode == "e":
            return stack, "q"
        if mode == "q":
            return stack, ("" if byte == ord('"') else "e" if byte == ord("\\") else "q")
        if byte == ord('"'):
            return stack, "q"
        if byte in b"{[":
            return stack + chr(byte), ""
        if byte in self._PAIRS:
            if self._PAIRS[byte] != stack[-1]:
                return None
            return (stack[:-1], "x") if len(stack) == 1 else (stack[:-1], "")
        return at

    def done(self, at: tuple[str, str]) -> bool:
        return at[1] == "x"

    def quiet(self, at: tuple[str, str]) -> re.Pattern | None:
        if not at[0]:
            return None
        # Inside brackets: only a bracket or a quote; inside a JSON string, a quote or a backslash.
        return {"": _JSON_LOUD, "q": _QUOTED_LOUD}.get(at[1])


class _End:

    def takes(self, mark: bytes) -> bool:
        return False

    def first(self) -> None:
        return None

    def step(self, at, byte):
        return None

    def done(self, at) -> bool:
        return False

    def quiet(self, at) -> None:
        return None


END = _End()


@dataclass(frozen=True)
class State:
    phase: Phase
    at: Hashable
    call: tuple  # the call so far, as the grammar keeps it

    def key(self) -> Hashable:
        """The same key, the same tokens allowed."""
        return self.phase, self.at, self.call


class Grammar(Protocol):
    key: Hashable  # the same key, the same calls allowed (what a state's set of tokens is kept under, with the state)

    def begin(self, required: bool = False) -> State:
        """Just after the token that opens a call is chosen. ``required``: a call must follow, where that token may
        open something else too."""
        ...

    def follow(self, phase: Phase, at: Hashable, call: tuple) -> State:
        """What comes once a phase is over."""
        ...


def feed(grammar: Grammar, state: State, data: bytes) -> State | None:
    """The state after these bytes, or None where they cannot be written here."""
    phase, at, call = state.phase, state.at, state.call
    for byte in data:
        at = phase.step(at, byte)
        if at is None:
            return None
        if phase.done(at):
            state = grammar.follow(phase, at, call)
            phase, at, call = state.phase, state.at, state.call
    return State(phase, at, call)


def ended(state: State) -> bool:
    return state.phase is END


TERM = b"</parameter>\n"


class _OfTools:
    """The functions a request gave, as a grammar of calls holds to them: their names, and each one's parameters with
    their schemas and which are required."""

    def __init__(self, tools: Sequence[Mapping]):
        self.functions: dict[str, tuple[dict, frozenset]] = {}
        for tool in tools:
            function = tool.get("function") or {}
            name = function.get("name")
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.\-]+", name):
                raise ValueError(f"a tool's name is letters, digits, '_', '.', '-': {name!r}")
            schema = function.get("parameters") or {}
            properties = schema.get("properties") or {}
            for parameter in properties:
                if not re.fullmatch(r"[A-Za-z0-9_.\-]+", parameter):
                    raise ValueError(f"{name}: a parameter's name is letters, digits, '_', '.', '-': {parameter!r}")
            if not isinstance(schema.get("required") or [], list) or not all(
                    said is None or isinstance(said, Mapping) and isinstance(said.get("enum") or [], list) for said in properties.values()):
                raise ValueError(f"{name}: its schema is not one a value can be held to here")
            self.functions[name] = (properties, frozenset(schema.get("required") or ()) & frozenset(properties))
        if not self.functions:
            raise ValueError("no tools to call")
        # Parameters whose pattern is not read here: their values are written as any string (said in the record).
        self.loose = tuple(f"{n}.{p}" for n, (properties, _) in sorted(self.functions.items())
                           for p, schema in sorted(properties.items()) if _pattern_of(schema or {}) is False)
        # What the calls may be, whatever order the tools came in: two requests with the same have the same sets.
        self.key = json.dumps({n: [p, sorted(r)] for n, (p, r) in sorted(self.functions.items())}, sort_keys=True, default=str)


class FunctionGrammar(_OfTools):
    """``FunctionTags``' calls (Qwen3.6, Qwen4) as their template writes them::

        <tool_call>
        <function=NAME>
        <parameter=NAME>
        VALUE
        </parameter>
        </function>
        </tool_call>

    A function the request gave; its parameters in any order (models do not keep the schema's), each once, the
    required ones before ``</function>``; a value by its schema's type."""

    def begin(self, required: bool = False) -> State:
        return State(Literal(b"\n<function="), 0, ("open",))

    def follow(self, phase: Phase, at: Hashable, call: tuple) -> State:
        stage = call[0]
        if stage == "open":
            return _choice(tuple(n.encode() + b">\n" for n in sorted(self.functions)), ("function",))
        if stage == "function":
            return self._parameters(at[:-2].decode(), frozenset())
        if stage == "parameters":
            function, written = call[1], call[2]
            if at == b"<parameter=":
                properties = self.functions[function][0]
                left = sorted(p for p in properties if p not in written)
                return _choice(tuple(p.encode() + b">\n" for p in left), ("name", function, written))
            return State(END, None, ("end", function))
        if stage == "name":
            function, written = call[1], call[2]
            parameter = at[:-2].decode()
            schema = self.functions[function][0][parameter] or {}
            return self._value(schema, ("value", function, written | {parameter}))
        if stage == "value":
            function, written = call[1], call[2]
            if isinstance(phase, Text):
                return State(Literal(b"\n"), 0, ("tail", function, written))
            if isinstance(phase, Json):
                return State(Literal(b"\n" + TERM), 0, ("tail", function, written))
            return State(Literal(TERM), 0, ("tail", function, written))  # a number, or a choice: its new line written
        if stage == "tail":
            return self._parameters(call[1], call[2])
        raise AssertionError(call)

    def _parameters(self, function: str, written: frozenset) -> State:
        properties, required = self.functions[function]
        options = ((b"<parameter=",) if set(properties) - written else ()) + ((b"</function>\n</tool_call>",) if required <= written else ())
        return _choice(options, ("parameters", function, written))

    @staticmethod
    def _value(schema: Mapping, call: tuple) -> State:
        kind = schema.get("type")
        if "enum" in schema and schema["enum"]:
            written = tuple((v if isinstance(v, str) else _json_of(v)).encode() + b"\n" for v in schema["enum"])
            phase: Phase = Choice(written)
        elif kind == "boolean":
            phase = Choice((b"true\n", b"false\n"))
        elif kind == "integer":
            phase = Number(True)
        elif kind == "number":
            phase = Number(False)
        elif kind in ("object", "array"):
            phase = Json()
        elif _pattern_of(schema):
            phase = Patterned(schema["pattern"])
        else:
            phase = Text()  # a string, or a type this does not hold the value to (a list of types, none said)
        return State(phase, phase.first(), call)


QUOTE, CLOSE = b'<|"|>', b"<tool_call|>"  # Gemma 4's marks around a string, and where its call ends
_KINDS = frozenset({"string", "integer", "number", "boolean", "null", "object", "array"})
_WORDS = ((b"true", "boolean"), (b"false", "boolean"), (b"null", "null"))
_IN_NO_KEY = frozenset(b"{}[],")  # what the reader takes no key with, quoted or not
_IN_NO_BARE_KEY = frozenset(range(0x21)) | _IN_NO_KEY | frozenset(b':<"')
_KEY_LOUD, _QUOTED_KEY_LOUD = re.compile(rb'[\x00-\x20{}\[\],:<"]'), re.compile(rb"[<{}\[\],]")


@dataclass(frozen=True)
class Braced:
    """A value in Gemma 4's notation (``tool_calls.BracedCalls``): a string between two ``<|"|>``, nothing in it escaped;
    ``{key:value,…}``, a key bare or between the same marks; ``[value,…]``; a number, ``true``, ``false``, ``null``
    bare. Of one of ``kinds`` (JSON Schema's types; what an object or a list holds is of any), over with the byte
    after it, one of ``ends``. Where it is: the brackets open, what is being written there, and how far that is."""

    kinds: frozenset[str]
    ends: bytes

    def takes(self, mark: bytes) -> bool:
        return mark == QUOTE

    def first(self) -> tuple[str, str, Hashable]:
        return "", "value", ""

    def step(self, at: tuple[str, str, Hashable], byte: int) -> tuple[str, str, Hashable] | None:
        stack, mode, so_far = at
        if mode in ("value", "item"):  # ("item": a list's first, where it may also close)
            return self._closed(stack) if mode == "item" and byte == 0x5D else self._begun(stack, byte)
        if mode == "opening":  # a string's first mark
            if byte != QUOTE[so_far]:
                return None
            return (stack, "opening", so_far + 1) if so_far + 1 < len(QUOTE) else (stack, "string", 0)
        if mode == "string":
            matched = _matched(QUOTE, so_far, byte)
            return (stack, "string", matched) if matched < len(QUOTE) else (stack, "after", "")
        if mode == "number":
            moved = _number(so_far, byte, self._whole(stack))
            if moved is not None:
                return stack, "number", moved
            return self._after(stack, byte) if so_far in _NUMBER_COMPLETE else None
        if mode == "word":
            longer = so_far + bytes((byte,))
            if any(word == longer for word, _ in _WORDS):
                return stack, "after", ""
            return (stack, "word", longer) if any(word.startswith(longer) for word, _ in _WORDS) else None
        if mode == "after":
            return self._after(stack, byte)
        if mode in ("key", "member"):  # ("member": an object's first, where it may also close)
            if mode == "member" and byte == 0x7D:
                return self._closed(stack)
            if byte == QUOTE[0]:
                return stack, "opening key", 1
            return None if byte in _IN_NO_BARE_KEY else (stack, "bare key", "")
        if mode == "bare key":
            return (stack, "value", "") if byte == 0x3A else None if byte in _IN_NO_BARE_KEY else at
        if mode == "opening key":
            if byte != QUOTE[so_far]:
                return None
            return (stack, "opening key", so_far + 1) if so_far + 1 < len(QUOTE) else (stack, "quoted key", (0, False))
        if mode == "quoted key":
            matched, some = so_far  # (how much of the closing mark; whether the key has any text before it)
            if byte in _IN_NO_KEY:
                return None
            now = _matched(QUOTE, matched, byte)
            if now == len(QUOTE):
                return (stack, "colon", "") if some else None
            return stack, "quoted key", (now, some or now != matched + 1)
        if mode == "colon":
            return (stack, "value", "") if byte == 0x3A else None
        return None  # over

    def done(self, at: tuple[str, str, Hashable]) -> bool:
        return at[1] == "over"

    def quiet(self, at: tuple[str, str, Hashable]) -> re.Pattern | None:
        _, mode, so_far = at
        if mode == "string" and so_far == 0:
            return _TEXT_LOUD
        if mode == "bare key":
            return _KEY_LOUD
        return _QUOTED_KEY_LOUD if mode == "quoted key" and so_far == (0, True) else None

    def _whole(self, stack: str) -> bool:
        return not stack and "number" not in self.kinds

    def _begun(self, stack: str, byte: int) -> tuple[str, str, Hashable] | None:
        kinds = _KINDS if stack else self.kinds
        if byte == QUOTE[0]:
            return (stack, "opening", 1) if "string" in kinds else None
        if byte == 0x7B:
            return (stack + "{", "member", "") if "object" in kinds else None
        if byte == 0x5B:
            return (stack + "[", "item", "") if "array" in kinds else None
        for word, kind in _WORDS:
            if word[0] == byte and kind in kinds:
                return stack, "word", word[:1]
        moved = _number("start", byte, self._whole(stack)) if kinds & {"integer", "number"} else None
        return (stack, "number", moved) if moved is not None else None

    def _after(self, stack: str, byte: int) -> tuple[str, str, Hashable] | None:
        """A value has just been written whole."""
        if not stack:
            return ("", "over", bytes((byte,))) if byte in self.ends else None
        if byte == 0x2C:
            return stack, "key" if stack[-1] == "{" else "value", ""
        return self._closed(stack) if byte == (0x7D if stack[-1] == "{" else 0x5D) else None

    @staticmethod
    def _closed(stack: str) -> tuple[str, str, Hashable]:
        return stack[:-1], "after", ""


def _matched(mark: bytes, matched: int, byte: int) -> int:
    """How much of ``mark`` has just been written, after one more byte (its first byte comes in it only there)."""
    return matched + 1 if byte == mark[matched] else 1 if byte == mark[0] else 0


@dataclass(frozen=True)
class QuotedPattern:
    """A string held to its schema's ``pattern``, up to the end of the mark that closes it (``closing``: Gemma's second
    ``<|"|>``, or a closing tag; its first byte comes in it only at its start). Where it is:
    where the pattern's machine is (None where no value goes on), how much of the closing mark has just been written,
    and whether the value before that mark matches."""

    pattern: str
    closing: bytes = QUOTE

    def takes(self, mark: bytes) -> bool:
        return mark == self.closing

    def first(self) -> tuple[frozenset | None, int, bool]:
        return BytePattern.of(self.pattern).start, 0, False

    def step(self, at: tuple[frozenset | None, int, bool], byte: int) -> tuple[frozenset | None, int, bool] | None:
        machine, matched, whole = at
        if matched == len(self.closing):
            return None  # over
        pattern, now = BytePattern.of(self.pattern), _matched(self.closing, matched, byte)
        if now == 1:
            whole = machine is not None and pattern.accepts(machine)
        elif now == 0:
            whole = False
        if now == len(self.closing):
            return (None, now, True) if whole else None
        moved = pattern.step(machine, byte) if machine is not None else None
        return (moved, now, whole) if moved is not None or whole else None

    def done(self, at: tuple[frozenset | None, int, bool]) -> bool:
        return at[1] == len(self.closing)

    def quiet(self, at: tuple[frozenset | None, int, bool]) -> re.Pattern | None:
        return _loud(BytePattern.of(self.pattern), at[0]) if at[1] == 0 else None


class BracedGrammar(_OfTools):
    """``BracedCalls``' calls (Gemma 4) as its template writes them: ``call:NAME{KEY:VALUE,…}<tool_call|>``, with no
    blanks between. A function the request gave; its parameters in any order, each once, the required ones before the
    closing brace; a value of its schema's type (of one of them, where it has several; of any, where it says none),
    written as ``Braced`` says."""

    def __init__(self, tools: Sequence[Mapping]):
        super().__init__(tools)
        for properties, _ in self.functions.values():
            for schema in properties.values():
                _choices_of(schema or {})  # (one that cannot be written is refused here, not while writing)

    def begin(self, required: bool = False) -> State:
        return State(Literal(b"call:"), 0, ("open",))

    def follow(self, phase: Phase, at: Hashable, call: tuple) -> State:
        stage = call[0]
        if stage == "open":
            return _choice(tuple(n.encode() + b"{" for n in sorted(self.functions)), ("function",))
        if stage == "function":
            function = at[:-1].decode()
            return self._parameter(function, frozenset(), closes=not self.functions[function][1])
        function = call[1]
        if stage == "close":
            return State(END, None, ("end", function))
        if stage == "parameter" and at != b"}":
            return self._value(function, at[:-1].decode(), call[2])
        if stage == "quote":
            phase = QuotedPattern(self.functions[function][0][call[3]]["pattern"])
            return State(phase, phase.first(), ("quoted", function, call[2]))
        if stage == "quoted":
            return _choice(tuple(bytes((b,)) for b in self._ends(function, call[2])), ("value", function, call[2]))
        if stage == "value" and (at[-1] if isinstance(phase, Braced) else at[-1:]) == b",":
            return self._parameter(function, call[2], closes=False)
        if stage in ("parameter", "value"):  # the closing brace is written
            return State(Literal(CLOSE), 0, ("close", function))
        raise AssertionError(call)

    def _parameter(self, function: str, written: frozenset, closes: bool) -> State:
        left = sorted(set(self.functions[function][0]) - written)
        return _choice((*(p.encode() + b":" for p in left), *((b"}",) if closes else ())), ("parameter", function, written))

    def _ends(self, function: str, written: frozenset) -> bytes:
        """What may come after a value: a comma where a parameter is left, the brace where none left is required."""
        properties, required = self.functions[function]
        return (b"," if set(properties) - written else b"") + (b"}" if required <= written else b"")

    def _value(self, function: str, parameter: str, before: frozenset) -> State:
        schema, written = self.functions[function][0][parameter] or {}, before | {parameter}
        ends, call = self._ends(function, written), ("value", function, written)
        choices = _choices_of(schema)
        if choices:
            return _choice(tuple(c + bytes((b,)) for c in choices for b in ends), call)
        if _pattern_of(schema):  # (held to it even where the schema would take null too)
            return State(Literal(QUOTE), 0, ("quote", function, written, parameter))
        phase = Braced(_kinds_of(schema), ends)
        return State(phase, phase.first(), call)


MESSAGE, CALL_ENDS = b"<|message|>", b"</atem:invoke>\n</atem:function_calls>"
_NOT_TOOLS = frozenset({"self", "user", "commentary"})  # whom else Muse Glimmer writes to


class _BetweenTags(_OfTools):
    """Calls whose values stand right up against their tags (``closing``: the one a value ends at), a string as it is
    and anything else as JSON."""

    closing: bytes

    def __init__(self, tools: Sequence[Mapping]):
        super().__init__(tools)
        for properties, _ in self.functions.values():
            for schema in properties.values():
                self._choices(schema or {})  # (one that cannot be written makes no grammar, now and not halfway in a call)

    def _choices(self, schema: Mapping) -> tuple[bytes, ...]:
        """A schema's ``enum`` as it is written, each with the closing tag; ``ValueError`` for a value that holds it."""
        written = [(v if isinstance(v, str) else _json_of(v)).encode() for v in schema.get("enum") or ()]
        if any(self.closing in v for v in written):
            raise ValueError(f"a value that holds the tag values end with cannot be written: {schema['enum']!r}")
        return tuple(dict.fromkeys(v + self.closing for v in written))

    def _value(self, schema: Mapping, call: tuple) -> State:
        kind, choices = schema.get("type"), self._choices(schema)
        if choices:
            phase: Phase = Choice(choices)
        elif kind == "boolean":
            phase = Choice((b"true" + self.closing, b"false" + self.closing))
        elif kind in ("integer", "number"):
            phase = Number(kind == "integer", self.closing[0])
        elif kind in ("object", "array"):
            phase = Json()
        elif _pattern_of(schema):
            phase = QuotedPattern(schema["pattern"], self.closing)
        else:
            phase = Text(self.closing, b"")  # a string, or a type this does not hold the value to
        return State(phase, phase.first(), call)

    def _unclosed(self, phase: Phase) -> bytes:
        """What is left to write of the closing tag after what ended a value."""
        return self.closing if isinstance(phase, Json) else self.closing[1:] if isinstance(phase, Number) else b""


class KeyValueGrammar(_BetweenTags):
    """``KeyValueTags``' calls (GLM) as their template writes them, nothing between the tags::

        <tool_call>NAME<arg_key>NAME</arg_key><arg_value>VALUE</arg_value></tool_call>"""

    closing, KEY, KEY_ENDS, CALL_ENDS = b"</arg_value>", b"<arg_key>", b"</arg_key><arg_value>", b"</tool_call>"

    def begin(self, required: bool = False) -> State:
        return _choice(tuple(n.encode() + then for n in sorted(self.functions) for then in self._next(n, frozenset())), ("function",))

    def _next(self, function: str, written: frozenset) -> tuple[bytes, ...]:
        properties, required = self.functions[function]
        return ((self.KEY,) if set(properties) - written else ()) + ((self.CALL_ENDS,) if required <= written else ())

    def follow(self, phase: Phase, at: Hashable, call: tuple) -> State:
        stage = call[0]
        if stage == "value":
            function, written = call[1], call[2]
            rest = self._unclosed(phase)
            if rest:
                return State(Literal(rest), 0, ("closed", function, written))
            return _choice(self._next(function, written), ("next", function, written))
        if stage == "closed":
            return _choice(self._next(call[1], call[2]), ("next", call[1], call[2]))
        if stage == "name":
            function, parameter = call[1], at[:-len(self.KEY_ENDS)].decode()
            return self._value(self.functions[function][0][parameter] or {}, ("value", function, call[2] | {parameter}))
        ends = at.endswith(self.CALL_ENDS)
        function, written = (at[:-len(self.CALL_ENDS if ends else self.KEY)].decode(), frozenset()) if stage == "function" else call[1:]
        if ends:
            return State(END, None, ("end", function))
        left = sorted(p for p in self.functions[function][0] if p not in written)
        return _choice(tuple(p.encode() + self.KEY_ENDS for p in left), ("name", function, written))


class AddressedGrammar(_BetweenTags):
    """``AddressedCalls``' calls (Muse Glimmer) as its template writes them, from the mark that opens a message::

        <|start|>assistant to=NAME<|message|><atem:function_calls>
        <atem:invoke name="NAME">
        <atem:parameter name="NAME">VALUE</atem:parameter>
        </atem:invoke>
        </atem:function_calls>

    The call's own tags are plain text to its tokenizer, but a message is opened by a mark, and whom it is to says
    whether it is a call. So the grammar holds every message's head: one to itself or to the user is the model's own
    from there on (none such where a call is ``required``), one to a tool is a call to that tool, its parameters as
    ``FunctionGrammar`` has them."""

    closing = b"</atem:parameter>"

    def __init__(self, tools: Sequence[Mapping]):
        super().__init__(tools)
        if _NOT_TOOLS & set(self.functions):
            raise ValueError(f"a tool named as someone else the model writes to: {sorted(_NOT_TOOLS & set(self.functions))}")

    def begin(self, required: bool = False) -> State:
        return State(Literal(b"assistant to="), 0, ("head", required))

    def follow(self, phase: Phase, at: Hashable, call: tuple) -> State:
        stage = call[0]
        if stage == "head":
            return _choice(tuple(n.encode() + MESSAGE for n in sorted(self.functions) + ([] if call[1] else sorted(_NOT_TOOLS))), ("to",))
        if stage == "to":
            name = at[:-len(MESSAGE)].decode()
            if name in _NOT_TOOLS:
                return State(END, None, ("end", name))
            return State(Literal(b'<atem:function_calls>\n<atem:invoke name="' + name.encode() + b'">\n'), 0, ("tail", name, frozenset()))
        function, written = call[1], call[2] if len(call) > 2 else frozenset()
        if stage == "tail":
            properties, required = self.functions[function]
            options = ((b'<atem:parameter name="',) if set(properties) - written else ()) + ((CALL_ENDS,) if required <= written else ())
            return _choice(options, ("parameters", function, written))
        if stage == "parameters":
            if at == CALL_ENDS:
                return State(END, None, ("end", function))
            left = sorted(p for p in self.functions[function][0] if p not in written)
            return _choice(tuple(p.encode() + b'">' for p in left), ("name", function, written))
        if stage == "name":
            parameter = at[:-2].decode()
            return self._value(self.functions[function][0][parameter] or {}, ("value", function, written | {parameter}))
        if stage == "value":  # what is left of the closing tag, after what ended the value
            return State(Literal(self._unclosed(phase) + b"\n"), 0, ("tail", function, written))
        raise AssertionError(call)


def _choice(options: tuple[bytes, ...], call: tuple) -> State:
    phase = Choice(options)
    return State(phase, phase.first(), call)


def _kinds_of(schema: Mapping) -> frozenset[str]:
    """The types a schema lets a value have: all of them where it says none, or one that is not JSON Schema's."""
    said = schema.get("type")
    kinds = frozenset([said] if isinstance(said, str) else said or ())
    if not kinds or not kinds <= _KINDS:
        return _KINDS
    return kinds | {"null"} if schema.get("nullable") else kinds


def _choices_of(schema: Mapping) -> tuple[bytes, ...]:
    """A schema's ``enum`` in Gemma's notation, each once; none where it has no ``enum``."""
    values = list(schema.get("enum") or ())
    if values and schema.get("nullable"):
        values.append(None)
    return tuple(dict.fromkeys(_braced(v) for v in values))


def _braced(value) -> bytes:
    """A value in Gemma's notation; ``ValueError`` for one it cannot write (a string with its own mark in it)."""
    if isinstance(value, str):
        if QUOTE in value.encode():
            raise ValueError(f"a string that holds the mark strings end with cannot be written: {value!r}")
        return QUOTE + value.encode() + QUOTE
    if isinstance(value, Mapping):
        if any(not k or _IN_NO_KEY & set(k.encode()) for k in value):
            raise ValueError(f"an object's key that cannot be written: {sorted(value)!r}")
        return b"{" + b",".join((_braced(k) if _IN_NO_BARE_KEY & set(k.encode()) else k.encode()) + b":" + _braced(v) for k, v in value.items()) + b"}"
    if isinstance(value, (list, tuple)):
        return b"[" + b",".join(_braced(v) for v in value) + b"]"
    return _json_of(value).encode()


def _pattern_of(schema: Mapping) -> bool | None:
    """Whether a value is held to its schema's pattern: None where it has none (or is not a string's), False where it
    is one this does not read."""
    pattern = schema.get("pattern")
    if not isinstance(pattern, str) or schema.get("type", "string") != "string" or schema.get("enum"):
        return None
    try:
        BytePattern.of(pattern)
    except Unsupported:
        return False
    return True


def _json_of(value) -> str:
    return json.dumps(value, ensure_ascii=False)


class _Kept(OrderedDict):
    """At most ``most`` entries: the one used longest ago goes first."""

    def __init__(self, most: int):
        super().__init__()
        self.most = most

    def get(self, key, default=None):
        if key in self:
            self.move_to_end(key)
            return self[key]
        return default

    def put(self, key, value):
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.most:
            self.popitem(last=False)
        return value


class Masks:
    """Which tokens are allowed in a state, as ``Allowed`` takes them: one bit a token, ``size`` bits (the tokens the
    model scores), the bits of tokens that spell nothing 0. ``tokens``: the bytes each token spells, None for one that
    spells none; ``special``: the model's own marks (written only where the format itself has them). Kept for the
    life of a tokenizer: what stays inside a phase from a point, a set a point; a state's set, a set a state."""

    # How many sets are kept: a set is a bit a token (some 31 KB for 250,000 tokens).
    KEPT_PHASES, KEPT_STATES = 2048, 1024

    def __init__(self, tokens: Sequence[bytes | None], special: frozenset[int], size: int):
        tokens = list(tokens[:size])  # a token past those the model scores is never chosen: it spells nothing here
        self.tokens, self.special, self.size = tokens, special & frozenset(range(len(tokens))), size
        self._by_first: dict[int, list[int]] = {}
        for t, spelled in enumerate(tokens):
            if spelled and t not in special:
                self._by_first.setdefault(spelled[0], []).append(t)
        # What stays inside a phase from a point depends on nothing else, so it is kept for any grammar; a state's
        # set depends on what follows the phase too, so it is kept under the grammar's key with the state.
        self._inside = _Kept(self.KEPT_PHASES)
        self._sets = _Kept(self.KEPT_STATES)
        self._single = _Kept(self.KEPT_STATES)

    def allowed(self, grammar: Grammar, state: State) -> bytes:
        key = (grammar.key, state.key())
        found = self._sets.get(key)
        if found is None:
            inside, leaving = self._phase(state.phase, state.at)
            mask = bytearray(inside)
            for t, at, rest in leaving:
                if feed(grammar, grammar.follow(state.phase, at, state.call), rest) is not None:
                    mask[t >> 3] |= 1 << (t & 7)
            found = self._sets.put(key, bytes(mask))
        return found

    def only(self, grammar: Grammar, state: State) -> int | None:
        """The one token allowed, where only one is."""
        key = (grammar.key, state.key())
        if key not in self._single:
            mask, one = self.allowed(grammar, state), None
            for i, byte in enumerate(mask):
                if byte:
                    if one is not None or byte & (byte - 1):
                        one = None
                        break
                    one = i * 8 + byte.bit_length() - 1
            return self._single.put(key, one)
        return self._single.get(key)

    def _phase(self, phase: Phase, at: Hashable) -> tuple[bytearray, list]:
        """The tokens that stay inside ``phase`` from ``at`` (a set), and those that leave it on the way: (token,
        where the phase ended, the bytes after)."""
        key = (phase, at)
        found = self._inside.get(key)
        if found is not None:
            return found
        inside, leaving = bytearray((self.size + 7) // 8), []
        groups = [self._by_first[b] for b in self._by_first if phase.step(at, b) is not None]
        groups.append(sorted(t for t in self.special if (mark := self.tokens[t]) and phase.takes(mark) and phase.step(at, mark[0]) is not None))
        quiet = phase.quiet(at)
        for group in groups:
            for t in group:
                spelled = self.tokens[t]
                if quiet is not None and not quiet.search(spelled):
                    inside[t >> 3] |= 1 << (t & 7)
                    continue
                where = at
                for i, byte in enumerate(spelled):
                    where = phase.step(where, byte)
                    if where is None:
                        break
                    if phase.done(where):
                        leaving.append((t, where, spelled[i + 1:]))
                        break
                else:
                    inside[t >> 3] |= 1 << (t & 7)
        return self._inside.put(key, (inside, leaving))


class CallsWithin:
    """One answer's calls to tools written within their grammar (``coordinate.Within``): a call begins where the
    model writes the format's opening token outside its thinking; from there each token is one the grammar allows;
    once the call is complete the model writes by itself again (another call, or its end).

    ``sorting``: a new ``thinking.Sorting`` for this answer, or None for a model that does not think. What the device
    said it would have chosen instead (``chosen``) is counted: how many tokens went against it, and by how much at
    most (in 2^-12 of a score).

    ``must``: the answer calls a tool (the request requires it), and until one is begun the call's opening is written
    for the model where it would otherwise not come: where its answer begins (at the start, unless the prompt has
    opened the thinking, ``thinks``; else just after the token that closes the thinking, one of ``closes``); where it
    chooses to end, or to open a call, while still thinking (the thinking is closed for it first: a call is written
    in the answer, not the thinking); where it would end its answer without a call; and where its thinking has run to
    within ``reserve`` tokens of the answer's limit, so that the call has room. Where the answer's text is under way,
    ``ends_text`` is written before the opening (a model whose text is a message that a mark ends). Without ``must`` a call opened inside
    the thinking is the model's own writing and stays there."""

    narrows = True

    def __init__(self, grammar: Grammar, masks: Masks, opens: int, sorting=None, must: bool = False,
                 thinks: bool = False, closes: frozenset[int] = frozenset(), reserve: int = 0, ends_text: Sequence[int] = ()):
        self.grammar, self.masks, self.opens, self._sorting = grammar, masks, frozenset({opens}), sorting
        self._opening, self._must, self._thinks, self._closes = opens, must, thinks, frozenset(closes)
        self.reserve = reserve if must else 0
        self._after_text = [*ends_text, opens]
        self._called = False
        self._before: list[int] = []  # what the answer wrote before it went on on another line
        self.chosen_under, self.against, self.most_against = 0, 0, 0

    @property
    def pending(self) -> bool:
        """A call is required and none has been begun."""
        return self._must and not self._called

    @property
    def checks(self) -> frozenset[int]:
        return self._closes if self.pending else frozenset()

    def _where(self, answer: Sequence[int]) -> str:
        """Where the answer stands: "thinking", "closed" (the thinking has just been closed) or "answering"."""
        if not answer:
            return "thinking" if self._thinks else "answering"
        sorter = self._sorting() if self._sorting is not None else None
        if sorter is None:
            return "answering"
        kinds = [sorter.sort(token) for token in answer]
        if kinds[-1] == "thinking":
            return "thinking"
        if kinds[-1] is None:  # a mark: the one that closes the thinking, or the one the model opened it with
            return "closed" if answer[-1] in self._closes else "thinking"
        return "answering"

    def _close_then_open(self) -> list[int] | None:
        return [min(self._closes), self._opening] if self._closes else None

    def forced(self, written: Sequence[int], left: int) -> list[int] | None:
        if not self.pending:
            return None
        answer = [*self._before, *written]
        if self._opened(answer):
            return None
        where = self._where(answer)
        if where == "closed" or (where == "answering" and not answer):
            return [self._opening]  # asked again (the job started again from the start), it is again: begun, it is not
        if left <= self.reserve:  # so near the limit that the call would not fit after more: written now
            return self._close_then_open() if where == "thinking" else list(self._after_text)
        return None

    def instead(self, written: Sequence[int], token: int) -> list[int] | None:
        if not self.pending:
            return None
        answer = [*self._before, *written]
        if self._opened(answer):
            return None
        where = self._where(answer)
        if token in self.opens:
            return self._close_then_open() if where == "thinking" else None  # opened in the answer: the model's own
        return self._close_then_open() if where == "thinking" else list(self._after_text)

    def carried(self, written: Sequence[int]) -> None:
        """The answer goes on on another line after ``written`` (all it wrote so far): what that line writes is read
        after it, so that the thinking is told apart from the start."""
        self._before = list(written)

    def _opened(self, answer: Sequence[int]) -> list[int]:
        """Where in the whole answer so far calls were opened outside the thinking."""
        sorter = self._sorting() if self._sorting is not None else None
        found = []
        for i, token in enumerate(answer):
            kind = sorter.sort(token) if sorter is not None else None
            if token in self.opens and kind != "thinking":
                found.append(i)
        return found

    def begin(self, written: Sequence[int]) -> State | None:
        answer = [*self._before, *written]
        if not written or len(answer) - 1 not in self._opened(answer):
            return None
        required, self._called = self.pending, True
        return self.grammar.begin(required)

    def open_after(self, answer: Sequence[int]) -> bool:
        """Whether the whole answer so far ends inside a call (opened, and not complete)."""
        opened = self._opened(answer)
        if not opened:
            return False
        state = self.grammar.begin()
        for token in answer[opened[-1] + 1:]:
            spelled = self.masks.tokens[token] if token < len(self.masks.tokens) else None
            state = feed(self.grammar, state, spelled or b"")
            if state is None or ended(state):
                return False
        return True

    def allowed(self, state: State):
        from .contract import Array
        mask = self.masks.allowed(self.grammar, state)
        return Array((len(mask),), "uint8", mask)

    def only(self, state: State) -> int | None:
        return self.masks.only(self.grammar, state)

    def after(self, state: State, token: int) -> State:
        spelled = self.masks.tokens[token] if token < len(self.masks.tokens) else None
        moved = feed(self.grammar, state, spelled) if spelled else None
        if moved is None:
            raise ValueError(f"token {token} was written where the grammar does not allow it")
        return moved

    def complete(self, state: State) -> bool:
        return ended(state)

    def chosen(self, unmasked) -> None:
        self.chosen_under += 1
        if unmasked is not None and unmasked[1] > unmasked[2]:
            self.against += 1
            self.most_against = max(self.most_against, unmasked[1] - unmasked[2])
