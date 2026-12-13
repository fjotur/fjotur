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

GRAMMAR_VERSION = 2  # 2: a string's schema pattern is held to


class Phase(Protocol):
    free: bool  # text of the caller's own (a value): marks of the model's own (special tokens) are never written in it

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
    free = False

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
    free = False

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
    (``</function>``) or for the value's end (``</parameter>``, which is how it ends here). Where it is: how much of
    one of the marks has just been written."""

    ENDS = b"</parameter>"
    NEVER = b"</function>"
    free = True

    def first(self) -> bytes:
        return b""

    def step(self, at: bytes, byte: int) -> bytes | None:
        if at == self.ENDS:
            return None  # over
        longer = at + bytes((byte,))
        if longer == self.NEVER:
            return None
        if self.ENDS.startswith(longer) or self.NEVER.startswith(longer):
            return longer
        return b"<" if byte == 0x3C else b""  # the marks hold "<" only at their start

    def done(self, at: bytes) -> bool:
        return at == self.ENDS

    def quiet(self, at: bytes) -> re.Pattern | None:
        return _TEXT_LOUD if at == b"" else None  # away from any closing mark, only "<" begins one


@dataclass(frozen=True)
class Number:
    """A JSON number (``integer``: whole only), ended by the new line before ``</parameter>``."""

    whole: bool
    free = True
    _DIGIT, _NONZERO = frozenset(b"0123456789"), frozenset(b"123456789")
    _MOVES = {  # where it is -> ((the bytes that may come, where they lead), …)
        "start": ((b"-", "sign"), (b"0", "zero"), (_NONZERO, "int")),
        "sign": ((b"0", "zero"), (_NONZERO, "int")),
        "zero": ((b".", "dot"), (b"eE", "e"), (b"\n", "end")),
        "int": ((_DIGIT, "int"), (b".", "dot"), (b"eE", "e"), (b"\n", "end")),
        "dot": ((_DIGIT, "frac"),),
        "frac": ((_DIGIT, "frac"), (b"eE", "e"), (b"\n", "end")),
        "e": ((b"+-", "esign"), (_DIGIT, "exp")),
        "esign": ((_DIGIT, "exp"),),
        "exp": ((_DIGIT, "exp"), (b"\n", "end")),
    }

    def first(self) -> str:
        return "start"

    def step(self, at: str, byte: int) -> str | None:
        for allowed, then in self._MOVES.get(at, ()):
            if byte in allowed and not (self.whole and then in ("dot", "e")):
                return then
        return None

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
    free = True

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
        if longer in (Text.ENDS, Text.NEVER):
            return None
        if Text.ENDS.startswith(longer) or Text.NEVER.startswith(longer):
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

    free = True
    _PAIRS = {ord("}"): "{", ord("]"): "["}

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
    free = False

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

    def begin(self) -> State:
        """Just after the token that opens a call is chosen."""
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


class FunctionGrammar:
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
            self.functions[name] = (properties, frozenset(schema.get("required") or ()) & frozenset(properties))
        if not self.functions:
            raise ValueError("no tools to call")
        # Parameters whose pattern is not read here: their values are written as any string (said in the record).
        self.loose = tuple(f"{n}.{p}" for n, (properties, _) in sorted(self.functions.items())
                           for p, schema in sorted(properties.items()) if _pattern_of(schema or {}) is False)
        # What the calls may be, whatever order the tools came in: two requests with the same have the same sets.
        self.key = json.dumps({n: [p, sorted(r)] for n, (p, r) in sorted(self.functions.items())}, sort_keys=True, default=str)

    def begin(self) -> State:
        return State(Literal(b"\n<function="), 0, ("open",))

    def follow(self, phase: Phase, at: Hashable, call: tuple) -> State:
        stage = call[0]
        if stage == "open":
            return self._choice(tuple(n.encode() + b">\n" for n in sorted(self.functions)), ("function",))
        if stage == "function":
            return self._parameters(at[:-2].decode(), frozenset())
        if stage == "parameters":
            function, written = call[1], call[2]
            if at == b"<parameter=":
                properties = self.functions[function][0]
                left = sorted(p for p in properties if p not in written)
                return self._choice(tuple(p.encode() + b">\n" for p in left), ("name", function, written))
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
        return self._choice(options, ("parameters", function, written))

    @staticmethod
    def _choice(options: tuple[bytes, ...], call: tuple) -> State:
        phase = Choice(options)
        return State(phase, phase.first(), call)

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
        if not phase.free:
            groups.append(sorted(t for t in self.special if self.tokens[t] and phase.step(at, self.tokens[t][0]) is not None))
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
    within ``reserve`` tokens of the answer's limit, so that the call has room. Without ``must`` a call opened inside
    the thinking is the model's own writing and stays there."""

    def __init__(self, grammar: Grammar, masks: Masks, opens: int, sorting=None, must: bool = False,
                 thinks: bool = False, closes: frozenset[int] = frozenset(), reserve: int = 0):
        self.grammar, self.masks, self.opens, self._sorting = grammar, masks, frozenset({opens}), sorting
        self._opening, self._must, self._thinks, self._closes = opens, must, thinks, frozenset(closes)
        self.reserve = reserve if must else 0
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
            return self._close_then_open() if where == "thinking" else [self._opening]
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
        return self._close_then_open() if where == "thinking" else [self._opening]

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
        self._called = True
        return self.grammar.begin()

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
