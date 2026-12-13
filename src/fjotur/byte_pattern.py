"""A JSON Schema ``pattern`` as a machine on bytes: what a string value written byte by byte may still become.

As JSON Schema reads it, a pattern is found anywhere in the value unless it is anchored with ``^`` and ``$``. Read
here: characters, ``.``, classes (``[...]``, ``[^...]``, ``\\d \\w \\s`` and their opposites), groups (``(...)``,
``(?:...)``), ``|``, and repeats (``* + ? {m} {m,} {m,n}``, lazy or not, which match the same values); ``^`` only at
the very start and ``$`` only at the very end, with no ``|`` outside a group beside them. What is not read here
(lookaround, back references, word boundaries, Unicode classes, a non-ASCII character in a class, a pattern or a
repeat past the bounds) raises ``Unsupported``: the value is then written as any string. A value never holds a new
line, since one ends it.

Where the machine is: the set of the nodes it may be at (frozen), the same for the same pattern each time it is
compiled, so what is kept for a point outlives the compiled machine."""

from __future__ import annotations

import functools
import re

MOST_PATTERN = 1000  # characters of a pattern
MOST_REPEAT = 100  # the most a counted repeat counts
MOST_NODES = 5000  # nodes of a compiled machine

NEW_LINE = 0x0A


class Unsupported(ValueError):
    """A pattern this does not read: its value is written as any string."""


# Byte sets as frozensets of ints; a character as a sequence of byte sets.
_ALL_ASCII = frozenset(range(0x80))
_DIGITS = frozenset(b"0123456789")
_WORD = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
_SPACE = frozenset(b" \t\n\r\f\v")
_CONTINUATION = frozenset(range(0x80, 0xC0))


def _any_but(excluded: frozenset) -> tuple:
    """Any one character but the ASCII ones given and a new line: an alternation of byte sequences (UTF-8)."""
    return ("alt", [("set", _ALL_ASCII - excluded - {NEW_LINE}),
                    ("seq", [("set", frozenset(range(0xC2, 0xE0))), ("set", _CONTINUATION)]),
                    ("seq", [("set", frozenset(range(0xE0, 0xF0))), ("set", _CONTINUATION), ("set", _CONTINUATION)]),
                    ("seq", [("set", frozenset(range(0xF0, 0xF5))), ("set", _CONTINUATION), ("set", _CONTINUATION),
                             ("set", _CONTINUATION)])])


def _literal(character: str) -> tuple:
    return ("seq", [("set", frozenset({b})) for b in character.encode()])


class _Parser:
    """The pattern read into a tree: ("alt", [..]), ("seq", [..]), ("rep", node, least, most or None), ("set", bytes),
    ("begin",), ("end",)."""

    def __init__(self, source: str):
        self.source, self.at = source, 0

    def parse(self) -> tuple:
        tree = self._alternation()
        if self.at != len(self.source):
            raise Unsupported(f"unmatched ')' at {self.at}")
        return tree

    def _peek(self) -> str | None:
        return self.source[self.at] if self.at < len(self.source) else None

    def _alternation(self) -> tuple:
        branches = [self._sequence()]
        while self._peek() == "|":
            self.at += 1
            branches.append(self._sequence())
        return branches[0] if len(branches) == 1 else ("alt", branches)

    def _sequence(self) -> tuple:
        items = []
        while self._peek() not in (None, "|", ")"):
            items.append(self._repeated(self._atom()))
        return ("seq", items)

    def _atom(self) -> tuple:
        c = self.source[self.at]
        self.at += 1
        if c == "(":
            if self.source.startswith("?:", self.at):
                self.at += 2
            elif self._peek() == "?":
                raise Unsupported("only (...) and (?:...) groups are read")
            inner = self._alternation()
            if self._peek() != ")":
                raise Unsupported("unclosed group")
            self.at += 1
            return inner
        if c == "[":
            return self._class()
        if c == ".":
            return _any_but(frozenset({0x0D}))
        if c == "^":
            return ("begin",)
        if c == "$":
            return ("end",)
        if c == "\\":
            return self._escape(in_class=False)
        if c in "*+?":
            raise Unsupported(f"nothing to repeat at {self.at - 1}")
        return _literal(c)  # "{", "}" and "]" not part of a repeat or a class are themselves

    def _escape(self, in_class: bool):
        """After a backslash: a byte set (in a class), or a tree."""
        c = self._peek()
        if c is None:
            raise Unsupported("a pattern ends in a backslash")
        self.at += 1
        shorthand = {"d": _DIGITS, "w": _WORD, "s": _SPACE}
        if c in shorthand:
            return ("set", shorthand[c] - {NEW_LINE})
        if c in "DWS":
            if in_class:
                raise Unsupported(f"\\{c} in a class")
            return _any_but(shorthand[c.lower()])
        controls = {"t": "\t", "n": "\n", "r": "\r", "f": "\f", "v": "\v"}
        if c in controls:
            return _literal(controls[c])
        if c in "xu":
            digits = 2 if c == "x" else 4
            text = self.source[self.at:self.at + digits]
            if len(text) != digits or not re.fullmatch(r"[0-9A-Fa-f]+", text):
                raise Unsupported(f"\\{c} without {digits} hexadecimal digits")
            self.at += digits
            return _literal(chr(int(text, 16)))
        if c.isalnum():
            raise Unsupported(f"\\{c} is not read here")
        return _literal(c)

    def _class(self) -> tuple:
        negated = self._peek() == "^"
        if negated:
            self.at += 1
        members: set[int] = set()
        first = True
        while True:
            c = self._peek()
            if c is None:
                raise Unsupported("unclosed class")
            if c == "]" and not first:
                self.at += 1
                break
            first = False
            low = self._class_member()
            if isinstance(low, frozenset):
                members |= low
                continue
            if self._peek() == "-" and self.source[self.at + 1:self.at + 2] not in ("]", ""):
                self.at += 1
                high = self._class_member()
                if isinstance(high, frozenset) or high < low:
                    raise Unsupported("a range in a class that does not go up")
                members |= set(range(low, high + 1))
            else:
                members.add(low)
        members.discard(NEW_LINE)
        if negated:
            return _any_but(frozenset(members))
        return ("set", frozenset(members))

    def _class_member(self) -> int | frozenset:
        """One byte (an ASCII character), or a set (``\\d``, say)."""
        c = self.source[self.at]
        self.at += 1
        if c == "\\":
            found = self._escape(in_class=True)
            if found[0] == "set":
                return found[1]
            sets = found[1]  # a character: one byte set a byte
            if len(sets) != 1:
                raise Unsupported("a character past ASCII in a class")
            return next(iter(sets[0][1]))
        if ord(c) >= 0x80:
            raise Unsupported("a character past ASCII in a class")
        return ord(c)

    def _repeated(self, atom: tuple) -> tuple:
        c = self._peek()
        if c in ("*", "+", "?"):
            self.at += 1
            least, most = {"*": (0, None), "+": (1, None), "?": (0, 1)}[c]
        elif c == "{":
            found = re.match(r"\{(\d+)(,(\d*))?\}", self.source[self.at:])
            if found is None:
                return atom  # a "{" that begins no repeat is itself (the next atom)
            self.at += found.end()
            least = int(found.group(1))
            most = least if found.group(2) is None else (int(found.group(3)) if found.group(3) else None)
            if least > MOST_REPEAT or (most is not None and (most > MOST_REPEAT or most < least)):
                raise Unsupported(f"a repeat counts at most {MOST_REPEAT}, and its most is not below its least")
        else:
            return atom
        if self._peek() == "?":
            self.at += 1  # lazy: the same values
        if atom[0] in ("begin", "end"):
            raise Unsupported("an anchor repeated")
        return ("rep", atom, least, most)


def _anchored(tree: tuple) -> tuple[tuple, bool, bool]:
    """The tree without its anchors, and whether it begins and ends where the value does. Anchors anywhere but the
    very start and end of a top level sequence are not read."""
    begins = ends = False
    if tree[0] == "seq":
        items = list(tree[1])
        if items and items[0] == ("begin",):
            begins, items = True, items[1:]
        if items and items[-1] == ("end",):
            ends, items = True, items[:-1]
        tree = ("seq", items)
    if _has_anchor(tree):
        raise Unsupported("^ only at the start and $ only at the end, with no | beside them outside a group")
    return tree, begins, ends


def _has_anchor(tree: tuple) -> bool:
    kind = tree[0]
    if kind in ("begin", "end"):
        return True
    if kind in ("alt", "seq"):
        return any(_has_anchor(t) for t in tree[1])
    if kind == "rep":
        return _has_anchor(tree[1])
    return False


class _Builder:
    """Thompson's construction: a node is ("set", bytes, next), ("split", [next, ..]) or ("accept",)."""

    def __init__(self):
        self.nodes: list = []

    def node(self, value) -> int:
        if len(self.nodes) >= MOST_NODES:
            raise Unsupported(f"a pattern compiles to more than {MOST_NODES} nodes")
        self.nodes.append(value)
        return len(self.nodes) - 1

    def build(self, tree: tuple, then: int) -> int:
        """The node that begins ``tree``, going on to ``then`` once it is matched."""
        kind = tree[0]
        if kind == "set":
            return self.node(["set", tree[1] - {NEW_LINE}, then])  # a new line ends the value: none is in it
        if kind == "seq":
            for item in reversed(tree[1]):
                then = self.build(item, then)
            return then
        if kind == "alt":
            return self.node(["split", [self.build(t, then) for t in tree[1]]])
        if kind == "rep":
            _, inner, least, most = tree
            if most is None:  # least copies, then a loop
                loop = self.node(["split", []])
                body = self.build(inner, loop)
                self.nodes[loop][1] = [body, then]
                start = loop
            else:  # least copies, then up to most - least optional ones
                start = then
                for _ in range(most - least):
                    start = self.node(["split", [self.build(inner, start), then]])
            for _ in range(least):
                start = self.build(inner, start)
            return start
        raise AssertionError(tree)


class BytePattern:
    """A compiled pattern (``of``): ``start``, ``step`` and ``accepts`` on sets of nodes."""

    KEPT_MOVES = 200_000  # moves worked out and kept, at most

    def __init__(self, source: str):
        if len(source) > MOST_PATTERN:
            raise Unsupported(f"a pattern of more than {MOST_PATTERN} characters")
        tree, begins, ends = _anchored(_Parser(source).parse())
        anything = ("rep", _any_but(frozenset()), 0, None)
        tree = ("seq", [*(() if begins else (anything,)), tree, *(() if ends else (anything,))])
        builder = _Builder()
        accept = builder.node(["accept"])
        first = builder.build(tree, accept)
        self._nodes = _without_dead_ends(tuple(tuple(n) for n in builder.nodes), accept)
        if not self._nodes[first]:
            raise Unsupported("no value without a new line matches the pattern")
        self.source, self._accept = source, accept
        self.start = self._closure([first])
        self._moves: dict[tuple[frozenset, int], frozenset | None] = {}

    @staticmethod
    @functools.lru_cache(maxsize=256)
    def of(source: str) -> BytePattern:
        """The compiled pattern, kept: compiling it again gives the same machine."""
        return BytePattern(source)

    def step(self, at: frozenset, byte: int) -> frozenset | None:
        """Where the machine is after one more byte, or None where no value goes on with it."""
        key = (at, byte)
        if key not in self._moves:
            if len(self._moves) >= self.KEPT_MOVES:
                self._moves.clear()
            moved = [n[2] for n in (self._nodes[i] for i in at) if n[0] == "set" and byte in n[1]]
            self._moves[key] = self._closure(moved) or None
        return self._moves[key]

    def _closure(self, at) -> frozenset:
        """The nodes reached from these without a byte: those that take one, and the end."""
        seen, stack = set(), list(at)
        while stack:
            n = stack.pop()
            if n in seen or not self._nodes[n]:
                continue
            seen.add(n)
            if self._nodes[n][0] == "split":
                stack.extend(self._nodes[n][1])
        return frozenset(n for n in seen if self._nodes[n][0] != "split")

    def accepts(self, at: frozenset) -> bool:
        return self._accept in at

    def staying(self, at: frozenset) -> frozenset:
        """The bytes that leave the machine where it is."""
        return frozenset(b for b in range(256) if self.step(at, b) == at)


def _without_dead_ends(nodes: tuple, accept: int) -> tuple:
    """The nodes with those that cannot reach the end blanked (an empty tuple), so the machine never goes where no
    value can be finished."""
    reaches = {accept}
    changed = True
    while changed:
        changed = False
        for i, n in enumerate(nodes):
            if i in reaches:
                continue
            if (n[0] == "set" and n[1] and n[2] in reaches) or (n[0] == "split" and any(t in reaches for t in n[1])):
                reaches.add(i)
                changed = True
    return tuple(n if i in reaches else () for i, n in enumerate(nodes))
