"""A schema's pattern as a machine on bytes: it takes what Python's ``re.search`` finds, short of new lines."""

import random
import re

import pytest

from fjotur.byte_pattern import MOST_REPEAT, BytePattern, Unsupported

PATTERNS = [r"\{input\}.*\{output\}|\{output\}.*\{input\}", r"^(mini|pc|macbook):[^ ]+/$", r"^a{2,3}b?$", r"ab*c",
            r"^[a-c\d]+(?:-[a-c]+)*$", r"^\w+\s\S$", r"^x.y$", r"[^ab]{2}", r"^(ab|a)c$", r"^$", r"^\.\*\x41$", "^é+ü?$"]
ALPHABET = list("abcxy-0 .{}*A") + ["input", "output", "{input}", "{output}", "mini", "pc:", "macbook", ":", "/",
                                     "é", "ü", "\t"]


def matches(pattern: BytePattern, text: str) -> bool:
    at = pattern.start
    for byte in text.encode():
        at = pattern.step(at, byte)
        if at is None:
            return False
    return pattern.accepts(at)


@pytest.mark.parametrize("source", PATTERNS)
def test_a_value_matches_where_re_search_finds_the_pattern_in_it(source):
    pattern = BytePattern(source)
    rng = random.Random(source)
    for _ in range(3000):
        text = "".join(rng.choice(ALPHABET) for _ in range(rng.randrange(0, 9)))
        assert matches(pattern, text) == bool(re.search(source, text, re.ASCII)), (source, text)  # \d \w \s are ASCII, as JSON Schema reads them


@pytest.mark.parametrize("source", PATTERNS)
def test_where_a_value_has_gone_some_end_of_it_still_matches(source):
    """The machine never goes where no value can be finished: from every point it reaches, some bytes end it."""
    pattern = BytePattern(source)
    rng = random.Random(source)
    for _ in range(300):
        at = pattern.start
        for _ in range(rng.randrange(0, 12)):
            moves = [b for b in range(256) if pattern.step(at, b) is not None]
            if not moves:
                break
            at = pattern.step(at, rng.choice(moves))
        seen, frontier = {at}, [at]
        while frontier and not any(pattern.accepts(a) for a in frontier):
            frontier = {m for a in frontier for b in range(256) if (m := pattern.step(a, b)) is not None} - seen
            seen.update(frontier)
        assert any(pattern.accepts(a) for a in seen), (source, at)


def test_the_same_pattern_compiled_again_is_the_same_machine():
    source = PATTERNS[0]
    first, again = BytePattern(source), BytePattern(source)
    assert first.start == again.start
    text = b"run {input} into {output}"
    a, b = first.start, again.start
    for byte in text:
        a, b = first.step(a, byte), again.step(b, byte)
        assert a == b


@pytest.mark.parametrize("source", [r"(?=a)b", r"\bword", r"(a)\1", r"\p{L}", "[é]", f"a{{{MOST_REPEAT + 1}}}",
                                    r"^a|b$", r"a^b", r"(^a)", "a\nb", r"a(b", "a)b", "*a", "x" * 1001])
def test_what_is_not_read_here_is_said(source):
    with pytest.raises(Unsupported):
        BytePattern(source)


def test_a_value_never_holds_a_new_line():
    for source in (r"a\sb", r"a.b", r"a[^x]b", r"a\Sb"):
        pattern = BytePattern(source)
        assert not matches(pattern, "a\nb")
