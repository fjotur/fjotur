"""May one device's work be used in place of another's without being checked?

Two devices that hold the same model chunk still compute it with their own
engine, in their own number type. What one writes may be taken for what the
other would have written (a copy of a job on a helper, a line cut between
them, state handed over) only as far as their numbers agree. The rule:

- Different precision: never. Which precision a model is computed in is part
  of which model chunk it is.
- The same engine at the same precision: yes, untested.
- Different engines at the same precision: only if each has taken the
  tolerance test and passed.

The test compares a device with a reference, not two devices with each
other, so that a device passes or fails by itself. The reference computes
the same weights at a higher precision by other code. It writes a few tokens
after each of a fixed set of prompts, always taking the best-scoring token;
the device then reads exactly those tokens, and at every position its scores
are set against the reference's. What "close enough" means is not a number
chosen here: the same comparison is made for the reference's own code run at
the device's precision (the yardstick), which shows what that precision
costs when nothing else differs, and a device passes if it is no further off
than a multiple of that.

This is the first three steps of the test the unit contract describes: fixed
inputs, no sampling, score differences and where the texts part. Not in it:
the same device with other work sharing its passes, sampled output compared
as distributions, and carrying on from kept state. ``SUITE`` names what was
run, so that a profile cannot be read as more than it is.

Nothing here measures time, opens a file or knows an engine.
"""

from __future__ import annotations

import math
from array import array
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import median

from .coordinate import Line, one_pass, stop_and_forget

SUITE = "scores along the reference's text, steps 1-3 of the contract's test, v1"

# The fixed inputs, as text: short and long, plain and not English. Whoever runs the test turns
# them into the model's tokens. Changing them makes it another suite.
QUESTIONS = (
    "Hi", "Explain in two sentences why the sky is blue.", "What is a mutex?", "Describe a linked list.",
    "Name the capital of France.", "List three uses of a binary heap.", "What does TCP guarantee?",
    "Explain recursion briefly.", "What is a prime number?", "用一句中文回答:台灣最高的山是哪一座?",
    "Write a haiku about autumn.", "What is the derivative of x squared?", "Why do we have seasons?",
    "Give one sentence about the Roman Empire.", "What is the boiling point of water at sea level?",
    "Translate 'good morning' into French and Spanish.",
    "Here are my notes.\n\n" + (
        "A hash table stores key-value pairs in an array of buckets. A hash function turns each key into an index. "
        "When two keys land in the same bucket the table must resolve the collision, by chaining or by probing. "
        "As the table fills up, lookups slow down, so the table grows and every entry is placed again. "
    ) * 6 + "\nSummarise these notes in two sentences.",
)
STEPS = 8  # tokens written after each prompt

Scores = Sequence[Sequence[Sequence[float]]]  # per prompt, per position, a score for every token


@dataclass(frozen=True)
class Measured:
    """How far one set of scores is from the reference's.

    gap: at one position, the largest difference in any token's score.
    apart: at one position, half the summed difference of the two
        probability distributions (0: the same; 1: nothing in common). It is
        the chance that the two would choose differently if they drew with
        the same dice.
    differ: positions at which the best-scoring token is not the same.
    widest_margin: among those, the largest lead the reference's best token
        had over its second. A small one is a near tie going the other way;
        a large one is a different answer.
    """

    positions: int
    gap_median: float
    gap_max: float
    apart_median: float
    apart_max: float
    differ: int
    widest_margin: float


@dataclass(frozen=True)
class Profile:
    """The numerics of one device on one model: the engine that computes it
    there and the precision it computes in, and how the tolerance test went
    if it was taken: what was run, against what, the device's distance from
    the reference and the yardstick's."""

    engine: str
    precision: str
    suite: str = ""
    reference: str = ""
    measured: Measured | None = None
    yardstick: Measured | None = None


def _probabilities(scores: Sequence[float]) -> list[float]:
    top = max(scores)
    weights = [math.exp(score - top) for score in scores]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def compare(subject: Scores, reference: Scores) -> Measured:
    """Set a device's scores against the reference's, position by position.
    Both must have read the same tokens."""
    gaps, aparts, differ, widest = [], [], 0, 0.0
    if len(subject) != len(reference):
        raise ValueError("the two did not read the same prompts")
    for mine, theirs in zip(subject, reference):
        if len(mine) != len(theirs):
            raise ValueError("the two did not read the same number of positions")
        for s, r in zip(mine, theirs):
            if len(s) != len(r):
                raise ValueError("the two do not score the same tokens")
            gaps.append(max(abs(a - b) for a, b in zip(s, r)))
            aparts.append(0.5 * math.fsum(abs(a - b) for a, b in zip(_probabilities(s), _probabilities(r))))
            best = max(range(len(r)), key=r.__getitem__)
            if max(range(len(s)), key=s.__getitem__) != best:
                differ += 1
                second = max(score for token, score in enumerate(r) if token != best)
                widest = max(widest, r[best] - second)
    if not gaps:
        raise ValueError("nothing to compare")
    return Measured(len(gaps), median(gaps), max(gaps), median(aparts), max(aparts), differ, widest)


def _decode(out) -> array:
    if out.scores is None or out.scores.dtype != "float32":
        raise ValueError("the tolerance test needs scores as 32-bit numbers")
    values = array("f")
    values.frombytes(out.scores.data)
    return values[-out.scores.shape[-1]:]  # the last position's


def follow(line: Line, prompts: Sequence[Sequence[int]], written: Sequence[Sequence[int]], job: str = "tolerance") -> Scores:
    """A line's scores along a text it did not choose: after each prompt, and
    after each token of ``written`` but the last. The prompt is read in one
    pass and every token after it in a pass of its own, which is how the
    reference must have read them too. Nothing is left on the devices."""
    scores = []
    for number, (prompt, tokens) in enumerate(zip(prompts, written)):
        name = f"{job}-{number}"
        try:
            mine = [_decode(one_pass(line, name, list(prompt), with_scores=True))]
            for token in tokens[:-1]:
                mine.append(_decode(one_pass(line, name, [token], with_scores=True)))
        finally:
            stop_and_forget(line, name)
        scores.append(mine)
    return scores


def lead(line: Line, prompts: Sequence[Sequence[int]], steps: int, job: str = "tolerance-lead") -> tuple[list[list[int]], Scores]:
    """A line writes ``steps`` tokens after each prompt, always the
    best-scoring one, and gives them with its scores at every position: what
    a reference does, when the reference is itself a line."""
    written, scores = [], []
    for number, prompt in enumerate(prompts):
        name, feed, tokens, mine = f"{job}-{number}", list(prompt), [], []
        try:
            for _ in range(steps):
                out = one_pass(line, name, feed, with_scores=True)
                mine.append(_decode(out))
                feed = [out.tokens[0]]
                tokens.append(out.tokens[0])
        finally:
            stop_and_forget(line, name)
        written.append(tokens)
        scores.append(mine)
    return written, scores


@dataclass(frozen=True)
class Within:
    """A device passes when it is no further from the reference than
    ``times`` what the yardstick is, in the typical position and in the
    worst. The multiple is a judgement, not a measurement: two correct
    implementations at one precision are not off by the same amount, and
    the worst of a few dozen positions varies from run to run."""

    times: float = 1.5

    def __call__(self, profile: Profile) -> bool:
        m, y = profile.measured, profile.yardstick
        if m is None or y is None:
            return False
        return all(
            mine <= self.times * theirs
            for mine, theirs in ((m.gap_median, y.gap_median), (m.gap_max, y.gap_max),
                                 (m.apart_median, y.apart_median), (m.apart_max, y.apart_max))
        )


def why_not(a: Profile | None, b: Profile | None, passes: Callable[[Profile], bool]) -> str:
    """Why the work of two devices may not be used for each other unchecked;
    empty if it may."""
    if a is None or b is None:
        return "the numerics of one of them are not known"
    if a.precision != b.precision:
        return f"they compute in different precisions ({a.precision} and {b.precision})"
    if a.engine == b.engine:
        return ""
    for profile in (a, b):
        if profile.measured is None or profile.suite != SUITE:
            return f"the engines differ ({a.engine}, {b.engine}) and {profile.engine} has not taken the tolerance test"
        if not passes(profile):
            return f"the engines differ ({a.engine}, {b.engine}) and {profile.engine} did not pass the tolerance test"
    return ""
