"""Was an answer what another device would have written?

A device that holds the same model reads the prompt and the answer in one
pass and says what it would have chosen at every written position: with the
same seed, so at each position it makes the same draw. Where its choice is
not the written token, the two devices differ.

That they differ does not say which of them is wrong, and two devices that
are both right differ now and then: on a tie between two tokens when the
best is taken, and when a draw falls where two tokens meet. Measured on one
model and two machines (``reference/recheck.py``), that was up to 0.2% of the
positions, never more than a few in an answer; a device with another model
or another precision differed at 11% to 29%, and an answer with a token
replaced differed at that token and several after it. The verdicts here
rest on those figures and are proposals:

- ``agree``: the same choice at every position, or, taking the best, only
  at ties (the written token scores within ``TIE`` of the choice).
- ``disagree``: at least ``SEVERAL`` positions and ``SHARE`` of them all,
  or, taking the best, a written token that scores clearly under the choice.
- ``undecided``: a few positions of a sampled answer. A changed token and an
  honest draw at the meeting of two tokens look the same from here.

Nothing here knows an engine, a device's name or what is done about a verdict.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from dataclasses import dataclass

from .contract import Sampling
from .coordinate import Line, one_pass, stop_and_forget

SHARE, SEVERAL = 0.05, 3  # this share of the positions, and at least this many: more than two right devices were seen to differ
TIE = 0.05  # taking the best: a written token within this score of the checker's choice is a tie
PIECE = 256  # written positions a checker is asked about in one pass
LOOKED_AT = 3  # positions at which the checker's scores are asked for


@dataclass(frozen=True)
class Checked:
    positions: int
    differ: tuple[int, ...]  # the written positions at which the checker would have chosen otherwise
    under: tuple[float, ...]  # for the first few of them, taking the best: how far the written token scored under the choice
    verdict: str  # "agree", "disagree" or "undecided"

    def __str__(self) -> str:
        if not self.differ:
            return f"agree: all {self.positions} positions"
        said = f"{self.verdict}: {len(self.differ)} of {self.positions} positions differ"
        return said + (f"; the written tokens scored {', '.join(f'{gap:.2f}' for gap in self.under)} under its choices" if self.under else "")


def judge(positions: int, differ: Sequence[int], under: Sequence[float], sampling: Sampling) -> str:
    if not differ:
        return "agree"
    if len(differ) >= SEVERAL and len(differ) >= SHARE * positions:
        return "disagree"
    if sampling.temperature == 0:
        return "disagree" if any(gap > TIE for gap in under) else "agree"
    return "undecided"


def recheck(line: Line, job: str, prompt: Sequence[int], written: Sequence[int], sampling: Sampling = Sampling()) -> Checked:
    """Have ``line`` read ``prompt`` and ``written`` and say where it would have
    chosen otherwise. Nothing is left on its devices. The line must have a
    seat free for this: it is a pass over each stretch of the text, and when the
    best token is taken, one more for each of the first few positions that
    differ, to see by how much."""
    written = list(written)
    if not written:
        return Checked(0, (), (), "agree")
    would = []
    try:
        # A piece at a time: a device works out a score for every token of the vocabulary at every position it is
        # asked about, and for a long answer in one go that was measured at over a gigabyte beyond what it held.
        for start in range(0, len(written), PIECE):
            end = min(start + PIECE, len(written))
            feed = [*prompt, *written[:end - 1]] if start == 0 else written[start - 1:end - 1]
            would += one_pass(line, job, feed, last=end - start, sampling=sampling).tokens
    finally:
        stop_and_forget(line, job)
    differ = tuple(i for i, (mine, theirs) in enumerate(zip(would, written)) if mine != theirs)
    under = []
    if sampling.temperature == 0 and judge(len(written), differ, (), sampling) != "disagree":  # too few to settle it by their number
        for number, i in enumerate(differ[:LOOKED_AT]):
            name = f"{job}~{number}"
            try:
                seen = one_pass(line, name, [*prompt, *written[:i]], with_scores=True)
            finally:
                stop_and_forget(line, name)
            scores = array("f")
            scores.frombytes(seen.scores.data)
            scores = scores[-seen.scores.shape[-1]:]
            under.append(max(scores) - scores[written[i]])
    return Checked(len(written), differ, tuple(under), judge(len(written), differ, under, sampling))
