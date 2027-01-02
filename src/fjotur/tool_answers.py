"""How long one answer to a coding tool may be, and how much of it may be thinking: for each model it was measured
with, here and nowhere else. ``connect`` tells a tool the first, the front holds a request to the second.

A model not listed is as it is without this: a tool is told the usual length, and its thinking runs until the model
ends it. The reasons, and what was measured, are in docs/thinking-room.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

MOST_ASKED = 32_000  # OpenCode (1.19.6) asks for no longer answer, whatever it is told
LEAST = 1024  # in a shorter answer nothing is ended: the thinking would be cut to a few hundred tokens


@dataclass(frozen=True)
class Lengths:
    of_window: Fraction  # how much of the model's context an answer may fill
    of_answer: Fraction | None  # and how much of the answer's limit its thinking may; None: it is never ended for it
    # The APIs (``request_log.APIS``) whose requests' thinking this holds for; None: every one's. Each tool was to be
    # measured by itself: Claude Code asks for its summaries with tools too, and writes them as text after its thinking.
    by: frozenset[str] | None = None

    def answer(self, context: int) -> int:
        return min(int(context * self.of_window), MOST_ASKED)

    def thinking(self, limit: int, via: str) -> int | None:
        """The longest thinking in an answer of at most ``limit`` tokens to a request that came by ``via``; None: as
        long as the model likes."""
        measured = self.by is None or via in self.by
        return None if self.of_answer is None or not measured or limit < LEAST else int(limit * self.of_answer)


MEASURED: Mapping[str, Lengths] = {}  # none yet: a line comes in with the runs that decided its two numbers
