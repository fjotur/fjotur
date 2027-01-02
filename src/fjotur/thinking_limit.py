"""An answer whose thinking is closed for the model once it has run to a length.

A model that keeps thinking over what it has decided can write to the end of its answer's limit with nothing
answered. Where a request says how long the thinking may be, the model writes by itself up to there; if it is still
thinking then, a sentence that ends the thinking and the mark that closes it are written for it, and it goes on by
itself with its answer. What is written so is part of the thinking: it is given and counted as the rest of it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from .call_grammar import CallsWithin
from .thinking import THINKING, Sorting

# Said in the model's own voice. Not "I give the answer now": a model at work with tools is to go on with its next call.
CLOSING = "\n\nI have thought long enough. I will act on what I have decided now.\n"


class ThinkingWithin:
    """``coordinate.Within`` for a thinking of at most ``most`` tokens (the mark the model opens it with counted, what
    is written to close it not; so for a model that opens it itself, at least that mark), around the answer's
    ``calls`` where they are written within their grammar.

    ``closing``: the tokens written for the model, the mark that closes the thinking last; ``limit``: the whole
    answer's (``max_tokens``); ``thinks``: whether the prompt has opened the thinking; ``sorting``: a new
    ``thinking.Sorting`` for this answer."""

    def __init__(self, most: int, closing: Sequence[int], limit: int, thinks: bool, sorting: Callable[[], Sorting],
                 calls: CallsWithin | None = None) -> None:
        if not thinks:  # whether it thinks is known once it has written its first token: the mark, or its answer
            most = max(most, 1)
        self.most, self._closing, self._thinks, self._sorting, self.calls = most, list(closing), thinks, sorting, calls
        self._kept = limit - most  # so many tokens of the limit are left where the thinking has run to its length
        self._before: list[int] = []  # what the answer wrote before it went on on another line
        self._open = True  # the thinking may still have to be closed
        self.ended_at: int | None = None  # after how many tokens of the answer it was, by what is here
        self.opens = calls.opens if calls is not None else frozenset()
        self.narrows = calls is not None  # nothing is chosen within a set of tokens but in a call

    @classmethod
    def fits(cls, most: int, closing: Sequence[int], limit: int) -> bool:
        """Whether a thinking closed at ``most`` leaves room in ``limit`` for what closes it and some of an answer."""
        return most + len(closing) < limit

    @property
    def pending(self) -> bool:
        return self._open or (self.calls is not None and self.calls.pending)

    @property
    def checks(self) -> frozenset[int]:
        """The marks that close the thinking: once the model has written one, there is nothing left to close."""
        return (frozenset(self._closing[-1:]) if self._open else frozenset()) | (self.calls.checks if self.calls is not None else frozenset())

    @property
    def reserve(self) -> int:
        return max(self._kept if self._open else 0, self.calls.reserve if self.calls is not None and self.calls.pending else 0)

    def _thinking(self, answer: Sequence[int]) -> bool:
        if not answer:
            return self._thinks
        sorter = self._sorting()
        kind = [sorter.sort(token) for token in answer][-1]
        return kind == THINKING or (kind is None and answer[-1] != self._closing[-1])  # a mark: the one that opens it

    def forced(self, written: Sequence[int], left: int) -> list[int] | None:
        answer = [*self._before, *written]
        if not answer:  # (also of a job started again from its start)
            self._open, self.ended_at = True, None
        if self._open and left > self._kept:
            self._open = not answer or self._thinking(answer)  # asked at the start, or after a mark
        elif self._open:
            self._open = False
            if self._thinking(answer) and left > 1:
                # (Gone on on another line with no room to say the sentence again: the mark alone.)
                closing = self._closing if left > len(self._closing) else self._closing[-1:]
                self.ended_at = len(answer)
                after = [*written, *closing]
                call = self.calls.forced(after, left - len(closing)) if self.calls is not None else None
                return [*closing, *(call or ())]  # a call that is required begins where the thinking ends
        return self.calls.forced(written, left) if self.calls is not None else None

    def instead(self, written: Sequence[int], token: int) -> list[int] | None:
        return self.calls.instead(written, token) if self.calls is not None else None

    def carried(self, written: Sequence[int]) -> None:
        """As ``CallsWithin.carried``. What was written to close the thinking may not all have been given out: it is
        then still open where the answer goes on, and is closed there."""
        self._before = list(written)
        self._open = self._thinking(written) if written else True
        if self._open:
            self.ended_at = None
        if self.calls is not None:
            self.calls.carried(written)

    def open_after(self, answer: Sequence[int]) -> bool:
        return self.calls is not None and self.calls.open_after(answer)

    def begin(self, written: Sequence[int]):
        return self.calls.begin(written) if self.calls is not None else None

    def allowed(self, state):
        return self.calls.allowed(state)

    def only(self, state) -> int | None:
        return self.calls.only(state)

    def after(self, state, token: int):
        return self.calls.after(state, token)

    def complete(self, state) -> bool:
        return self.calls.complete(state)

    def chosen(self, unmasked) -> None:
        self.calls.chosen(unmasked)
