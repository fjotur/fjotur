"""Guessing what comes next from what has already been written, without a model.

Text repeats itself: an answer quotes its question, a summary copies its
source, code names the same variables again, a list keeps its pattern. If the
last few tokens have occurred before, what followed them then is a guess at
what follows now. It costs a search through the text and nothing else, so
any device can make it, and it is at hand at once.

A wrong guess costs what any wrong guess costs: the model that checks reads a
few more positions in the pass it was making anyway.
"""

from __future__ import annotations

from collections.abc import Sequence


def repeats(text: Sequence[int], most: int, longest: int = 8, shortest: int = 2) -> list[int]:
    """Up to ``most`` tokens that followed the latest earlier occurrence of
    the end of ``text``. The longest ending that occurred before is used,
    from ``longest`` tokens down to ``shortest``; with none, nothing is
    guessed. A shorter ending matches more often and is wrong more often."""
    size = len(text)
    for width in range(min(longest, size - 1), shortest - 1, -1):
        ending = list(text[size - width:])
        # The latest earlier occurrence: what was said most recently is likeliest to be said again.
        for start in range(size - width - 1, -1, -1):
            if text[start] == ending[0] and list(text[start:start + width]) == ending:
                following = list(text[start + width:start + width + most])
                if following:
                    return following
                break
    return []
