"""Guesses of the tokens a job will write next, taken from its own text.

A pass that reads a job's last token can read a few more positions after it for little more: the weights are
read once either way, and reading them is what a token costs. If those positions hold guesses of the next
tokens, the pass says after each of them what the model writes there, so every guess that was right is a token
written without a pass of its own, and what is written is exactly what would have been written without guessing.

Here the guess needs no model: the last few tokens are looked up where they last stood earlier in the prompt and
the answer, and what followed them there is the guess (an answer that quotes, corrects or continues its prompt
repeats it for long stretches; one that does not costs a little and gains a little). How many tokens are guessed
at a time is earned: twice as many after a pass whose guesses all held, one more than held otherwise. So a text
that cannot be guessed is asked for one position more at most.

Whether a few positions more cost little is the device's affair (it is so wherever a token costs a reading of
the weights; it is not where a pass of two positions is computed as a pass of sixteen). So nothing is assumed
of it: the engine tells ``Costs`` how long each pass took, and tokens are guessed only as far as what they are
expected to bring (by how the guesses in this text have held) is more than what the longer pass costs there.

What does not depend on the device was counted by replaying answers two models wrote (reference/guess_from_text.py):
tokens a pass, 1.2 for short answers, 2 to 10 where the answer repeats its prompt, 1.03 for a translation.

A model may carry a layer that guesses its next tokens itself, and an engine that computes it gets those guesses
with each pass (``FromItsLayer``): a second source, which costs something for every guess asked. Each pass reads the
guesses of the source expected to bring more for the pass's time.
"""

from __future__ import annotations

from collections.abc import Sequence


class Costs:
    """What a pass of so many positions costs on one device with one model, as its passes have shown: in passes of
    one position, each pass held against the pass of one position timed last before it. A device that others use
    gets busy and idle again within one text: how long a pass took says little then, and how long it took beside
    a pass of one of the same moment says what it costs."""

    UNKNOWN = 0.1  # of a pass of one, for each position more, until a pass of that many has been timed: what makes it worth a first try

    RECENT = 9  # passes of each length that count: the device may get busy, or hot, and what it did long ago is no guide
    FIRST = 3  # passes of a length before what they took is believed: the first of a length is often slow for reasons
    # that do not come again (a card records it, a processor has not the weights at hand yet)
    AGAIN = 16  # longer passes after which a pass of one position is to be timed again: every other cost is held
    # against it, and where guesses are always there to read none would come by itself
    OLD = 512  # passes after which what was timed of a length, or of a layer's guesses, is forgotten if none came
    # since: what was found dear is not tried again, so nothing else would ever show that it is dear no longer

    def __init__(self) -> None:
        self._last: dict[int, list[float]] = {}  # of each length the last passes, each in passes of one position
        self._took: dict[int, float] = {}  # and what a pass of that length is believed to cost
        self._drafts: list[float] = []  # what a guess asked of the model's own layer cost, in the last passes that gave some
        self._one: float | None = None  # how long the last pass of one position took
        self._since_one = 0  # longer passes timed since
        self._passes = 0  # passes timed in all
        self._when: dict = {}  # at how many passes a length was timed last (and "guesses": a layer's)

    def took(self, positions: int, seconds: float) -> None:
        """A pass of ``positions`` took this long. What counts is the middle one of the last few (the lower of the
        two in the middle: waiting for something else on the device only ever makes a pass longer)."""
        self._passes += 1
        if positions == 1:
            self._one, self._since_one, self._took[1] = seconds, 0, 1.0
        else:
            self._since_one += 1
            if self._one:  # (before any pass of one there is nothing to hold it against)
                last = self._last.setdefault(positions, [])
                last.append(seconds / self._one)
                del last[:-self.RECENT]
                self._when[positions] = self._passes
                if len(last) >= self.FIRST:
                    self._took[positions] = sorted(last)[(len(last) - 1) // 2]
        for what in [what for what, when in self._when.items() if self._passes - when > self.OLD]:
            del self._when[what]
            if what == "guesses":
                self._drafts.clear()
            else:
                del self._last[what]
                self._took.pop(what, None)

    def knows_one(self) -> bool:
        """Whether a pass of one position has been timed, and not too many longer ones since: what every other
        cost is held against. Where it has not, the next pass is to be of one position."""
        return self._one is not None and self._since_one < self.AGAIN

    def against_one(self, positions: int) -> float:
        """What a pass of ``positions`` costs, in passes of one position."""
        if 1 not in self._took:
            return 1.0 + self.UNKNOWN * (positions - 1)
        if positions in self._took:
            return max(self._took[positions], 1.0)
        # not timed yet: at least what the nearest shorter pass that was timed took
        shorter = max((n for n in self._took if n < positions), default=1)
        return max(self._took[shorter], 1.0) + self.UNKNOWN * (positions - shorter)

    def drafted(self, guesses: int, seconds: float) -> None:
        """The layer a model carries for guessing took this long with a pass, and gave ``guesses`` of them."""
        if guesses > 0 and self._one:
            self._drafts.append(seconds / guesses / self._one)
            del self._drafts[:-self.RECENT]
            self._when["guesses"] = self._passes

    def a_draft(self) -> float:
        """What one such guess costs the pass that gives it, in passes of one position."""
        if self._drafts:
            return sorted(self._drafts)[(len(self._drafts) - 1) // 2]
        return self.UNKNOWN


class FromTheText:
    """What is to be guessed with: runs of ``least`` to ``longest`` last tokens are looked up, the longest first,
    and at most ``most`` tokens are guessed at a time."""

    def __init__(self, least: int = 2, longest: int = 4, most: int = 16) -> None:
        if not 1 <= least <= longest or most < 1:
            raise ValueError("runs of at least one token, the longest no shorter than the least, and at least one guess")
        self.least, self.longest, self.most = least, longest, most

    def of(self, tokens: Sequence[int], costs: Costs) -> Looking:
        """The guessing for one text, which starts as ``tokens``, where passes cost what ``costs`` says."""
        return Looking(self, tokens, costs)


class Looking:
    """One text as it grows, and where each run of tokens in it was last followed by something."""

    def __init__(self, rule: FromTheText, tokens: Sequence[int], costs: Costs) -> None:
        self._rule, self._costs, self._text, self._followed = rule, costs, [], {}
        self._now = 2  # how many are guessed at a time, as earned so far
        # how often a guess in this text has held, the recent ones counting for more; kept by how long a run it was
        # looked up by, since a long run found again is followed by the same far more often than a short one
        # (counted in the replay: 14 to 67 in a hundred after a run of two, 64 to 99 after a run of four)
        self._holds = dict.fromkeys(range(rule.least, rule.longest + 1), 0.5)
        self._by = 0  # how long a run the last guess was looked up by
        self.add(tokens)

    def add(self, tokens: Sequence[int]) -> None:
        """The text goes on with these tokens."""
        text, rule = self._text, self._rule
        for token in tokens:
            # every run that ended just before this token is now followed by it: the latest place counts
            for size in range(rule.least, min(rule.longest, len(text)) + 1):
                self._followed[tuple(text[len(text) - size:])] = len(text)
            text.append(token)

    def guess(self, room: int) -> list[int]:
        """The tokens guessed to come next: no more than ``room``, none where the last tokens never stood before,
        and only as many as are expected to bring more than the longer pass costs."""
        return self.offer(room)[0]

    def offer(self, room: int) -> tuple[list[int], float]:
        """``guess``, and how many tokens the pass that reads them is expected to write in the time of a pass of
        one position (1 with no guess)."""
        text, rule = self._text, self._rule
        many = min(self._now, rule.most, room)
        if many < 1:
            return [], 1.0
        for size in range(min(rule.longest, len(text)), rule.least - 1, -1):
            at = self._followed.get(tuple(text[len(text) - size:]))
            if at is not None:
                found, self._by = text[at:at + many], size
                break
        else:
            return [], 1.0
        holds = self._holds[size]
        # tokens a pass of one position writes for its time: 1. With k guesses: 1 and one more for each guess that
        # holds along with all before it, in the time of a pass of 1 + k positions.
        best, worth, expected, all_held = 0, 1.0, 1.0, 1.0
        for k in range(1, len(found) + 1):
            all_held *= holds
            expected += all_held
            if expected / self._costs.against_one(1 + k) > worth:
                best, worth = k, expected / self._costs.against_one(1 + k)
        return found[:best], worth

    def held(self, guessed: int, held: int) -> None:
        """Of ``guessed`` tokens the first ``held`` were right: that decides how many are guessed next time."""
        if guessed:
            self._now = min(2 * self._now, self._rule.most) if held == guessed else held + 1
            tried = held + (held < guessed)  # the guesses that were put to the test: those that held and the first that did not
            self._holds[self._by] = min(max(0.7 * self._holds[self._by] + 0.3 * held / tried, 0.05), 0.95)


class FromItsLayer:
    """The guesses a model's own layer for guessing gives with a job's passes, for one text: each pass is asked for
    some, of the tokens after the one it writes, and the pass after it reads them. At most ``most`` at a time.

    How often they hold is kept by how far on a guess is: the first is made by what the model itself left at the
    last position, each further one by the layer's own guess before it. ``known``: how often they have held in
    other texts of the same model (a list this one's guesses are counted into as well, so whoever keeps it has it
    for the next text). A text starts from that where it is better than even, so that a short one need not find
    out again how many are worth asking; and no worse than even, since in this text they may hold.

    A guess that is not asked is not put to the test, so once a few have missed nothing would show that they
    hold again further on in the text (a real model's do: of twelve texts three were given up on halfway, and
    over the whole of them the first guess held four times in five in two, two in three in the third, where
    two in five would have paid). So one guess more than seems worth asking is asked
    all the same, and read, once the guess so far on has not been put to the test for ``SOON`` passes; for twice
    as many after each time it was asked so (to ``LATE``), so that guesses which never hold come to cost next
    to nothing; and for ``SOON`` again once it held. The wait is kept by how far on the guess is, as how often
    it holds is: a second guess that never holds does not put off trying the first."""

    EVEN = 0.5  # how often a guess is taken to hold before any was put to the test
    SOON = 8  # passes a guess is not put to the test before it is asked to be tried, at first
    LATE = 64  # and at most: the wait doubles each time it is asked so, until it holds
    TRIED = 1.0 + 2.0 ** -20  # what guesses read to try the last of them are said to bring, at the least

    def __init__(self, costs: Costs, most: int = 16, known: list[float] | None = None) -> None:
        if most < 1:
            raise ValueError("at least one guess")
        self._costs, self._most = costs, most
        self._known = known if known is not None else []
        self._known.extend([self.EVEN] * (most - len(self._known)))
        # how often the guess so far on has held where all before it did, the recent ones counting for more
        self._holds = [max(often, self.EVEN) for often in self._known[:most]]
        self._given: list[int] = []
        self._after: int | None = None
        # by how far on a guess is: the passes to wait before it is tried, and the passes since it was last put to the test
        self._wait, self._since = [self.SOON] * most, [0] * most
        # The guess being tried, by how many guesses it is the last of (0: none): as the last pass was asked, as the
        # guesses given last have it, and as the guesses offered last to be read have it.
        self._asked_more, self._given_more, self._read_more = 0, 0, 0

    def _brings(self, many: int, each: float) -> list[float]:
        """For one guess, two, up to ``many``: how many tokens a pass that reads them is expected to write in the
        time of a pass of one position, where each costs ``each`` passes of one besides the longer pass."""
        rates, expected, all_held = [], 1.0, 1.0
        for k in range(1, many + 1):
            all_held *= self._holds[k - 1]
            expected += all_held
            rates.append(expected / (self._costs.against_one(1 + k) + k * each))
        return rates

    def _best(self, many: int, each: float) -> tuple[int, float]:
        """How many guesses, of up to ``many``, bring the most tokens for a pass's time; and how many tokens for
        the time of a pass of one that is."""
        best, worth = 0, 1.0
        for k, rate in enumerate(self._brings(many, each), 1):
            if rate > worth:
                best, worth = k, rate
        return best, worth

    def wanted(self, room: int) -> int:
        """How many guesses a pass is to ask the layer for, where the pass after it may read ``room`` at most: as
        many as are expected to bring more than they and the longer pass cost, and one more where it is time to
        try one (and there is room). None may be."""
        many = max(min(room, self._most), 0)
        best = self._best(many, self._costs.a_draft())[0]
        self._asked_more = best + 1 if best < many and self._since[best] >= self._wait[best] else 0
        return self._asked_more or best

    def given(self, guesses: Sequence[int], after: int | None) -> None:
        """What a pass gave: guesses of the tokens that follow a text of ``after`` positions (None: it gave none)."""
        self._given, self._after = list(guesses), after
        self._given_more = self._asked_more if 0 < self._asked_more <= len(self._given) else 0
        self._since = [passes + 1 for passes in self._since]
        if self._given_more:  # the guess to try is there: it is waited for twice as long next time, unless it holds
            tried = self._given_more - 1
            self._since[tried], self._wait[tried] = 0, min(2 * self._wait[tried], self.LATE)

    def offer(self, room: int, at: int) -> tuple[list[int], float]:
        """The guesses to read after a text of ``at`` positions, and how many tokens the pass that reads them is
        expected to write in the time of a pass of one position. None unless the last pass's guesses follow just
        that text. (What they cost is spent: only the longer pass counts now.) A guess asked to be tried is among
        them whatever it is expected to bring, and they are said to bring just more than a pass of one: read,
        unless something else brings more."""
        self._read_more = 0
        if self._after != at:
            return [], 1.0
        found = self._given[:max(min(room, self._most), 0)]
        best, worth = self._best(len(found), 0.0)
        if 0 < self._given_more <= len(found):
            self._read_more = self._given_more
            if best < self._given_more:
                best, worth = self._given_more, max(self._brings(self._given_more, 0.0)[-1], self.TRIED)
        return found[:best], worth

    def held(self, guessed: int, held: int) -> None:
        """Of ``guessed`` tokens read the first ``held`` were right."""
        for at in range(min(held + 1, guessed, self._most)):  # those put to the test: the ones that held and the first that did not
            for often in (self._holds, self._known):
                often[at] = min(max(0.7 * often[at] + 0.3 * (at < held), 0.05), 0.95)
            self._since[at] = 0
        if 0 < self._read_more <= held:  # the guess tried held: it is tried as soon as at first again
            self._wait[self._read_more - 1] = self.SOON
        self._read_more = 0
