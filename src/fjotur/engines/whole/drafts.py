"""One job's guesses at tokens to come, by the layer its model carries for that.

Such a layer reads, at each position, the token there and the streams the model left at the position before, and
scores the token that follows: one position ahead of the model, which has not read that token yet. A guess further
on reads the token guessed and the layer's own streams. On a core, the processor's or a card's, the layer is a model of one
layer (opened from its own numbers with the model's tables beside them), and a guess is a position like any other,
read to be taken back: what the reference shows to be the same numbers (``reference/guessing_layer_spec.py``).

So the layer's job runs beside the model's. After each pass of the model it reads what that pass settled, by the
streams the pass left, then the position of the token the model chose (ahead of the model, by the last of those
streams), and from there guesses on, a position at a time, each the best-scoring token after the one before. When
the model's next pass comes, the guesses are forgotten: the tokens the model has read since are read again, by the
model's streams this time. What the layer has read stands as the model's text does, wherever the model was taken
back to, as long as that is within what its last pass kept; past that it cannot follow (``Drafting.lost``), and
guesses nothing until the job reads its text from the start again.
"""

from __future__ import annotations

import numpy as np

from . import chance


def remembered(layer) -> tuple[int, int]:
    """What a job's guessing by ``layer`` comes to take of memory at most: for each position of its text, and
    besides, however long the text. The second is what gives positions back (the record of a pass read for that,
    and the copy of it where the job stood before its guesses) and the streams kept: the model's last pass's, the
    layer's own at the position ahead."""
    a_position, besides = layer.a_jobs_sizes()
    kept = int(getattr(layer, "gives_back", 0)) + 1
    return a_position, besides + (kept + 1) * layer.stream_width * 4


class Drafting:
    """``layer``: the layer as a core opened it (a model of one layer whose piece "entering" is held, with its
    layer and the model's table and scores). ``room``: as many positions as the model's job has room for."""

    def __init__(self, layer, room: int) -> None:
        self.layer = layer
        self.limit = min(room, layer.positions)  # positions a text can have
        self.job = layer.job(self.limit, reads_tokens=False)
        # A pass of the model may be taken back by as many positions as a core gives back, and the layer then by one
        # more (the position it read ahead): so many of its own last positions it keeps to give back, as far as its
        # core does, and of the model's last pass the tokens and streams of one position more than the model gives back.
        self.gives_back = int(getattr(layer, "gives_back", 0))
        self.kept = self.gives_back + 1
        self._begin()

    def _begin(self) -> None:
        self.job.take_back(self.job.read)
        self.text = 0  # positions of the text it has read, each by the stream the model left before it
        self.ahead = None  # the token it read at the position after those, which the model had chosen and not read (None: none)
        self.lost = False  # the model's text is somewhere it could not follow
        self._mark = None  # where the job stood after the text and the position ahead, before any guess
        self._at_ahead = None  # at the position ahead: the best-scoring token, how sure of it, and the layer's own streams
        self._seen = (0, [], np.zeros((0, self.layer.stream_width), dtype=np.int32))  # the model's last pass: from which position, its last tokens, the streams it left

    def copied(self) -> "Drafting":
        """Another job's guessing that stands as this one does: for a job that begins as a copy of this one's (forked
        from it, on the same core). What it read is copied, with what gives its last positions back; what is kept and
        never written over (where it stood before its guesses, the model's last pass) is the same for both."""
        one = Drafting.__new__(Drafting)
        one.layer, one.limit, one.gives_back, one.kept = self.layer, self.limit, self.gives_back, self.kept
        one.job = self.layer.job(self.limit, reads_tokens=False)
        one.job.stands_as(self.job)
        one.text, one.ahead, one.lost, one._mark, one._at_ahead, one._seen = self.text, self.ahead, self.lost, self._mark, self._at_ahead, self._seen
        return one

    @property
    def nbytes(self) -> int:
        """What the job takes of memory now: what its layer remembers of each position, where it stood before its
        guesses, and of the model's last pass the streams kept (and the layer's own at the position ahead)."""
        marked = self.job.mark_takes(self._mark) if self._mark is not None else 0  # (of a job that keeps something as it stands only: the copy of that)
        return int(self.job.nbytes) + marked + self._seen[2].nbytes + (self._at_ahead[2].nbytes if self._at_ahead is not None else 0)

    @property
    def drafted_after(self) -> int | None:
        """How many positions the text has with the token the model chose last: the guesses are of the tokens that
        follow them. None where the layer does not stand ahead of the model."""
        return None if self._at_ahead is None else self.text + 1

    def follow(self, before: int, tokens, streams, upto: int, chosen: int, scored: bool = True) -> bool:
        """The model's job, having read ``before`` positions, read ``tokens`` and left ``streams`` (a row a
        position: its streams after the last layer). The first ``upto`` of them are the text (any after were
        guesses the model's own choices did not bear out, to be taken back), and ``chosen`` is the token the model
        chose after those. The layer reads the text up to there, and then ``chosen`` ahead of the model. With
        ``scored``, the position ahead is scored, for guesses to be asked (``drafts``). Says whether it stands
        there: False where it is lost, or the text has no room for a position ahead."""
        tokens, streams = [int(token) for token in tokens], np.asarray(streams, dtype=np.int32).reshape(len(tokens), -1)
        if not 1 <= upto <= len(tokens):
            raise ValueError(f"of the {len(tokens)} positions read, {upto} are the text: at least the first is, and no more than were read")
        if before == 0:
            self._begin()
        self._at_ahead = None
        standing = not self.lost and self._stands(before, tokens[0])
        ends = before + upto  # the position ahead
        if standing:
            first, last = self.job.read, min(ends, self.limit - 1)
            given = [self._given(position, before, tokens, streams, chosen if position == ends else None) for position in range(first, last + 1)]
            standing = all(one is not None for one in given)
        if standing and given:
            ahead = last == ends
            entering = self.layer.enter([token for token, _ in given], np.stack([stream for _, stream in given]))
            wanted = int(ahead and scored)
            best, rows, after = self.layer.part(self.job, hidden=entering, wanted=wanted, scores=True, left=True, to_take_back=min(len(given), self.gives_back))
            self.text, self.ahead = ends if ahead else last + 1, chosen if ahead else None
            self._at_ahead = (int(best[0]), chance.sure_of(rows[0]), after[-1].copy()) if wanted else None
            self._mark = self.job.marked()
        elif standing:  # (nothing more to read: the text is as long as it can be)
            self.text, self.ahead = self.job.read, None
        self.lost = not standing
        self._seen = (before + max(len(tokens) - self.kept, 0), tokens[-self.kept:], streams[-self.kept:].copy())
        return standing and self.ahead is not None

    def _stands(self, before: int, first: int) -> bool:
        """Put the job where what it has read is the model's text of ``before`` positions, or that and the token
        ``first`` after it (the position it read ahead, where the model now reads the token it chose). False where
        that is further back than its last pass kept."""
        right = min(self.text, before)
        if self.ahead is not None and self.text == before and first == self.ahead:
            right += 1
        if self._mark is not None:
            self.job.back_to(self._mark)  # (the guesses read since: gone)
        if right == self.job.read:
            return True
        try:
            self.job.take_back(self.job.read - right)
        except ValueError:
            return False
        self.text, self.ahead, self._mark = min(self.text, right), None, None
        return True

    def _given(self, position: int, before: int, tokens, streams, chosen):
        """What the layer reads at a position of the text: its token and the streams the model left before it
        (nothing before the first). From the model's pass just read; a position before that pass, and the streams
        before the pass's first, from what was kept of the pass before. None where neither has it."""
        from_, seen, left = self._seen

        def of_the_pass_before(at):
            return 0 <= at - from_ < len(seen)

        if position < before and not of_the_pass_before(position):
            return None
        token = seen[position - from_] if position < before else chosen if chosen is not None else tokens[position - before]
        if position == 0:
            return token, np.zeros(self.layer.stream_width, dtype=np.int32)
        if position - 1 >= before:
            return token, streams[position - 1 - before]
        return (token, left[position - 1 - from_]) if of_the_pass_before(position - 1) else None

    def drafts(self, most: int, sure_above: int = 0) -> tuple[list[int], list[int]]:
        """Guesses at the tokens after the one the model chose last, up to ``most``: each the best-scoring token
        after the one before it, and how sure each is (``chance.sure_of``, of 2^16). The first that is less sure
        than ``sure_above`` ends them, and is not given. None where the layer does not stand ahead of the model."""
        if self._at_ahead is None or most < 1:
            return [], []
        self.job.back_to(self._mark)
        (token, how, own), guessed, sure = self._at_ahead, [], []
        while True:
            if how < sure_above:
                break
            guessed.append(int(token))
            sure.append(how)
            if len(guessed) == most or self.job.read >= self.limit:
                break
            best, rows, after = self.layer.part(self.job, hidden=self.layer.enter([token], own, own=True), wanted=1, scores=True, left=True)
            token, how, own = best[0], chance.sure_of(rows[0]), after[0]
        return guessed, sure
