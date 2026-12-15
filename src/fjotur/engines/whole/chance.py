"""Choosing a token by chance from whole-number scores, the same on every device.

The scores a core gives are whole numbers and the same from any core, so every core draws the same token from the
same number. This is the chooser of the cores whose scores lie in the machine's memory; a card draws on the card
(``card.Card.drawn``), by this table and these numbers, so that its scores need not leave it.

What is drawn is said in the reference (``reference/integer_spec.py``, "choosing a token by chance"), in its own words;
this is set against it in the tests. In short:

- the number drawn for a position is Philox4x32 of ten rounds, keyed by the seed, counting the position: a
  function of those two and nothing else, so a position can be drawn again alone (by whoever re-reads an answer,
  by a pass that checks guesses, by another device that takes the job over);
- a token's weight is exp of how far its score is under the best, over the temperature, from a table made by
  whole numbers alone; the weights are added up in the order of the tokens' numbers, and the token drawn is the
  first whose running total is above the drawn number's share of the total.

A temperature of 0 is not this: the best-scoring token is taken (the first of equals), with nothing drawn.

Either way a position may be given the tokens it is allowed (``allowed_tokens``): the choice is then made as if
the others were not there. The best is the best of the allowed, and a token's weight goes by how far it is under
that; the number drawn is the same. So a set that allows every token changes nothing, and one that allows a single
token gives that token whatever is drawn.

How a core is told to choose (``one``): None, the best token; a temperature and a seed, a draw; or five things, a
choice asked for more (``narrowed``): the temperature (0: the best), the seed, the best few, the share of the
chance, and what to take off the scores of the tokens written already (the tokens, and how much off each).

A draw may also be asked to keep to the best few tokens (``top_k``), to those that carry a share of the chance
(``top_p``), and to go by scores that what was written already has made lower (``penalized``). The order is the
reference's: the penalties, the allowed, the standing of what is left (by score, the lower number first of equals),
the best few of it, their weights, the shortest run of them that carries the share, and the draw among those in the
order of the tokens' numbers. Asked for none of it, a draw is what it was.

A model that bends its scores towards a limit before it gives them out (``Bent``: its file has the table) is
chosen from by the bent scores, as the reference says: a penalty comes off a bent score and a weight goes by how
far a bent score is under the best. Bending makes equals of scores that were not, so a token then stands by its
bent score, of equals by its score before bending (``raw``), and of those equal too by the lower number. Whoever
chooses hands both rows in; for a model that bends nothing there is no row before, and nothing here changes.
"""

from __future__ import annotations

import fractions
import functools
import math

import numpy as np

LOGIT = 12  # scores are whole numbers of 2^-12
TEMPERATURE = 10  # a temperature is taken to 2^-10
HOTTEST = 1 << 20  # the most a temperature is taken as
WEIGHT = 40  # a weight to 2^-40 of the best token's
TOP_P = 16  # a share of the chance is taken to 2^-16
PENALTY_MOST = 8  # the most a penalty for having been written is, either way, in scores
_PLACE = 20  # a token's place in a row is under 2^20: a score times that, less the place, stands as the token does
_M, _W, _WORD = (0xD2511F53, 0xCD9E8D57), (0x9E3779B9, 0xBB67AE85), 0xFFFFFFFF


def drawn(seed: int, position: int) -> int:
    """The 64-bit number drawn for ``position`` (the place in the text whose scores are drawn from, from 0) under
    ``seed``: the first two words of Philox4x32-10 with the seed as key and the position as counter."""
    if not (0 <= seed < 1 << 64 and 0 <= position < 1 << 64):
        raise ValueError(f"a seed and a position are whole numbers from 0 to below 2^64, not {seed} and {position}")
    c, k = [position & _WORD, position >> 32, 0, 0], [seed & _WORD, seed >> 32]
    for round_ in range(10):
        if round_:
            k = [(k[0] + _W[0]) & _WORD, (k[1] + _W[1]) & _WORD]
        first, second = _M[0] * c[0], _M[1] * c[2]
        c = [(second >> 32) ^ c[1] ^ k[0], second & _WORD, (first >> 32) ^ c[3] ^ k[1], first & _WORD]
    return c[0] << 32 | c[1]


@functools.cache
def weights() -> np.ndarray:
    """exp(-x / 2^LOGIT) to 2^-WEIGHT for x = 0, 1, ... while it is not nothing: by whole numbers alone (the series
    of exp(-2^-LOGIT) in exact fractions to 200 bits, its powers by multiplying and dropping what is past 200 bits,
    each rounded halves upward), so that every machine makes the same table."""
    wide = 200
    step, term = fractions.Fraction(0), fractions.Fraction(1)
    for n in range(1, 40):
        step += term
        term *= fractions.Fraction(-1, n << LOGIT)
    step, power, table = int(step * (1 << wide)), 1 << wide, []
    half, down = 1 << (wide - WEIGHT - 1), wide - WEIGHT
    while weight := (power + half) >> down:
        table.append(weight)
        power = (power * step) >> wide
    return np.array(table, dtype=np.int64)


def temperature_of(given: float) -> int:
    """A temperature as the whole number of 2^-TEMPERATURE it is taken to (halves upward, never under one, never
    over HOTTEST). From a 64-bit floating-point number: compared, times a power of two, plus a half, the fraction
    dropped, all of which are exact, so every device that is sent the same number takes the same temperature."""
    if not math.isfinite(given) or given <= 0:
        raise ValueError(f"a temperature to choose by chance at is a number above 0, not {given}")
    if given >= HOTTEST >> TEMPERATURE:
        return HOTTEST
    return max(int(math.floor(given * (1 << TEMPERATURE) + 0.5)), 1)


def top_p_of(given: float) -> int:
    """A share of the chance as the whole number of 2^-TOP_P it is taken to (halves upward, never under one; only 1
    itself is all of it). From a 64-bit floating-point number, by exact steps, as a temperature is."""
    if not (isinstance(given, (int, float)) and 0 < given <= 1):  # (not a number fails the comparison too)
        raise ValueError(f"a share of the chance to keep to is a number above 0 and 1 at most, not {given!r}")
    return 1 << TOP_P if given == 1 else min(max(int(math.floor(given * (1 << TOP_P) + 0.5)), 1), (1 << TOP_P) - 1)


def penalty_of(given: float) -> int:
    """A penalty for having been written as the whole number of 2^-LOGIT it is taken to (halves upward), of either
    sign. From a 64-bit floating-point number, by exact steps."""
    if not (isinstance(given, (int, float)) and abs(given) <= PENALTY_MOST):
        raise ValueError(f"a penalty is a number from -{PENALTY_MOST} to {PENALTY_MOST}, not {given!r}")
    return int(math.floor(given * (1 << LOGIT) + 0.5))


def costs(tokens, counts, presence: int, frequency: int) -> tuple[np.ndarray, np.ndarray]:
    """What having been written takes off each token's score: ``tokens``, the different tokens written at the
    positions that count, and ``counts``, how many times each; the penalties as ``penalty_of`` gives them. The
    tokens, and beside each how much comes off."""
    return np.asarray(tokens, dtype=np.int64), presence + frequency * np.asarray(counts, dtype=np.int64)


def lowered(row, tokens, amounts) -> np.ndarray:
    """A row of scores with ``amounts`` taken off the scores of ``tokens`` (``costs``), as 64-bit numbers."""
    lower = np.asarray(row).astype(np.int64)
    if len(tokens):
        lower[tokens] -= amounts
    return lower


def penalized(row, tokens, counts, presence: int, frequency: int) -> np.ndarray:
    """A row of scores less what its tokens cost for having been written, as 64-bit numbers (``costs``)."""
    return lowered(row, *costs(tokens, counts, presence, frequency))


class AsTheyAre:
    """The scores of a model that gives them out as its steps end in them."""

    def given(self, scores):
        """The scores as the model gives them out: these."""
        return scores

    def raw(self, scores):
        """The scores before bending, for a choice that stands equals by them: there are none."""
        return None


class Bent:
    """The scores of a model that bends them towards a limit before it gives them out, by its file's table: for
    every whole number a score's size can be, from 0 up, what it is bent to; every size past the table is bent to
    the table's last. A score under 0 is bent as its size is, and is under 0."""

    def __init__(self, table) -> None:
        self.table = np.ascontiguousarray(table, dtype=np.int32)
        if self.table.ndim != 1 or not len(self.table) or self.table[0] != 0 or (np.diff(self.table) < 0).any():
            # (a table that put a score above one it was under would make the best token another than the core's)
            raise ValueError("the table a model's scores are bent by starts at 0 and never comes down: this one does not")

    def given(self, scores):
        """The scores as the model gives them out: bent (32-bit, whatever shape they come in)."""
        scores = np.asarray(scores, dtype=np.int32)
        return (np.sign(scores) * self.table[np.minimum(np.abs(scores), len(self.table) - 1)]).astype(np.int32)

    def raw(self, scores):
        """The scores before bending, for a choice that stands equals by them: as they came."""
        return np.asarray(scores)


AS_THEY_ARE = AsTheyAre()


def bending(table):
    """How a model gives its scores out: by ``table`` (its file's "cap"), or, with None, as they are."""
    return AS_THEY_ARE if table is None else Bent(table)


def narrowed(temperature: int, seed: int | None, top_k: int | None, top_p: int | None, off=None) -> tuple:
    """A choice asked for more than a temperature and a seed, as a core is told it: the temperature (0: the best
    token is taken), the seed, the best few, the share of the chance, and ``off``: the tokens written already and
    how much comes off the score of each (``costs``), or None."""
    return temperature, seed, top_k, top_p, off


def each(how, rows: int) -> list:
    """How each of ``rows`` positions of a pass is chosen: ``how`` for every one, or, where it is a list, as it
    says position by position (a penalty takes something else off at each: what was written up to it)."""
    if isinstance(how, list):
        if len(how) != rows:
            raise ValueError(f"{len(how)} ways of choosing for {rows} positions")
        return how
    return [how] * rows


def one(row, how, position: int, allowed=None, raw=None) -> int:
    """The token chosen from one position's scores as ``how`` says (None, a temperature and a seed, or
    ``narrowed``); ``allowed``: the tokens it may be (``allowed_tokens``), or None for any. ``raw``: of a model
    that bends its scores, the row before bending (``row`` being as the model gives it out), or None."""
    if how is None:
        return best(row, allowed, raw)
    some, before = None if allowed is None else [allowed], None if raw is None else np.asarray(raw)[None]
    if len(how) == 2:
        return chosen(np.asarray(row)[None], *how, [position], some, raw=before)[0]
    temperature, seed, top_k, top_p, off = how
    if off is not None:
        row = lowered(row, *off)
    if not temperature:
        return best(row, allowed, raw)
    return chosen(np.asarray(row)[None], temperature, seed, [position], some, top_k=top_k, top_p=top_p, raw=before)[0]


class Written:
    """The tokens a job has read from the position they count from on, in the order of their positions, and how
    often each: what the penalties go by. Kept by position so that a job taken back some way has them as they
    stood there (``upto``), and counted as they come so that a long answer is not counted over at every token."""

    def __init__(self, counted_from: int, tokens=()) -> None:
        self.counted_from, self.tokens, self.counts = counted_from, [], {}
        for token in tokens:
            self.add(token)

    @property
    def read(self) -> int:
        """How many tokens the job has read once the last of these is read."""
        return self.counted_from + len(self.tokens)

    def add(self, token: int) -> None:
        self.tokens.append(token)
        self.counts[token] = self.counts.get(token, 0) + 1

    def upto(self, read: int) -> None:
        """Forget the tokens at the positions from ``read`` on: the job was taken back to there."""
        while self.tokens and self.read > read:
            token = self.tokens.pop()
            if self.counts[token] == 1:
                del self.counts[token]
            else:
                self.counts[token] -= 1

    def lowered(self, row, presence: int, frequency: int) -> np.ndarray:
        """A row of scores less what these tokens cost (``penalized``)."""
        return penalized(row, list(self.counts), list(self.counts.values()), presence, frequency)

    def counted(self, read: int) -> dict:
        """How often each token had been written when the job had read ``read`` tokens (those past that, if it is
        being taken back, are not counted; nothing here is forgotten): a count of its own, to be added to."""
        if read >= self.read:
            return dict(self.counts)
        counts: dict = {}
        for token in self.tokens[:max(read - self.counted_from, 0)]:
            counts[token] = counts.get(token, 0) + 1
        return counts


def allowed_tokens(mask, tokens: int) -> np.ndarray:
    """The tokens a set allows, in the order of their numbers. ``mask``: one bit to a token (bytes: token t is
    the bit t % 8 of byte t // 8, the lowest first), as many bytes as hold ``tokens`` of them, the bits past the
    last token 0. A set of another length, with a bit past the last token, or that allows nothing is refused."""
    bits = np.frombuffer(mask, dtype=np.uint8)
    if len(bits) != -(-tokens // 8):
        raise ValueError(f"a set of allowed tokens of {len(bits)} bytes, where {tokens} tokens are scored: one bit to a token is {-(-tokens // 8)} bytes")
    allowed = np.flatnonzero(np.unpackbits(bits, bitorder="little"))
    if not len(allowed):
        raise ValueError("a set of allowed tokens that allows none")
    if allowed[-1] >= tokens:
        raise ValueError(f"a set of allowed tokens allows token {int(allowed[-1])}, where the last one scored is {tokens - 1}")
    return allowed


def best(row, allowed=None, raw=None) -> int:
    """The best-scoring token of a row (the first of equals); with ``allowed`` (``allowed_tokens``), of those.
    ``raw``: of a model that bends its scores, the row before bending: of equals the better by it, then the first."""
    row = np.asarray(row)
    if raw is not None:
        among = np.arange(len(row)) if allowed is None else np.asarray(allowed)
        scores = row[among]
        among = among[scores == scores.max()]  # (in the order of their numbers, as the allowed are)
        before = np.asarray(raw)[among]
        return int(among[int(before.argmax())])
    of_all = int(row.argmax())
    if allowed is None:
        return of_all
    # Where the best of all is allowed it is the best of the allowed too (and the first of equals among them): so
    # a wide set, which nearly always allows it, costs a look in the set and not a row taken out token by token.
    at = int(np.searchsorted(allowed, of_all))
    if at < len(allowed) and allowed[at] == of_all:
        return of_all
    return int(allowed[row[allowed].argmax()])


SURE = 16  # how sure a guess is, is said to 2^-16
FEW = 10  # ... by the best token's share of the chance among the best so many


def sure_of(row, few: int = FEW) -> int:
    """The best-scoring token's share of the chance the ``few`` best-scoring tokens of a row have between them, of
    2^SURE, by the scores as they are (a temperature of one): what a guess at a token to come is trusted by. From
    the table of weights, in whole numbers, so every device says the same; tokens that score alike weigh alike, so
    which of equals is counted among the few changes nothing."""
    row, table = np.asarray(row, dtype=np.int64), weights()
    under = int(row.max()) - row
    few = min(few, len(under))
    under = np.partition(under, few - 1)[:few]  # how far under the best the few best are (the best itself: nothing)
    weighs = table[np.minimum(under, len(table) - 1)] * (under < len(table))  # (past the table: no weight)
    return (int(table[0]) << SURE) // int(weighs.sum())


def share_of(total: int, top_p: int) -> int:
    """What the weights of the tokens that stay must come to: ceil(top_p * total / 2^TOP_P), by steps that stay
    within 64 bits wherever they are taken (the product itself can pass them), which is how a card takes them."""
    whole, rest = total >> TOP_P, total & ((1 << TOP_P) - 1)
    return whole * top_p + ((rest * top_p + (1 << TOP_P) - 1) >> TOP_P)


def _of_the_few(among, temperature: int, u: int, top_k: int | None, top_p: int | None, raw=None) -> int:
    """The place in ``among`` (one position's scores, of the tokens it may be) of the token drawn by ``u`` when the
    draw keeps to the best few, to a share of the chance, or both. ``raw``: those tokens' scores before bending,
    of a model that bends them."""
    table, twice, count = weights(), 1 << (TEMPERATURE + 1), len(among)
    if count > 1 << _PLACE:
        raise ValueError(f"a row of {count} scores: the best few are told apart for rows of up to {1 << _PLACE}")
    if raw is not None:
        # A score, the score before it and a place do not go into one 64-bit number: the few are found by their
        # scores (every token that scores as the last of the few does comes along), and those are put in order.
        scores = among.astype(np.int64)
        if top_k is not None and top_k < count:
            near = np.flatnonzero(scores >= np.partition(scores, count - top_k)[count - top_k])
        else:  # (as below: only those near enough the best to weigh anything)
            near = np.flatnonzero(scores >= int(scores.max()) - ((2 * len(table) - 1) * temperature - 1) // twice)
        return of_the_near(near, scores[near], np.asarray(raw)[near], temperature, u, top_k, top_p)
    # No two tokens have the same key, and by it they stand as the reference has them: by score, the lower place first.
    keys = standing_keys(among.astype(np.int64), np.arange(count, dtype=np.int64))
    if top_k is not None and top_k < count:
        keys = keys[np.argpartition(keys, count - top_k)[count - top_k:]]
    else:  # all of them may stay: but only those near enough the best to weigh anything can be drawn or carry a share
        far = ((2 * len(table) - 1) * temperature - 1) // twice
        keys = keys[among >= int(among.max()) - far]
    keys = np.sort(keys)[::-1]  # (no equals among them: any sort gives the one order)
    return among_the_few(keys, temperature, u, top_p)


def of_the_near(places, scores, raw, temperature: int, u: int, top_k: int | None, top_p: int | None) -> int:
    """The place of the token drawn by ``u`` among the tokens at ``places`` of a row of a model that bends its
    scores: every token that scores at least as the last of the best few does (or, with no few asked, every token
    near enough the best to weigh), in any order, with their ``scores`` (bent, less any penalty) and their scores
    before bending (``raw``). They are put in order here: by score, of equals by the score before, of those equal
    too the lower place first; the best ``top_k`` of them stay. (A core that found these where its scores lie, a
    card, hands them over: so many numbers, not a row.)"""
    places, scores = np.asarray(places, dtype=np.int64), np.asarray(scores, dtype=np.int64)
    order = np.lexsort((places, -np.asarray(raw, dtype=np.int64), -scores))
    if top_k is not None:
        order = order[:top_k]
    return _drawn_among(places[order], scores[order], temperature, u, top_p)


def standing_keys(scores, places):
    """For each score (64-bit) the number its token stands by: no two alike, the greater the better it stands (by
    score, the lower place first of equals). ``places``: each one's place in its row, under 2^20."""
    return (scores << _PLACE) + ((1 << _PLACE) - 1 - places)


def among_the_few(keys, temperature: int, u: int, top_p: int | None) -> int:
    """The place of the token drawn by ``u`` among the few whose ``keys`` (``standing_keys``) these are, the best
    first: by their weights at the temperature, those of them that carry the share ``top_p`` if one is asked, added
    up in the order of the tokens' numbers. (A core that found the best few where its scores lie, a card, hands
    these over: so many numbers, not a row.)"""
    keys = np.asarray(keys, dtype=np.int64)
    return _drawn_among((1 << _PLACE) - 1 - (keys & ((1 << _PLACE) - 1)), keys >> _PLACE, temperature, u, top_p)


def _drawn_among(places, scores, temperature: int, u: int, top_p: int | None) -> int:
    """The place of the token drawn by ``u`` among a few, the best-standing first: their ``places`` in the row and
    their ``scores`` (64-bit), as they stand."""
    table, twice = weights(), 1 << (TEMPERATURE + 1)
    under = ((int(scores[0]) - scores) * twice + temperature) // (2 * temperature)
    weighs = table[np.minimum(under, len(table) - 1)] * (under < len(table))  # (past the table: no weight)
    if top_p is not None:
        kept = int(np.searchsorted(np.cumsum(weighs), share_of(int(weighs.sum()), top_p), side="left")) + 1  # the first that reaches it stays, none after
        places, weighs = places[:kept], weighs[:kept]
    by_number = np.argsort(places)  # the draw adds the weights up in the order of the tokens' numbers
    running = np.cumsum(weighs[by_number])
    at = (u * int(running[-1])) >> 64
    return int(places[by_number][np.searchsorted(running, at, side="right")])


def chosen(rows, temperature: int, seed: int, positions, allowed=None, top_k: int | None = None, top_p: int | None = None, raw=None) -> list[int]:
    """The token drawn at each position. ``rows``: positions x tokens, each position's scores (whole numbers of
    2^-LOGIT; after any penalties: ``penalized``); ``temperature``: as ``temperature_of`` gives it; ``positions``:
    each row's place in the text; ``allowed``: for each row the tokens it may be (``allowed_tokens``) or None for
    any, or None for any at all; ``top_k``: the best so many only (1 or more); ``top_p``: only those that carry
    this share of the chance (``top_p_of``). A ``top_p`` of all of it is as none: every token that weighs stays.
    ``raw``: of a model that bends its scores, each position's row before bending (``rows`` being the bent ones,
    after any penalties): who stays among the best few, or carries the share, goes by it where bent scores are
    equal. Where every token that weighs stays it changes nothing: equals weigh alike."""
    if top_k is not None and top_k < 1:
        raise ValueError(f"the best few a draw keeps to are 1 or more, not {top_k}")
    if top_p is not None and not 1 <= top_p <= 1 << TOP_P:
        raise ValueError(f"a share of the chance is a whole number of 2^-{TOP_P} from 1 to {1 << TOP_P}, not {top_p}")
    if top_p == 1 << TOP_P:
        top_p = None
    table = weights()
    twice = 1 << (TEMPERATURE + 1)
    # how far under the best a score may be and still weigh something: past it the token is left out before any sum
    far = ((2 * len(table) - 1) * temperature - 1) // twice
    tokens = []
    for number, (row, position) in enumerate(zip(np.asarray(rows), positions, strict=True)):
        some = None if allowed is None else allowed[number]
        among = row if some is None else row[some]  # the tokens not allowed are not there: neither compared nor added up
        if top_p is not None or (top_k is not None and top_k < len(among)):
            before = None if raw is None else raw[number] if some is None else np.asarray(raw[number])[some]
            token = _of_the_few(among, temperature, drawn(seed, position), top_k, top_p, before)
            tokens.append(token if some is None else int(some[token]))
            continue
        best = int(among.max())
        near = np.flatnonzero(among >= max(best - far, -(1 << 31)))  # in the order of the tokens' numbers (no 32-bit score is under that)
        under = best - among[near].astype(np.int64)
        running = np.cumsum(table[(under * twice + temperature) // (2 * temperature)])
        at = (drawn(seed, position) * int(running[-1])) >> 64
        token = int(near[np.searchsorted(running, at, side="right")])
        tokens.append(token if some is None else int(some[token]))
    return tokens
