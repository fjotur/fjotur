"""What the components exchange. Plain data only: nothing here belongs to an engine."""

from __future__ import annotations

import hashlib
import math

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Part:
    """Which part of a model a chunk holds.

    A layer range is not enough to say this. The table that turns token ids
    into the first hidden state, and the layer that turns the last hidden
    state into scores, sit outside the layers, and in many models they share
    one set of weights. ``reads_tokens`` and ``gives_scores`` say whether the
    chunk has them; a chunk has to hold the shared table if it has either.
    """

    first_layer: int = 0
    last_layer: int | None = None  # exclusive; None means through the last layer
    reads_tokens: bool = True
    gives_scores: bool = True

    @classmethod
    def whole(cls) -> Part:
        return cls()


@dataclass(frozen=True)
class ChunkRef:
    """Names one model chunk. Two copies are the same chunk only if all five agree."""

    weights: str
    part: Part = Part()
    quantization: str = ""
    compute_dtype: str = ""
    version: str = "base"


@dataclass(frozen=True)
class Array:
    """An array as it crosses between devices: bytes, with the shape and number type to read them."""

    shape: tuple[int, ...]
    dtype: str
    data: bytes

    @property
    def nbytes(self) -> int:
        return len(self.data)


@dataclass(frozen=True)
class Update:
    """What a training work chunk gives back: for the weights of one chunk at
    one version, how the loss on the data it was given changes with each
    weight (the gradient of the mean loss per position). It changes nothing
    by itself; applying it is another operation, and only the writable copy
    decides whether to.

    base: the version of the chunk it was computed on.
    arrays: by tensor, named by the piece of the model and the tensor's name
        within it. The token table is never in it.
    positions: how many positions of text the loss was taken over, which is
        its weight when several updates are applied together.
    """

    weights: str
    part: Part
    base: str
    arrays: Mapping[str, Array]
    positions: int
    loss: float
    quantization: str = ""
    compute_dtype: str = ""

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for array in self.arrays.values())

    def of(self, ref: ChunkRef) -> bool:
        """Whether it was computed on this chunk at the version it has now."""
        return (self.weights, self.part, self.base, self.quantization, self.compute_dtype) == (
            ref.weights, ref.part, ref.version, ref.quantization, ref.compute_dtype)


def version_after(base: str, rate: float, updates: Sequence[Update]) -> str:
    """The name of the version a chunk has after these updates are applied
    to version ``base`` at this rate. It follows from all of them, so two
    copies carry the same name only if they took the same updates the same
    way, and a name is never given to anything else."""
    # Written out the same whether or not a value has crossed a connection on the way here.
    digest = hashlib.sha256(f"{base}|{float(rate)!r}".encode())
    for update in updates:
        digest.update(f"|{int(update.positions)}".encode())
        for name, array in sorted(update.arrays.items()):
            digest.update(f"|{name}|{tuple(int(n) for n in array.shape)}|{array.dtype}|".encode())
            digest.update(array.data)
    return "t-" + digest.hexdigest()[:16]


MOST_SEED = 2**53  # every reader of a message can hold whole numbers below this exactly, whatever it is written in
TOP_P = 16  # a share of the chance is a whole number of 2^-16
PENALTY = 12  # a penalty is a whole number of 2^-12, the unit of the scores
MOST_PENALTY = 8 << PENALTY  # either way
MOST_TOP_K = 2**31  # more than any vocabulary, and held exactly by every reader


def top_p_of(given: float) -> int:
    """A share of the chance (above 0, 1 at most) as the whole number of 2^-TOP_P a draw keeps to: halves upward, never
    under one of them, and only 1 itself is all of it (a share just under 1 still leaves the least likely out). Exact
    of a 64-bit floating-point number: multiplying by a power of two, adding a half and dropping the fraction are."""
    if not 0 < given <= 1:
        raise ValueError(f"a share of the chance is above 0 and 1 at most, not {given!r}")
    return 1 << TOP_P if given == 1 else min(max(int(math.floor(given * (1 << TOP_P) + 0.5)), 1), (1 << TOP_P) - 1)


def penalty_of(given: float) -> int:
    """A penalty for having been written (a number of either sign) as the whole number of 2^-PENALTY it is taken to:
    halves upward, so half a unit under 0 is 0. Exact of a 64-bit floating-point number."""
    if not math.isfinite(given) or abs(given) > MOST_PENALTY >> PENALTY:
        raise ValueError(f"a penalty is a number from -{MOST_PENALTY >> PENALTY} to {MOST_PENALTY >> PENALTY}, not {given!r}")
    return int(math.floor(given * (1 << PENALTY) + 0.5))


@dataclass(frozen=True)
class Sampling:
    """How a token is chosen from scores. Temperature 0 takes the highest
    score. Otherwise ``seed`` is required: the choice is then a function of
    the seed and the position, not of what else the device is doing.

    What the makers of a model say it is to be drawn with, beyond that, in whole numbers (``top_p_of``,
    ``penalty_of``): ``top_k``, only among the best so many; ``top_p``, only among those that carry that share of
    the chance (of 2^TOP_P); ``presence`` and ``frequency``, a score taken off a token for having been written in
    this answer, and for each time (of 2^-PENALTY). Left out, each changes nothing. A penalty counts the tokens read
    from ``counted_from`` on, where the answer begins: neither the prompt nor an earlier answer within it. It is
    said by whoever puts the job in, who knows where its prompt ends; a device refuses a penalty without it. The
    rules, and their order, are ``reference/integer_spec.py``'s (choosing a token by chance)."""

    temperature: float = 0.0
    seed: int | None = None
    top_k: int | None = None
    top_p: int | None = None
    presence: int = 0
    frequency: int = 0
    counted_from: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.temperature, (int, float)) or not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError(f"a temperature is a finite number, 0 or more, not {self.temperature!r}")
        if self.temperature > 0 and self.seed is None:
            raise ValueError("sampling with a temperature needs a seed")
        if self.seed is not None and not 0 <= self.seed < MOST_SEED:
            raise ValueError(f"a seed is a whole number from 0 to below 2**53, not {self.seed}")
        if self.top_k is not None and (type(self.top_k) is not int or not 1 <= self.top_k < MOST_TOP_K):
            raise ValueError(f"top_k is a whole number, 1 or more and below 2**31, not {self.top_k!r}")
        if self.top_p is not None and (type(self.top_p) is not int or not 1 <= self.top_p <= 1 << TOP_P):
            raise ValueError(f"top_p is a whole number of 2^-{TOP_P}, from 1 to 2^{TOP_P}, not {self.top_p!r}")
        for name in ("presence", "frequency"):
            value = getattr(self, name)
            if type(value) is not int or abs(value) > MOST_PENALTY:
                raise ValueError(f"{name} is a whole number of 2^-{PENALTY}, {MOST_PENALTY} at most either way, not {value!r}")
        if self.counted_from is not None and (type(self.counted_from) is not int or self.counted_from < 0):
            raise ValueError(f"counted_from is a position, 0 or more, not {self.counted_from!r}")

    @property
    def counts(self) -> bool:
        """Whether a choice takes what this answer has written into account (a penalty)."""
        return self.presence != 0 or self.frequency != 0

    @property
    def narrowed(self) -> bool:
        """Whether anything beyond a temperature is asked for: only a device that says it draws so is given it."""
        return self.top_k is not None or self.top_p is not None or self.counts


@dataclass(frozen=True)
class Allowed:
    """Which tokens may be chosen at each of a pass's last positions. ``masks``: the sets that occur, each one
    bit to a token the unit scores (``Engine.scored_tokens``): uint8, as many bytes as hold them, token t the bit
    t % 8 of byte t // 8 (the lowest first), the bits past the last token 0. ``at``: for each of the last
    positions, which of ``masks`` it is chosen under, or None where any token may be chosen. A set that many
    positions share is there once.

    Who makes them knows the text the tokens spell (what is being written has to keep to some form); a unit
    knows tokens only by their numbers, and chooses as if the tokens a set leaves out were not there."""

    masks: tuple[Array, ...]
    at: tuple[int | None, ...]

    def __post_init__(self) -> None:
        for which in self.at:
            if which is not None and not (isinstance(which, int) and 0 <= which < len(self.masks)):
                raise ValueError(f"a position is chosen under the set numbered {which!r}, where {len(self.masks)} are given")


@dataclass(frozen=True)
class Output:
    """What one pass over a chunk gives back. A chunk that gives scores
    returns the tokens chosen at the last positions (and the scores, if
    asked); any other chunk returns the hidden state for the next chunk.

    ``read`` is how many tokens of the job the chunk has read after this
    pass. A caller sends it back as the position it expects next time, so a
    pass that was lost or doubled on the way is refused, not silently
    applied to the wrong place."""

    hidden: Array | None = None
    tokens: tuple[int, ...] = ()
    scores: Array | None = None
    read: int = 0
    # Where tokens were chosen among allowed ones (``Allowed``): for each of the last positions None, or, where
    # it was chosen under a set, the token that scored best of all, its score, and the score of the one chosen
    # (scores as whole numbers of 2^-12). How far the two scores are apart says how much the set went against
    # what the model would have written.
    unmasked: tuple[tuple[int, int, int] | None, ...] | None = None
    # Where the chunk that gives the scores has a guessing layer of its own and was asked for drafts (``Engine.run``'s
    # ``draft``): the tokens it guesses come next, each with how sure it is of it (0 to 2^16: the best token's share of
    # the chance among the ten best), and the position they follow. A job that has read the tokens this pass chose,
    # as far as the guesses it read held, stands at ``drafted_after``; ``drafts[0]`` is its guess for the position after
    # that. None where nothing was drafted.
    drafts: tuple[int, ...] = ()
    sure: tuple[int, ...] = ()
    drafted_after: int | None = None


@dataclass(frozen=True)
class LayerState:
    """What one layer that looks back remembers about one job: the keys and values of each position read, the
    earliest first. It grows with the text, and can be cut back to any length. Of a layer that looks at its last
    positions only, a device that keeps no more than those hands over the last positions it has (the shape says how
    many: at least the ones the next position looks at), and a job that came so is cut back no further than they
    reach (``Engine.given_back``, ``CannotTakeBack``)."""

    keys: Array
    values: Array

    @property
    def nbytes(self) -> int:
        return self.keys.nbytes + self.values.nbytes


@dataclass(frozen=True)
class MatrixState:
    """What one layer that keeps a matrix instead (a linear-attention layer, as in Qwen3.5) remembers about one job:
    each head's matrix, how much of it counts and how coarse it stands, and what the last few positions entering the
    layer were (its short convolution reads them). The same size however long the text; and nothing in it says how
    it stood some tokens ago: from this alone a job is only forgotten whole (``CannotTakeBack``)."""

    matrix: Array
    share: Array
    coarseness: Array
    last: Array
    # How the matrix's numbers lie, in words (``"heads, values, keys"``: a head's matrix one value's column after
    # another). Two layouts can have the same shape (keys and values as wide), and are not the same bytes: a state is
    # taken only by an engine that lays it out the same.
    layout: str = ""

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for array in (self.matrix, self.share, self.coarseness, self.last))


@dataclass(frozen=True)
class TableState:
    """What the layer before a model's table step (``Engine.table_before``) remembers about one job beside its own
    state: the last positions the step read (``tail``: positions x the streams' numbers, the earliest first, as many
    however long the text) and the last tokens read (``last``), by which the next pass finds its rows. Like a matrix,
    it is not kept as it stood some tokens ago: such a job is taken back whole or not at all."""

    tail: Array
    last: Array

    @property
    def nbytes(self) -> int:
        return self.tail.nbytes + self.last.nbytes


@dataclass(frozen=True)
class ChosenState:
    """What a layer whose attention looks only at positions chosen for it remembers about one job beside its keys
    and values: the key of every group of positions read whole, by which later positions choose (``keys``: groups
    x a small key's width), and the small keys of the group not yet whole, added up (``filling``). Like a matrix,
    it is not kept as it stood some tokens ago: such a job is taken back whole or not at all."""

    keys: Array
    filling: Array

    @property
    def nbytes(self) -> int:
        return self.keys.nbytes + self.filling.nbytes


@dataclass(frozen=True)
class JobState:
    """What a chunk remembers about one job: how many tokens it has read, and
    the state of each of its layers, by layer number. Moving a layer to
    another device means moving its entry.

    It also says which model it came from. State is only meaningful on the
    same weights at the same quantisation, number type and version; shapes
    alone cannot tell two quantisations of one model apart."""

    tokens_read: int
    layers: Mapping[int, LayerState | MatrixState] = field(default_factory=dict)
    weights: str = ""
    quantization: str = ""
    compute_dtype: str = ""
    version: str = "base"
    tables: Mapping[int, TableState] = field(default_factory=dict)  # by the layer before the table step, where there is one
    chosen: Mapping[int, ChosenState] = field(default_factory=dict)  # by layer, where its attention looks only at chosen positions
    # Where what was written makes tokens less likely (a penalty): the position its tokens count from, and the tokens
    # read from there on, in the order of their positions. Only the chunk that chooses has it, and only then.
    written: tuple[int, tuple[int, ...]] | None = None

    def same_model_as(self, ref: ChunkRef) -> bool:
        return (self.weights, self.quantization, self.compute_dtype, self.version) == (
            ref.weights,
            ref.quantization,
            ref.compute_dtype,
            ref.version,
        )

    @property
    def nbytes(self) -> int:
        return sum(s.nbytes for s in self.layers.values()) + sum(t.nbytes for t in self.tables.values()) + sum(c.nbytes for c in self.chosen.values())


@dataclass(frozen=True)
class Slot:
    """One row of the assignment table for a device: a memory budget, how
    many work chunks it takes at once, and the model chunks assigned to it.

    The row does not say how much memory each chunk needs. Chunks of one
    model share layers, so sizes do not add up; the device works out what a
    set of chunks takes together.

    ``batch`` lets the jobs generating on one of its chunks share each pass
    over the weights. The slot then writes more tokens in total, each job
    gets its own more slowly than it would alone, and a job's scores differ
    slightly with what else shares the pass, so a near tie between two
    tokens can go the other way.

    ``writable`` names those of its chunks whose copy here decides which
    updates the chunk takes (training). Of all the copies of a chunk on all
    devices one may be writable; the others only follow what it took. That
    there is only one is for whoever makes the table to see to.

    ``room``: positions a job started in this slot may fill at most, its
    prompt and what it writes together, over all its turns: what the table's
    maker planned each seat's memory for, and refuses longer prompts by. None:
    the device's own default."""

    name: str
    max_concurrency: int
    memory_bytes: int | None = None
    chunks: frozenset[ChunkRef] = frozenset()
    batch: bool = False
    writable: frozenset[ChunkRef] = frozenset()
    room: int | None = None


@dataclass(frozen=True)
class Settlement:
    """What one work chunk used, reported by the device when it ends. Times
    are the device's own clock: compare them with each other, never with
    another device's or the entry's.

    read: tokens the work chunk read (the prompt, for one that writes).
    first_token: when the first token came out, for a work chunk that
        writes; everything before it is reading the prompt.
    seq: the device's count of settlements, so a reader can ask for what it
        has not seen and notice what it missed.
    """

    chunk_id: str
    job: str
    kind: str  # "generate" (reads a prompt, then writes) or "run" (one pass)
    started: float
    finished: float
    outcome: str  # "done", "cancelled" or "failed"
    tokens: int  # tokens it gave back
    read: int = 0
    first_token: float | None = None
    seq: int = 0
