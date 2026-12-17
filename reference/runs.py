"""Weights kept in runs of small whole numbers: what such a weight is, and the kinds there are.

A matrix can be kept a few bits a weight (a GGUF file keeps most of a model that way). Along a row, the columns go
in runs of 16 or 32; a weight is a small whole number of a few bits, its run has a scale and maybe an offset, and
some runs together (a super-block) have a scale of their own, and maybe one more for the offsets:

    weight = D * sc * q - Dm * m

``q`` the weight's small number, ``sc`` and ``m`` its run's scale and offset, ``D`` and ``Dm`` its super-block's.
Every one is a whole number; D and Dm are on the row's grid 2^-f (a row has one grid, as a row of 8-bit weights
has). That is the model's weight: the file a matrix came from had D and Dm as 16-bit floating-point numbers, and
on the row's grid they are rounded (``on_a_grid``).

A row's sum against a position's values is the sum of these weights times the values, exactly. An engine does not
multiply the weights out: a run's small numbers are summed against the run's values, the sum takes the run's scale
and the values' step, a super-block's runs are added up and take D; the offsets take the sum of the run's values
instead. So the grid is chosen for what an engine adds up, not for the weights multiplied out: every run's

    |D * sc| * (the most a small number of the kind can be) + |Dm * m|

stays within 2^23 - 1, whatever the run's small numbers are. (A weight multiplied out is then within that too: the
reference's sums of them in 64-bit floating point stay exact.) A run's scale is any 8-bit number and its offset
any unsigned 8-bit one, whatever narrower limits the file a matrix came from had: the widths an engine sums in
are to hold for those. A scale that no run of its super-block uses, or an
offset scale whose runs' offsets are all nothing, is written as nothing, so that no number of a file is left without a limit.

The values such weights are summed against are 8-bit in runs of 32 columns ("values.run"), and are not mixed
first: mixing would make every weight of a block of columns out of all of them. (A file that keeps its matrices
mixed already, with what they are summed against to be mixed the same way, is another matter: its runs are kept as
they are and the values turned as the file says, ``integer_spec.turned``.)

A kind says how many bits a small number has, how long a run is, how many runs make a super-block, whether runs
have offsets, and how a super-block's small numbers are packed into bytes (``Kind.small`` unpacks them). The
packings are the GGUF format's own for its kinds of block, a super-block's bytes after another's along a row, so a
file's bytes are taken as they are. A model's file says a matrix's kind by its number in ``KINDS``.
"""
import dataclasses
import math
import typing

import numpy as np

WIDE = 2**23 - 1  # the limit of what a run's scale and offset can make of a small number
FINEST = 40  # a row's grid is at most 2^-40
VALUES_RUN = 32  # the values such weights are summed against are narrowed in runs of this many columns


def halves_of_a_byte(packed):
    """32 bytes hold two runs of 32 small numbers: the low halves the first run, the high halves the second.
    ``packed``: blocks x 128. Gives blocks x 8 x 32."""
    pairs = packed.reshape(-1, 4, 32)
    return np.stack([pairs & 15, pairs >> 4], 2).reshape(-1, 8, 32).view(np.int8)


def four_bits(packed):
    return halves_of_a_byte(packed)


def five_bits(packed):
    """The fifth bits first, 32 bytes: bit j of byte i is the fifth bit of small number i of run j. Then the four low bits, as ``four_bits``."""
    top = packed[:, :32]
    fifth = np.stack([(top >> bit) & 1 for bit in range(8)], 1).view(np.int8)
    return halves_of_a_byte(packed[:, 32:]) + (fifth << 4)


def six_bits(packed):
    """128 bytes of low four bits, then 64 bytes of top pairs of bits. Each half of the super-block is four
    stretches of 32 small numbers (two runs each): their low bits are the low and the high halves of two
    stretches of 32 bytes, their top bits the four pairs of bits of one stretch of 32 bytes. A small number is
    what the six bits say, less 32."""
    low, high = packed[:, :128].reshape(-1, 2, 64), packed[:, 128:].reshape(-1, 2, 32)
    first, second = low[:, :, :32], low[:, :, 32:]
    q = np.stack([(first & 15) | ((high & 3) << 4), (second & 15) | (((high >> 2) & 3) << 4), (first >> 4) | (((high >> 4) & 3) << 4), (second >> 4) | (((high >> 6) & 3) << 4)], 2)
    return q.reshape(-1, 16, 16).view(np.int8) - np.int8(32)


def a_byte_each(packed):
    return np.ascontiguousarray(packed).view(np.int8).reshape(-1, 1, 32)


def six_bits_packed(q):
    """What ``six_bits`` unpacks: super-blocks x 16 x 16 small numbers (-32..31) as their 192 bytes."""
    six = (np.asarray(q, dtype=np.int16) + 32).astype(np.uint8).reshape(-1, 2, 4, 32)  # each half's four stretches of 32
    low, top = six & 15, six >> 4
    first, second = low[:, :, 0] | (low[:, :, 2] << 4), low[:, :, 1] | (low[:, :, 3] << 4)
    high = top[:, :, 0] | (top[:, :, 1] << 2) | (top[:, :, 2] << 4) | (top[:, :, 3] << 6)
    return np.concatenate([np.stack([first, second], 2).reshape(-1, 128), high.reshape(-1, 64)], 1)


def three_bits(packed):
    """Sixteen runs of 16 small numbers of 3 bits (-4..3) in 96 bytes: 32 bytes of top bits, then 64 of low pairs.
    Each half of the super-block is 32 bytes of low pairs: byte i's pair j (bits 2j, 2j+1) belongs to weight i % 16
    of run 2j (i < 16) or 2j + 1 of that half. The top bit of that weight is bit j (first half) or 4 + j (second)
    of top byte i; a small number is what its three bits say, less 4. Gives super-blocks x 16 x 16."""
    top, low = packed[:, :32].astype(np.int8), packed[:, 32:].reshape(-1, 2, 32).astype(np.int8)
    q = np.empty((len(packed), 2, 4, 2, 16), dtype=np.int8)  # half, pair of bits, which sixteen bytes, weight
    for half in range(2):
        for pair in range(4):
            both = ((low[:, half] >> (2 * pair)) & 3) + 4 * ((top >> (4 * half + pair)) & 1) - 4
            q[:, half, pair] = both.reshape(-1, 2, 16)
    return q.reshape(-1, 16, 16)


def four_bits_from_the_middle(packed):
    """A packing a file can have that is no kind here (no core sums it as it lies; what is read from it is kept
    8 bits a weight, which holds the same numbers: ``gguf``). A run of 32 small numbers of 4 bits in 16 bytes, the
    low halves the first sixteen: each what its 4 bits say, less 8 (-8..7). Gives runs x 1 x 32."""
    return (np.concatenate([packed & 15, packed >> 4], 1).astype(np.int8) - np.int8(8)).reshape(-1, 1, 32)


def five_bits_from_the_middle(packed):
    """Another packing that is no kind here, kept 8 bits a weight the same way. A run of 32 small numbers of 5 bits
    in 20 bytes: four bytes that are a 32-bit number, low byte first, whose bit ``j`` is the fifth bit of the run's
    weight ``j``; then 16 bytes of the low four bits, the low halves the first sixteen. Each is what its 5 bits
    say, less 16 (-16..15). Gives runs x 1 x 32."""
    return five_bits_less_sixteen(packed).astype(np.int8).reshape(-1, 1, 32)


def halves(packed):
    """The 4 bits of each of a run's 32 weights from the run's 16 bytes (any shape x 16, whole numbers): the low
    halves of the bytes are the first sixteen weights, the high halves the rest. Any shape x 32."""
    packed = np.asarray(packed).astype(np.int64)
    return np.concatenate([packed & 15, packed >> 4], -1)


def five_bits_less_sixteen(packed):
    """What a run's 20 bytes of 5 bits a weight say (any shape x 20, whole numbers): each weight's 5 bits less 16,
    its fifth bit from the first four bytes and its low four from the other sixteen. Any shape x 32, 64-bit."""
    packed = np.asarray(packed).astype(np.uint8)
    fifth = np.unpackbits(packed[..., :4], axis=-1, bitorder="little").astype(np.int64)
    return (halves(packed[..., 4:]) | (fifth << 4)) - 16


def two_bits_less_one(packed):
    """Super-blocks x bytes, a byte four small numbers of 2 bits (its lowest two bits the first), each what its
    bits say less 1 (-1, 0, 1 or 2): super-blocks x runs of 32 x 32."""
    two = (np.ascontiguousarray(packed)[..., None] >> np.arange(0, 8, 2, dtype=np.uint8)) & 3
    return (two.astype(np.int8) - 1).reshape(len(packed), -1, 32)


@dataclasses.dataclass(frozen=True)
class Kind:
    name: str  # in words, for saying which
    run: int  # columns to a run
    runs: int  # runs to a super-block
    most: int  # the most a small number can be, either way
    scaled: bool  # a run has a scale of its own (else only its super-block has one)
    offsets: bool  # a run has an offset, and a super-block a scale for them
    size: int  # bytes a super-block's small numbers are packed into
    small: typing.Callable  # those bytes (super-blocks x size, unsigned 8-bit) as the small numbers, 8-bit: super-blocks x runs x a run's length

    @property
    def columns(self):
        """The columns of a super-block."""
        return self.run * self.runs


KINDS = (
    Kind("4 bits a weight: super-blocks of 8 runs of 32, with offsets", 32, 8, 15, True, True, 128, four_bits),
    Kind("5 bits a weight: super-blocks of 8 runs of 32, with offsets", 32, 8, 31, True, True, 160, five_bits),
    Kind("6 bits a weight: super-blocks of 16 runs of 16", 16, 16, 32, True, False, 192, six_bits),
    Kind("8 bits a weight: runs of 32, each with a scale of its own", 32, 1, 128, False, False, 32, a_byte_each),
    Kind("3 bits a weight: super-blocks of 16 runs of 16", 16, 16, 4, True, False, 96, three_bits),
    Kind("2 bits a weight, each what its bits say less 1: super-blocks of 4 runs of 32", 32, 4, 2, False, False, 32, two_bits_less_one),
)

# One more kind is read but never summed in runs by a core: a table that is read a few rows at a time (and
# multiplied out) may be kept so. 16 bytes hold a run of 32 small numbers, 4 bits each naming one of sixteen fixed
# steps (the low halves of the bytes the first sixteen, the high halves the rest); the run has a scale of its own.
SIXTEEN_STEPS = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.int8)


def one_of_sixteen(packed):
    return np.concatenate([SIXTEEN_STEPS[packed & 15], SIXTEEN_STEPS[packed >> 4]], 1).reshape(-1, 1, 32)


# A table read a few rows at a time may also be kept evenly, as the file it came from has it: 4 bits a weight,
# each what its 4 bits say less 8, or 5 bits a weight, each what its 5 bits say less 16.
SIXTEEN_EVEN = np.arange(-8, 8, dtype=np.int8)


@dataclasses.dataclass(frozen=True)
class Lying:
    """A way a large table's small numbers are kept in a model's file as they lay in the file it came from.
    ``wide``: the bytes a run of 32 weights takes (after its scale, which the model keeps apart as a 16-bit whole
    number). ``small``: those bytes (any shape x ``wide``) to the run's 32 small numbers (any shape x 32, 64-bit).
    ``over``: the power of two a small number times its run's whole number is taken over to be the weight on the
    table's grid: no small number is larger than 2^``over``, so the weight has 16 bits whatever the two are."""

    wide: int
    over: int
    small: typing.Callable


# The ways there are, by the name a model's file has its table's small numbers under ("N.table.NAME").
TABLE_AS_IT_LIES = {
    "steps": Lying(16, 8, lambda packed: SIXTEEN_STEPS.astype(np.int64)[halves(packed)]),  # 4 bits, each one of sixteen fixed steps
    "even": Lying(16, 4, lambda packed: halves(packed) - 8),  # 4 bits less 8
    "five": Lying(20, 4, five_bits_less_sixteen),  # 5 bits less 16
}


IN_STEPS = Kind("4 bits a weight, each one of sixteen fixed steps: runs of 32, each with a scale of its own", 32, 1, 127, False, False, 16, one_of_sixteen)


# One more is read and never summed in runs by a core: the 2 bits a weight of the last kind above with a scale to
# every 64 weights, where a file has two scales that differ in what would be one super-block of 128. (A file
# whose weights are only -1, 0 and 1 is kept 2 bits a weight, or more closely: below.)
IN_TWO_BITS_OF_64 = Kind("2 bits a weight, each what its bits say less 1: runs of 64, each with a scale of its own", 64, 1, 2, False, False, 16,
                         lambda packed: two_bits_less_one(packed).reshape(len(packed), 1, 64))

# The five numbers a byte holds where each is one of three (0, 1 or 2), the first the most significant: the byte is
# their number in threes (0 to 242) times 256 over 243, rounded up, so each comes off the top as the byte is
# multiplied by three.
OF_THREE = np.array([[(byte * 3**place % 256 * 3) >> 8 for place in range(5)] for byte in range(256)], dtype=np.uint8)


def of_three_as_two_bits(packed):
    """Runs of 128 weights, each one of three, as their file packs them into 26 bytes (runs x 26), packed 2 bits a
    weight instead (runs x 32, as the kind of 2 bits a weight has them): the same weights. Of the 26 bytes, the first
    sixteen hold the run's first 80 weights (a byte's first number is one of the first sixteen weights, its second
    one of the next sixteen, and so on), the next eight the 40 after them the same way, and the last two the last
    eight, four to a byte."""
    numbers = OF_THREE[np.ascontiguousarray(packed)]  # runs x 26 x 5
    across = lambda some: some.transpose(0, 2, 1).reshape(len(some), -1)  # noqa: E731
    each = np.concatenate([across(numbers[:, :16]), across(numbers[:, 16:24]), across(numbers[:, 24:, :4])], 1).reshape(len(numbers), 32, 4)
    return (each << np.arange(0, 8, 2, dtype=np.uint8)).sum(2, dtype=np.uint8)


def on_a_grid(kind, d, less, scale, offset, rows, by=1.0):
    """A matrix's super-block scales as whole numbers on a grid a row: D and Dm (rows x super-blocks) and f (rows).

    ``d``, ``less``: every super-block's scale and its scale for the offsets as the source has them (``less``:
    None for a kind without offsets), times ``by`` (a constant the model multiplies the matrix by). ``scale``,
    ``offset``: every run's (super-blocks x runs; None where the kind has none).

    A row's f is the largest, not above FINEST, at which the rounded numbers keep every run's
    |D * sc| * kind.most + |Dm * m| within WIDE. It is found by lowering f from one that is surely too fine, and
    checking the whole numbers themselves each time: nothing here depends on how a logarithm is rounded."""
    d = np.asarray(d, dtype=np.float64) * by
    less = np.zeros_like(d) if less is None else np.asarray(less, dtype=np.float64) * by
    if not (np.isfinite(d).all() and np.isfinite(less).all()):
        raise ValueError("a super-block's scale is not a finite number: such a matrix is not a model's")
    scale = np.ones((len(d), kind.runs), dtype=np.int64) if scale is None else np.abs(np.asarray(scale, dtype=np.int64))
    offset = np.zeros((len(d), kind.runs), dtype=np.int64) if offset is None else np.abs(np.asarray(offset, dtype=np.int64))
    d = np.where((scale != 0).any(1), d, 0.0).reshape(rows, -1)  # a scale no run uses
    less = np.where((offset != 0).any(1), less, 0.0).reshape(rows, -1)
    scale, offset = scale.reshape(rows, d.shape[1], kind.runs), offset.reshape(rows, d.shape[1], kind.runs)

    def reach(of_scales, of_offsets):
        return (np.abs(of_scales)[:, :, None] * scale * kind.most + np.abs(of_offsets)[:, :, None] * offset).max(axis=(1, 2))

    _, exponent = np.frexp(reach(d, less))  # reach is in [2^(e-1), 2^e): at 2^-(25 - e) it is 2^24 or more, past the limit whatever the rounding
    f = np.minimum(25 - exponent, FINEST).astype(np.int64)
    while True:
        D, Dm = np.floor(d * 2.0 ** f[:, None] + 0.5), np.floor(less * 2.0 ** f[:, None] + 0.5)
        over = reach(D, Dm) > WIDE
        if not over.any():
            return D.astype(np.int64), Dm.astype(np.int64), f
        f = f - over


def multiplied_out(kind, small, D, Dm=None, scale=None, offset=None):
    """Every weight as its whole number, rows x columns: D * sc * q - Dm * m. ``small``: rows x bytes, packed."""
    rows = small.shape[0]
    q = kind.small(np.ascontiguousarray(small).reshape(-1, kind.size)).reshape(rows, -1, kind.runs, kind.run)
    by = np.asarray(D, dtype=np.int64)[:, :, None]  # what each run's small numbers are multiplied by: rows x super-blocks x runs
    if scale is not None:
        by = by * np.asarray(scale, dtype=np.int64).reshape(rows, -1, kind.runs)
    w = by[:, :, :, None] * q
    if offset is not None:
        w -= (np.asarray(Dm, dtype=np.int64)[:, :, None] * np.asarray(offset, dtype=np.int64).reshape(rows, -1, kind.runs))[:, :, :, None]
    return w.reshape(rows, -1)


# The arrays a model's file has for a matrix kept in runs, after the matrix's name:
#   .runs         one number: the kind, by its place in KINDS
#   .small        rows x bytes (unsigned 8-bit): the small numbers, packed as the kind says
#   .run.scale    rows x runs (8-bit): every run's scale (not in a kind whose runs have none)
#   .run.less     rows x runs (unsigned 8-bit): every run's offset (in a kind with offsets)
#   .block.scale  rows x super-blocks (32-bit): D
#   .block.less   rows x super-blocks (32-bit): Dm (in a kind with offsets)
#   .f            rows: the row's grid, as for any matrix
PARTS = ("runs", "small", "run.scale", "run.less", "block.scale", "block.less")


def arrays_of(kind, small, d, less, scale, offset, rows, by=1.0):
    """Those arrays, by what follows the matrix's name."""
    D, Dm, f = on_a_grid(kind, d, less, scale, offset, rows, by)
    out = {"runs": np.array([KINDS.index(kind)]), "small": np.ascontiguousarray(small).reshape(rows, -1), "block.scale": D.astype(np.int32), "f": f}
    if kind.scaled:
        out["run.scale"] = np.asarray(scale).reshape(rows, -1).astype(np.int8)
    if kind.offsets:
        out["run.less"], out["block.less"] = np.asarray(offset).reshape(rows, -1).astype(np.uint8), Dm.astype(np.int32)
    return out


def parts_of(kind):
    """The arrays a matrix of a kind has, besides its kind's number and its rows' grids."""
    return ("small", "block.scale") + (("run.scale",) if kind.scaled else ()) + (("run.less", "block.less") if kind.offsets else ())


def kind_of(arrays, name):
    """A matrix's kind, and how many super-blocks a row of it has. A kind's number that is not one of ``KINDS``, a
    matrix that lacks an array of its kind or has one its kind has not, or arrays whose shapes do not go together,
    are not a model's: refused."""
    number = int(arrays[name + ".runs"][0])
    if not 0 <= number < len(KINDS):
        raise ValueError(f"{name} is kept in runs of a kind this does not know (the file's '{name}.runs' says {number})")
    kind = KINDS[number]
    have = {part for part in PARTS[1:] if f"{name}.{part}" in arrays}
    shapes = {part: tuple(np.asarray(arrays[f"{name}.{part}"]).shape) for part in have}
    rows = len(arrays[name + ".f"]) if name + ".f" in arrays else -1
    packed = shapes.get("small", ())
    fits = have == set(parts_of(kind)) and len(packed) == 2 and packed[0] == rows and packed[1] > 0 and packed[1] % kind.size == 0
    blocks = packed[1] // kind.size if fits else 0
    if not fits or any(shapes[part] != (rows, blocks * (kind.runs if part.startswith("run.") else 1)) for part in have - {"small"}):
        raise ValueError(f"{name}: its arrays are not those of a matrix kept in runs of the kind it says ({', '.join(sorted(have)) or 'none'}, "
                         f"of shapes that do not go together or not the kind's)")
    return kind, blocks


def weights_of(arrays, name):
    """A matrix's weights multiplied out (whole numbers, rows x columns), from a model's arrays."""
    kind, _ = kind_of(arrays, name)
    part = lambda what: np.asarray(arrays[f"{name}.{what}"]) if f"{name}.{what}" in arrays else None  # noqa: E731
    return multiplied_out(kind, np.asarray(arrays[name + ".small"]), part("block.scale"), part("block.less"), part("run.scale"), part("run.less"))


def columns_of(arrays, name):
    kind, blocks = kind_of(arrays, name)
    return blocks * kind.columns


# A row's sum of such weights against narrowed values is taken exactly in 64-bit floating point (the reference does)
# while the row is no wider than this: a weight within WIDE, a value multiplied back within 127 * 259.
EXACT_COLUMNS = 2**53 // (WIDE * 127 * 259)


assert all(kind.columns % VALUES_RUN == 0 and VALUES_RUN % kind.run == 0 for kind in KINDS)
assert all(kind.most * 127 * (128 if kind.scaled else 1) * kind.run < 2**31 for kind in KINDS), "a run's sum times its scale is to fit 32 bits"
assert all(255 * 259 * 127 * VALUES_RUN * kind.runs < 2**31 for kind in KINDS if kind.offsets), "a super-block's offsets against the values' sums are to fit 32 bits"
assert math.log2(WIDE + 1) == 23
