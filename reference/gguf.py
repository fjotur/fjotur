"""A model's weights as a GGUF file holds them: read here as the whole numbers they are.

A GGUF file (the format llama.cpp reads; its layout is public: ``docs/gguf.md`` of the ggml project) keeps most of a
model's weights a few bits each, in runs of 16 or 32 weights along a row, every run with a scale of its own:

- "Q8_0": runs of 32, each weight 8 bits (-128..127) times the run's scale (a 16-bit floating-point number);
- "Q4_K": 256 weights at a time, in 8 runs of 32. A weight is 4 bits (0..15) times its run's scale, less its
  run's offset; a run's scale and offset are each a 6-bit whole number (0..63) times one 16-bit floating-point
  number for the 256;
- "Q6_K": 256 weights at a time, in 16 runs of 16. A weight is 6 bits (-32..31) times its run's scale, an 8-bit
  whole number (-128..127) times one 16-bit floating-point number for the 256;
- "Q3_K": 256 weights at a time, in 16 runs of 16. A weight is 3 bits (-4..3) times its run's scale, a 6-bit
  whole number less 32 (-32..31) times one 16-bit floating-point number for the 256;
- "Q4_0": runs of 32, each weight 4 bits less 8 (-8..7) times the run's scale (a 16-bit floating-point number);
- "Q5_0": runs of 32, each weight 5 bits less 16 (-16..15) times the run's scale (a 16-bit floating-point number).

A 16-bit floating-point number is a whole number times a power of two, so every such weight is exactly a whole
number times a power of two: nothing here is rounded. ``Blocks`` keeps the parts apart (the small whole numbers
still packed as the file has them, every run's scale and offset, every super-block's scales), which is what an
engine that sums whole numbers a run at a time needs (``runs.py``: what such a weight is as a model's);
``Blocks.plain`` multiplies them out. The last two kinds are not summed as they lie by any core: their small
numbers are read and kept in the kind of 8 bits, which has the same runs and holds the same numbers and scales, so
the weights are the file's exactly and take more room than the file gives them (twice, or eight bits for five).

Written from the format's description and the layout of its blocks, not from another reader's code. Only what is
listed above (and tensors kept as 32- or 16-bit floating point) is read; a file with another kind is refused.

    uv run --group torch python reference/gguf.py FILE.gguf            (what the file holds)
"""
import dataclasses
import mmap
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import runs  # noqa: E402

SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}  # a value's kind by its number in the file
STRING, ARRAY = 8, 9
KINDS = {0: "F32", 1: "F16", 2: "Q4_0", 6: "Q5_0", 8: "Q8_0", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 20: "IQ4_NL", 30: "BF16", 42: "Q2_0",
         142: "PQ2_0", 143: "PTQ1_0"}  # a tensor's kind by its number, of those read here
NAMED = {3: "Q4_1", 7: "Q5_1", 9: "Q8_1", 10: "Q2_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 21: "IQ3_S", 22: "IQ2_S",
         23: "IQ4_XS", 29: "IQ1_M", 39: "MXFP4"}  # kinds not read here, for saying which
# weights a block, bytes a block
SIZES = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210), "IQ4_NL": (32, 18),
         "Q3_K": (256, 110), "Q4_0": (32, 18), "Q5_0": (32, 22), "Q2_0": (64, 18), "PQ2_0": (128, 34), "PTQ1_0": (128, 28)}


def floating(kind, data):
    """A tensor kept in floating point, as 64-bit numbers. ("BF16": the top 16 bits of a 32-bit number.)"""
    if kind == "BF16":
        return (np.frombuffer(data, dtype="<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return np.frombuffer(data, dtype="<f4" if kind == "F32" else "<f2").astype(np.float64)


AT_ONCE = 1 << 16  # blocks multiplied out at a time (``Blocks.plain``)


@dataclasses.dataclass
class Blocks:
    """A tensor's weights as its file has them, the parts apart (``runs``: what each is). ``kind``: the kind of
    runs (``runs.Kind``). ``small``: super-blocks x bytes, the small whole numbers still packed, the file's own
    bytes. ``d``: every super-block's scale; ``less``: its scale for the offsets (None where the kind has no
    offsets). ``scale``, ``offset``: every run's (super-blocks x runs; None where the kind has none). The
    super-blocks' scales are exact: whole numbers times powers of two, held in 64-bit floating point.
    ``shape``: the tensor's, rows first; a row is whole super-blocks."""

    kind: runs.Kind
    shape: tuple
    small: np.ndarray
    d: np.ndarray
    less: np.ndarray | None
    scale: np.ndarray | None
    offset: np.ndarray | None

    @property
    def run(self):
        return self.kind.run

    @property
    def q(self):
        """The small whole numbers: runs x a run's length."""
        return self.kind.small(self.small).reshape(-1, self.kind.run)

    def plain(self):
        """Every weight multiplied out, in the tensor's shape: exact in 64-bit floating point. (Some blocks at a
        time: a token table so multiplied out is most of a machine's memory, and is not held there twice.)"""
        out = np.empty((len(self.small), self.kind.columns), dtype=np.float64)
        for first in range(0, len(out), AT_ONCE):
            some = slice(first, first + AT_ONCE)
            part = self.kind.small(self.small[some]).astype(np.float64) * self.d[some, None, None]
            if self.scale is not None:
                part *= self.scale[some, :, None]
            if self.offset is not None:
                part -= (self.less[some, None] * self.offset[some])[:, :, None]
            out[some] = part.reshape(len(part), -1)
        return out.reshape(self.shape)

    def rows(self, which):
        """Some of the rows (a slice, or the rows' numbers), as the same kind of thing."""
        rows = np.arange(self.shape[0])[which]
        to_a_row = self.shape[1] // self.kind.columns
        blocks = (rows[:, None] * to_a_row + np.arange(to_a_row)).reshape(-1)
        some = lambda part: None if part is None else part[blocks]  # noqa: E731
        return Blocks(self.kind, (len(rows), self.shape[1]), self.small[blocks], self.d[blocks], some(self.less), some(self.scale), some(self.offset))

    def columns(self, which):
        """The columns in another order, or some of them (the columns' numbers), as the same kind of thing: only
        where whole super-blocks change places or are taken, each staying as it is. (Columns taken out of a
        super-block would have its scale without being one.)"""
        which, wide = np.asarray(which), self.kind.columns
        starts = which[::wide]
        if len(which) % wide or (starts % wide).any() or not np.array_equal(which, (starts[:, None] + np.arange(wide)).reshape(-1)):
            raise ValueError(f"columns that are not whole super-blocks of {wide} in another order: such a matrix cannot be kept in the same runs")
        to_a_row = self.shape[1] // wide
        blocks = (np.arange(self.shape[0])[:, None] * to_a_row + starts // wide).reshape(-1)
        some = lambda part: None if part is None else part[blocks]  # noqa: E731
        return Blocks(self.kind, (self.shape[0], len(which)), self.small[blocks], self.d[blocks], some(self.less), some(self.scale), some(self.offset))


def halves(two_bytes):
    """16-bit floating-point numbers, exactly, as 64-bit ones."""
    return np.ascontiguousarray(two_bytes).view("<f2").astype(np.float64)[..., 0]


def six_bits_of_eight_runs(packed):
    """Eight runs' scales and offsets, 6 bits each, in 12 bytes: the first four plainly in the low 6 bits of bytes
    0-3 (scales) and 4-7 (offsets); the last four with their low 4 bits in bytes 8-11 (scale low, offset high)
    and their top 2 bits in the top 2 bits of bytes 0-3 (scales) and 4-7 (offsets)."""
    packed = packed.astype(np.int64)
    scale = np.concatenate([packed[:, 0:4] & 63, (packed[:, 8:12] & 15) | ((packed[:, 0:4] >> 6) << 4)], 1)
    less = np.concatenate([packed[:, 4:8] & 63, (packed[:, 8:12] >> 4) | ((packed[:, 4:8] >> 6) << 4)], 1)
    return scale, less


def six_bits_of_sixteen_runs(packed):
    """Sixteen runs' scales, 6 bits each, in 12 bytes: the low 4 bits of the first eight in the low halves of bytes
    0-7, of the last eight in the high halves; the top 2 bits of runs i, 4 + i, 8 + i and 12 + i are the four pairs
    of bits of byte 8 + i, the lowest pair first. A scale is what its six bits say, less 32."""
    packed = packed.astype(np.int64)
    low = np.concatenate([packed[:, :8] & 15, packed[:, :8] >> 4], 1)
    top = np.concatenate([(packed[:, 8:12] >> (2 * pair)) & 3 for pair in range(4)], 1)
    return (low | (top << 4)) - 32


# Where a block of each kind has its parts. (How the small numbers are packed inside their bytes is ``runs``'s to say.)
def q8_0(data, shape):
    blocks = data.reshape(-1, 34)
    return Blocks(runs.KINDS[3], shape, blocks[:, 2:], halves(blocks[:, :2]), None, None, None)


def with_offsets(kind, bytes_a_block):
    def read(data, shape):
        blocks = data.reshape(-1, bytes_a_block)
        scale, offset = six_bits_of_eight_runs(blocks[:, 4:16])
        return Blocks(kind, shape, blocks[:, 16:], halves(blocks[:, 0:2]), halves(blocks[:, 2:4]), scale, offset)
    return read


def q6_k(data, shape):
    blocks = data.reshape(-1, 210)
    return Blocks(runs.KINDS[2], shape, blocks[:, :192], halves(blocks[:, 208:210]), None, np.ascontiguousarray(blocks[:, 192:208]).view(np.int8).astype(np.int64), None)


def iq4_nl(data, shape):
    blocks = data.reshape(-1, 18)
    return Blocks(runs.IN_STEPS, shape, blocks[:, 2:], halves(blocks[:, :2]), None, None, None)


def q3_k(data, shape):
    blocks = data.reshape(-1, 110)
    return Blocks(runs.KINDS[4], shape, blocks[:, :96], halves(blocks[:, 108:110]), None, six_bits_of_sixteen_runs(blocks[:, 96:108]), None)


def q4_0(data, shape):
    """(Kept as the kind of 8 bits, which has the same runs, each with its scale.)"""
    blocks = data.reshape(-1, 18)
    return Blocks(runs.KINDS[3], shape, runs.four_bits_from_the_middle(blocks[:, 2:]).view(np.uint8).reshape(-1, 32), halves(blocks[:, :2]), None, None, None)


def q5_0(data, shape):
    """(Kept as the kind of 8 bits, as the 4 bits less 8 are.)"""
    blocks = data.reshape(-1, 22)
    return Blocks(runs.KINDS[3], shape, runs.five_bits_from_the_middle(blocks[:, 2:]).view(np.uint8).reshape(-1, 32), halves(blocks[:, :2]), None, None, None)


TWO_BITS = runs.KINDS[5]


def pq2_0(data, shape):
    blocks = data.reshape(-1, 34)
    return Blocks(TWO_BITS, shape, blocks[:, 2:], halves(blocks[:, :2]), None, None, None)


def q2_0(data, shape):
    """(A scale to every 64 weights. Where every two of a row's that follow each other are the same scale, which
    is how a file made of weights with a scale to every 128 has them, it is kept as the kind of 128, the same
    weights; else as it is, which no core sums.)"""
    blocks = data.reshape(-1, 18)
    d = halves(blocks[:, :2])
    if shape[-1] % 128 == 0 and np.array_equal(d[::2], d[1::2]):
        return Blocks(TWO_BITS, shape, np.ascontiguousarray(blocks[:, 2:]).reshape(-1, 32), d[::2], None, None, None)
    return Blocks(runs.IN_TWO_BITS_OF_64, shape, blocks[:, 2:], d, None, None, None)


def ptq1_0(data, shape):
    """(Kept as the kind of 2 bits a weight, which holds the same weights. A run's scale comes after its weights
    here.)"""
    blocks = data.reshape(-1, 28)
    return Blocks(TWO_BITS, shape, runs.of_three_as_two_bits(blocks[:, :26]), halves(blocks[:, 26:]), None, None, None)


READERS = {"Q3_K": q3_k, "Q4_0": q4_0, "Q5_0": q5_0, "Q8_0": q8_0, "Q4_K": with_offsets(runs.KINDS[0], 144), "Q5_K": with_offsets(runs.KINDS[1], 176), "Q6_K": q6_k, "IQ4_NL": iq4_nl,
           "Q2_0": q2_0, "PQ2_0": pq2_0, "PTQ1_0": ptq1_0}


TURNED = "prism.hadamard."  # what a file says of itself begins so where its matrices are kept times signs and a mixing of their columns (a Hadamard matrix)


AS_A_TABLE = {"IQ4_NL": "steps", "Q4_0": "even", "Q5_0": "five"}  # the kinds a large table can be kept in as it lies, and what such a table is called (``runs.TABLE_AS_IT_LIES``)


def columns_a_block(kind):
    """The columns a super-block of a kind of tensor takes (the file's name for the kind), as the tensor is given
    here: of 2 bits a weight with a scale to every 64 that is 128, since such a tensor is given in super-blocks
    of 128 wherever its scales allow (``q2_0``), and whoever asks whether columns can change places a super-block
    at a time is to be told no where it might not be so."""
    return {"Q8_0": runs.KINDS[3], "Q4_K": runs.KINDS[0], "Q5_K": runs.KINDS[1], "Q6_K": runs.KINDS[2], "IQ4_NL": runs.IN_STEPS, "Q3_K": runs.KINDS[4],
            "Q4_0": runs.KINDS[3], "Q5_0": runs.KINDS[3], "Q2_0": TWO_BITS, "PQ2_0": TWO_BITS, "PTQ1_0": TWO_BITS}[kind].columns


class File:
    """A GGUF file opened: ``said`` (what it says of itself, by key; a long list as its length only, but what it
    says of how its matrices are turned, which is whole) and
    ``tensors`` (name -> kind, shape with rows first, where its bytes start, how many bytes)."""

    turning = None  # how its matrices are kept turned (``Turning``): read as it lies, a file is not asked that (``TurnedBack``)

    def __init__(self, path, long=64):
        self.path = pathlib.Path(path)
        with open(self.path, "rb") as opened:
            self.bytes = mmap.mmap(opened.fileno(), 0, access=mmap.ACCESS_READ)
        self._blocks = {}  # the last few tensors asked for as their blocks: one of many matrices kept together is asked for again and again
        view, self.at = self.bytes, 0
        if view[:4] != b"GGUF":
            raise ValueError(f"{self.path.name} is not a GGUF file")
        version, count, said = self._take("<I", 4)[0], *self._take("<QQ", 0)
        if version != 3:
            raise ValueError(f"{self.path.name} is version {version} of the format; version 3 is read here")
        self.said = {}
        for _ in range(said):
            key, kind = self._string(), self._take("<I")[0]
            self.said[key] = self._value(kind, None if key.startswith(TURNED) else long)  # (how its matrices are turned is needed whole: a sign a column)
        found = []
        for _ in range(count):
            name, dimensions = self._string(), self._take("<I")[0]
            shape = self._take(f"<{dimensions}Q")
            kind, start = self._take("<IQ")
            found.append((name, kind, tuple(reversed(shape)), start))  # the file says the innermost first: rows first here
        alignment = int(self.said.get("general.alignment", 32))
        base = self.at + (alignment - self.at % alignment) % alignment
        self.tensors = {}
        for name, kind, shape, start in found:
            if kind not in KINDS:
                raise ValueError(f"{self.path.name}: {name} is kept as {NAMED.get(kind, f'kind {kind}')}, which is not read here")
            per, size = SIZES[KINDS[kind]]
            weights = int(np.prod(shape, dtype=np.int64))
            if weights % per:
                raise ValueError(f"{self.path.name}: {name} has {weights} weights, not whole blocks of {per}")
            self.tensors[name] = (KINDS[kind], shape, base + start, weights // per * size)

    def _take(self, form, skip=0):
        self.at += skip
        values = struct.unpack_from(form, self.bytes, self.at)
        self.at += struct.calcsize(form)
        return values

    def _string(self):
        length = self._take("<Q")[0]
        text = self.bytes[self.at:self.at + length].decode("utf-8", errors="replace")
        self.at += length
        return text

    def _value(self, kind, long):
        if kind in SCALARS:
            return self._take(SCALARS[kind])[0]
        if kind == STRING:
            return self._string()
        if kind == ARRAY:
            of, length = self._take("<IQ")
            if of in SCALARS and long is not None and length > long:  # a long list of numbers: stepped over
                self.at += struct.calcsize(SCALARS[of]) * length
                return length
            values = [self._value(of, long) for _ in range(length)]
            return values if long is None or length <= long else length
        raise ValueError(f"{self.path.name}: a value of kind {kind}, which the format does not have")

    def blocks(self, name):
        """A quantized tensor as its runs of small whole numbers (``Blocks``): its rows are the rows of its last
        dimension, one after another (a tensor of several matrices kept together is their rows, matrix after matrix)."""
        if name not in self._blocks:
            kind, shape, start, size = self.tensors[name]
            if kind not in READERS:
                raise ValueError(f"{name} is kept as {kind}: floating point, not runs of small whole numbers")
            if shape[-1] % SIZES[kind][0]:
                raise ValueError(f"{name}: a row of {shape[-1]} weights is not whole blocks of {SIZES[kind][0]}")
            while len(self._blocks) >= 4:
                del self._blocks[next(iter(self._blocks))]
            self._blocks[name] = READERS[kind](np.frombuffer(self.bytes, dtype=np.uint8, count=size, offset=start), (int(np.prod(shape[:-1], dtype=np.int64)), shape[-1]))
        return self._blocks[name]

    def plain(self, name):
        """A tensor's weights multiplied out, as 64-bit floating point in its shape (rows first)."""
        kind, shape, start, size = self.tensors[name]
        if kind in READERS:
            return self.blocks(name).plain().reshape(shape)
        return floating(kind, self.bytes[start:start + size]).reshape(shape)

    def steps(self, name):
        """A tensor that is kept 4 or 5 bits a weight in runs of 32, each with its scale, as it lies in the file:
        the small numbers still packed (rows x runs x the bytes of a run, 16 or 20: the file's own bytes, not read
        until they are asked for), every run's scale (rows x runs, 16-bit floating point), and what the bits name
        (``runs.TABLE_AS_IT_LIES``: "steps", one of sixteen fixed ones; "even", 4 bits less 8; "five", 5 bits less
        16). None for a tensor kept any other way. For a table too large to multiply out, which a model written
        from this file keeps as it is here."""
        kind, shape, start, size = self.tensors[name]
        if kind not in AS_A_TABLE or len(shape) != 2:
            return None
        lying = np.frombuffer(self.bytes, dtype=np.uint8, count=size, offset=start).reshape(shape[0], shape[1] // 32, SIZES[kind][1])
        return lying[:, :, 2:], np.ascontiguousarray(lying[:, :, :2]).view("<f2")[:, :, 0], AS_A_TABLE[kind]

    def rows(self, name, which):
        """Some rows of a tensor (of its last dimension's rows, one after another; a slice, or the rows' numbers)
        multiplied out, as 64-bit floating point: only those rows are read."""
        kind, shape, start, size = self.tensors[name]
        many = int(np.prod(shape[:-1], dtype=np.int64)) if len(shape) > 1 else shape[0]
        each = size // many  # a row's bytes: only the rows asked for are taken out of the file (a table may be far larger than memory)
        taken = np.frombuffer(self.bytes, dtype=np.uint8, count=size, offset=start).reshape(many, each)[which]
        if kind in READERS:
            return READERS[kind](np.ascontiguousarray(taken).reshape(-1), (len(taken), shape[-1])).plain()
        out = floating(kind, np.ascontiguousarray(taken).tobytes())
        return out.reshape(len(taken), shape[-1]) if len(shape) > 1 else out


class InParts:
    """A model's GGUF file where it is given out in several: what the parts say of themselves taken together (a
    key of the first to say it), every tensor read from the part that holds it. As one ``File`` otherwise. Parts
    that say how many they are of, or how many tensors there are in all, are held to it: a part left out would be
    a model with tensors missing, and some models are read whichever tensors they have."""

    turning = None  # (as ``File``)

    def __init__(self, paths, long=64):
        self.parts = [File(path, long) for path in paths]
        self.path = self.parts[0].path
        self.said, self.tensors, self.where = {}, {}, {}
        for part in self.parts:
            for key, value in part.said.items():
                self.said.setdefault(key, value)
            for name, entry in part.tensors.items():
                if name in self.tensors:
                    raise ValueError(f"{part.path.name}: {name} is in {self.where[name].path.name} too")
                self.tensors[name], self.where[name] = entry, part
        of, in_all = self.said.get("split.count"), self.said.get("split.tensors.count")
        if (of is not None and int(of) != len(self.parts)) or (in_all is not None and int(in_all) != len(self.tensors)):
            raise ValueError(f"{self.path.name} and the files with it: {len(self.parts)} parts holding {len(self.tensors)} tensors, where they say {of} parts and {in_all} tensors")

    def blocks(self, name):
        return self.where[name].blocks(name)

    def plain(self, name):
        return self.where[name].plain(name)

    def rows(self, name, which):
        return self.where[name].rows(name, which)

    def steps(self, name):
        return self.where[name].steps(name)


# What llama.cpp calls a layer's tensors, in a model of attention and one feed-forward step, by the original's names
PARTS = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
         "ffn_down": "mlp.down_proj", "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}
WHOLE = {"token_embd.weight": "embed_tokens.weight", "output.weight": "lm_head.weight", "output_norm.weight": "norm.weight"}
# ... and in a model with layers of two kinds (the file calls it "qwen35"): the tensors of a layer that keeps a
# matrix and of attention with a gate, and a layer's second normalising under another name. (Checked against a
# real file and the original it was made from, tensor by tensor: research_notes/GGUF 的權重格式/qwen35.md.)
PARTS_OF_TWO_KINDS = {
    **{name: theirs for name, theirs in PARTS.items() if name != "ffn_norm"}, "post_attention_norm": "post_attention_layernorm",
    "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm", "attn_qkv": "linear_attn.in_proj_qkv", "attn_gate": "linear_attn.in_proj_z",
    "ssm_beta": "linear_attn.in_proj_b", "ssm_alpha": "linear_attn.in_proj_a", "ssm_out": "linear_attn.out_proj", "ssm_conv1d": "linear_attn.conv1d", "ssm_norm": "linear_attn.norm",
    "ssm_dt": "linear_attn.dt_bias", "ssm_a": "linear_attn.A_log"}
TWO_KINDS = "qwen35"
# ... and where such a model's feed-forward step is a mixture of experts (the file calls it "qwen35moe"): the router,
# the expert every position goes through and the row it is counted by, each a tensor of its own; and every expert's
# gate, up and down, all the experts' of a kind kept together as one tensor (experts x rows x columns). They are
# given here an expert at a time, under the names the library gives them when it names every expert on its own.
MIXTURE = TWO_KINDS + "moe"
PARTS_OF_A_MIXTURE = {"ffn_gate_inp": "mlp.gate", "ffn_gate_inp_shexp": "mlp.shared_expert_gate", "ffn_gate_shexp": "mlp.shared_expert.gate_proj",
                      "ffn_up_shexp": "mlp.shared_expert.up_proj", "ffn_down_shexp": "mlp.shared_expert.down_proj"}
EXPERTS_TOGETHER = {"ffn_gate_exps": "gate_proj", "ffn_up_exps": "up_proj", "ffn_down_exps": "down_proj"}
# ... and in a Gemma 4 model of attention and one feed-forward step (the file calls it "gemma4"): each of a layer's
# two steps is normalised before and after, queries and keys are normalised, and a layer has a number of its own
# that what it adds is multiplied by. Every number is kept as the original has it: nothing is added to a gain.
# (Checked against a real file of 4 bits a weight and the floating-point original it was trained to be written
# as, three layers tensor by tensor: the gains and the layers' own numbers the same to the last bit, the matrices
# the same way up and a twentieth of their length away, which is what 4 bits lose.)
GEMMA = "gemma4"
PARTS_OF_GEMMA = {**{name: theirs for name, theirs in PARTS.items() if not name.endswith("_norm")}, "attn_norm": "input_layernorm",
                  "post_attention_norm": "post_attention_layernorm", "ffn_norm": "pre_feedforward_layernorm", "post_ffw_norm": "post_feedforward_layernorm",
                  "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm", "layer_output_scale": "layer_scalar"}
# ... and in a Muse Glimmer model (the file calls it "muse-glimmer"): a layer's two steps are normalised before and
# after as a Gemma 4's are, and what attention gives goes through a gate with a matrix of its own. The four gains of a
# layer are kept with the one added that the original leaves out; the last normalising's is kept as it is. The file
# has two more to a layer that the original has none of: what a query is multiplied by after it is normalised, one
# number of the original's account of itself, written out a column at a time, and ones for the keys. And the rows of
# the queries' and the keys' matrices lie in another order: a head's columns are turned two by two, which in the file
# are one beside the other and in the original half a head apart. (Checked against the real file of 4 bits a weight
# its makers trained, and the original: the names, shapes and kinds of all 52 layers the same, the gains of three
# layers within 0.03 of the original's with the one taken off, every query's number 3.87, every key's 1; and in four
# layers, one that turns nothing among them, the queries and keys follow the original's at 0.98 and more in this
# order of rows, and at 0.04 and less as they lie.)
MUSE = "muse-glimmer"
PARTS_OF_MUSE = {**{name: theirs for name, theirs in PARTS_OF_GEMMA.items() if name not in ("attn_q_norm", "attn_k_norm", "layer_output_scale")},
                 "attn_gate": "self_attn.gate_proj"}
TURNED_IN_PAIRS = {"attn_q": "num_attention_heads", "attn_k": "num_key_value_heads"}  # ... and how many heads the original says each has
CONSTANTS_OF_MUSE = {"attn_q_norm": "qk_scale_factor", "attn_k_norm": None}  # the number of the original's account every column has (None: one)
# What a file keeps that is llama.cpp's own and no tensor of the original: what each pair of columns is turned by,
# which the original says in its account of itself.
NOT_THE_ORIGINALS = ("rope_freqs.weight",)
# The originals that are numbers of a layer and not a matrix or a gain: named without the file's ".weight"
BARE = ("ssm_dt", "ssm_a", "layer_output_scale")
KEPT_AS = {"bfloat16": "BF16", "float16": "F16", "float32": "F32", "float64": "F64"}  # what an original says its numbers are, as a file of its own names the kind
# ... and where such a mixture model keeps several streams to a position (the file calls it "qwen4exp"): what mixes
# the streams before a step (a gain, a wide matrix, and a narrow one kept as one tensor with the few rows that say
# how much of the step goes back to each stream: the narrow one's rows first), the same once more before the scores,
# the layer that reads a table by the tokens (the table itself is one tensor for the whole model, its rows as the
# original's pieces have them one after another; the numbers its rows are found by are in what the file says of
# itself, not tensors), and attention's small queries and key for choosing positions (one matrix in the original,
# the queries' rows first; two tensors here). (Checked against a real file and the original it was made from by
# fetching the same tensors of both: the streams lie in the same order, gains are kept with the one added as in the
# other models of two kinds, the table's 4-bit steps multiplied out are the original's rows to 8 parts in 100 and
# other rows' not at all.)
SEVERAL = "qwen4exp"
# A layer's tensors by what the file calls its model (one of another name: ``PARTS``); what a mixture or several streams add is added to these
PARTS_BY_MODEL = {TWO_KINDS: PARTS_OF_TWO_KINDS, MIXTURE: PARTS_OF_TWO_KINDS, SEVERAL: PARTS_OF_TWO_KINDS, GEMMA: PARTS_OF_GEMMA, MUSE: PARTS_OF_MUSE}
PARTS_OF_SEVERAL_STREAMS = {
    "hc_attn_norm": "attn_hyper_connection.hc_norm", "hc_ffn_norm": "mlp_hyper_connection.hc_norm", "hc_attn_up": "attn_hyper_connection.input_mix_weight_up",
    "hc_ffn_up": "mlp_hyper_connection.input_mix_weight_up", "ple_key": "ple.key_proj", "ple_value": "ple.value_proj", "ple_norm_key": "ple.norm_key",
    "ple_norm_query": "ple.norm_query", "ple_norm_conv": "ple.norm_conv", "ple_conv1d": "ple.conv1d"}
NARROW_AND_BACK = {"hc_attn_down_inject": "attn_hyper_connection", "hc_ffn_down_inject": "mlp_hyper_connection"}
WHOLE_OF_SEVERAL_STREAMS = {"output_hc_norm.weight": "hyper_connection_mixer.hc_norm.weight", "output_hc_down.weight": "hyper_connection_mixer.input_mix_weight_down.weight",
                            "output_hc_up.weight": "hyper_connection_mixer.input_mix_weight_up.weight"}
TABLE = "per_layer_token_embd.weight"
TABLES_NUMBERS = {"ple.layer_multipliers": "layer_multipliers", "ple.head_vocab_sizes": "ngram_heads_vocab_sizes", "ple.head_offsets": "ngram_heads_offsets"}
CHOOSING = {"q_norm": "q_layernorm", "k_norm": "k_layernorm"}
# What the layer for guessing at tokens to come has that no layer of the model has (a file of several streams): the
# two gains its entering is normalised by, and the mixing of its streams before the scores. (The matrix its entering
# is summed by is one in the file and two in the original: ``AsItsOriginal``.)
GUESSING = "mtp."
GUESSINGS_OWN = {"enorm": "pre_fc_norm_embedding", "hnorm": "pre_fc_norm_hidden", "hc_head_norm": "hyper_connection_mixer.hc_norm",
                 "hc_head_down": "hyper_connection_mixer.input_mix_weight_down", "hc_head_up": "hyper_connection_mixer.input_mix_weight_up"}
ENTERING = ("fc_embedding", "fc_hidden")  # the columns a token's row is summed by, then the columns one of the streams is


@dataclasses.dataclass(frozen=True)
class Turning:
    """How a file keeps its matrices turned: every ``block`` columns mixed (a Hadamard matrix over the root of
    ``block``), each column with a sign first, +1 or -1: ``signs``, by how many columns a matrix has."""

    block: int
    signs: dict


TURNED_BACK = "turned back"  # the kind ``TurnedBack`` says a tensor is of where it gives the tensor turned back: 64-bit floating point, made from what the file keeps


def mixed_in_blocks(values, block):
    """Rows of numbers (rows x columns, 64-bit floating point; changed where they lie), every ``block`` columns of
    a row times the Hadamard matrix of that size over the square root of ``block``: the matrix that is +1 where
    the numbers of a row and a column share an even count of bits and -1 elsewhere (its own inverse once it is
    divided so, and the same read by rows or by columns). ``block``: a power of two."""
    rows, wide = values.shape
    for start in range(0, rows, 1024):  # (a stretch of rows at a time: what is held beside the rows stays small)
        some = values[start:start + 1024]
        span = 1
        while span < block:
            pairs = some.reshape(len(some), wide // (2 * span), 2, span)
            first = pairs[:, :, 0].copy()
            pairs[:, :, 0] += pairs[:, :, 1]
            pairs[:, :, 1] = first - pairs[:, :, 1]
            span *= 2
    values /= np.sqrt(block)
    return values


class TurnedBack:
    """A file whose matrices are kept turned, as a file that keeps the same model plainly: asked for as ``File``
    is, and read as a model's (``AsItsOriginal``) like one.

    Such a file keeps, of a matrix W it names, W times signs (+1 or -1 a column, the same for every matrix of that
    many columns) times a Hadamard matrix mixing every ``block`` columns; whoever computes with the file gives
    what the matrix is summed against the signs and the mixing first, which comes to the same product. Here the
    matrix itself is turned back, what is kept times the mixing and then the signs: 64-bit floating point, and
    exact where what is kept is small whole numbers times a scale. The table a token's row is read from is kept
    the same way, and so are a row's numbers turned back as they are read.

    One matrix of a layer that keeps a matrix, the one the layer's memory leaves through, is kept turned in
    another order of its columns than the file's own (by head of values and then head of keys, where the file has
    them the other way round); its columns are put in the file's order.

    The tensors turned back are said to be of the kind ``TURNED_BACK``: their runs of small whole numbers are not
    the model's weights, and are not given as its (``blocks``). They are given as what they are (``kept``) to
    whoever computes as the file's own program does, turning what a matrix is summed against (``turning`` says
    how) and leaving the matrix as it lies; ``rows_turned`` names the tensors whose rows are what is turned (a
    table: a row read from it is mixed and then given the signs)."""

    def __init__(self, file):
        self.file, self.path = file, file.path
        said = {key.removeprefix(TURNED): value for key, value in file.said.items() if key.startswith(TURNED)}
        as_read = {"version": 1, "transform": "normalized-sylvester-walsh-hadamard", "axis": "input-last-dimension", "sign_mode": "explicit"}
        for key, value in as_read.items():
            if said.get(key) != value:
                raise ValueError(f"{self.path.name} keeps its matrices turned with '{TURNED}{key}' {said.get(key)!r}: only {value!r} is turned back here")
        if said.get("tied_output"):
            raise ValueError(f"{self.path.name} keeps its matrices turned and reads its scores from the table of tokens ('{TURNED}tied_output'), which is not turned back here")
        self.block = int(said.get("block_size", 0))
        if self.block < 2 or self.block & (self.block - 1):
            raise ValueError(f"{self.path.name} keeps its matrices turned in blocks of {self.block} columns, which is not a power of two")
        widths, values = [int(wide) for wide in said.get("sign_widths", [])], np.asarray(said.get("sign_values", []), dtype=np.int64)
        if sum(widths) != len(values) or len(set(widths)) != len(widths) or any(wide % self.block for wide in widths) or not np.isin(values, (-1, 1)).all():
            raise ValueError(f"{self.path.name} keeps its matrices turned with {len(values)} signs for matrices of {widths} columns (blocks of {self.block}): "
                             "not a sign of +1 or -1 a column for each of those widths, each whole blocks")
        self.signs = {wide: values[sum(widths[:at]):sum(widths[:at + 1])].astype(np.float64) for at, wide in enumerate(widths)}
        self.turning = Turning(self.block, {wide: signs.astype(np.int8) for wide, signs in self.signs.items()})
        names, table = list(said.get("weight_names", [])), list(said.get("inverse_weight_names", []))
        self.turned, self.rows_turned = set(names) | set(table), frozenset(table)
        if len(self.turned) != len(names) + len(table) or not self.turned <= file.tensors.keys():
            raise ValueError(f"{self.path.name} names matrices it keeps turned twice, or that it does not have: {sorted((self.turned - file.tensors.keys()) or self.turned)[0]}")
        for name in sorted(self.turned):
            if file.tensors[name][1][-1] not in self.signs:
                raise ValueError(f"{self.path.name} keeps {name} turned, a matrix of {file.tensors[name][1][-1]} columns, and has signs only for {widths}")
        plain = sorted(name for name, (kind, *_) in file.tensors.items() if kind in READERS and name not in self.turned)
        if plain:
            raise ValueError(f"{self.path.name} keeps its matrices turned but does not say so of {plain[0]}, kept in runs of small whole numbers like them: "
                             "whether it is turned is not known")
        # The one matrix whose columns are turned in another order: by head of values (of which there are several
        # to a head of keys) and then by head of keys, where the file has the heads of keys within each of the
        # several. Column d of the head the file has at k + keys * r was turned as column d of head r + several * k.
        self.order = {}
        through = sorted(name for name in names if ".ssm_out." in name)
        if through:
            if not said.get("gdn_v_grouped"):
                raise ValueError(f"{self.path.name} keeps {through[0]} turned in the file's own order of its columns ('{TURNED}gdn_v_grouped' is not set), which is not turned back here")
            model = file.said.get("general.architecture")
            heads, keys = (int(file.said.get(f"{model}.ssm.{key}") or 0) for key in ("time_step_rank", "group_count"))
            for name in through:
                wide = file.tensors[name][1][-1]
                if keys <= 0 or heads <= 0 or heads % keys or wide % heads:
                    raise ValueError(f"{self.path.name} keeps {name} turned by head, and says {heads} heads of values to {keys} of keys for its {wide} columns")
                each, several = wide // heads, heads // keys
                d, k, r = np.meshgrid(np.arange(each), np.arange(keys), np.arange(several), indexing="ij")
                order = np.empty(wide, dtype=np.int64)
                order[(d + each * (k + keys * r)).reshape(-1)] = (d + each * (r + several * k)).reshape(-1)
                self.order[name] = order
        self.said = {key: value for key, value in file.said.items() if not key.startswith(TURNED)}
        self.tensors = {name: ((TURNED_BACK if name in self.turned else kind), shape, start, size) for name, (kind, shape, start, size) in file.tensors.items()}

    def _back(self, name, rows):
        """Rows of a matrix kept turned (some of its rows, every column), turned back."""
        rows = mixed_in_blocks(np.ascontiguousarray(rows, dtype=np.float64), self.block)
        rows *= self.signs[rows.shape[1]]
        return rows[:, self.order[name]] if name in self.order else rows

    def plain(self, name):
        value = self.file.plain(name)
        return self._back(name, value.reshape(-1, value.shape[-1])).reshape(value.shape) if name in self.turned else value

    def rows(self, name, which):
        value = self.file.rows(name, which)
        return self._back(name, value) if name in self.turned else value

    def blocks(self, name):
        if name in self.turned:
            raise ValueError(f"{name} is kept turned: its runs of small whole numbers are not the model's weights")
        return self.file.blocks(name)

    def kept(self, name):
        """A tensor kept turned as the runs of small whole numbers the file has (not the model's weights: what the
        file's own program sums turned values against, in the order of columns it was turned in); None for a
        tensor that is not kept turned, or not in runs."""
        return self.file.blocks(name) if name in self.turned and self.file.tensors[name][0] in READERS else None

    def steps(self, name):
        return None if name in self.turned else self.file.steps(name)


def opened(paths):
    """A model's GGUF file, or the several it is given out in (their paths), as what the model is read from:
    turned back where the file keeps its matrices turned."""
    paths = [pathlib.Path(path) for path in ([paths] if isinstance(paths, (str, pathlib.Path)) else paths)]
    file = InParts(paths) if len(paths) > 1 else File(paths[0])
    return TurnedBack(file) if any(key.startswith(TURNED) for key in file.said) else file



class AsItsOriginal:
    """A GGUF file's tensors under the names the original model's own files give them: a source of a model's
    tensors for ``integer_model.Model``, in place of the original's files.

    ``said``: what the original says of itself (its ``config.json``); the file's own account of the model is not
    read. A file that has a table of its own for the scores is a model that does not take them against the
    token table, whatever the original says: the two tables are kept with different numbers of bits.

    Models of attention and one feed-forward step a layer, Gemma 4 and Muse Glimmer models of the same, and models
    with layers of two kinds (as the file says which it is), named as llama.cpp names them; a tensor of another name is
    refused. In a Muse Glimmer's file a layer's gains are kept with the one the original leaves out, and what the
    original has as constants is written out as tensors too: those are no tensors here, and a file where one of them is
    not the constant is refused, since the model read would not be the file's. The rows of its queries and keys are
    given in the original's order, each row as it is. In a file with layers of two kinds some numbers are kept changed, and are given here as the original has them: a gain of a normalising
    (but for the one after a matrix is read) is kept with the one the original leaves out; what a head's fading
    is multiplied by is kept as that, where the original keeps its logarithm; and the weights a column is summed
    by over positions are kept without the original's middle dimension of one.

    Two more things such a file may do, both undone here:

    - two of a layer's matrices can be kept as one, the rows of the second after the first's (what a position's
      queries, keys and values are summed by, then its gate's; what is written, then what fades);
    - where several heads of values share a head of keys (R to one), the file keeps the heads of values in
      another order: the original's head g * R + r (the r-th of key head g's) is the file's head r * Kh + g. That
      goes for everything that is by head of values: rows of the matrices above, each head's own numbers, the
      weights over positions of the values' columns, and the columns of the matrix that takes what was read.
      Rows and numbers are simply taken in the original's order. The columns of that last matrix are too where
      every layer's can be: kept in floating point, or in runs that are each a super-block (a head's columns
      are then whole super-blocks). Kept in super-blocks that hold two heads' columns, it cannot be put in the
      original's order and stay those blocks: then every layer's is given as it lies, and the source says that
      the heads are to be given to that matrix in the file's order (``heads_out``, a number of
      ``integer_model.ORDERS``). ``heads_put_back=False``: given as it lies even where it could be put back.
      (Either way the model is the same one: the columns and what they are summed with change places together.)

    ``beyond``: the file's tensors of layers past the model's own, which it says are for guessing at tokens to come.
    They are no part of the model that is read. Of a model with several streams to a position they are given all the
    same, under the names the original has them by (``mtp.``; its one such layer is ``mtp.layers.0``), for whoever
    computes that layer: the matrix its entering is summed by is two in the original, the columns a token's row is
    summed by and those a stream is, and the two gains its entering is normalised by are kept, like the others,
    with the one the original leaves out. Of other models they are left out."""

    def __init__(self, file, said, heads_put_back=True):
        self.file, self.names, self.shapes = file, {}, {}
        self.turning = file.turning  # how the file keeps matrices turned (``Turning``; ``turned`` gives one as it is kept), or None
        self.heads_out = 0
        self.taken = {}  # the original's name -> (the rows, the columns) of the file's tensor it is (None: all of them, as they lie)
        self.joined = {}  # the original's name -> the file's tensors that are its rows, one after another
        self.told = {}  # the original's name -> whole numbers the file says of itself and the original keeps as a tensor
        turned = sorted(key for key in file.said if key.startswith(TURNED))
        if turned:
            raise ValueError(f"{file.path.name} says its matrices are kept turned (its '{turned[0]}' and {len(turned) - 1} more): each is the model's times signs and a mixing "
                             "of its columns, so what is read from it is not the model's weights. Open it with ``opened``, which turns them back")
        kind_of_model = file.said.get("general.architecture")
        self.two_kinds, mixture, several = kind_of_model in (TWO_KINDS, MIXTURE, SEVERAL), kind_of_model in (MIXTURE, SEVERAL), kind_of_model == SEVERAL
        self.gains_with_one = kind_of_model == MUSE
        by_head, in_pairs = {}, {}
        if kind_of_model == MUSE:
            config = said.get("text_config", said)
            one_head = np.arange(int(config["head_dim"])).reshape(-1, 2).T.reshape(-1)  # where the file has each of a head's rows
            in_pairs = {mine: (np.arange(int(config[heads]))[:, None] * len(one_head) + one_head).reshape(-1) for mine, heads in TURNED_IN_PAIRS.items()}
        if self.two_kinds:
            config = said.get("text_config", said)
            key_heads, heads, key_wide, wide = (int(config[key]) for key in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim"))
            keys, to_a_key = key_heads * key_wide, heads // key_heads
            if heads % key_heads:
                raise ValueError(f"{file.path.name}: {heads} heads of values do not go into {key_heads} heads of keys")
            order = (np.arange(heads) % to_a_key) * key_heads + np.arange(heads) // to_a_key  # where the file has each of the original's heads of values
            columns = (order[:, None] * wide + np.arange(wide)).reshape(-1)  # ... and each of their columns
            entering = np.concatenate([np.arange(2 * keys), 2 * keys + columns])  # the queries' and keys' rows as they lie, then the values'
            # by the file's name for a tensor: the originals it holds, each with its rows and columns there
            by_head = {"attn_qkv": [("linear_attn.in_proj_qkv", entering, None)], "attn_gate": [("linear_attn.in_proj_z", columns, None)],
                       "attn_qkv_gate": [("linear_attn.in_proj_qkv", entering, None), ("linear_attn.in_proj_z", 2 * keys + heads * wide + columns, None)],
                       "ssm_beta": [("linear_attn.in_proj_b", order, None)], "ssm_alpha": [("linear_attn.in_proj_a", order, None)],
                       "ssm_beta_alpha": [("linear_attn.in_proj_b", order, None), ("linear_attn.in_proj_a", heads + order, None)],
                       "ssm_a": [("linear_attn.A_log", order, None)], "ssm_dt": [("linear_attn.dt_bias", order, None)],
                       "ssm_conv1d": [("linear_attn.conv1d", entering, None)], "ssm_out": [("linear_attn.out_proj", None, columns)]}
            as_it_lies = to_a_key == 1
        parts, whole = PARTS_BY_MODEL.get(kind_of_model, PARTS), WHOLE
        if mixture:
            parts = {**parts, **PARTS_OF_A_MIXTURE}
        choosing = {}
        if several:
            parts, whole = {**parts, **PARTS_OF_SEVERAL_STREAMS}, {**WHOLE, **WHOLE_OF_SEVERAL_STREAMS}
            narrow, streams = int(config["hc_lowrank"]), int(config["hc_count"])
            by_head.update({mine: [(theirs + ".input_mix_weight_down", np.arange(narrow), None), (theirs + ".block_inject_weight", narrow + np.arange(streams), None)]
                            for mine, theirs in NARROW_AND_BACK.items()})
            before = [number - 1 for number in config.get("ple_layer_ids") or []]
            if len(before) != 1:
                raise ValueError(f"{file.path.name}: one table for the whole model, and the original says {len(before)} layers read one")
            table = f"layers.{before[0]}.ple.ple_embedding."
            for mine, theirs in TABLES_NUMBERS.items():
                if isinstance(file.said.get(f"{kind_of_model}.{mine}"), list):
                    self.told[table + theirs] = [int(number) for number in file.said[f"{kind_of_model}.{mine}"]]
                    self.shapes[table + theirs] = (len(self.told[table + theirs]),)
        # A file may hold, after the model's own layers, layers that guess at tokens to come; it says how many
        # (the last of its blocks). They are no part of the model that is read here: left out by their number,
        # whatever their tensors are called, and kept by name for saying so.
        guessing, blocks = int(file.said.get(f"{kind_of_model}.nextn_predict_layers") or 0), file.said.get(f"{kind_of_model}.block_count")
        own = int(blocks) - guessing if guessing and blocks is not None else None
        layers = said.get("text_config", said).get("num_hidden_layers")
        if own is not None and layers is not None and own != int(layers):
            raise ValueError(f"{file.path.name}: {blocks} blocks, the last {guessing} for guessing at tokens to come, leave {own} layers where the original says {layers}")
        self.beyond = []
        by_heads_columns = self.by_heads = set()  # the originals whose columns are taken by head of values: given as they lie where one layer's cannot be put back
        for name, (kind, shape, _, _) in file.tensors.items():
            past = own is not None and name.startswith("blk.") and name.split(".")[1].isdigit() and int(name.split(".")[1]) >= own
            if past:
                self.beyond.append(name)
                if not several:
                    continue
                if guessing != 1:
                    raise ValueError(f"{file.path.name}: {guessing} layers for guessing at tokens to come, where a model of several streams has one")
            if name in whole:
                self.names[whole[name]], self.shapes[whole[name]] = name, shape
                continue
            if name in NOT_THE_ORIGINALS:
                continue
            if several and name == TABLE:
                self.names[table + "ngram_embedding.weight"], self.shapes[table + "ngram_embedding.weight"] = name, shape
                continue
            first, layer, what, *last = name.split(".")
            if kind_of_model == MUSE and what in CONSTANTS_OF_MUSE:
                self._constant(name, CONSTANTS_OF_MUSE[what], said.get("text_config", said))
                continue
            where = f"{GUESSING}layers.{int(layer) - own}" if past else f"layers.{layer}"
            if past and what == "nextn":
                if last == ["eh_proj", "weight"]:  # a token's row beside a stream, summed by one matrix: the original has it as two
                    each = shape[1] // 2
                    for half, theirs in enumerate(ENTERING):
                        theirs = f"{GUESSING}{theirs}.weight"
                        self.names[theirs], self.shapes[theirs], self.taken[theirs] = name, (shape[0], each), (None, np.arange(half * each, (half + 1) * each))
                    continue
                if len(last) != 2 or last[0] not in GUESSINGS_OWN or last[1] != "weight":
                    raise ValueError(f"{file.path.name}: {name} is not a tensor of a model this knows the names of")
                theirs = f"{GUESSING}{GUESSINGS_OWN[last[0]]}.weight"
                self.names[theirs], self.shapes[theirs] = name, shape
                continue
            if several and first == "blk" and what == "indexer" and len(last) == 2 and last[1] == "weight" and last[0] in ("q_proj", "k_proj", *CHOOSING):
                if last[0] in CHOOSING:
                    theirs = f"{where}.self_attn.indexer.{CHOOSING[last[0]]}.weight"
                    self.names[theirs], self.shapes[theirs] = name, shape
                else:
                    choosing.setdefault(where, {})[last[0]] = name
                continue
            if first == "blk" and what in EXPERTS_TOGETHER and len(shape) == 3 and mixture:
                experts, each, _ = shape  # an expert's matrix is so many rows of the tensor's, the experts one after another
                for expert in range(experts):
                    theirs = f"{where}.mlp.experts.{expert}.{EXPERTS_TOGETHER[what]}.weight"
                    self.names[theirs], self.shapes[theirs], self.taken[theirs] = name, shape[1:], (slice(expert * each, (expert + 1) * each), None)
                continue
            if first != "blk" or (what not in parts and what not in by_head) or len(last) > 1:
                raise ValueError(f"{file.path.name}: {name} is not a tensor of a model this knows the names of")
            for part, rows, columns in by_head.get(what, [(parts.get(what), None, None)]):
                theirs = f"{where}.{part}" + ("" if what in BARE else "." + "".join(last))
                mine = shape if rows is None else (len(rows), *shape[1:])
                if what in by_head and not (as_it_lies and len(by_head[what]) == 1):
                    if columns is not None and (not heads_put_back or (kind in READERS and wide % columns_a_block(kind))):
                        self.heads_out = 1  # (a key's heads of values a key apart: as the file's columns lie)
                    self.taken[theirs] = (rows, columns)
                    if columns is not None:
                        by_heads_columns.add(theirs)
                if what in in_pairs:
                    if len(in_pairs[what]) != shape[0]:
                        raise ValueError(f"{file.path.name}: {name} has {shape[0]} rows, where the original's heads have {len(in_pairs[what])}")
                    self.taken[theirs] = (in_pairs[what], None)
                self.names[theirs], self.shapes[theirs] = name, (mine[0], 1, mine[1]) if what in ("ssm_conv1d", "ple_conv1d") else (1, *mine) if what == "ffn_gate_inp_shexp" else mine
        for where, found in choosing.items():  # the queries' rows, then the key's: one matrix in the original
            if set(found) != {"q_proj", "k_proj"} or file.tensors[found["q_proj"]][1][1:] != file.tensors[found["k_proj"]][1][1:]:
                raise ValueError(f"{file.path.name}: {where} has not both the queries and the key that positions are chosen by, as wide as each other")
            theirs = f"{where}.self_attn.indexer.index_qk_proj.weight"
            self.joined[theirs] = [found["q_proj"], found["k_proj"]]
            self.names[theirs] = found["q_proj"]
            self.shapes[theirs] = (sum(file.tensors[mine][1][0] for mine in self.joined[theirs]), *file.tensors[found["q_proj"]][1][1:])
        if self.heads_out:  # one order for the model: every layer's last matrix as it lies
            for theirs in by_heads_columns:
                self.taken[theirs] = (self.taken[theirs][0], None)
        # Whether the scores are taken against the token table: what the original says (in the part that reads text
        # or at the top), unless the file holds a table for the scores; said again in both places, for whoever asks.
        within = said.get("text_config", said)
        tied = bool(within.get("tie_word_embeddings", said.get("tie_word_embeddings", True))) and "lm_head.weight" not in self.names
        self.said = {**said, "tie_word_embeddings": tied}
        if "text_config" in said:
            self.said["text_config"] = {**said["text_config"], "tie_word_embeddings": tied}
        # How the original keeps its numbers, where it says so of itself (the file keeps them its own way): a Gemma 4
        # multiplies a token's row by a constant brought to that kind of number, so the model is not said without it.
        kept = KEPT_AS.get(within.get("dtype") or said.get("dtype") or within.get("torch_dtype") or said.get("torch_dtype"))
        self.kinds = None if kept is None else dict.fromkeys(self.names, kept)

    def _constant(self, name, key, config):
        """Refuses a file whose tensor ``name`` is not the one number the original says (``key`` of its account; None:
        one) in every column: the original has no tensor for it, so nothing here could give what the file has."""
        by, held = 1.0 if key is None else float(config[key]), self.file.plain(name)
        if not (np.asarray(held, dtype=np.float32) == np.float32(by)).all():
            raise ValueError(f"{self.file.path.name}: {name} is not {by:g} in every column, as it is in the original{f' ({key})' if key else ''}: "
                             "a model changed there is not computed here")

    def read(self, name):
        import torch

        if name in self.told:
            return torch.tensor(self.told[name], dtype=torch.long)
        if name in self.joined:
            return torch.from_numpy(np.concatenate([self.file.plain(mine) for mine in self.joined[name]]))
        rows, columns = self.taken.get(name, (None, None))
        value = self.file.plain(self.names[name]) if rows is None else self.file.rows(self.names[name], rows)
        if columns is not None:
            value = value[:, columns]
        value = torch.from_numpy(np.ascontiguousarray(value))
        if self.gains_with_one and name.endswith("layernorm.weight"):
            return value - 1
        if self.two_kinds:
            if (name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight")) or ".ple.norm_" in name or name.startswith(GUESSING + "pre_fc_norm_"):
                return value - 1
            if name.endswith("linear_attn.A_log"):
                return torch.log(-value)
            if name.endswith("conv1d.weight"):
                return value[:, None, :]
            if name.endswith("mlp.shared_expert_gate.weight"):  # (one row, which the file keeps as a row of numbers)
                return value.reshape(1, -1)
        return value

    def rows(self, name, which):
        """Some rows of a tensor (the rows' numbers), multiplied out: only those are read from the file."""
        import torch

        return torch.from_numpy(self.file.rows(self.names[name], np.asarray(which)))

    def steps(self, name):
        """A tensor kept in sixteen steps as it lies in the file (``File.steps``), where the file keeps the whole of
        it so; None otherwise."""
        if name not in self.names or name in self.joined or name in self.taken:
            return None
        return self.file.steps(self.names[name])

    def blocks(self, name):
        """A tensor as its runs of small whole numbers, or None where the file keeps it in floating point (or in
        several tensors, or in runs of a kind that is only read, never summed by)."""
        if name not in self.names or name in self.joined or self.file.tensors[self.names[name]][0] not in READERS:
            return None
        blocks = self.file.blocks(self.names[name])
        if blocks.kind not in runs.KINDS:
            return None
        rows, columns = self.taken.get(name, (None, None))
        if rows is not None:
            blocks = blocks.rows(rows)
        return blocks if columns is None else blocks.columns(columns)

    def turned(self, name):
        """A tensor the file keeps turned, as it is kept: its runs of small whole numbers (the rows the original has,
        in its order), and whether it is the tensor's rows that are turned (a table's) and not what it is summed
        against. For whoever turns the values (``turning``) and sums them against the matrix as it lies. None
        where the file does not keep the tensor turned in runs a model's sums are taken by, or not whole.

        The matrix whose columns go by head of values was turned in the original's order of heads, whatever order
        the file has: it is given, as it lies, where the model gives that matrix its heads in the original's order
        (``heads_out`` 0), and not where it gives them in the file's (it is then read turned back, like any
        number)."""
        if self.turning is None or name not in self.names or name in self.joined:
            return None
        blocks = self.file.kept(self.names[name])
        rows, columns = self.taken.get(name, (None, None))
        if name in self.by_heads:
            if self.heads_out:
                return None
            columns = None
        if blocks is None or blocks.kind not in runs.KINDS or columns is not None:
            return None
        return (blocks if rows is None else blocks.rows(rows)), self.names[name] in self.file.rows_turned


def main():
    file = File(sys.argv[1])
    print(f"{file.path.name}: {len(file.tensors)} tensors; says of itself: " + ", ".join(f"{key} = {value}" for key, value in file.said.items() if key.startswith("general.") and not isinstance(value, list))[:600])
    by_kind = {}
    for name, (kind, shape, _, size) in file.tensors.items():
        seen = by_kind.setdefault(kind, [0, 0, 0, []])
        seen[0], seen[1], seen[2] = seen[0] + 1, seen[1] + int(np.prod(shape, dtype=np.int64)), seen[2] + size
        seen[3].append(name)
    for kind, (count, weights, size, names) in sorted(by_kind.items()):
        print(f"  {kind}: {count} tensors, {weights / 1e6:.1f}M weights, {size / 2**20:.0f} MiB ({8 * size / weights:.2f} bits a weight); e.g. {', '.join(names[:4])}")


if __name__ == "__main__":
    main()
