"""GGUF files written by the tests themselves, from the format's description: the container, a block of each
kind with every field given a known value, and whole matrices put into blocks of a kind (plainly, with none of a
real quantiser's care: what is tested is that such a file is read and computed, not how well it was made).

Not a test file: what the tests of the reader and of the cores share.
"""
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reference"))
import gguf  # noqa: E402

NUMBER = {"F32": 0, "Q4_0": 2, "Q5_0": 6, "Q8_0": 8, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ4_NL": 20, "BF16": 30, "Q2_0": 42, "PQ2_0": 142,
          "PTQ1_0": 143}  # a kind's number in a file


def half(value):
    return np.array([value], dtype="<f2").tobytes()


def text(value):
    return struct.pack("<Q", len(value.encode())) + value.encode()


def a_file(path, tensors, said=(), alignment=None, version=3):
    """``tensors``: name -> (kind's number, shape with rows first, bytes)."""
    pairs = [(key, kind, packed) for key, kind, packed in said] + ([("general.alignment", 4, struct.pack("<I", alignment))] if alignment else [])
    head = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(pairs))
    for key, kind, packed in pairs:
        head += text(key) + struct.pack("<I", kind) + packed
    data, starts = b"", {}
    by = alignment or 32
    for name, (kind, shape, packed) in tensors.items():
        data += b"\0" * (-len(data) % by)
        starts[name] = len(data)
        data += packed
    for name, (kind, shape, packed) in tensors.items():
        head += text(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *reversed(shape)) + struct.pack("<IQ", kind, starts[name])
    path.write_bytes(head + b"\0" * (-len(head) % by) + data)
    return path


def six_bits_packed(scale, less):
    """Eight runs' scales and offsets (0..63 each) in 12 bytes."""
    packed = np.zeros(12, dtype=np.uint8)
    packed[0:4] = scale[:4] | ((scale[4:] >> 4) << 6)
    packed[4:8] = less[:4] | ((less[4:] >> 4) << 6)
    packed[8:12] = (scale[4:] & 15) | ((less[4:] & 15) << 4)
    return packed.tobytes()


def block_q4_k(d, d_less, scale, less, q):
    """A block of 256 weights, 4 bits each: its bytes. ``scale``, ``less``: 8 whole numbers 0..63; ``q``: 8 x 32, 0..15."""
    nibbles = np.concatenate([q[2 * pair] | (q[2 * pair + 1] << 4) for pair in range(4)]).astype(np.uint8)
    return half(d) + half(d_less) + six_bits_packed(scale, less) + nibbles.tobytes()


def block_q5_k(d, d_less, scale, less, q):
    """A block of 256 weights, 5 bits each: the low four as a 4-bit block has them, the fifth of all eight runs in 32 bytes."""
    top = sum((q[run] >> 4) << run for run in range(8)).astype(np.uint8)
    nibbles = np.concatenate([(q[2 * pair] & 15) | ((q[2 * pair + 1] & 15) << 4) for pair in range(4)]).astype(np.uint8)
    return half(d) + half(d_less) + six_bits_packed(scale, less) + top.tobytes() + nibbles.tobytes()


def block_q6_k(d, scale, q):
    """A block of 256 weights, 6 bits each. ``scale``: 16 whole numbers -128..127; ``q``: 16 x 16, -32..31."""
    low, high = np.zeros(128, dtype=np.uint8), np.zeros(64, dtype=np.uint8)
    stored = (q + 32).reshape(2, 4, 32)  # two halves, each four stretches of 32 weights
    for part in range(2):
        first, second, third, fourth = stored[part]
        low[64 * part:64 * part + 32] = (first & 15) | ((third & 15) << 4)
        low[64 * part + 32:64 * part + 64] = (second & 15) | ((fourth & 15) << 4)
        high[32 * part:32 * part + 32] = (first >> 4) | ((second >> 4) << 2) | ((third >> 4) << 4) | ((fourth >> 4) << 6)
    return low.tobytes() + high.tobytes() + np.asarray(scale).astype(np.int8).tobytes() + half(d)


def block_q3_k(d, scale, q):
    """A block of 256 weights, 3 bits each, written a weight at a time as the format says where each bit goes.
    ``scale``: 16 whole numbers -32..31; ``q``: 16 x 16, -4..3."""
    top, low, scales = np.zeros(32, dtype=np.uint8), np.zeros(64, dtype=np.uint8), np.zeros(12, dtype=np.uint8)
    for run in range(16):
        half_of_block, pair, second = run // 8, (run % 8) // 2, run % 2  # which 128 weights, which pair of bits, which sixteen bytes
        for weight in range(16):
            three = int(q[run][weight]) + 4
            low[32 * half_of_block + 16 * second + weight] |= (three & 3) << (2 * pair)
            top[16 * second + weight] |= (three >> 2) << (4 * half_of_block + pair)
        six = int(scale[run]) + 32
        scales[run % 8] |= (six & 15) << (4 * (run // 8))
        scales[8 + run % 4] |= (six >> 4) << (2 * (run // 4))
    return top.tobytes() + low.tobytes() + scales.tobytes() + half(d)


def a_block_q3_k(rng):
    d, scale, q = 0.0078125 * int(rng.integers(1, 60)), rng.integers(-32, 32, 16), rng.integers(-4, 4, (16, 16))
    return block_q3_k(d, scale, q), (d * scale[:, None] * q).reshape(-1), q.reshape(-1)


def a_run_q4_0(rng):
    """A run of 32 weights, 4 bits each less 8, with its scale: its bytes, and what it stands for."""
    d, q = 0.0078125 * int(rng.integers(1, 60)), rng.integers(-8, 8, 32)
    stored = (q + 8).astype(np.uint8)
    return half(d) + (stored[:16] | (stored[16:] << 4)).tobytes(), d * q, q


def a_run_q5_0(rng):
    """A run of 32 weights, 5 bits each less 16, with its scale: its bytes, and what it stands for. The fifth bits
    are a 32-bit number, low byte first, weight ``j``'s at bit ``j``; the low four bits follow, sixteen bytes."""
    d, q = 0.0078125 * int(rng.integers(1, 60)), rng.integers(-16, 16, 32)
    stored = (q + 16).astype(np.uint8)
    fifth = sum(int(bit) << at for at, bit in enumerate(stored >> 4))
    low = stored & 15
    return half(d) + fifth.to_bytes(4, "little") + (low[:16] | (low[16:] << 4)).astype(np.uint8).tobytes(), d * q, q


def a_block_q4_k(rng):
    """A block of 256 weights, 4 bits each, of any numbers: its bytes, and what it stands for."""
    d, d_less = 0.03125 * int(rng.integers(1, 40)), 0.015625 * int(rng.integers(1, 40))
    scale, less, q = rng.integers(0, 64, 8), rng.integers(0, 64, 8), rng.integers(0, 16, (8, 32))
    return block_q4_k(d, d_less, scale, less, q), (d * scale[:, None] * q - d_less * less[:, None]).reshape(-1), q.reshape(-1)


def a_block_q5_k(rng):
    d, d_less = 0.03125 * int(rng.integers(1, 40)), 0.015625 * int(rng.integers(1, 40))
    scale, less, q = rng.integers(0, 64, 8), rng.integers(0, 64, 8), rng.integers(0, 32, (8, 32))
    return block_q5_k(d, d_less, scale, less, q), (d * scale[:, None] * q - d_less * less[:, None]).reshape(-1), q.reshape(-1)


def a_block_q6_k(rng):
    d, scale, q = 0.0078125 * int(rng.integers(1, 60)), rng.integers(-128, 128, 16), rng.integers(-32, 32, (16, 16))
    return block_q6_k(d, scale, q), (d * scale[:, None] * q).reshape(-1), q.reshape(-1)


def as_half(value):
    """A number as the nearest 16-bit floating-point one (never nothing where the number is not)."""
    return float(np.maximum(np.asarray(value, dtype="<f2"), np.float16(2.0**-14)))


def as_q8_0(matrix):
    """A matrix's bytes kept 8 bits a weight in runs of 32, each run with a 16-bit floating-point scale."""
    runs = np.asarray(matrix, dtype=np.float64).reshape(-1, 32)
    d = (np.abs(runs).max(1) / 127).astype("<f2")
    q = np.clip(np.rint(runs / d.astype(np.float64)[:, None]), -127, 127).astype(np.int8)
    return b"".join(d[n].tobytes() + q[n].tobytes() for n in range(len(runs)))


def with_offsets(matrix, most, block):
    """A matrix's bytes in blocks of 8 runs of 32, each run's weights 0..``most`` times the run's scale less the run's offset."""
    out = []
    for runs in np.asarray(matrix, dtype=np.float64).reshape(-1, 8, 32):
        low = np.minimum(runs.min(1), 0)
        d, d_less = as_half((runs.max(1) - low).max() / most / 63), as_half((-low).max() / 63)
        scale = np.clip(np.rint((runs.max(1) - low) / most / d), 1, 63).astype(np.int64)
        less = np.clip(np.rint(-low / d_less), 0, 63).astype(np.int64)
        q = np.clip(np.rint((runs + (d_less * less)[:, None]) / (d * scale)[:, None]), 0, most).astype(np.int64)
        out.append(block(d, d_less, scale, less, q))
    return b"".join(out)


def as_q4_k(matrix):
    return with_offsets(matrix, 15, block_q4_k)


def as_q5_k(matrix):
    return with_offsets(matrix, 31, block_q5_k)


def as_q6_k(matrix):
    """A matrix's bytes in blocks of 16 runs of 16, each run's weights -32..31 times the run's scale (every other run's scale below nothing)."""
    out = []
    for runs in np.asarray(matrix, dtype=np.float64).reshape(-1, 16, 16):
        d = as_half(np.abs(runs).max() / 31 / 127)
        scale = np.clip(np.rint(np.abs(runs).max(1) / 31 / d), 1, 127).astype(np.int64) * np.where(np.arange(16) % 2, -1, 1)
        out.append(block_q6_k(d, scale, np.clip(np.rint(runs / (d * scale)[:, None]), -32, 31).astype(np.int64)))
    return b"".join(out)


def as_q3_k(matrix):
    """A matrix's bytes in blocks of 16 runs of 16, each run's weights -4..3 times the run's scale (every other run's scale below nothing)."""
    out = []
    for runs in np.asarray(matrix, dtype=np.float64).reshape(-1, 16, 16):
        d = as_half(np.abs(runs).max() / 3 / 31)
        scale = np.clip(np.rint(np.abs(runs).max(1) / 3 / d), 1, 31).astype(np.int64) * np.where(np.arange(16) % 2, -1, 1)
        out.append(block_q3_k(d, scale, np.clip(np.rint(runs / (d * scale)[:, None]), -4, 3).astype(np.int64)))
    return b"".join(out)


def as_q4_0(matrix):
    """Runs of 32 weights, each a scale (16-bit floating point) and 16 bytes: every weight 4 bits, less 8, times the
    scale; the first sixteen in the low halves of the bytes."""
    out = b""
    for run in np.asarray(matrix, dtype=np.float64).reshape(-1, 32):
        scale = float(np.float16(max(float(np.abs(run).max()), 1e-6) / 7))
        stored = (np.clip(np.rint(run / scale), -8, 7) + 8).astype(np.uint8)
        out += half(scale) + (stored[:16] | (stored[16:] << 4)).tobytes()
    return out


STEPS = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float64)  # as llama.cpp has them


def as_iq4_nl(matrix):
    """Runs of 32 weights, each a scale (16-bit floating point) and 16 bytes: every weight the nearest of sixteen
    fixed steps times the scale, its number in 4 bits, the first sixteen in the low halves of the bytes."""
    out = b""
    for run in np.asarray(matrix, dtype=np.float64).reshape(-1, 32):
        scale = float(np.float16(max(float(np.abs(run).max()), 1e-6) / 127))
        which = np.abs(run[:, None] / scale - STEPS[None]).argmin(1).astype(np.uint8)
        out += half(scale) + (which[:16] | (which[16:] << 4)).tobytes()
    return out


def as_bf16(values):
    """The top 16 bits of each 32-bit floating-point number."""
    return (np.asarray(values, dtype="<f4").reshape(-1).view("<u4") >> 16).astype("<u2").tobytes()


def as_q5_0(matrix):
    """Runs of 32 weights, each a scale (16-bit floating point), four bytes of fifth bits and 16 bytes of low
    halves: every weight 5 bits, less 16, times the scale (every other run's scale below nothing)."""
    out = b""
    for at, run in enumerate(np.asarray(matrix, dtype=np.float64).reshape(-1, 32)):
        scale = float(np.float16(max(float(np.abs(run).max()), 1e-6) / 15)) * (-1 if at % 2 else 1)
        stored = (np.clip(np.rint(run / scale), -16, 15) + 16).astype(np.uint8)
        fifth, low = sum(int(bit) << place for place, bit in enumerate(stored >> 4)), stored & 15
        out += half(scale) + fifth.to_bytes(4, "little") + (low[:16] | (low[16:] << 4)).astype(np.uint8).tobytes()
    return out


def one_of_three(run):
    """A run of weights as -1, 0 and 1 and the scale they are times: the largest of the run, either way (a weight
    nearer nothing than half of it is nothing)."""
    scale = float(np.float16(max(float(np.abs(run).max()), 1e-6)))
    return np.clip(np.rint(run / scale), -1, 1).astype(np.int64), scale


def as_two_bits(run):
    """Runs of ``run`` weights (64 or 128), each a scale (16-bit floating point) and then 2 bits a weight, four to a
    byte, the lowest two bits the first: each what its bits say less 1, times the scale."""
    def packed(matrix):
        out = b""
        for weights in np.asarray(matrix, dtype=np.float64).reshape(-1, run):
            small, scale = one_of_three(weights)
            out += half(scale) + bytes(sum(int(two) << 2 * place for place, two in enumerate(four)) for four in (small + 1).reshape(-1, 4))
        return out
    return packed


def as_two_bits_in_pairs(matrix):
    """Runs of 64 weights, 2 bits each, made of weights with a scale to every 128: every two runs that follow
    each other have the one scale, also where one of them is all nothing. As a file made from such weights has
    them."""
    out = b""
    for weights in np.asarray(matrix, dtype=np.float64).reshape(-1, 128):
        small, scale = one_of_three(weights)
        for half_of in (small[:64], small[64:]):
            out += half(scale) + bytes(sum(int(two) << 2 * place for place, two in enumerate(four)) for four in (half_of + 1).reshape(-1, 4))
    return out


def where_of_three(at):
    """Where the weight numbered ``at`` of a run of 128, each one of three, is kept: which of the run's 26 bytes,
    and which of the byte's numbers (the first the most significant)."""
    if at < 80:
        return at % 16, at // 16
    if at < 120:
        return 16 + (at - 80) % 8, (at - 80) // 8
    return 24 + (at - 120) % 2, (at - 120) // 2


def as_ptq1_0(matrix):
    """Runs of 128 weights, each one of three: 26 bytes of them and then the run's scale (16-bit floating point).
    A byte is five numbers of 0, 1 and 2 as one number in threes (the last two bytes four, as if a fifth were
    0), times 256 over 243 rounded up. (Which weight is which byte's which number: ``where_of_three``.)"""
    out = b""
    for weights in np.asarray(matrix, dtype=np.float64).reshape(-1, 128):
        small, scale = one_of_three(weights)
        numbers = np.zeros((26, 5), dtype=np.int64)
        for at, one in enumerate(small + 1):
            numbers[where_of_three(at)] = one
        out += bytes((int(sum(int(n) * 3 ** (4 - place) for place, n in enumerate(five))) * 256 + 242) // 243 for five in numbers) + half(scale)
    return out


COLUMNS = {"Q8_0": 32, "Q4_0": 32, "Q5_0": 32, "IQ4_NL": 32, "Q2_0": 64, "PQ2_0": 128, "PTQ1_0": 128}  # the columns a block of a kind takes, where not 256
PACKED = {"Q8_0": as_q8_0, "Q4_K": as_q4_k, "Q5_K": as_q5_k, "Q6_K": as_q6_k, "IQ4_NL": as_iq4_nl, "Q3_K": as_q3_k, "Q4_0": as_q4_0, "Q5_0": as_q5_0,
          "Q2_0": as_two_bits(64), "PQ2_0": as_two_bits(128), "PTQ1_0": as_ptq1_0, "Q2_0 in pairs": as_two_bits_in_pairs}


def kept_as(kind, value):
    """A tensor as a file's entry for it: (the kind's number, its shape, its bytes)."""
    if kind == "F32":
        return NUMBER[kind], tuple(value.shape), value.numpy().astype("<f4").tobytes()
    if kind == "BF16":
        return NUMBER[kind], tuple(value.shape), as_bf16(value.float().numpy())
    return NUMBER[kind], tuple(value.shape), PACKED[kind](value.double().numpy())


def a_gguf_of(directory, path, kinds=None):
    """The small model of ``random_weights`` written as a GGUF file: the matrices in blocks (8 bits in runs of 32,
    or as ``kinds`` says for those whose name ends in one of its keys), the rest 32-bit floating point."""
    from safetensors.torch import load_file

    names = {theirs: mine for mine, theirs in gguf.WHOLE.items()}
    tensors = {}
    for key, value in load_file(directory / "model.safetensors").items():
        key = key.removeprefix("model.")
        if key in names:
            name = names[key]
        else:
            _, layer, rest = key.split(".", 2)
            part, kind = rest.rsplit(".", 1)
            name = f"blk.{layer}.{next(mine for mine, theirs in gguf.PARTS.items() if theirs == part)}.{kind}"
        kind = next((kind for ending, kind in (kinds or {}).items() if key.endswith(ending)), "Q8_0") if value.ndim == 2 else "F32"
        tensors[name] = kept_as(kind, value)
    return a_file(path, tensors)


def a_gguf_of_a_gemma(directory, path, kinds=None):
    """A small Gemma 4 model written as a GGUF file the way llama.cpp writes one: its names for a layer's tensors,
    every number as the original has it, the file's own table of what the columns are turned by beside them, and
    no table for the scores (they are taken against the token table). Matrices in blocks (as ``a_gguf_of``), the
    rest 32-bit floating point."""
    from safetensors.torch import load_file

    names, parts = {theirs: mine for mine, theirs in gguf.WHOLE.items()}, {theirs: mine for mine, theirs in gguf.PARTS_OF_GEMMA.items()}
    tensors = {}
    for key, value in load_file(pathlib.Path(directory) / "model.safetensors").items():
        key = key.removeprefix("model.")
        if key == "lm_head.weight":
            continue
        if key in names:
            name = names[key]
        else:
            _, layer, rest = key.split(".", 2)
            part = rest.removesuffix(".weight")
            name = f"blk.{layer}.{parts[part]}.weight"
        kind = next((kind for ending, kind in (kinds or {}).items() if key.endswith(ending)), "Q8_0") if value.ndim == 2 else "F32"
        tensors[name] = kept_as(kind, value)
    tensors["rope_freqs.weight"] = (NUMBER["F32"], (4,), np.array([1.0, 1.0, 1e30, 1e30], dtype="<f4").tobytes())
    return a_file(path, tensors, said=[("general.architecture", 8, text(gguf.GEMMA))])


def a_gguf_of_a_muse(directory, path, kinds=None, changed=None):
    """A small Muse Glimmer written as a GGUF file the way its makers' is: llama.cpp's names, the part that reads
    pictures left out, a layer's four gains with the one added that the original leaves out, the rows of a head's
    queries and keys that are turned together one beside the other, and the two constants of attention written out for
    every layer. ``changed``: tensors put in place of these, by the file's names. Matrices in
    blocks (as ``a_gguf_of``), the rest 32-bit floating point."""
    import json

    import torch
    from safetensors.torch import load_file

    said = json.loads((pathlib.Path(directory) / "config.json").read_text(encoding="utf-8"))["text_config"]
    names, parts = {theirs: mine for mine, theirs in gguf.WHOLE.items()}, {theirs: mine for mine, theirs in gguf.PARTS_OF_MUSE.items()}
    tensors = {}
    for key, value in load_file(pathlib.Path(directory) / "model.safetensors").items():
        if "language_model." not in key and key != "lm_head.weight":
            continue
        key = key.removeprefix("model.language_model.")
        if key in names:
            name = names[key]
        else:
            _, layer, rest = key.split(".", 2)
            name = f"blk.{layer}.{parts[rest.removesuffix('.weight')]}.weight"
        kind = next((kind for ending, kind in (kinds or {}).items() if key.endswith(ending)), "Q8_0") if value.ndim == 2 else "F32"
        if key.endswith(("q_proj.weight", "k_proj.weight")):
            value = value.reshape(-1, 2, said["head_dim"] // 2, value.shape[1]).transpose(1, 2).reshape(value.shape)
        tensors[name] = kept_as(kind, value + 1 if key.endswith("layernorm.weight") else value)
    for layer in range(said["num_hidden_layers"]):
        for what, by in (("attn_q_norm", said["qk_scale_factor"]), ("attn_k_norm", 1.0)):
            tensors[f"blk.{layer}.{what}.weight"] = kept_as("F32", torch.full((said["head_dim"],), by))
    tensors.update({name: kept_as("F32", value) for name, value in (changed or {}).items()})
    return a_file(path, tensors, said=[("general.architecture", 8, text(gguf.MUSE))])


def a_gguf_of_two_kinds(directory, path, kinds=None, two_in_one=False, beyond=None, turned=None):
    """A small model with layers of two kinds written as a GGUF file the way llama.cpp writes one: its names, the
    gains with the one the original leaves out, a head's fading as what multiplies it, the weights over positions
    without their middle dimension; where several heads of values share a head of keys, the heads of values in
    the file's order (the original's head g * R + r as the file's r * Kh + g), in everything that is by head of
    values; matrices in blocks (as ``a_gguf_of``), the rest 32-bit floating point. ``two_in_one``: a layer's
    matrices that such a file may keep as one are kept so (the second's rows after the first's). ``beyond``:
    with one more block after the model's layers, as a file has for guessing at tokens to come (the first layer's
    tensors again and one that no layer has), said to be so (``True``) or not said (``"unsaid"``). ``turned``: as
    a file that keeps its matrices turned (``kept_turned``; ``kinds`` must have every tensor 32-bit floating
    point); a third of ``turned``, a function of a tensor's name, says how each is then packed (the name of a
    kind, or ``None`` for 32-bit floating point: the weights are then what that packing keeps of them)."""
    import json

    from safetensors.torch import load_file

    said = json.loads((pathlib.Path(directory) / "config.json").read_text(encoding="utf-8"))
    config = said.get("text_config", said)
    held = {key.removeprefix("model."): value for key, value in load_file(pathlib.Path(directory) / "model.safetensors").items()}
    experts = config.get("num_experts", 0)
    kind_of_model = gguf.MIXTURE if experts else gguf.TWO_KINDS
    tensors, about = tensors_of_two_kinds(held, config, kinds, two_in_one), [("general.architecture", 8, text(kind_of_model))]
    if beyond:
        layers = int(config["num_hidden_layers"])
        tensors.update({name.replace("blk.0.", f"blk.{layers}.", 1): entry for name, entry in list(tensors.items()) if name.startswith("blk.0.")})
        tensors[f"blk.{layers}.nextn.eh_proj.weight"] = (NUMBER["F32"], (4, 8), np.ones((4, 8), dtype="<f4").tobytes())
        if beyond is True:
            about += [(f"{kind_of_model}.block_count", 4, struct.pack("<I", layers + 1)), (f"{kind_of_model}.nextn_predict_layers", 4, struct.pack("<I", 1))]
    if turned:  # (a block of columns, a random generator): those such a file keeps turned kept so
        block, rng, *packed = turned
        heads = (config["linear_value_head_dim"], config["linear_num_key_heads"], config["linear_num_value_heads"] // config["linear_num_key_heads"])
        tensors, signs, names, table = kept_turned(tensors, block, heads, rng, *packed)
        about += said_of_turning(names, table, signs, block)
        about += [(f"{kind_of_model}.ssm.time_step_rank", 4, struct.pack("<I", config["linear_num_value_heads"])), (f"{kind_of_model}.ssm.group_count", 4, struct.pack("<I", config["linear_num_key_heads"]))]
    return a_file(path, tensors, said=about)


def hadamard(block):
    """The matrix a file's matrices are mixed by, as llama.cpp makes it: +1 where the numbers of the row and the
    column share an even count of bits, -1 elsewhere, over the square root of the block."""
    return np.array([[-1.0 if bin(row & column).count("1") % 2 else 1.0 for column in range(block)] for row in range(block)]) / np.sqrt(block)


def before_a_matrix(wide, block, signs, heads=None):
    """What llama.cpp does to what a matrix kept turned is summed against, as three matrices to multiply it by in
    turn (``wide`` numbers): its columns put in another order (``heads``: (a head's width, the heads of keys, the
    heads of values to each): number d of the head at k + keys * r goes to d of the head at r + several * k; else
    left as they are), a sign each, and every ``block`` of them mixed."""
    order = np.eye(wide)
    if heads:
        each, keys, several = heads
        order = np.zeros((wide, wide))
        for d in range(each):
            for k in range(keys):
                for r in range(several):
                    order[d + each * (r + several * k), d + each * (k + keys * r)] = 1.0
    return order, np.diag(np.asarray(signs, dtype=np.float64)), np.kron(np.eye(wide // block), hadamard(block))


TURNED_PARTS = ("attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "ssm_out")  # a layer's matrices a file keeps turned


def said_of_turning(names, table, signs, block, said=()):
    """What a file says of itself where it keeps matrices turned (``names``; ``table``: those that are read by
    rows), as ``a_file`` takes it. ``said``: keys said otherwise, or (None) left out."""
    listed = lambda of, items: struct.pack("<IQ", of, len(items)) + b"".join(items)  # noqa: E731
    about = {"version": (4, struct.pack("<I", 1)), "block_size": (4, struct.pack("<I", block)), "transform": (8, text("normalized-sylvester-walsh-hadamard")),
             "axis": (8, text("input-last-dimension")), "sign_mode": (8, text("explicit")), "weight_names": (9, listed(8, [text(name) for name in names])),
             "sign_widths": (9, listed(5, [struct.pack("<i", wide) for wide in signs])),
             "sign_values": (9, listed(5, [struct.pack("<i", int(sign)) for wide in signs for sign in signs[wide]])),
             "inverse_weight_names": (9, listed(8, [text(name) for name in table])), "gdn_v_grouped": (7, struct.pack("<?", True))}
    about.update(dict(said))
    return [("prism.hadamard." + key, *entry) for key, entry in about.items() if entry is not None]


def kept_turned(tensors, block, heads, rng, packing=lambda name: None):
    """A file's tensors (name -> (kind's number, shape, bytes), the matrices 32-bit floating point) with the
    matrices such a file keeps turned kept so, the signs by width, and the names turned (the layers' and the
    scores'; the table's). A matrix kept turned is such that what it gives, summed against numbers put through
    ``before_a_matrix``, is what the matrix itself gives summed against the numbers: held to that here, on numbers
    of its own. ``heads``: of the one matrix whose columns are in another order. ``packing``: by a tensor's name,
    the kind a turned matrix is then packed in (what the file keeps is then that packing's weights), or ``None``
    for 32-bit floating point."""
    signs, names, table, out = {}, [], [], dict(tensors)
    for name, (kind, shape, packed) in tensors.items():
        part = name.split(".")[-2] if name.startswith("blk.") else name.removesuffix(".weight")
        if not (part in TURNED_PARTS or name in ("output.weight", "token_embd.weight")):
            continue
        assert kind == NUMBER["F32"] and len(shape) == 2, name
        matrix, wide = np.frombuffer(packed, dtype="<f4").astype(np.float64).reshape(shape), shape[1]
        signs.setdefault(wide, rng.choice([-1, 1], size=wide))
        order, sign, mixing = before_a_matrix(wide, block, signs[wide], heads if part == "ssm_out" else None)
        turned = matrix @ order.T @ sign @ mixing
        against = rng.standard_normal(wide)
        if name == "token_embd.weight":  # a row read from the table is mixed and then given its signs
            assert np.allclose(sign @ (mixing @ turned[3]), matrix[3], atol=1e-12)
        else:
            assert np.allclose(turned @ (mixing @ (sign @ (order @ against))), matrix @ against, atol=1e-10), name
        out[name] = (kind, shape, turned.astype("<f4").tobytes()) if packing(name) is None else (NUMBER[packing(name).split()[0]], shape, PACKED[packing(name)](turned))
        (table if name == "token_embd.weight" else names).append(name)
    return out, signs, names, table


def tensors_of_two_kinds(held, config, kinds=None, two_in_one=False):
    """The tensors of ``a_gguf_of_two_kinds``'s file, from the model's own (``held``: by the original's names;
    emptied of those that are written)."""
    import torch

    key_heads, heads, key_wide, wide = (config[key] for key in ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim"))
    keys, to_a_key = key_heads * key_wide, heads // key_heads
    theirs = torch.arange(heads).reshape(key_heads, to_a_key).T.reshape(-1)  # the original's head that the file has at each place: r * Kh + g holds g * R + r
    columns = (theirs[:, None] * wide + torch.arange(wide)).reshape(-1)
    entering = torch.cat([torch.arange(2 * keys), 2 * keys + columns])
    by_head = {"linear_attn.in_proj_qkv.weight": lambda value: value[entering], "linear_attn.in_proj_z.weight": lambda value: value[columns],
               "linear_attn.in_proj_b.weight": lambda value: value[theirs], "linear_attn.in_proj_a.weight": lambda value: value[theirs],
               "linear_attn.A_log": lambda value: value[theirs], "linear_attn.dt_bias": lambda value: value[theirs],
               "linear_attn.conv1d.weight": lambda value: value[entering], "linear_attn.out_proj.weight": lambda value: value[:, columns]}
    whole = {theirs: mine for mine, theirs in gguf.WHOLE.items()}
    parts = {theirs: mine for mine, theirs in gguf.PARTS_OF_TWO_KINDS.items()}
    # (a mixture's own are said here as llama.cpp names them, not taken from the reader: a name the reader had wrong would be written wrong alike)
    parts.update({"mlp.shared_expert.gate_proj": "ffn_gate_shexp", "mlp.shared_expert.up_proj": "ffn_up_shexp", "mlp.shared_expert.down_proj": "ffn_down_shexp"})
    tensors, experts = {}, config.get("num_experts", 0)

    def kept(key, value):
        kind = next((kind for ending, kind in (kinds or {}).items() if key.endswith(ending)), "Q8_0")
        return kept_as(kind if value.shape[-1] % COLUMNS.get(kind, 256) == 0 else "F32", value)

    if experts:  # all the experts' gates as one tensor, their ups as another, their downs as a third: however the model's files name them
        for layer in sorted({key.split(".")[1] for key in held if ".mlp.experts." in key}):
            name = f"layers.{layer}.mlp.experts."
            if name + "gate_up_proj" in held:
                both, down = held.pop(name + "gate_up_proj"), held.pop(name + "down_proj")
                gate, up = both[:, :both.shape[1] // 2], both[:, both.shape[1] // 2:]
            else:
                gate, up, down = (torch.stack([held.pop(f"{name}{expert}.{short}_proj.weight") for expert in range(experts)]) for short in ("gate", "up", "down"))
            for short, value in (("gate", gate), ("up", up), ("down", down)):
                tensors[f"blk.{layer}.ffn_{short}_exps.weight"] = kept(f"{name}{short}_proj.weight", value.contiguous())
        for key in [key for key in held if key.endswith("mlp.shared_expert_gate.weight")]:  # one row: kept as a row of numbers, in floating point
            tensors[f"blk.{key.split('.')[1]}.ffn_gate_inp_shexp.weight"] = kept_as("F32", held.pop(key).reshape(-1))
        for key in [key for key in held if key.endswith("mlp.gate.weight")]:  # the router: in floating point
            tensors[f"blk.{key.split('.')[1]}.ffn_gate_inp.weight"] = kept_as("F32", held.pop(key))
    if two_in_one:  # the second's rows after the first's, each already in the file's order of heads
        for layer in {key.split(".")[1] for key in held if ".linear_attn." in key}:
            name = f"layers.{layer}.linear_attn."
            for first, second, both in (("in_proj_qkv", "in_proj_z", "attn_qkv_gate"), ("in_proj_b", "in_proj_a", "ssm_beta_alpha")):
                value = torch.cat([by_head[f"linear_attn.{part}.weight"](held.pop(name + part + ".weight")) for part in (first, second)])
                kind = next((kind for ending, kind in (kinds or {}).items() if (name + first + ".weight").endswith(ending)), "Q8_0")
                tensors[f"blk.{layer}.{both}.weight"] = kept_as(kind if value.shape[1] % COLUMNS.get(kind, 256) == 0 else "F32", value)
    for key, value in held.items():
        if ".linear_attn." in key and key.split(".", 2)[2] in by_head:
            value = by_head[key.split(".", 2)[2]](value)
        if key.endswith("norm.weight") and not key.endswith("linear_attn.norm.weight"):
            value = value + 1
        if key in whole:
            name = whole[key]
        else:
            _, layer, rest = key.split(".", 2)
            if rest == "linear_attn.A_log":
                name, value = f"blk.{layer}.ssm_a", -torch.exp(value)
            elif rest == "linear_attn.dt_bias":
                name = f"blk.{layer}.ssm_dt.bias"
            else:
                part, kind = rest.rsplit(".", 1)
                name = f"blk.{layer}.{parts[part]}.{kind}"
                if part == "linear_attn.conv1d":
                    value = value[:, 0, :]
        kind = next((kind for ending, kind in (kinds or {}).items() if key.endswith(ending)), "Q8_0")
        whole_blocks = value.ndim == 2 and "conv1d" not in name and value.shape[1] % COLUMNS.get(kind, 256) == 0  # (a row that is not whole blocks stays floating point, as in a real file)
        tensors[name] = kept_as(kind if whole_blocks else "F32", value)
    return tensors


def numbers(of, values):
    """A list of whole numbers as a file says one of itself: (the kind's number, its bytes)."""
    return 9, struct.pack("<IQ", of, len(values)) + struct.pack(f"<{len(values)}{'q' if of == 11 else 'I'}", *values)


def a_gguf_of_several_streams(directory, path, kinds=None, table="F32", told=True, changed=None, guessing=None):
    """A small model with several streams to a position written as a GGUF file the way llama.cpp writes one: what
    it shares with a model of two kinds as ``a_gguf_of_two_kinds`` writes it (the linear layers' matrices kept two
    in one), and its own: the narrow matrix that mixes the streams and the rows that say how much goes back kept as
    one tensor (the narrow one's rows first), gains with the one added, the queries and the key that positions are
    chosen by as two tensors, the table's pieces as one tensor (kept as ``table`` says), its weights over positions
    without their middle dimension, and the whole numbers its rows are found by in what the file says of itself
    (``told=False``: left out; ``changed``: one of them by its name there, with other numbers). Where the model has a
    layer for guessing at tokens to come (``mtp.``), it is the block after the model's layers, said to be so: its
    tensors as a layer's, the two matrices its entering is summed by as one (a token's columns, then a stream's),
    and the gains and the mixing that are its own under the names such a file has for them (``guessing``: more
    tensors of that block, by their names there)."""
    import json

    import torch
    from safetensors.torch import load_file

    said = json.loads((pathlib.Path(directory) / "config.json").read_text(encoding="utf-8"))
    config = said.get("text_config", said)
    held = {key.removeprefix("model.").removeprefix("language_model."): value.float() if value.is_floating_point() else value
            for key, value in load_file(pathlib.Path(directory) / "model.safetensors").items()}
    tensors, about = {}, [("general.architecture", 8, text("qwen4exp"))]
    layers = int(config["num_hidden_layers"])

    def kept(key, value):
        kind = next((kind for ending, kind in (kinds or {}).items() if key.endswith(ending)), "Q8_0")
        return kept_as(kind if value.ndim == 2 and value.shape[-1] % 32 == 0 or kind in ("F32", "BF16") else "F32", value)

    guesses = any(key.startswith("mtp.") for key in held)
    if guesses:
        own = f"blk.{layers}.nextn."
        tensors[own + "eh_proj.weight"] = kept("mtp.fc_embedding.weight", torch.cat([held.pop("mtp.fc_embedding.weight"), held.pop("mtp.fc_hidden.weight")], 1))
        for theirs, mine in (("pre_fc_norm_embedding", "enorm"), ("pre_fc_norm_hidden", "hnorm"), ("hyper_connection_mixer.hc_norm", "hc_head_norm")):
            tensors[f"{own}{mine}.weight"] = kept_as("F32", held.pop(f"mtp.{theirs}.weight") + 1)
        for theirs, mine in (("input_mix_weight_down", "hc_head_down"), ("input_mix_weight_up", "hc_head_up")):
            tensors[f"{own}{mine}.weight"] = kept(f"mtp.hyper_connection_mixer.{theirs}.weight", held.pop(f"mtp.hyper_connection_mixer.{theirs}.weight"))
        for name, entry in (guessing or {}).items():
            tensors[f"blk.{layers}.{name}"] = entry
        for key in [key for key in held if key.startswith("mtp.layers.0.")]:  # from here on a layer like the others, by its number in the file
            held[f"layers.{layers}." + key.removeprefix("mtp.layers.0.")] = held.pop(key)
        about += [("qwen4exp.block_count", 4, struct.pack("<I", layers + 1)), ("qwen4exp.nextn_predict_layers", 4, struct.pack("<I", 1))]
    for name, mine in (("hyper_connection_mixer.", "output_hc_"),):
        tensors[mine + "norm.weight"] = kept_as("F32", held.pop(name + "hc_norm.weight") + 1)
        tensors[mine + "down.weight"] = kept(name + "input_mix_weight_down.weight", held.pop(name + "input_mix_weight_down.weight"))
        tensors[mine + "up.weight"] = kept(name + "input_mix_weight_up.weight", held.pop(name + "input_mix_weight_up.weight"))
    for layer in range(layers + guesses):
        for step, mine in (("attn", "hc_attn"), ("mlp", "hc_ffn")):
            name = f"layers.{layer}.{step}_hyper_connection."
            both = torch.cat([held.pop(name + "input_mix_weight_down.weight"), held.pop(name + "block_inject_weight.weight")])
            tensors[f"blk.{layer}.{mine}_down_inject.weight"] = kept(name + "input_mix_weight_down.weight", both)
            tensors[f"blk.{layer}.{mine}_up.weight"] = kept(name + "input_mix_weight_up.weight", held.pop(name + "input_mix_weight_up.weight"))
            tensors[f"blk.{layer}.{mine}_norm.weight"] = kept_as("F32", held.pop(name + "hc_norm.weight") + 1)
        name = f"layers.{layer}.self_attn.indexer."
        if name + "index_qk_proj.weight" in held:
            both, queries = held.pop(name + "index_qk_proj.weight"), config["indexer_n_heads"] * config["indexer_head_dim"]
            tensors[f"blk.{layer}.indexer.q_proj.weight"] = kept(name + "index_qk_proj.weight", both[:queries])
            tensors[f"blk.{layer}.indexer.k_proj.weight"] = kept(name + "index_qk_proj.weight", both[queries:])
            for short in "qk":
                tensors[f"blk.{layer}.indexer.{short}_norm.weight"] = kept_as("F32", held.pop(name + f"{short}_layernorm.weight") + 1)
        name = f"layers.{layer}.ple."
        if name + "key_proj.weight" in held:
            pieces = sorted((key for key in held if key.startswith(name + "ple_embedding.ngram_embedding.")), key=lambda key: int(key.split("shard_")[1].split(".")[0]) if "shard_" in key else 0)
            tensors["per_layer_token_embd.weight"] = kept_as(table, torch.cat([held.pop(key) for key in pieces]))
            for theirs, mine, of in (("layer_multipliers", "ple.layer_multipliers", 11), ("ngram_heads_vocab_sizes", "ple.head_vocab_sizes", 4), ("ngram_heads_offsets", "ple.head_offsets", 4)):
                values = [int(number) for number in held.pop(name + "ple_embedding." + theirs)]
                if told:
                    about.append(("qwen4exp." + mine, *numbers(of, (changed or {}).get(mine, values))))
            tensors[f"blk.{layer}.ple_key.weight"] = kept(name + "key_proj.weight", held.pop(name + "key_proj.weight"))
            tensors[f"blk.{layer}.ple_value.weight"] = kept(name + "value_proj.weight", held.pop(name + "value_proj.weight"))
            tensors[f"blk.{layer}.ple_conv1d.weight"] = kept_as("F32", held.pop(name + "conv1d.weight")[:, 0, :])
            for short in ("key", "query", "conv"):
                tensors[f"blk.{layer}.ple_norm_{short}.weight"] = kept_as("F32", held.pop(name + f"norm_{short}.weight") + 1)
    tensors.update(tensors_of_two_kinds(held, config, kinds, two_in_one=True))
    return a_file(path, tensors, said=about)
