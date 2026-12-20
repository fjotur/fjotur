"""``reference/gguf.py`` reads a GGUF file's weights as the whole numbers they are.

The files here are written by the tests from the format's description (``gguf_files.py``): the container, and
a block of each kind with every field given a known value. What is read back has to be those values, and each
weight what the format's arithmetic makes of them.

Skipped only where torch or numpy is missing.
"""
import pathlib
import struct
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reference"))
import gguf  # noqa: E402
import runs  # noqa: E402
from gguf_files import PACKED, before_a_matrix, said_of_turning, a_block_q3_k, a_block_q4_k, a_block_q5_k, a_block_q6_k, a_file, a_run_q4_0, a_run_q5_0, a_gguf_of, a_gguf_of_two_kinds, block_q4_k, half, text  # noqa: E402


def test_each_kind_of_block_is_read_as_the_numbers_it_was_written_from(tmp_path):
    rng = np.random.default_rng(4)
    four, five, six = [a_block_q4_k(rng) for _ in range(6)], [a_block_q5_k(rng) for _ in range(4)], [a_block_q6_k(rng) for _ in range(4)]
    eight_d, eight_q = [0.5, 0.0625, 3.0], rng.integers(-128, 128, (3, 32))
    eight = b"".join(half(d) + row.astype(np.int8).tobytes() for d, row in zip(eight_d, eight_q))
    plain = rng.standard_normal(7).astype("<f4")
    path = a_file(tmp_path / "a.gguf", {
        "four.weight": (12, (3, 512), b"".join(block for block, _, _ in four)),
        "five.weight": (13, (2, 512), b"".join(block for block, _, _ in five)),
        "six.weight": (14, (2, 512), b"".join(block for block, _, _ in six)),
        "eight.weight": (8, (3, 32), eight),
        "gain.weight": (0, (7,), plain.tobytes()),
        "halves.weight": (1, (2, 2), np.array([1.5, -0.25, 8, 0], dtype="<f2").tobytes())},
        said=[("general.name", 8, text("made here")), ("some.list", 9, struct.pack("<IQ", 5, 3) + struct.pack("<3i", 1, -2, 3)), ("a.long.list", 9, struct.pack("<IQ", 4, 200) + bytes(800))])
    file = gguf.File(path)
    assert file.said["general.name"] == "made here" and file.said["some.list"] == [1, -2, 3] and file.said["a.long.list"] == 200
    assert {name: (kind, shape) for name, (kind, shape, _, _) in file.tensors.items()} == {
        "four.weight": ("Q4_K", (3, 512)), "five.weight": ("Q5_K", (2, 512)), "six.weight": ("Q6_K", (2, 512)), "eight.weight": ("Q8_0", (3, 32)), "gain.weight": ("F32", (7,)),
        "halves.weight": ("F16", (2, 2))}
    blocks = file.blocks("four.weight")
    assert blocks.run == 32 and blocks.q.shape == (48, 32) and np.array_equal(blocks.q.reshape(-1), np.concatenate([q for _, _, q in four]))
    assert np.array_equal(file.plain("four.weight"), np.concatenate([weights for _, weights, _ in four]).reshape(3, 512))
    blocks = file.blocks("five.weight")
    assert blocks.run == 32 and blocks.less is not None and blocks.kind is runs.KINDS[1] and np.array_equal(blocks.q.reshape(-1), np.concatenate([q for _, _, q in five])) and int(blocks.q.max()) == 31
    assert np.array_equal(file.plain("five.weight"), np.concatenate([weights for _, weights, _ in five]).reshape(2, 512))
    blocks = file.blocks("six.weight")
    assert blocks.run == 16 and blocks.less is None and np.array_equal(blocks.q.reshape(-1), np.concatenate([q for _, _, q in six]))
    assert np.array_equal(file.plain("six.weight"), np.concatenate([weights for _, weights, _ in six]).reshape(2, 512))
    assert np.array_equal(file.plain("eight.weight"), np.array(eight_d)[:, None] * eight_q)
    # some of a tensor's rows, as the same kind of thing: the rows' own blocks
    for name, rows in (("four.weight", slice(1, 3)), ("five.weight", np.array([1])), ("six.weight", np.array([1, 0])), ("eight.weight", slice(0, 3, 2))):
        some = file.blocks(name).rows(rows)
        assert some.shape == (len(np.arange(file.tensors[name][1][0])[rows]), file.tensors[name][1][1]) and np.array_equal(some.plain(), file.plain(name)[rows]), name
    assert np.array_equal(file.plain("gain.weight"), plain.astype(np.float64)) and file.plain("halves.weight").tolist() == [[1.5, -0.25], [8.0, 0.0]]
    with pytest.raises(ValueError, match="floating point"):
        file.blocks("gain.weight")


def test_weights_that_are_each_one_of_three_are_read_the_same_from_the_three_ways_a_file_packs_them(tmp_path):
    """2 bits a weight less 1 in runs of 64 or of 128, and five weights to a byte in runs of 128: one matrix of
    weights that are -1, 0 and 1 times a run's scale is the same weights read from each, and all three are kept as
    one kind, byte for byte: 2 bits a weight in super-blocks of 128. (Runs of 64 are, where every two that follow
    each other have one scale; where two differ they are kept as they are, a kind no core sums.) Some rows alone
    are read as the whole is."""
    rng = np.random.default_rng(42)
    small = rng.integers(-1, 2, size=(6, 2, 128))
    small[:, :, 0], small[:, :, 64] = 1, -1  # (every run of 64 has a weight at its scale)
    scales = rng.integers(1, 2000, size=(6, 2, 1)).astype(np.float16).astype(np.float64) / 4096
    matrix = (small * scales).reshape(6, 256)
    apart = matrix.copy()
    apart[2, 192:] = 0  # (a run of 64 that is all nothing: its scale is its own, not its neighbour's)
    numbers = {"two.weight": 42, "wide.weight": 142, "three.weight": 143, "apart.weight": 42}
    kinds = {"two.weight": "Q2_0", "wide.weight": "PQ2_0", "three.weight": "PTQ1_0", "apart.weight": "Q2_0"}
    file = gguf.File(a_file(tmp_path / "a.gguf", {name: (numbers[name], (6, 256), PACKED[kinds[name]](apart if name == "apart.weight" else matrix)) for name in numbers}))
    assert {name: (kind, shape, size) for name, (kind, shape, _, size) in file.tensors.items()} == {
        "two.weight": ("Q2_0", (6, 256), 24 * 18), "wide.weight": ("PQ2_0", (6, 256), 12 * 34), "three.weight": ("PTQ1_0", (6, 256), 12 * 28), "apart.weight": ("Q2_0", (6, 256), 24 * 18)}
    for name in numbers:
        want = apart if name == "apart.weight" else matrix
        assert np.array_equal(file.plain(name), want), name
        assert np.array_equal(file.blocks(name).rows(slice(1, 5)).plain(), want[1:5]) and np.array_equal(file.rows(name, np.array([4, 0])), want[[4, 0]]), name
    two, wide, three, left = (file.blocks(name) for name in numbers)
    kind = runs.KINDS[5]
    assert two.kind is wide.kind is three.kind is kind and (kind.run, kind.runs, kind.most, kind.size, kind.scaled, kind.offsets) == (32, 4, 2, 32, False, False)
    assert two.small.shape == wide.small.shape == three.small.shape == (12, 32) and wide.scale is None and wide.offset is None
    assert all(np.array_equal(other.small, wide.small) and np.array_equal(other.d, wide.d) for other in (two, three)) and np.array_equal(wide.d, scales.reshape(-1))
    assert np.array_equal(wide.q.reshape(-1, 128), small.reshape(-1, 128)) and wide.q.shape == (48, 32)
    assert [gguf.columns_a_block(kind) for kind in kinds.values()] == [128, 128, 128, 128]  # (also of runs of 64: they are given as super-blocks of 128 where they can be)
    assert left.kind is runs.IN_TWO_BITS_OF_64 and left.kind not in runs.KINDS and left.small.shape == (24, 16) and left.d.shape == (24,) and left.d[11] != left.d[10]
    # (an odd number of runs of 64 to a row is kept as it is too: its runs are not super-blocks of 128)
    odd = gguf.File(a_file(tmp_path / "odd.gguf", {"odd.weight": (42, (2, 192), PACKED["Q2_0"](matrix[:2, :192]))}))
    assert odd.blocks("odd.weight").kind is runs.IN_TWO_BITS_OF_64 and np.array_equal(odd.plain("odd.weight"), matrix[:2, :192])
    # (bytes worked out by hand from the format: 2 bits say 0, 1, 2, 3 from a byte's lowest, each less 1; the fourth is 2, which a file of three has none of)
    by_hand = gguf.READERS["Q2_0"](np.frombuffer(half(0.5) + bytes([0b11100100]) + bytes([0b01010101] * 15), dtype=np.uint8), (1, 64))
    assert by_hand.plain().reshape(-1).tolist() == [-0.5, 0.0, 0.5, 1.0] + [0.0] * 60
    # (a byte of five: their number in threes, the first the most significant, times 256 over 243 rounded up. Five of
    # nothing are 121, the byte 128; four of nothing in the last two bytes are 120, the byte 127. One weight is put
    # at +1 or -1 in each stretch of the 26 bytes: the weight it is by where the format reads it)
    nothing = bytes([128] * 24 + [127] * 2)
    for byte, value, at, weight in ((3, 213, 3, 1), (3, 127, 4 * 16 + 3, -1), (16 + 5, 137, 80 + 2 * 8 + 5, 1), (24 + 1, 130, 120 + 3 * 2 + 1, 1)):
        packed = bytearray(nothing)
        packed[byte] = value
        want = np.zeros(128)
        want[at] = weight * 0.25
        assert np.array_equal(gguf.READERS["PTQ1_0"](np.frombuffer(bytes(packed) + half(0.25), dtype=np.uint8), (1, 128)).plain().reshape(-1), want), (byte, value)
    with pytest.raises(ValueError, match="not whole blocks of 128"):
        gguf.File(a_file(tmp_path / "short.gguf", {"three.weight": (143, (1, 64), bytes(14))}))


def one_of_three_turned(rng, shape):
    """A matrix as a file keeps one turned: -1, 0 and 1 times a scale every 128 columns (exact in 16 bits)."""
    small = rng.integers(-1, 2, size=(shape[0], shape[1] // 128, 128))
    small[:, :, 0] = 1
    return (small * (rng.integers(1, 2000, size=(shape[0], shape[1] // 128, 1)).astype(np.float64) / 4096)).reshape(shape)


def a_file_kept_turned(path, rng, block=64, said=(), more=None, about=()):
    """A file of four matrices kept turned, each one of three a weight: one of a layer, the one whose columns are
    in another order (six heads of values of 64 to two of keys), the scores' and the table. With them: the
    matrices as they lie, the signs by width, and what each is once turned back, as llama.cpp computes with it:
    what is kept, times the mixing, the signs and the order its columns are given in (``before_a_matrix``)."""
    lying = {"blk.0.ffn_gate.weight": one_of_three_turned(rng, (4, 256)), "blk.0.ssm_out.weight": one_of_three_turned(rng, (4, 384)),
             "output.weight": one_of_three_turned(rng, (8, 256)), "token_embd.weight": one_of_three_turned(rng, (8, 256))}
    signs = {256: rng.choice([-1, 1], size=256), 384: rng.choice([-1, 1], size=384)}
    back = {}
    for name, kept in lying.items():
        order, sign, mixing = before_a_matrix(kept.shape[1], block, signs[kept.shape[1]], (64, 2, 3) if "ssm_out" in name else None)
        back[name] = kept @ mixing @ sign @ order
    tensors = {name: (142, kept.shape, PACKED["PQ2_0"](kept)) for name, kept in lying.items()}
    tensors.update(more or {})
    heads = [("general.architecture", 8, text("qwen35")), ("qwen35.ssm.time_step_rank", 4, struct.pack("<I", 6)), ("qwen35.ssm.group_count", 4, struct.pack("<I", 2))]
    names = [name for name in lying if name != "token_embd.weight"]
    a_file(path, tensors, said=[*heads, *said_of_turning(names, ["token_embd.weight"], signs, block, said), *about])
    return lying, signs, back


def test_matrices_a_file_keeps_turned_are_turned_back_to_the_number(tmp_path):
    """A file may keep a matrix times signs and a mixing of every so many of its columns, and say so: whoever
    computes with it gives what the matrix is summed against the signs and then the mixing. Opened here, the
    matrix read is what that comes to, to the last bit: each of -1, 0 and 1 times a scale, mixed and signed, is
    exact in 64 bits. The table's rows are mixed and then signed as they are read; the one matrix turned in
    another order of its columns has them back in the file's; some rows alone are read as the whole is. Its runs
    of small whole numbers are not given as the model's."""
    rng = np.random.default_rng(64)
    lying, signs, back = a_file_kept_turned(tmp_path / "a.gguf", rng, more={"blk.0.ssm_alpha.weight": (0, (2, 3), np.arange(6, dtype="<f4").tobytes())})
    file = gguf.opened(tmp_path / "a.gguf")
    assert isinstance(file, gguf.TurnedBack) and file.block == 64 and file.path.name == "a.gguf" and not any(key.startswith(gguf.TURNED) for key in file.said)
    assert file.said["general.architecture"] == "qwen35" and {wide: sign.tolist() for wide, sign in file.signs.items()} == {wide: sign.tolist() for wide, sign in signs.items()}
    assert {name: (kind, shape) for name, (kind, shape, _, _) in file.tensors.items()} == {
        **{name: (gguf.TURNED_BACK, kept.shape) for name, kept in lying.items()}, "blk.0.ssm_alpha.weight": ("F32", (2, 3))}
    for name, kept in lying.items():
        assert np.array_equal(file.file.plain(name), kept) and not np.array_equal(kept, back[name]), name
        assert np.array_equal(file.plain(name), back[name]), name  # (to the bit)
        assert np.array_equal(file.rows(name, np.array([3, 0])), back[name][[3, 0]]) and np.array_equal(file.rows(name, slice(1, 3)), back[name][1:3]), name
        assert file.steps(name) is None
        with pytest.raises(ValueError, match="kept turned: its runs of small whole numbers are not the model's weights"):
            file.blocks(name)
    # (said from the side of whoever computes: numbers summed against the matrix read are the numbers, put in the other order, signed and mixed, summed against what is kept)
    against = rng.integers(-50, 50, size=384).astype(np.float64)
    order, sign, mixing = before_a_matrix(384, 64, signs[384], (64, 2, 3))
    assert np.array_equal(file.plain("blk.0.ssm_out.weight") @ against, lying["blk.0.ssm_out.weight"] @ (mixing @ (sign @ (order @ against))))
    assert not np.array_equal(order, np.eye(384)) and np.array_equal(order @ np.arange(384.0), np.arange(384).reshape(3, 2, 64).transpose(1, 0, 2).reshape(-1))
    # (a row of the table: mixed, then signed)
    _, sign, mixing = before_a_matrix(256, 64, signs[256])
    assert np.array_equal(file.rows("token_embd.weight", np.array([5]))[0], sign @ (mixing @ lying["token_embd.weight"][5]))
    assert np.array_equal(file.plain("blk.0.ssm_alpha.weight"), np.arange(6.0).reshape(2, 3)) and file.blocks is not None
    # (the mixing itself, at the size real files use: every 1,024 columns, over 32)
    values = rng.integers(-3, 4, size=(3, 2048)).astype(np.float64)
    assert np.array_equal(gguf.mixed_in_blocks(values.copy(), 1024), values @ before_a_matrix(2048, 1024, np.ones(2048))[2])
    assert np.array_equal(gguf.mixed_in_blocks(gguf.mixed_in_blocks(values.copy(), 1024), 1024), values)
    many = rng.integers(-3, 4, size=(1030, 32)).astype(np.float64)  # (more rows than are mixed at a time)
    assert np.array_equal(gguf.mixed_in_blocks(many.copy(), 16), many @ before_a_matrix(32, 16, np.ones(32))[2])
    # (a table kept turned 4 bits a weight, which a file that keeps it plainly gives as it lies: not as it lies here)
    four = {"token_embd.weight": (2, (8, 256), PACKED["Q4_0"](rng.standard_normal((8, 256))))}
    a_file_kept_turned(tmp_path / "four.gguf", rng, more=four)
    table = gguf.opened(tmp_path / "four.gguf")
    assert table.file.steps("token_embd.weight") is not None and table.steps("token_embd.weight") is None
    assert np.array_equal(table.rows("token_embd.weight", np.array([2])), gguf.mixed_in_blocks(table.file.rows("token_embd.weight", np.array([2])), 64) * table.signs[256])
    # (opened as any other: one file as it is, several as one)
    plain = a_file(tmp_path / "plain.gguf", {"gain.weight": (0, (2,), np.ones(2, dtype="<f4").tobytes())})
    assert type(gguf.opened(plain)) is gguf.File and type(gguf.opened([plain])) is gguf.File and type(gguf.opened(str(plain))) is gguf.File
    other = a_file(tmp_path / "other.gguf", {"more.weight": (0, (2,), np.ones(2, dtype="<f4").tobytes())})
    assert type(gguf.opened([plain, other])) is gguf.InParts and set(gguf.opened([plain, other]).tensors) == {"gain.weight", "more.weight"}


@pytest.mark.parametrize("said, more, about, refused", [
    ({"version": (4, struct.pack("<I", 2))}, None, (), "'prism.hadamard.version' 2: only 1 is turned back here"),
    ({"transform": (8, text("another"))}, None, (), "'prism.hadamard.transform' 'another'"),
    ({"axis": (8, text("output"))}, None, (), "'prism.hadamard.axis' 'output'"),
    ({"sign_mode": (8, text("identity"))}, None, (), "'prism.hadamard.sign_mode' 'identity': only 'explicit'"),
    ({"sign_mode": None}, None, (), "'prism.hadamard.sign_mode' None"),
    ({"tied_output": (7, struct.pack("<?", True))}, None, (), "reads its scores from the table of tokens"),
    ({"block_size": (4, struct.pack("<I", 48))}, None, (), "blocks of 48 columns, which is not a power of two"),
    ({"block_size": (4, struct.pack("<I", 512))}, None, (), r"640 signs for matrices of \[256, 384\] columns \(blocks of 512\)"),
    ({"sign_widths": (9, struct.pack("<IQ", 5, 1) + struct.pack("<i", 256))}, None, (), r"640 signs for matrices of \[256\] columns"),
    ({"sign_values": (9, struct.pack("<IQ", 5, 640) + struct.pack("<640i", *([1] * 639 + [0])))}, None, (), "not a sign of \\+1 or -1 a column"),
    ({"inverse_weight_names": (9, struct.pack("<IQ", 8, 1) + text("output.weight"))}, None, (), "names matrices it keeps turned twice, or that it does not have: "),
    ({"inverse_weight_names": (9, struct.pack("<IQ", 8, 1) + text("absent.weight"))}, None, (), "that it does not have: absent.weight"),
    ({}, {"blk.1.ffn_up.weight": (142, (2, 128), PACKED["PQ2_0"](np.ones((2, 128))))}, (), "does not say so of blk.1.ffn_up.weight"),
    ({"inverse_weight_names": (9, struct.pack("<IQ", 8, 0))}, None, (), "does not say so of token_embd.weight"),
    ({"gdn_v_grouped": (7, struct.pack("<?", False))}, None, (), "blk.0.ssm_out.weight turned in the file's own order of its columns"),
    ({"gdn_v_grouped": None}, None, (), "blk.0.ssm_out.weight turned in the file's own order of its columns"),
    ({}, None, [("qwen35.ssm.time_step_rank", 4, struct.pack("<I", 5))], "says 5 heads of values to 2 of keys for its 384 columns"),
])
def test_a_file_kept_turned_some_other_way_is_refused_in_words(tmp_path, said, more, about, refused):
    """What is turned back is what was read at its source and checked: one version of one mixing, along a
    matrix's columns, with a sign a column said by the file; every matrix kept in runs named, each once. A file
    that says otherwise is refused, saying what it says."""
    a_file_kept_turned(tmp_path / "a.gguf", np.random.default_rng(1), said=said, more=more, about=about)
    with pytest.raises(ValueError, match=refused):
        gguf.opened(tmp_path / "a.gguf")


def test_a_file_whose_matrices_are_kept_turned_is_not_read_as_a_model_until_they_are_turned_back(tmp_path):
    """A file that keeps every matrix times signs and a mixing of its columns is read tensor by tensor as it
    lies, but as a model's weights those would be wrong ones: given as it lies, it is refused in words. Opened
    the way a model's file is, it is the model: every tensor the one a file that keeps the model plainly has (to
    what 32 bits of the turned matrix lose), the heads in the original's order or the file's as asked, the scores
    the same. No matrix of it is given in runs of small whole numbers, nor a table as it lies."""
    from test_integer_forward import a_model_with_layers_of_two_kinds

    a_model_with_layers_of_two_kinds(tmp_path)  # (four heads of values to two of keys: the file's order of them is not the original's)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    floating = {"": "F32"}
    plainly = gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "plain.gguf", kinds=floating))
    a_gguf_of_two_kinds(tmp_path, tmp_path / "turned.gguf", kinds=floating, turned=(16, np.random.default_rng(5)))
    lying = gguf.File(tmp_path / "turned.gguf")
    assert lying.said["prism.hadamard.sign_widths"] == [64, 96, 128] and len(lying.said["prism.hadamard.sign_values"]) == 288 and len(lying.said["prism.hadamard.weight_names"]) == 51
    assert float(np.abs(lying.plain("blk.0.ssm_out.weight") - plainly.plain("blk.0.ssm_out.weight")).max()) > 0.01
    with pytest.raises(ValueError, match=r"turned\.gguf says its matrices are kept turned \(its 'prism.hadamard.axis' and 9 more\).*Open it with ``opened``"):
        gguf.AsItsOriginal(lying, said)
    with pytest.raises(ValueError, match="kept turned"):
        gguf.AsItsOriginal(gguf.InParts([tmp_path / "turned.gguf"]), said)
    file = gguf.opened(tmp_path / "turned.gguf")
    assert isinstance(file, gguf.TurnedBack) and file.order.keys() == {name for name in file.tensors if ".ssm_out." in name} and len(file.turned) == len(lying.said["prism.hadamard.weight_names"]) + 1
    assert file.tensors.keys() == plainly.tensors.keys()
    for name in file.tensors:
        assert float(np.abs(file.plain(name) - plainly.plain(name)).max()) < 2e-6, name
    for put_back in (True, False):
        theirs, want = gguf.AsItsOriginal(file, said, heads_put_back=put_back), gguf.AsItsOriginal(plainly, said, heads_put_back=put_back)
        assert theirs.names == want.names and theirs.shapes == want.shapes and theirs.taken.keys() == want.taken.keys()
        for name in theirs.names:
            assert float((theirs.read(name) - want.read(name)).abs().max()) < 2e-6, (name, put_back)
            assert theirs.blocks(name) is None and theirs.steps(name) is None, name
    how = integer_model.How("as the library computes it")
    with torch.no_grad():
        original, got = (integer_model.Model(source).forward(SHORT, how, at=list(range(len(SHORT)))) for source in (tmp_path, gguf.AsItsOriginal(file, said)))
    assert float(original.std()) > 0.05 and float((got - original).abs().max()) < 1e-4


def test_blocks_of_three_bits_and_of_four_less_eight_are_read(tmp_path):
    """3 bits a weight in runs of 16, and 4 bits less 8 in runs of 32: read as the format's arithmetic makes them.
    The first is a kind of its own, the file's bytes as they lie; the second no core sums as it lies, and it is
    kept as the kind of 8 bits, whose runs and scales are the same."""
    rng = np.random.default_rng(8)
    three, plain_four = [a_block_q3_k(rng) for _ in range(6)], [a_run_q4_0(rng) for _ in range(24)]
    file = gguf.File(a_file(tmp_path / "a.gguf", {"three.weight": (11, (3, 512), b"".join(block for block, _, _ in three)),
                                                  "four.weight": (2, (6, 128), b"".join(run for run, _, _ in plain_four))}))
    assert {name: (kind, shape) for name, (kind, shape, _, _) in file.tensors.items()} == {"three.weight": ("Q3_K", (3, 512)), "four.weight": ("Q4_0", (6, 128))}
    blocks = file.blocks("three.weight")
    assert blocks.kind is runs.KINDS[4] and blocks.run == 16 and blocks.small.shape == (6, 96) and blocks.less is None and not blocks.small.flags.owndata
    assert np.array_equal(blocks.q.reshape(-1), np.concatenate([q for _, _, q in three])) and (int(blocks.q.min()), int(blocks.q.max())) == (-4, 3)
    assert int(blocks.scale.min()) >= -32 and int(blocks.scale.max()) <= 31
    assert np.array_equal(file.plain("three.weight"), np.concatenate([weights for _, weights, _ in three]).reshape(3, 512))
    blocks = file.blocks("four.weight")
    assert blocks.kind is runs.KINDS[3] and blocks.run == 32 and blocks.small.shape == (24, 32) and blocks.scale is None
    assert np.array_equal(blocks.q.reshape(-1), np.concatenate([q for _, _, q in plain_four])) and (int(blocks.q.min()), int(blocks.q.max())) == (-8, 7)
    assert np.array_equal(file.plain("four.weight"), np.concatenate([weights for _, weights, _ in plain_four]).reshape(6, 128))
    for name, rows in (("three.weight", np.array([2, 0])), ("four.weight", slice(1, 5))):
        assert np.array_equal(file.blocks(name).rows(rows).plain(), file.plain(name)[rows]), name
    # a table of that 4-bit kind lies in the file as one of the other does, and says which it is
    steps, scales, way = file.steps("four.weight")
    assert way == "even" and steps.shape == (6, 4, 16) and not steps.flags.owndata and file.steps("three.weight") is None
    even = (np.concatenate([steps & 15, steps >> 4], -1).astype(np.float64) - 8) * scales.astype(np.float64)[:, :, None]
    assert np.array_equal(runs.TABLE_AS_IT_LIES["even"].small(steps), np.concatenate([steps & 15, steps >> 4], -1).astype(np.int64) - 8)
    assert np.array_equal(even.reshape(6, 128), file.plain("four.weight"))
    # every small number of six bits goes into its bytes and comes back
    q = rng.integers(-32, 32, (5, 16, 16)).astype(np.int8)
    assert np.array_equal(runs.six_bits(runs.six_bits_packed(q)), q)


def test_blocks_of_five_bits_less_sixteen_are_read_and_are_a_table_as_they_lie(tmp_path):
    """5 bits less 16 in runs of 32, a run's fifth bits in four bytes before its sixteen of low halves: read as the
    format's arithmetic makes them and kept as the kind of 8 bits, like the 4 bits less 8. Some rows alone are
    read as the whole is. A table kept so lies in the file as a model's file keeps it: a run's 20 bytes, its
    scale apart, by the name "five"."""
    rng = np.random.default_rng(11)
    five = [a_run_q5_0(rng) for _ in range(24)]
    file = gguf.File(a_file(tmp_path / "a.gguf", {"five.weight": (6, (6, 128), b"".join(run for run, _, _ in five))}))
    assert {name: (kind, shape, size) for name, (kind, shape, _, size) in file.tensors.items()} == {"five.weight": ("Q5_0", (6, 128), 24 * 22)}
    blocks = file.blocks("five.weight")
    assert blocks.kind is runs.KINDS[3] and blocks.run == 32 and blocks.small.shape == (24, 32) and blocks.scale is None
    assert np.array_equal(blocks.q.reshape(-1), np.concatenate([q for _, _, q in five])) and (int(blocks.q.min()), int(blocks.q.max())) == (-16, 15)
    assert np.array_equal(file.plain("five.weight"), np.concatenate([weights for _, weights, _ in five]).reshape(6, 128))
    assert np.array_equal(file.blocks("five.weight").rows(slice(1, 5)).plain(), file.plain("five.weight")[1:5])
    assert np.array_equal(file.rows("five.weight", np.array([4, 0])), file.plain("five.weight")[[4, 0]])
    lying, scales, way = file.steps("five.weight")
    assert way == "five" and lying.shape == (6, 4, 20) and lying.dtype == np.uint8 and not lying.flags.owndata and scales.shape == (6, 4) and scales.dtype == np.dtype("<f2")
    small = runs.TABLE_AS_IT_LIES["five"].small(lying)
    assert small.shape == (6, 4, 32) and np.array_equal(small.reshape(-1), np.concatenate([q for _, _, q in five]))
    assert np.array_equal((small * scales.astype(np.float64)[:, :, None]).reshape(6, 128), file.plain("five.weight"))
    assert {way: (lying.wide, lying.over) for way, lying in runs.TABLE_AS_IT_LIES.items()} == {"steps": (16, 8), "even": (16, 4), "five": (20, 4)}
    # (one weight alone in a run, at each place: its fifth bit and its low four land where the format puts them)
    for at in (0, 7, 15, 16, 23, 31):
        packed = np.zeros((1, 20), dtype=np.uint8)
        packed[0, at // 8] = 1 << (at % 8)
        packed[0, 4 + at % 16] = 5 << (4 * (at // 16))
        want = np.full(32, -16)
        want[at] = 5
        assert np.array_equal(runs.five_bits_from_the_middle(packed).reshape(-1), want), at


def test_the_data_starts_where_the_file_says_it_is_aligned(tmp_path):
    block, weights, _ = a_block_q4_k(np.random.default_rng(1))
    for alignment in (None, 8, 64):
        file = gguf.File(a_file(tmp_path / f"{alignment}.gguf", {"first.weight": (0, (3,), np.arange(3, dtype="<f4").tobytes()), "four.weight": (12, (1, 256), block)}, alignment=alignment))
        assert np.array_equal(file.plain("four.weight").reshape(-1), weights) and file.plain("first.weight").tolist() == [0.0, 1.0, 2.0]


def test_a_file_given_out_in_several_parts_is_read_as_one(tmp_path):
    """What the parts say of themselves is taken together, and a tensor is read from the part that holds it: whole,
    by rows, or as its blocks. Parts that say how many they are, or how many tensors they hold in all, are held to
    it (a part left out is a model with tensors missing), and a tensor in two parts is refused."""
    import struct

    rng = np.random.default_rng(4)
    first, second, third = (rng.standard_normal(shape).astype("<f4") for shape in ((3, 4), (2, 5), (4, 2)))
    block = b"".join(a_block_q4_k(rng)[0] for _ in range(2))
    count = lambda many: struct.pack("<H", many)  # noqa: E731

    def part(name, tensors, number, parts=3, in_all=4, **said):
        about = [("split.no", 2, count(number)), ("split.count", 2, count(parts)), ("split.tensors.count", 5, struct.pack("<i", in_all))] + [(key, 8, text(value)) for key, value in said.items()]
        return a_file(tmp_path / name, tensors, said=about)

    paths = [part("a.gguf", {}, 0, **{"general.architecture": "some"}), part("b.gguf", {"first.weight": (0, (3, 4), first.tobytes()), "four.weight": (12, (2, 256), block)}, 1),
             part("c.gguf", {"second.weight": (0, (2, 5), second.tobytes()), "third.weight": (0, (4, 2), third.tobytes())}, 2, **{"general.architecture": "another"})]
    file, alone = gguf.InParts(paths), gguf.File(paths[1])
    assert file.said["general.architecture"] == "some" and file.path.name == "a.gguf" and set(file.tensors) == {"first.weight", "four.weight", "second.weight", "third.weight"}
    assert np.array_equal(file.plain("second.weight"), second.astype(np.float64)) and np.array_equal(file.rows("third.weight", np.array([3, 0])), third[[3, 0]].astype(np.float64))
    assert np.array_equal(file.plain("four.weight"), alone.plain("four.weight")) and np.array_equal(file.blocks("four.weight").small, alone.blocks("four.weight").small)
    with pytest.raises(ValueError, match="2 parts holding 2 tensors, where they say 3 parts and 4 tensors"):
        gguf.InParts(paths[:2])
    with pytest.raises(ValueError, match="where they say 3 parts and 5 tensors"):
        gguf.InParts([part("a5.gguf", {}, 0, in_all=5), *paths[1:]])
    with pytest.raises(ValueError, match="first.weight is in b.gguf too"):
        gguf.InParts([*paths, part("d.gguf", {"first.weight": (0, (3, 4), first.tobytes())}, 3)])


def test_what_is_not_read_is_refused_by_name(tmp_path):
    (tmp_path / "other.gguf").write_bytes(b"GGML" + bytes(40))
    with pytest.raises(ValueError, match="not a GGUF file"):
        gguf.File(tmp_path / "other.gguf")
    with pytest.raises(ValueError, match="version 2"):
        gguf.File(a_file(tmp_path / "old.gguf", {}, version=2))
    with pytest.raises(ValueError, match="Q2_K, which is not read here"):
        gguf.File(a_file(tmp_path / "two.gguf", {"two.weight": (10, (1, 256), bytes(84))}))
    with pytest.raises(ValueError, match="not whole blocks of 256"):
        gguf.File(a_file(tmp_path / "short.gguf", {"four.weight": (12, (1, 100), bytes(144))}))
    file = gguf.File(a_file(tmp_path / "rows.gguf", {"four.weight": (12, (2, 128), bytes(144))}))  # whole blocks, but a row is not
    with pytest.raises(ValueError, match="a row of 128 weights"):
        file.blocks("four.weight")


# --- a model whose weights are a GGUF file's, computed in whole numbers ----------------------------------------

import json  # noqa: E402

import integer_model  # noqa: E402
import integer_spec  # noqa: E402
from test_integer_forward import LONG, SHORT, random_weights, tokens  # noqa: E402

from fjotur.engines.whole import shifts  # noqa: E402


def some_blocks(rng, kind, rows, blocks):
    """Weights in runs as a file would keep them, of any numbers the kind can hold: a row's super-blocks with scales of very different sizes."""
    count = rows * blocks
    small = rng.integers(0, 256, (count, kind.size)).astype(np.uint8)
    d = rng.integers(1, 2048, count) * 2.0 ** rng.integers(-14, -8, count)
    less = rng.integers(1, 2048, count) * 2.0 ** rng.integers(-14, -8, count) if kind.offsets else None
    scale = (rng.integers(0, 64, (count, kind.runs)) if kind.offsets else rng.integers(-128, 128, (count, kind.runs))) if kind.scaled else None
    offset = rng.integers(0, 64, (count, kind.runs)) if kind.offsets else None
    return gguf.Blocks(kind, (rows, blocks * kind.columns), small, d, less, scale, offset)


def summed_a_run_at_a_time(kind, arrays, values, steps):
    """A row's sums as an engine takes them, in the widths it takes them in: a run's small numbers against the
    run's values and times the run's scale in 32 bits; times the step, and a super-block's runs added up, in 64;
    then the super-block's scale. The offsets take the step times the sum of the run's values."""
    rows = arrays["small"].shape[0]
    q = kind.small(arrays["small"].reshape(-1, kind.size)).reshape(rows, -1, kind.runs, kind.run)
    blocks = q.shape[1]
    n = values.reshape(len(values), blocks, kind.runs, kind.run)
    by = np.repeat(steps, runs.VALUES_RUN // kind.run, axis=1).reshape(len(values), blocks, kind.runs)
    part = np.einsum("obrc,pbrc->pobr", q, n)
    if kind.scaled:
        part = part * arrays["run.scale"].astype(np.int64).reshape(rows, blocks, kind.runs)
    assert int(np.abs(part).max()) < 2**31, "a run's sum times its scale is to fit 32 bits"
    total = arrays["block.scale"].astype(np.int64)[None] * (part * by[:, None]).sum(-1)
    if kind.offsets:
        taken = arrays["run.less"].astype(np.int64).reshape(rows, blocks, kind.runs)[None] * (by * n.sum(-1))[:, None]
        assert int(np.abs(taken.sum(-1)).max()) < 2**31, "a super-block's offsets against the values' sums are to fit 32 bits"
        total = total - arrays["block.less"].astype(np.int64)[None] * taken.sum(-1)
    return total.sum(-1)


@pytest.mark.parametrize("kind", runs.KINDS, ids=[kind.name.split(":")[0] for kind in runs.KINDS])
def test_weights_kept_in_runs_are_whole_numbers_on_a_grid_a_row(kind):
    """The super-blocks' scales become whole numbers on the row's grid, the finest on which every run's scale
    times the most a small number can be, and its offset, stay within 23 bits; the weights multiplied out are the
    file's (times the constant asked for) to that grid; and summed a run at a time, in the widths an engine
    uses, they give exactly what the weights multiplied out give."""
    rng = np.random.default_rng(7)
    rows, per_row = 6, 3
    blocks = some_blocks(rng, kind, rows, per_row)
    for by in (1.0, 0.7071067811865476):
        arrays = runs.arrays_of(kind, blocks.small, blocks.d, blocks.less, blocks.scale, blocks.offset, rows, by)
        assert int(arrays["runs"][0]) == runs.KINDS.index(kind) and set(arrays) == {"runs", "small", "block.scale", "f"} | ({"run.scale"} if kind.scaled else set()) | ({"run.less", "block.less"} if kind.offsets else set())
        assert arrays["small"].dtype == np.uint8 and arrays["small"].shape == (rows, per_row * kind.size) and arrays["block.scale"].dtype == np.int32
        D = arrays["block.scale"].astype(np.int64)
        Dm = arrays["block.less"].astype(np.int64) if kind.offsets else np.zeros_like(D)
        scale = np.abs(blocks.scale).reshape(rows, per_row, -1) if kind.scaled else np.ones((rows, per_row, 1), dtype=np.int64)
        offset = blocks.offset.reshape(rows, per_row, -1) if kind.offsets else np.zeros((rows, per_row, 1), dtype=np.int64)

        def reach(of_scales, of_offsets):
            return (np.abs(of_scales)[:, :, None] * scale * kind.most + np.abs(of_offsets)[:, :, None] * offset).max(axis=(1, 2))

        assert (reach(D, Dm) <= runs.WIDE).all(), "what an engine adds up is to stay within the limit"
        finer = [np.floor(part.reshape(rows, per_row) * by * 2.0 ** (arrays["f"] + 1)[:, None] + 0.5) for part in (blocks.d, blocks.less if kind.offsets else np.zeros(rows * per_row))]
        assert (reach(*finer) > runs.WIDE).all(), "a row's grid is to be the finest that does"
        whole = runs.weights_of({f"m.{what}": value for what, value in arrays.items()}, "m")
        assert whole.shape == blocks.shape and int(np.abs(whole).max()) <= runs.WIDE and int(np.abs(whole).max(1).min()) > 2**19
        want = blocks.plain() * by
        assert float(np.abs(whole / 2.0 ** arrays["f"][:, None] - want).max()) < 2e-3 * float(np.abs(want).max())  # (a super-block of small scale keeps few bits of it)
        steps = rng.integers(1, 260, (9, blocks.shape[1] // 32))
        values = rng.integers(-127, 128, (9, blocks.shape[1]))
        assert np.array_equal(summed_a_run_at_a_time(kind, arrays, values, steps), (values * np.repeat(steps, 32, axis=1)) @ whole.T)


@pytest.mark.parametrize("kind", runs.KINDS, ids=[kind.name.split(":")[0] for kind in runs.KINDS])
def test_weights_kept_in_runs_at_the_most_every_number_can_be(kind):
    """Blocks no file's quantiser would make: every scale, small number and offset the largest its array can hold
    (more than a GGUF file's 6 bits of scale or offset), either sign, against values at their largest. The widths
    an engine sums in still hold (``summed_a_run_at_a_time`` says which), and the sums are those of the weights
    multiplied out."""
    rows, per_row = 2, 2
    count = rows * per_row
    for sign in (1.0, -1.0):
        # every small number the largest there is (all its bits set; in the kind of a byte each, 127), and in the kinds that go below nothing the least
        for byte in {0: (255,), 1: (255,), 2: (255, 0), 3: (127, 128), 4: (255, 0), 5: (255, 0)}[runs.KINDS.index(kind)]:
            small = np.full((count, kind.size), byte, dtype=np.uint8)
            scale = np.full((count, kind.runs), -128 if byte != 127 else 127, dtype=np.int64) if kind.scaled else None
            offset = np.full((count, kind.runs), 255, dtype=np.int64) if kind.offsets else None
            arrays = runs.arrays_of(kind, small, np.full(count, sign), np.full(count, -sign) if kind.offsets else None, scale, offset, rows)
            whole = runs.weights_of({f"m.{what}": value for what, value in arrays.items()}, "m")
            assert kind.small(small).dtype == np.int8 and int(np.abs(kind.small(small).astype(np.int64)).min()) >= kind.most - 1 and int(np.abs(whole).max()) > 2**20
            for value in (127, -127):
                values, steps = np.full((3, per_row * kind.columns), value), np.full((3, per_row * kind.columns // 32), 259)
                assert np.array_equal(summed_a_run_at_a_time(kind, arrays, values, steps), (values * 259) @ whole.T)


def test_columns_change_places_only_a_whole_super_block_at_a_time():
    """A matrix kept in runs can have its columns in another order only where whole super-blocks change places:
    each keeps its small numbers and its scales. Some of its columns can be taken the same way, as whole
    super-blocks (one matrix that is two beside one another gives each). Any other order would leave columns
    with a scale that is not theirs, and is refused."""
    rng = np.random.default_rng(13)
    for kind in runs.KINDS:
        blocks = some_blocks(rng, kind, 3, 4)
        wide = kind.columns
        order = np.array([2, 0, 3, 1])
        columns = (order[:, None] * wide + np.arange(wide)).reshape(-1)
        moved = blocks.columns(columns)
        assert moved.kind is kind and moved.shape == blocks.shape and np.array_equal(moved.plain(), blocks.plain()[:, columns]) and not np.array_equal(moved.plain(), blocks.plain())
        for some in (columns[:-wide], columns[wide:3 * wide], np.arange(2 * wide, 4 * wide)):
            taken = blocks.columns(some)
            assert taken.kind is kind and taken.shape == (3, len(some)) and np.array_equal(taken.plain(), blocks.plain()[:, some])
        for wrong in (np.roll(np.arange(4 * wide), 1), np.arange(4 * wide)[::-1], columns[:-1], (order[:, None] * wide + np.arange(wide)[::-1]).reshape(-1),
                      np.roll(np.arange(4 * wide), wide // 2), np.arange(wide // 2, wide // 2 + wide)):
            with pytest.raises(ValueError, match="not whole super-blocks"):
                blocks.columns(wrong)


def test_a_scale_nothing_uses_is_nothing_and_one_that_is_not_a_number_is_refused():
    """A super-block whose runs' scales are all nothing has a scale that no weight depends on, and likewise a
    scale for offsets that are all nothing: a file can hold any number there, so it is written as nothing and
    does not set the row's grid. A scale that is not a finite number is refused."""
    kind = runs.KINDS[0]
    rng = np.random.default_rng(3)
    small = rng.integers(0, 256, (4, kind.size)).astype(np.uint8)
    d, less = np.array([0.5, 60000.0, 0.25, 0.5]), np.array([0.125, 0.25, 50000.0, 0.125])
    scale, offset = rng.integers(1, 64, (4, 8)), rng.integers(1, 64, (4, 8))
    scale[1], offset[2] = 0, 0  # the second super-block's scale and the third's scale for offsets are used by nothing
    arrays = runs.arrays_of(kind, small, d, less, scale, offset, 2)
    assert arrays["block.scale"][0, 1] == 0 and arrays["block.less"][1, 0] == 0 and (arrays["block.scale"].reshape(-1)[[0, 2, 3]] != 0).all()
    assert int(arrays["f"].min()) > 5, "a number nothing uses does not make a row's grid coarse"
    plain = gguf.Blocks(kind, (2, 512), small, np.array([0.5, 0.0, 0.25, 0.5]), np.array([0.125, 0.25, 0.0, 0.125]), scale, offset).plain()
    whole = runs.weights_of({f"m.{what}": value for what, value in arrays.items()}, "m")
    assert float(np.abs(whole / 2.0 ** arrays["f"][:, None] - plain).max()) < 1e-3 * float(np.abs(plain).max())
    nothing = runs.arrays_of(kind, small, np.zeros(4), np.zeros(4), scale, offset, 2)
    assert not nothing["block.scale"].any() and not nothing["block.less"].any()
    for bad in (np.inf, -np.inf, np.nan):
        with pytest.raises(ValueError, match="not a finite number"):
            runs.arrays_of(kind, small, np.array([0.5, bad, 0.25, 0.5]), less, np.maximum(scale, 1), offset, 2)
        with pytest.raises(ValueError, match="not a finite number"):
            runs.arrays_of(kind, small, d, np.array([0.5, 0.5, bad, 0.5]), scale, np.maximum(offset, 1), 2)


@pytest.mark.parametrize("own_scores", [False, True], ids=["scores against the token table", "scores against a table of their own"])
def test_a_model_whose_weights_are_a_gguf_files_is_computed_in_whole_numbers(tmp_path, own_scores):
    """A GGUF file of a model stands in for the model's own files: read in floating point it is the original to
    what 8 bits a weight lose; made into whole numbers its matrices are kept as the file's runs (the small numbers
    still packed, the scales as whole numbers on a grid a row), the sums are exact, and the scores are the file's
    own. Such weights are summed against values in runs of 32 columns that are not mixed: anything else is refused."""
    random_weights(tmp_path, own_scores=own_scores)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of(tmp_path, tmp_path / "model.gguf")), said)
    assert ("lm_head.weight" in source.shapes) == own_scores and source.said["tie_word_embeddings"] == (not own_scores)
    # the original's words of it inside a part that reads text, or only at the top (Qwen3.5-9B): the file's own table decides, and both places say so
    for nested in ({"text_config": {key: value for key, value in said.items() if key != "tie_word_embeddings"}, "tie_word_embeddings": said["tie_word_embeddings"]},
                   {"text_config": {**said, "tie_word_embeddings": True}}):
        told = gguf.AsItsOriginal(gguf.File(tmp_path / "model.gguf"), nested).said
        assert told["tie_word_embeddings"] == told["text_config"]["tie_word_embeddings"] == (not own_scores)
        assert integer_model.Model(gguf.AsItsOriginal(gguf.File(tmp_path / "model.gguf"), nested)).head_name == ("lm_head.weight" if own_scores else "embed_tokens.weight")
    assert source.blocks("layers.0.self_attn.q_proj.weight").run == 32 and source.blocks("norm.weight") is None and source.blocks("layers.0.self_attn.q_proj.bias") is None
    plain = integer_model.How("as the library computes it")
    original, theirs = integer_model.Model(tmp_path), integer_model.Model(source)
    with torch.no_grad():
        want, got = (model.forward(SHORT, plain, at=list(range(len(SHORT)))) for model in (original, theirs))
        assert float(want.std()) > 0.05 and float((got - want).abs().max()) < 0.15 * float(want.std()) and not torch.equal(got, want)
        torch.manual_seed(0)
        texts = [tokens(40, seed) for seed in range(10, 16)]
        arrays = integer_spec.whole_numbers(theirs, texts, run=32)[0]
        assert not any(key.endswith(".w") for key in arrays) and all(arrays[name + ".runs"].tolist() == [3] for name in ("embed", "0.q", "1.down")) and ("head.runs" in arrays) == own_scores
        assert arrays["0.q.small"].dtype == np.uint8 and arrays["0.q.small"].shape == (128, 128) and arrays["0.q.block.scale"].shape == (128, 4) and "0.q.run.scale" not in arrays
        assert int(np.abs(runs.weights_of(arrays, "0.q")).max()) > 2**21 and arrays["0.q.b"].shape == (128,)
        shifts.of(arrays)  # (its grids are a model's as any other's)
        with pytest.raises(ValueError, match="are not mixed"):
            integer_spec.whole_numbers(integer_model.Model(source), texts, run=32, mix=32)
        for said in ({"values.run": np.array([64])}, {"values.mix": np.array([32]), "mix.signs": np.ones(128, dtype=np.int8)}):
            with pytest.raises(ValueError, match="values in runs of 32 columns, not mixed"):
                integer_spec.Reference({**arrays, **said})
        reference = integer_spec.Reference(arrays)
        reference.checking = True
        whole = reference.forward(LONG, at=list(range(len(LONG)))).double() / 2.0**integer_spec.LOGIT
        assert reference.checked
        float_scores = theirs.forward(LONG, plain, at=list(range(len(LONG))))
        # against the same model made into whole numbers from its own files, 8 bits a weight a row: the file's runs are no worse
        eight = integer_spec.Reference(integer_spec.whole_numbers(integer_model.Model(tmp_path), texts, run=32)[0]).forward(LONG, at=list(range(len(LONG)))).double() / 2.0**integer_spec.LOGIT
    gap = float((whole - float_scores).abs().median())
    assert gap < 0.05 * float(float_scores.std()) and gap < 1.5 * float((eight - float_scores).abs().median())
    assert float((whole.argmax(-1) == float_scores.argmax(-1)).double().mean()) > 0.9


def test_layers_a_file_has_for_guessing_at_tokens_to_come_are_left_out(tmp_path):
    """A file may hold one more block after the model's layers, with tensors named as a layer's and some no layer
    has, and say that its last block is for guessing at tokens to come: the model read is the model without it,
    and what was left out is said by name. A block past the layers that the file does not say that of is refused,
    and so is a file whose own layers are not as many as the original says."""
    from test_integer_forward import a_model_with_layers_of_two_kinds

    a_model_with_layers_of_two_kinds(tmp_path, value_heads=2)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    layers = said.get("text_config", said)["num_hidden_layers"]
    plain = gguf.AsItsOriginal(gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "model.gguf")), said)
    more = gguf.AsItsOriginal(gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "more.gguf", beyond=True)), said)
    assert plain.beyond == [] and more.shapes == plain.shapes and more.names == plain.names and more.taken.keys() == plain.taken.keys()
    assert f"blk.{layers}.nextn.eh_proj.weight" in more.beyond and len(more.beyond) > 5 and all(name.startswith(f"blk.{layers}.") for name in more.beyond)
    name = "layers.0.linear_attn.out_proj.weight"
    assert torch.equal(more.read(name), plain.read(name))
    with pytest.raises(ValueError, match="nextn.eh_proj.weight is not a tensor of a model this knows"):
        gguf.AsItsOriginal(gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "unsaid.gguf", beyond="unsaid")), said)
    fewer = {**said, **({"text_config": {**said["text_config"], "num_hidden_layers": layers - 1}} if "text_config" in said else {"num_hidden_layers": layers - 1})}
    with pytest.raises(ValueError, match=f"leave {layers} layers where the original says {layers - 1}"):
        gguf.AsItsOriginal(gguf.File(tmp_path / "more.gguf"), fewer)


def test_a_model_with_layers_of_two_kinds_is_read_from_a_gguf_file(tmp_path):
    """A GGUF file of a model with layers of two kinds, named and changed as llama.cpp has it, stands in for the
    model's own files: the gains, a head's fading and the weights over positions come back as the original has
    them, the scores are the original's to what 8 bits a weight lose, and the model is computed in whole numbers.
    A file of a model whose heads of values outnumber its heads of keys is refused: they lie in another order."""
    from test_integer_forward import a_model_with_layers_of_two_kinds

    a_model_with_layers_of_two_kinds(tmp_path, value_heads=2)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    file = gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "model.gguf"))
    source = gguf.AsItsOriginal(file, said)
    plain = integer_model.How("as the library computes it")
    original, theirs = integer_model.Model(tmp_path), integer_model.Model(source)
    for name in ("layers.0.linear_attn.A_log", "layers.0.linear_attn.dt_bias", "layers.0.linear_attn.conv1d.weight", "layers.0.linear_attn.norm.weight", "layers.3.self_attn.q_norm.weight",
                 "layers.1.input_layernorm.weight", "norm.weight"):
        assert theirs.raw[name].shape == original.raw[name].shape and float((theirs.raw[name] - original.raw[name]).abs().max()) < 1e-6, name
    assert source.blocks("layers.0.linear_attn.in_proj_qkv.weight").run == 32 and source.blocks("layers.0.linear_attn.conv1d.weight") is None
    for name in ("layers.0.linear_attn.in_proj_qkv.weight", "layers.1.linear_attn.in_proj_z.weight", "layers.2.linear_attn.in_proj_a.weight", "layers.4.linear_attn.in_proj_b.weight",
                 "layers.3.self_attn.q_proj.weight", "layers.3.self_attn.o_proj.weight", "layers.5.mlp.down_proj.weight", "embed_tokens.weight"):  # each matrix, to what 8 bits lose
        assert 0 < float((theirs.raw[name] - original.raw[name]).norm() / original.raw[name].norm()) < 0.02, name
    with torch.no_grad():
        want, got = (model.forward(SHORT, plain, at=list(range(len(SHORT)))) for model in (original, theirs))
        # (the layers that keep a matrix divide what they read by something small: what 8 bits lose shows more here than in a model of attention)
        assert float(want.std()) > 0.05 and float((got - want).abs().median()) < 0.1 * float(want.std())
        assert float(torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1]) > 0.98
        torch.manual_seed(0)
        arrays = integer_spec.whole_numbers(theirs, [tokens(60, seed) for seed in range(10, 16)], run=32)[0]
        assert arrays["kinds"].tolist() == [2, 2, 2, 1] * 2
        # every matrix of both kinds of layer is kept as the file's runs; those that are some rows of one matrix of the file, as those rows' runs
        in_runs = {key[:-len(".runs")] for key in arrays if key.endswith(".runs")}
        assert {"0.q", "0.k", "0.v", "0.z", "0.write", "0.fade", "3.q", "3.let", "3.k", "3.v", "3.o", "0.gate", "0.up", "0.down", "embed"} <= in_runs
        # (8 bits a weight a row are left: each column's weights over positions, and the one matrix whose rows are not whole runs, which the file keeps in floating point)
        assert sorted(key for key in arrays if key.endswith(".w")) == sorted(f"{layer}.{what}.w" for layer in range(8) if layer % 4 != 3 for what in ("taps", "o"))
        entering, asked = source.blocks("layers.0.linear_attn.in_proj_qkv.weight"), source.blocks("layers.3.self_attn.q_proj.weight")
        for name, theirs_rows in (("0.q", entering.plain()[:32]), ("0.k", entering.plain()[32:64]), ("0.v", entering.plain()[64:]),
                                  ("3.q", asked.plain().reshape(4, 2, 32, -1)[:, 0].reshape(128, -1)), ("3.let", asked.plain().reshape(4, 2, 32, -1)[:, 1].reshape(128, -1))):
            whole = runs.weights_of(arrays, name) / 2.0 ** arrays[name + ".f"][:, None]
            assert whole.shape == theirs_rows.shape and float(np.abs(whole - theirs_rows).max()) < 1e-3 * float(np.abs(theirs_rows).max()), name
        whole = integer_spec.Reference(arrays).forward(LONG[:80], at=list(range(80))).double() / 2.0**integer_spec.LOGIT
        float_scores = theirs.forward(LONG[:80], plain, at=list(range(80)))
    # (a model this small scores its tokens nearly alike: the whole numbers are judged by how far the scores are, not by which token is best)
    gaps = (whole - float_scores).abs() / float(float_scores.std())
    assert float(gaps.median()) < 0.3 and float(torch.corrcoef(torch.stack([whole.flatten(), float_scores.flatten()]))[0, 1]) > 0.9


@pytest.mark.parametrize("two_in_one", [False, True], ids=["each matrix by itself", "matrices kept two in one"])
def test_heads_of_values_kept_in_the_files_order_are_read_in_the_originals(tmp_path, two_in_one):
    """Where several heads of values share a head of keys, such a file keeps the heads of values in another order
    than the original, and may keep two of a layer's matrices as one. Read here, every tensor comes back as the
    original has it (to what 8 bits lose), the scores are the original's, and the model made of the file's runs
    is the one made of the original's order: the matrix that takes what was read has its columns, a head's four
    runs at a time, in the original's order too."""
    from test_integer_forward import a_model_with_layers_of_two_kinds

    a_model_with_layers_of_two_kinds(tmp_path, value_heads=6, value_wide=32)  # three heads of values to a head of keys
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    file = gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "model.gguf", two_in_one=two_in_one))
    assert ("blk.0.attn_qkv_gate.weight" in file.tensors) == two_in_one and ("blk.0.ssm_beta.weight" in file.tensors) != two_in_one
    source = gguf.AsItsOriginal(file, said)
    plain = integer_model.How("as the library computes it")
    original, theirs = integer_model.Model(tmp_path), integer_model.Model(source)
    assert theirs.shapes == original.shapes
    for name in ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_a.weight", "in_proj_b.weight", "out_proj.weight", "A_log", "dt_bias", "conv1d.weight", "norm.weight"):
        for layer in (0, 5):
            mine, want = theirs.raw[f"layers.{layer}.linear_attn.{name}"], original.raw[f"layers.{layer}.linear_attn.{name}"]
            assert mine.shape == want.shape and float((mine - want).norm() / want.norm()) < 0.02, (name, layer)
    # (as they lie in the file, the tensors by head of values are not the original's: the order is what brings them back)
    lying = torch.from_numpy(file.plain("blk.0.ssm_out.weight"))
    assert float((lying - original.raw["layers.0.linear_attn.out_proj.weight"]).norm() / lying.norm()) > 0.5
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
        blocks = source.blocks(f"layers.0.linear_attn.{name}.weight")
        assert blocks is not None and np.array_equal(blocks.plain(), theirs.raw[f"layers.0.linear_attn.{name}.weight"].numpy()), name
    with torch.no_grad():
        want, got = (model.forward(SHORT, plain, at=list(range(len(SHORT)))) for model in (original, theirs))
        assert float(want.std()) > 0.05 and float((got - want).abs().median()) < 0.1 * float(want.std())
        assert float(torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1]) > 0.98
        torch.manual_seed(0)
        arrays = integer_spec.whole_numbers(theirs, [tokens(60, seed) for seed in range(10, 16)], run=32)[0]
        assert {"0.q.runs", "0.z.runs", "0.write.runs", "0.fade.runs", "0.o.runs"} <= set(arrays) and arrays["kept"].tolist() == [2, 6, 16, 32]
        whole = integer_spec.Reference(arrays).forward(LONG[:80], at=list(range(80))).double() / 2.0**integer_spec.LOGIT
        float_scores = theirs.forward(LONG[:80], plain, at=list(range(80)))
    gaps = (whole - float_scores).abs() / float(float_scores.std())
    assert float(gaps.median()) < 0.3 and float(torch.corrcoef(torch.stack([whole.flatten(), float_scores.flatten()]))[0, 1]) > 0.9


def test_a_matrix_whose_columns_cannot_be_put_back_is_given_its_heads_in_the_files_order(tmp_path):
    """The matrix that takes what was read can be left as the file has it, its heads' columns a key apart, if the
    heads are given to it in that order: the model is the same one. Where the file keeps it in runs that are each
    a super-block both can be done, and are set against each other: the floating-point scores are the same, the
    whole-number model is the other's with that matrix's blocks in another order and the order said after the
    matrices' sizes, and the reference's scores are the same to the bit; they are not if the order is left unsaid,
    and an order no program knows yet is refused. A file that keeps the matrix in super-blocks holding several
    heads' columns can only be read the second way, and is."""
    from test_integer_forward import a_model_with_layers_of_two_kinds

    a_model_with_layers_of_two_kinds(tmp_path, value_heads=6, value_wide=32)  # three heads of values to a head of keys: the order is not its own undoing
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    file = gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "model.gguf"))
    back, lying = gguf.AsItsOriginal(file, said), gguf.AsItsOriginal(file, said, heads_put_back=False)
    assert (back.heads_out, lying.heads_out) == (0, 1)
    assert np.array_equal(lying.blocks("layers.0.linear_attn.out_proj.weight").plain(), file.plain("blk.0.ssm_out.weight"))
    assert not np.array_equal(back.blocks("layers.0.linear_attn.out_proj.weight").plain(), file.plain("blk.0.ssm_out.weight"))
    at = integer_model.heads_at(1, 2, 6).numpy()
    assert at.tolist() == [0, 3, 1, 4, 2, 5]  # at each place of the file's, the original's head: the first of each key's, then the second of each
    plain, text = integer_model.How("as the library computes it"), LONG[:80]
    models = [integer_model.Model(source) for source in (back, lying)]
    with torch.no_grad():
        one, other = (model.forward(SHORT, plain, at=list(range(len(SHORT)))) for model in models)
        assert float(one.std()) > 0.05 and float((one - other).abs().max()) < 1e-9 * float(one.std())
        made = []
        for model in models:
            torch.manual_seed(0)
            made.append(integer_spec.whole_numbers(model, [tokens(60, seed) for seed in range(10, 16)], run=32)[0])
        put_back, as_they_lie = made
        assert put_back["kept"].tolist() == [2, 6, 16, 32] and as_they_lie["kept"].tolist() == [2, 6, 16, 32, 1]
        by_hand = {**put_back, "kept": as_they_lie["kept"]}
        for layer in np.flatnonzero(put_back["kinds"] == 2):
            for part in runs.parts_of(runs.KINDS[int(put_back[f"{layer}.o.runs"][0])]):  # a head's columns are one run, which is a super-block
                value = put_back[f"{layer}.o.{part}"]
                by_hand[f"{layer}.o.{part}"] = value.reshape(len(value), 6, -1)[:, at].reshape(value.shape)
            assert not np.array_equal(by_hand[f"{layer}.o.small"], put_back[f"{layer}.o.small"])
        assert set(as_they_lie) == set(by_hand) and [key for key in by_hand if not np.array_equal(as_they_lie[key], by_hand[key])] == []
        want = integer_spec.Reference(put_back).forward(text, at=list(range(len(text))))
        assert torch.equal(integer_spec.Reference(as_they_lie).forward(text, at=list(range(len(text)))), want)
        assert not torch.equal(integer_spec.Reference({**as_they_lie, "kept": put_back["kept"]}).forward(text, at=list(range(len(text)))), want)
        with pytest.raises(ValueError, match="written by a later"):
            integer_spec.Reference({**as_they_lie, "kept": np.array([2, 6, 16, 32, 2])})
    # one layer's matrix in super-blocks of 256 columns (a head of 32 columns is not whole super-blocks), the others' in
    # runs that could be put back: one order for the model, so every layer's is left as it lies
    a_model_with_layers_of_two_kinds(tmp_path, value_heads=16, value_wide=32, kinds=["linear_attention"] * 3 + ["full_attention"])
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    wide = gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "wide.gguf", kinds={"layers.1.linear_attn.out_proj.weight": "Q4_K"}))
    source = gguf.AsItsOriginal(wide, said)
    assert source.heads_out == 1 and [wide.tensors[f"blk.{layer}.ssm_out.weight"][0] for layer in range(3)] == ["Q8_0", "Q4_K", "Q8_0"]
    for layer in range(3):
        assert np.array_equal(source.blocks(f"layers.{layer}.linear_attn.out_proj.weight").plain(), wide.plain(f"blk.{layer}.ssm_out.weight")), layer
    original, theirs = integer_model.Model(tmp_path), integer_model.Model(source)
    with torch.no_grad():
        want, got = (model.forward(SHORT, plain, at=list(range(len(SHORT)))) for model in (original, theirs))
        together = lambda a, b: float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])  # noqa: E731
        assert float(want.std()) > 0.05 and together(got, want) > 0.95  # (four bits a weight lose more than eight)
        theirs.heads_out = 0  # the heads given in the model's own order to columns that lie otherwise: another model
        assert together(theirs.forward(SHORT, plain, at=list(range(len(SHORT)))), want) < 0.8
        theirs.heads_out = 1
        torch.manual_seed(0)
        arrays = integer_spec.whole_numbers(theirs, [tokens(60, seed) for seed in range(10, 16)], run=32)[0]
        assert arrays["kept"].tolist() == [2, 16, 16, 32, 1] and [int(arrays[f"{layer}.o.runs"][0]) for layer in range(3)] == [3, 0, 3]
        whole = integer_spec.Reference(arrays).forward(text, at=list(range(len(text)))).double() / 2.0**integer_spec.LOGIT
        float_scores = theirs.forward(text, plain, at=list(range(len(text))))
    assert together(whole, float_scores) > 0.9


@pytest.mark.parametrize("as_given_out", [True, False], ids=["the original's experts in two arrays", "the original's experts each named"])
def test_a_mixture_of_experts_with_layers_of_two_kinds_is_read_from_a_gguf_file(tmp_path, as_given_out):
    """A GGUF file of such a model keeps all the experts' gates as one tensor, their ups as another and their downs
    as a third, with the router, the expert every position goes through and the row it is counted by beside them.
    Read here it is the original, an expert at a time, however the original's own files name the experts; and made
    into whole numbers every expert's matrices are kept as the file's runs (an expert's rows of the tensor)."""
    from test_integer_forward import a_model_with_layers_of_two_kinds

    a_model_with_layers_of_two_kinds(tmp_path, experts=6, as_given_out=as_given_out, value_heads=4, value_wide=32, inner=(32, 64))
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    file = gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "model.gguf"))
    assert file.said["general.architecture"] == "qwen35moe" and file.tensors["blk.0.ffn_gate_exps.weight"][:2] == ("Q8_0", (6, 32, 64)) and file.tensors["blk.0.ffn_down_exps.weight"][:2] == ("Q8_0", (6, 64, 32))
    assert file.tensors["blk.0.ffn_gate_inp.weight"][:2] == ("F32", (6, 64)) and file.tensors["blk.0.ffn_gate_inp_shexp.weight"][:2] == ("F32", (64,))
    source = gguf.AsItsOriginal(file, said)
    assert all(tuple(source.read(name).shape) == tuple(shape) for name, shape in source.shapes.items()), "a tensor is read in another shape than is said of it"
    plain = integer_model.How("as the library computes it")
    original, theirs = integer_model.Model(tmp_path), integer_model.Model(source)
    assert type(theirs.feed.where).__name__ == "PerExpert" and (theirs.feed.experts, theirs.feed.chosen, theirs.feed.where.shared, theirs.feed.where.inner) == (6, 2, True, 32)
    assert type(theirs.feed.mixing) is type(original.feed.mixing)
    for layer in (0, 7):
        mine, want = theirs.feed.where, original.feed.where
        assert torch.equal(mine.router(theirs.raw, layer).float(), want.router(original.raw, layer).float())
        for expert in range(6):
            for short in ("gate", "up", "down"):
                a, b = getattr(mine, short)(theirs.raw, layer, expert), getattr(want, short)(original.raw, layer, expert)
                assert a.shape == b.shape and 0 < float((a - b).norm() / b.norm()) < 0.02, (layer, expert, short)
        for a, b in zip(mine.shared_expert(theirs.raw, layer), want.shared_expert(original.raw, layer)):
            assert a.shape == b.shape and float((a - b).norm() / b.norm()) < 0.02
        # (one expert's matrix is not another's: an expert taken from the wrong rows of the tensor would show)
        assert float((mine.gate(theirs.raw, layer, 1) - want.gate(original.raw, layer, 2)).norm() / want.gate(original.raw, layer, 2).norm()) > 0.5
    with torch.no_grad():
        want, got = (model.forward(SHORT, plain, at=list(range(len(SHORT)))) for model in (original, theirs))
        # (which experts a position goes through turns on small differences of the router's scores: where 8 bits a weight
        # change a choice the scores move by more than the bits lose, so they are judged by how they go together)
        assert float(want.std()) > 0.05 and float(torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1]) > 0.85
        torch.manual_seed(0)
        arrays = integer_spec.whole_numbers(theirs, [tokens(60, seed) for seed in range(10, 16)], run=32)[0]
        in_runs = {key[:-len(".runs")] for key in arrays if key.endswith(".runs")}
        assert {f"{layer}.e{expert}.{short}" for layer in (0, 7) for expert in range(6) for short in ("gate", "up", "down")} | {"0.shared.gate", "0.shared.up", "0.shared.down"} <= in_runs
        # (the router and the row the shared expert is counted by, which the file keeps in floating point: in runs of 32 columns of 8 bits a weight)
        assert {"0.route", "0.share"} <= in_runs and arrays["0.route.runs"].tolist() == [3] and arrays["0.share.small"].shape == (1, 64) and arrays["moe"].tolist() == [6, 2, 0, 1]
        entering = source.blocks("layers.0.mlp.experts.4.down_proj.weight")
        assert entering.shape == (64, 32) and np.array_equal(entering.plain(), file.plain("blk.0.ffn_down_exps.weight")[4])
        whole = integer_spec.Reference(arrays).forward(LONG[:80], at=list(range(80))).double() / 2.0**integer_spec.LOGIT
        float_scores = theirs.forward(LONG[:80], plain, at=list(range(80)))
    gaps = (whole - float_scores).abs() / float(float_scores.std())
    assert float(gaps.median()) < 0.3 and float(torch.corrcoef(torch.stack([whole.flatten(), float_scores.flatten()]))[0, 1]) > 0.9


def test_a_gemma_4_is_read_from_a_gguf_file(tmp_path):
    """A GGUF file of a Gemma 4 model, named as llama.cpp has it, stands in for the model's own files: every gain
    and every layer's own number comes back as the original has it (nothing is added to them in such a file), a
    layer that looks at everything has no matrix for its values in either, the file's own table of what the
    columns are turned by is no tensor of the model, and the scores are the original's to what 8 bits a weight
    lose. A tensor of a name such a model has not is refused."""
    from gguf_files import a_gguf_of_a_gemma
    from test_gemma4 import a_gemma4
    from test_gemma4_whole import asking_softly, tokens as of_a_gemma

    a_gemma4(tmp_path, inner=64, change=asking_softly())  # (as it starts, a position's attention is all on one other: what 8 bits lose would move it)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    file = gguf.File(a_gguf_of_a_gemma(tmp_path, tmp_path / "model.gguf"))
    assert "rope_freqs.weight" in file.tensors and "blk.2.attn_v.weight" not in file.tensors and "blk.0.attn_v.weight" in file.tensors
    source = gguf.AsItsOriginal(file, said)
    assert not any("rope" in name for name in source.names) and "layers.2.self_attn.v_proj.weight" not in source.names
    from safetensors.torch import load_file

    held = {key.removeprefix("model."): value for key, value in load_file(tmp_path / "model.safetensors").items()}
    assert set(source.names) == set(held)
    for name, value in held.items():
        got = source.read(name)
        assert tuple(got.shape) == tuple(value.shape), name
        if value.ndim == 2:  # each matrix, to what 8 bits lose
            assert 0 < float((got - value).norm() / value.norm()) < 0.02, name
        else:  # a gain or a layer's own number: as it is
            assert float((got - value).abs().max()) < 1e-6, name
    plain = integer_model.How("as the library computes it")
    with torch.no_grad():
        read = of_a_gemma(40, 3)
        want, got = (model.forward(read, plain, at=list(range(len(read)))) for model in (integer_model.Model(tmp_path), integer_model.Model(source)))
    assert float(want.std()) > 0.05 and float((got - want).abs().median()) < 0.1 * float(want.std())
    assert float(torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1]) > 0.98
    stray = a_file(tmp_path / "stray.gguf", {"blk.0.ssm_out.weight": (0, (2, 2), np.ones((2, 2), dtype="<f4").tobytes())}, said=[("general.architecture", 8, text(gguf.GEMMA))])
    with pytest.raises(ValueError, match="blk.0.ssm_out.weight is not a tensor of a model this knows the names of"):
        gguf.AsItsOriginal(gguf.File(stray), said)


def test_a_muse_glimmer_is_read_from_a_gguf_file(tmp_path):
    """A GGUF file of a Muse Glimmer, named as llama.cpp has it, stands in for the model's own files: a layer's gains
    come back without the one such a file adds, the last one as it is, the constants it writes out are no tensors of
    the model, the matrices are given as the runs the file has, and the scores are the original's to what 8 bits lose."""
    from gguf_files import a_gguf_of_a_muse
    from safetensors.torch import load_file
    from test_muse import a_muse, some_tokens

    a_muse(tmp_path, inner=64, factor=1.2, cap=20.0)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    file = gguf.File(a_gguf_of_a_muse(tmp_path, tmp_path / "model.gguf"))
    source = gguf.AsItsOriginal(file, said)
    held = {key.removeprefix("model.language_model."): value for key, value in load_file(tmp_path / "model.safetensors").items()
            if "language_model." in key or key == "lm_head.weight"}
    assert set(source.names) == set(held) and "blk.0.attn_q_norm.weight" in file.tensors
    for name, value in held.items():
        got = source.read(name)
        assert tuple(got.shape) == tuple(value.shape) and (source.blocks(name) is None) == (value.ndim == 1), name
        if value.ndim == 2:
            assert 0 < float((got - value).norm() / value.norm()) < 0.02, name
        else:
            assert float((got - value).abs().max()) < 1e-6, name
    plain, read = integer_model.How("as the library computes it"), some_tokens(40)
    with torch.no_grad():
        theirs, ours = integer_model.Model(tmp_path), integer_model.Model(source)
        want, got = (model.forward(read, plain, at=list(range(len(read)))) for model in (theirs, ours))
    assert float(want.std()) > 0.05 and float((got - want).abs().median()) < 0.1 * float(want.std())
    assert float(torch.corrcoef(torch.stack([got.flatten(), want.flatten()]))[0, 1]) > 0.98


@pytest.mark.parametrize("name, by", [("blk.3.attn_q_norm.weight", 1.2), ("blk.5.attn_k_norm.weight", 1.0)])
def test_a_muse_glimmers_file_whose_constants_were_changed_is_refused(tmp_path, name, by):
    """One column of one layer is enough: the original has no tensor that could say it, and left out it would be lost."""
    from gguf_files import a_gguf_of_a_muse
    from test_muse import HEAD, a_muse

    a_muse(tmp_path, inner=64, factor=1.2)
    said, off = json.loads((tmp_path / "config.json").read_text(encoding="utf-8")), torch.full((HEAD,), by)
    off[2] += 0.01
    with pytest.raises(ValueError, match=f"{name} is not {by:g} in every column"):
        gguf.AsItsOriginal(gguf.File(a_gguf_of_a_muse(tmp_path, tmp_path / "changed.gguf", changed={name: off})), said)
    stray = a_gguf_of_a_muse(tmp_path, tmp_path / "stray.gguf", changed={"blk.0.layer_output_scale.weight": torch.ones(1)})
    with pytest.raises(ValueError, match="blk.0.layer_output_scale.weight is not a tensor of a model this knows the names of"):
        gguf.AsItsOriginal(gguf.File(stray), said)


def test_a_muse_glimmers_file_is_made_whole_numbers(tmp_path):
    """Every matrix goes into the whole-number file in runs, and what comes out is the original's."""
    integer_spec = pytest.importorskip("integer_spec")
    from gguf_files import a_gguf_of_a_muse
    from test_muse import a_muse, some_tokens

    a_muse(tmp_path, layers=4, inner=64, factor=1.2, cap=20.0)
    file = gguf.File(a_gguf_of_a_muse(tmp_path, tmp_path / "model.gguf"))
    with torch.no_grad():
        model = integer_model.Model(gguf.AsItsOriginal(file, json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))))
        arrays = integer_spec.whole_numbers(model, [some_tokens(40, seed) for seed in range(10, 18)], run=32, mix=0, positions=64)[0]
        in_runs = {key.removesuffix(".runs") for key in arrays if key.endswith(".runs")}
        text = some_tokens(40, 30)
        whole = integer_spec.Reference(arrays).forward(text, at=list(range(40))).double() / 2.0**integer_spec.LOGIT
        theirs = torch.atanh(model.forward(text, integer_model.How("as the library computes it"), at=list(range(40))) / model.cap) * model.cap
    assert {f"{layer}.{short}" for layer in range(4) for short in ("q", "k", "v", "o", "let", "gate", "up", "down")} | {"embed", "head"} == in_runs
    assert float(torch.corrcoef(torch.stack([whole.flatten(), theirs.flatten()]))[0, 1]) > 0.98
