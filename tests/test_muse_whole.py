"""Muse Glimmer's text model as whole numbers (``integer_spec``): a small model written and read back, and what its
layers have that no earlier file's had (a value as its matrix gives it, a gate of the layer's own, layers that turn
nothing among layers that do), set against the float original step by step."""
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reference"))
import integer_model  # noqa: E402
import integer_spec  # noqa: E402
from test_muse import HEAD, VOCAB, a_muse  # noqa: E402

PLAIN = integer_model.How("as the library computes it")
F = torch.float64
SOFTLY = 1.2  # what a query is multiplied by in a small model whose attention stays soft (the model's own 3.87 is for heads sixteen times as wide)
AS_FAR = 43.8 / HEAD ** 0.5  # ... and in one whose scores reach as far as the model's own do: 3.87 times the root of a head of 128


def tokens(count, seed):
    return torch.randint(3, VOCAB - 2, (count,), generator=torch.Generator().manual_seed(seed)).tolist()


def as_whole_numbers(directory, **how):
    a_muse(directory, **how)
    torch.manual_seed(0)
    with torch.no_grad():
        model = integer_model.Model(directory)
        arrays = integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 18)], run=16, mix=0, positions=64)[0]
    return model, arrays


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """A small Muse Glimmer, its float original, and its whole-number file."""
    return as_whole_numbers(tmp_path_factory.mktemp("muse"), factor=SOFTLY, cap=20.0)


def test_a_muse_as_whole_numbers(written):
    """The file says the forms it is in and the kind its layers are, every sum the specification takes of it is
    exact, and the scores keep up with the float original's (the measure the other kinds of model are held to)."""
    model, arrays = written
    assert [int(arrays[key][0]) for key in ("resid.bits", "rows", "back")] == [32, 1, 1] and "inner" not in arrays and "down_in.f" in arrays
    assert arrays["kinds"].tolist() == [4] * 6 and "sigmoid" in arrays and "head.w" in arrays
    # a layer's own numbers: heads, a head's width, heads of keys, columns turned, which table of turnings, the window, a value from the key's sum
    assert arrays["layout"].tolist() == [[4, 8, 2, 8, 0, 5, 0], [4, 8, 2, 0, 0, 0, 0], [4, 8, 2, 8, 0, 5, 0], [4, 8, 2, 8, 0, 5, 0], [4, 8, 2, 8, 0, 5, 0], [4, 8, 2, 0, 0, 0, 0]]
    # one table of turnings, of the layers that turn (a layer that turns nothing has none, and no table of no columns is written for it)
    assert sorted(key for key in arrays if key.startswith(("cos", "sin"))) == ["cos", "sin"] and arrays["cos"].shape == (64, 4)
    for layer in range(6):
        assert arrays[f"{layer}.let.w"].shape == (4 * HEAD, model.width) and arrays[f"{layer}.v.w"].shape == (2 * HEAD, model.width)
        assert f"{layer}.v.floor" not in arrays and arrays[f"{layer}.q.gain"].shape == (HEAD,) and len(set(arrays[f"{layer}.q.gain"].tolist())) == 1
    assert "v_sum.f" not in arrays and arrays["v.f"].shape == (6,)
    reference = integer_spec.Reference(arrays)
    reference.checking, reference.cut = True, {}
    same = []
    with torch.no_grad():
        for seed in range(30, 40):
            text = tokens(40, seed)
            whole = reference.forward(text, at=list(range(len(text))))
            theirs = torch.atanh(model.forward(text, PLAIN, at=list(range(len(text)))) / model.cap) * model.cap  # (the scores before the model bends them: what a file's scores are)
            same.append((whole.argmax(-1) == theirs.argmax(-1)).double())
            assert float((whole.double() / 4096 - theirs).abs().mean()) < 0.2
    assert float(torch.cat(same).mean()) > 0.85
    assert reference.checked > 350  # every sum against weights was taken in whole numbers too, and was the same (the gates' among them)
    assert not reference.cut.get("what a step makes", [0])[0]


def test_a_window_in_whole_numbers_is_the_positions_a_layer_looks_at(written):
    """Another token where a position's window no longer reaches leaves the position's scores as they were, to the
    last bit; one at the window's far edge does not. (Of a file whose every layer is given the first layer's
    numbers and weights: a model whose every layer has a window of 5.)"""
    _, arrays = written
    narrow = {**arrays, "layout": np.tile(arrays["layout"][0], (6, 1))}
    for layer in (1, 5):
        for key in [key for key in arrays if key.startswith(f"{layer}.")]:
            del narrow[key]
        narrow.update({f"{layer}.{key.split('.', 1)[1]}": value for key, value in arrays.items() if key.startswith("0.")})
    for key, value in arrays.items():  # (and the first layer's grids)
        if key.endswith(".f") and value.shape == (6,):
            narrow[key] = np.where(np.isin(np.arange(6), (1, 5)), value[0], value)
    reference, text = integer_spec.Reference(narrow), tokens(40, 3)
    other = list(text)
    other[10] = text[10] + 1 if text[10] + 1 < VOCAB - 2 else 3
    with torch.no_grad():
        first, second = reference.forward(text, at=list(range(40))), reference.forward(other, at=list(range(40)))
    # six layers of a window of 5 reach 24 positions back, itself among them: position 10 is seen up to position 34
    assert torch.equal(first[:10], second[:10]) and torch.equal(first[35:], second[35:])
    assert not torch.equal(first[34], second[34]) and not torch.equal(first[10], second[10])


def stepped(model, arrays, text):
    """How far the specification's values of the first layer are from the float original's, step by step: the
    largest difference over the original's largest value. The first layer is before anything a model does to
    differences, so this is how near the arithmetic is, whatever the model."""
    seen, site = {}, model.site

    def keep(kind, number, x, bits):
        seen[kind, number] = x.clone()
        return site(kind, number, x, bits)

    reference = integer_spec.Reference(arrays)
    reference.seen = []
    model.site = keep
    try:
        with torch.no_grad():
            model.forward(text, PLAIN, at=list(range(len(text))))
            reference.forward(text, at=list(range(len(text))))
    finally:
        model.site = site
    noted, f = dict(reference.seen), {key: int(arrays[key + ".f"][0]) for key in ("g_attn", "g_mlp", "q", "o_in")}
    stream = [int(n) for n in arrays["resid.f"][:3]]

    def off(whole, on, theirs):
        mine = whole.to(F) / 2.0**on
        return float((mine - theirs.reshape(mine.shape)).abs().max() / theirs.abs().max())

    return {"read for attention": off(noted["0 x_attn"], f["g_attn"], seen["norm_attn", 0]),
            "queries": off(noted["0 q"].transpose(0, 1), f["q"], seen["q", 0] * 8),  # (a query is kept times 8)
            "gate": off(noted["0 let"], integer_spec.SHARE, seen["attn_gate", 0].clamp(-16, 16)),
            "mixed": off(noted["0 mixed"], f["o_in"], seen["o_in", 0]),
            "attention added": off(noted["0 attn back"], stream[1], seen["back_attn", 0]),
            "stream after attention": off(noted["0 stream after attention"], stream[1], seen["resid", 1]),
            "read for the feed-forward": off(noted["0 x_mlp"], f["g_mlp"], seen["norm_mlp", 0]),
            "feed-forward added": off(noted["0 mlp back"], stream[2], seen["back_mlp", 0]),
            "stream after the layer": off(noted["0 stream"], stream[2], seen["resid", 2])}


@pytest.mark.parametrize("layers", [6, 5], ids=["a window and turned first", "all positions and nothing turned first"])
@pytest.mark.parametrize("factor", [SOFTLY, AS_FAR], ids=["scores that stay soft", "scores as far as the model's own reach"])
def test_the_first_layer_step_by_step(tmp_path, layers, factor):
    """Every value of the first layer is the float original's to a few hundredths of the largest (8-bit weights
    and inputs, in a model 32 wide), whether the layer has a window and turns by the position or looks at
    everything and turns nothing, and with a query multiplied so far that a score reaches where the model's own
    do (44 either way: attention all on one position there, which a wrong weight changes wholly). And each thing
    the layer has of its own is what decides it: with the gate's sums or the values another way, a window one
    longer, or a query not times 8, what attention gives is another row altogether."""
    model, arrays = as_whole_numbers(tmp_path, layers=layers, factor=factor)
    text, first = tokens(40, 31), model.mix[0].at
    assert (first.window, first.pairs) == ((5, HEAD // 2) if layers == 6 else (None, 0))
    as_written = stepped(model, arrays, text)
    # (where attention is all on one position, one position chosen otherwise is a whole value off, and so is everything after it)
    near, before_it = (0.1, ("read for attention", "queries", "gate", "read for the feed-forward")) if factor == SOFTLY else (0.5, ("read for attention", "queries", "gate"))
    assert max(as_written.values()) < near and max(as_written[step] for step in before_it) < 0.04, as_written

    def mixed(changed):
        return stepped(model, {**arrays, **changed}, text)["mixed"]

    assert mixed({"0.let.w": -arrays["0.let.w"]}) > 0.3  # (the gate's sums with the other sign: a gate open where it was shut)
    assert mixed({"0.v.w": np.roll(arrays["0.v.w"], HEAD, 0)}) > 0.5  # (one head of values in the other's place)
    layout = arrays["layout"].copy()
    layout[0, 5] = layout[0, 5] + 1 if first.window else 5
    assert mixed({"layout": layout}) > 0.3
    assert mixed({"0.q.gain": arrays["0.q.gain"] // 8}) > 0.3
    if first.pairs:  # a layer that turns, read as one that turns nothing
        layout = arrays["layout"].copy()
        layout[0, 3] = 0
        assert mixed({"layout": layout}) > 0.3


def test_each_root_has_the_small_number_that_is_its_own(tmp_path):
    """The model has two small numbers: one under the root where the stream, a query and a key are read, another
    under the root of what a step makes. Each is written where it stands, and with both as large as the rows the
    first layer is still the float original's, which one of them in the other's place would not leave it."""
    model, arrays = as_whole_numbers(tmp_path, factor=SOFTLY, small=3.0, small_back=0.5)
    width = model.width
    for layer in range(6):
        for step in ("attn", "mlp"):
            assert arrays[f"floor_back_{step}"][layer].tolist() == integer_spec.small_or_nothing(0.5, width, int(arrays[f"made_{step}.f"][layer]))
        assert arrays[f"{layer}.q.floor"].tolist() == integer_spec.small_or_nothing(3.0, HEAD, int(arrays["q_sum.f"][layer]))
    as_written = stepped(model, arrays, tokens(40, 31))
    assert max(as_written.values()) < 0.1, as_written
    for step in ("attn", "mlp"):
        other = np.array([integer_spec.small_or_nothing(3.0, width, int(arrays[f"made_{step}.f"][layer])) for layer in range(6)])
        changed, added = stepped(model, {**arrays, f"floor_back_{step}": other}, tokens(40, 31)), "attention added" if step == "attn" else "feed-forward added"
        assert changed[added] > 0.3 and changed[added] > 4 * as_written[added]


@pytest.mark.parametrize("under", ["the small number as the file has it", "nothing under the root"])
def test_a_step_that_makes_nothing_adds_nothing(written, under):
    """A gate shut at every number lets nothing through, and a row of nothing over its root is nothing, with the
    model's small number under the root (a hundred-millionth: a thousand or so of this grid's units) and with
    nothing there, as on a grid too coarse for it: the stream after attention is the stream before it, and no
    number is divided by nothing on the way."""
    _, arrays = written
    assert 0 < int(arrays["floor_back_attn"][:, 0].max()) < 2 ** 12
    shut = {**arrays, "sigmoid": np.zeros_like(arrays["sigmoid"])}
    if under == "nothing under the root":
        shut["floor_back_attn"] = np.zeros_like(arrays["floor_back_attn"])
    reference, text = integer_spec.Reference(shut), tokens(40, 31)
    reference.seen = []
    with torch.no_grad():
        scores = reference.forward(text, at=list(range(len(text))))
    noted = [value for what, value in reference.seen if what.endswith((" mixed", " attn back"))]
    assert len(noted) == 12 and not any(value.any() for value in noted) and int(scores.abs().max()) > 0


def test_a_file_of_this_kind_that_says_something_else_is_refused(written):
    _, arrays = written
    layout = arrays["layout"].copy()
    layout[2, 6] = 1
    with pytest.raises(ValueError, match="key's sum"):
        integer_spec.Reference({**arrays, "layout": layout})
    with pytest.raises((ValueError, IndexError)):
        integer_spec.Reference({**arrays, "kinds": np.full_like(arrays["kinds"], 5)})


def test_a_layer_with_one_of_the_two_and_not_the_other_has_no_number(tmp_path, monkeypatch):
    """A value as it is with no gate, or a gate on values brought to length one, is no model's layer: it is not
    written as one of the two that are."""
    a_muse(tmp_path, factor=SOFTLY)
    monkeypatch.setattr(integer_model.GatedStepsNormedBack, "values_normed", True)
    torch.manual_seed(0)
    with torch.no_grad():
        model = integer_model.Model(tmp_path)
        with pytest.raises(NotImplementedError, match="no file has a number"):
            integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 12)], run=16, mix=0, positions=64)


def test_a_large_token_table_is_written_some_rows_at_a_time_and_is_the_same(tmp_path, monkeypatch):
    """From a file that keeps it in runs, the table is never read whole, by the calibration either, and every array of
    the model is the one written with the table in one piece."""
    import json

    import gguf
    from gguf_files import a_gguf_of_a_muse

    a_muse(tmp_path, layers=4, factor=SOFTLY, cap=20.0, inner=64)
    file, said = a_gguf_of_a_muse(tmp_path, tmp_path / "model.gguf"), json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))

    def written(room):
        source = gguf.AsItsOriginal(gguf.File(file), said)
        read, whole = source.read, []
        source.read = lambda name: whole.append(name) or read(name)
        torch.manual_seed(0)
        with torch.no_grad():
            model = integer_model.Model(source, room=room)
            return integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 14)], run=32, mix=0, positions=64, a_layer_at_a_time=True)[0], whole, model.source

    at_once, _, source = written(None)
    table = integer_spec.in_runs_of_bytes(source.read("embed_tokens.weight"))
    monkeypatch.setattr(integer_spec, "PIECE", 8 * 32 * 10)  # ten rows of it
    monkeypatch.setattr(gguf, "AT_ONCE", 7)
    in_pieces, whole, _ = written(1 << 20)
    assert "embed_tokens.weight" not in whole and "lm_head.weight" in whole
    assert set(at_once) == set(in_pieces) and all(np.array_equal(at_once[name], in_pieces[name]) for name in at_once)
    assert all(np.array_equal(in_pieces[f"embed.{what}"], value) for what, value in table.items())
