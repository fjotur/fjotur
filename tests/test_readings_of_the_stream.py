"""The forms a file can say its stream is kept and read in, each on its own on a processor's core: a stream of 32
bits; the original's small number under the root; gains with a scale to each column; and a row multiplied by its
gains as the division leaves it, rounded once. With them, the form in which what goes into a feed-forward step's
last product is on a grid of each position's own. A small model of a family that is written in none of them is
written in one at a time (and in all together), and the core is set against the spec on that file: every step,
and each reading of the stream on rows no text brings. A core that computes none of them refuses each in words."""

import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "reference"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import integer_forward as engine  # noqa: E402, I001
import integer_model  # noqa: E402
import integer_spec  # noqa: E402
from integer_spec import Forms  # noqa: E402
from test_integer_forward import LONG, SHORT, THREADS, WIDTH, lib, loaded, pool, a_model_with_layers_of_two_kinds, random_mixture, random_weights, tokens, ways_for  # noqa: E402, F401

from fjotur.engines.whole import card, forward, shifts  # noqa: E402

# What the file is written in, and what a core that computes none of it says of the file.
WRITTEN = {"a stream of 32 bits": (Forms(bits=32, past=4), "the file's 'resid.bits'"),
           "a small number under the root": (Forms(small=True), "a small number under the root"),
           "a scale to each column": (Forms(a_scale_to_a_column=True), "a scale to each column"),
           "rounded once after the gains": (Forms(rows=1), "the file's 'rows'"),
           "an inner grid to each position": (Forms(inner=1), "the file's 'inner'"),
           "all of them": (Forms(inner=1, rows=1, bits=32, past=4, a_scale_to_a_column=True, small=True, every_token=True), "the file's")}


def written(source, forms, run=16):
    """A model (``source``: its folder, or what reads it) as whole numbers, written in ``forms`` (a family's forms
    are the spec's to say: its table is given this family's for the writing, and left as it was)."""
    model = integer_model.Model(source)
    family, before = type(model.family), dict(integer_spec.FORMS)
    integer_spec.FORMS[family] = forms
    try:
        torch.manual_seed(0)
        with torch.no_grad():
            return scales_apart(integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 16)], run=run)[0])
    finally:
        integer_spec.FORMS.clear()
        integer_spec.FORMS.update(before)


def scales_apart(arrays):
    """Gains drawn near one have the same scale in every column. So that a column's own scale is what is read, some
    columns' are moved (which is another model, as good as any: what the file says is what is computed)."""
    for key, columns, by in (("G_attn.f", slice(0, None, 3), 2), ("G_mlp.f", slice(1, None, 4), -1), ("G_last.f", slice(2, None, 5), 3)):
        if np.ndim(arrays[key]) == 2:
            scales = np.array(arrays[key])
            scales[:, columns] += by
            arrays[key] = scales
    return arrays


@pytest.fixture(scope="module", params=list(WRITTEN))
def one(request, tmp_path_factory):
    directory = tmp_path_factory.mktemp("readings")
    random_weights(directory)
    return request.param, written(directory, WRITTEN[request.param][0])


def test_every_step_of_a_model_written_in_one_form(one, lib, pool):  # noqa: F811
    name, arrays = one
    reference = integer_spec.Reference(arrays)
    said = shifts.of(arrays, forward.COMPUTES)
    assert (said.bits, said.rows) == ((32 if name in ("a stream of 32 bits", "all of them") else 24), int(name in ("rounded once after the gains", "all of them")))
    assert (said.each_last is not None) == (said.layers[0].each_attn is not None) == (name in ("a scale to each column", "all of them"))
    assert said.inner == int(name in ("an inner grid to each position", "all of them")) == int("down_in.f" not in arrays)
    for way, handle in ways_for(lib, arrays):  # (however the products' sums are done: a last product's come as they are where a position has its own grid)
        results = engine.checked(loaded(arrays, lib, pool, way, handle, from_=1), arrays, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"


def test_each_reading_of_the_stream_on_rows_of_every_size(one, lib, pool):  # noqa: F811
    """Rows no text brings: of nothing, at the stream's limit either way, a single column, columns of every size,
    and (where the file has a small number under the root) rows far under it."""
    name, arrays = one
    reference, model = integer_spec.Reference(arrays), loaded(arrays, lib, pool)
    most, drawn = reference.most, np.random.default_rng(17)
    assert int(model.model.most) == most == (2**31 - 1 if name in ("a stream of 32 bits", "all of them") else 2**23 - 1)
    rows = [np.zeros(WIDTH, dtype=np.int64), np.full(WIDTH, most), np.full(WIDTH, -most), drawn.integers(-3, 4, size=WIDTH), np.where(np.arange(WIDTH) == 7, 1, 0)]
    for size in [2**n for n in range(1, most.bit_length())]:
        rows += [drawn.integers(-size, size + 1, size=WIDTH), np.where(np.arange(WIDTH) == 5, size, 0), np.where(np.arange(WIDTH) == 9, -size, 0),
                 np.where(np.arange(WIDTH) % 2, size - 1, -size), np.where(np.arange(WIDTH) == 3, size, drawn.integers(-2, 3, size=WIDTH))]
    for which, layer in (("attn", 0), ("mlp", 1), ("last", 0)):
        for row in rows:
            with torch.no_grad():
                want = reference.norm(torch.from_numpy(row.astype(np.int64)), which, layer).numpy()
            assert np.array_equal(model.norm_alone(which, layer, row), want), (which, int(np.abs(row).max()))


def test_a_core_that_computes_none_of_these_refuses_the_file(one):
    name, arrays = one
    assert shifts.of(arrays, forward.COMPUTES).layers
    for refused in (lambda: shifts.of(arrays, card.COMPUTES), lambda: shifts.of(arrays), lambda: card.Card("cpu", kept=None).open(arrays)):
        with pytest.raises(ValueError, match=WRITTEN[name][1]):
            refused()


def test_the_model_laid_out_in_a_file_is_mapped_and_reads_the_same(one, tmp_path):
    """What the readings have besides (each column's shift, what stands under the root, the stream's limit) is in
    the file a processor's core lays the model out in: mapped, it gives the spec's scores, and a job handed over
    from a core that loaded the numbers goes on there."""
    from fjotur.contract import ChunkRef, Part
    from fjotur.engines.whole import image
    from fjotur.engines.whole.engine import WholeEngine
    from fjotur.engines.whole.forward import Processor

    name, arrays = one
    np.savez(tmp_path / "model.npz", **arrays)
    core = Processor((1, 1))
    image.lay(core, tmp_path / "model.npz")
    core.close()
    reference, ref = integer_spec.Reference(arrays), ChunkRef("model")
    mapped, from_numbers = (WholeEngine(lambda weights: tmp_path / "model.npz", core, room=128) for core in (Processor((2, 3)), Processor((2, 3), laid=None)))
    try:
        mapped.load(ref)
        from_numbers.load(ref)
        assert isinstance(mapped._models[("model", "", "", "base")].whole, forward.Mapped)
        with torch.no_grad():
            want = reference.forward(SHORT, at=list(range(len(SHORT)))).numpy().astype(np.float32) / 4096.0
        out = mapped.run(ref, "a", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(np.frombuffer(out.scores.data, dtype=np.float32).reshape(out.scores.shape), want)
        from_numbers.run(ref, "b", tokens=SHORT)
        mapped.import_state(ref, "moved", from_numbers.export_state(ref, "b"))
        feed = list(out.tokens)
        mine, theirs = mapped.run(ref, "a", tokens=feed, with_scores=True), mapped.run(ref, "moved", tokens=feed, with_scores=True)
        assert mine.scores.data == theirs.scores.data
        # cut between the two: the stream goes from one to the other as wide as the file keeps it
        front, back = ChunkRef("model", Part(0, 1, reads_tokens=True, gives_scores=False)), ChunkRef("model", Part(1, None, reads_tokens=False, gives_scores=True))
        from_numbers.load(front)
        mapped.load(back)
        passed = from_numbers.run(front, "cut", tokens=LONG[:70]).hidden
        stream = np.frombuffer(passed.data, dtype=np.int32)
        assert (int(np.abs(stream).max()) > 2**23) == (reference.most > 2**23)  # (a stream of 32 bits is past 24 here, so the cut is of what it is said to be)
        out = mapped.run(back, "cut", hidden=passed, last=5, with_scores=True)
        with torch.no_grad():
            want = reference.forward(LONG[:70], at=list(range(65, 70))).numpy().astype(np.float32) / 4096.0
        assert np.array_equal(np.frombuffer(out.scores.data, dtype=np.float32).reshape(out.scores.shape), want)
    finally:
        mapped.close()
        from_numbers.close()


EVERY = WRITTEN["all of them"][0]


@pytest.mark.parametrize("named", [False, True], ids=["experts in one array", "experts named apart, and one every position goes through"])
def test_a_mixture_of_experts_written_in_these_forms(named, tmp_path, lib, pool):  # noqa: F811
    """A stream that the experts' sums are added to is read in each of these forms as one that a single step adds
    to. All but its width: what the experts make is cut off at 24 bits where it joins the stream, so a file that
    keeps such a model's stream to 32 is no model of the spec's, and the core says so."""
    random_mixture(tmp_path, named=named)
    arrays = written(tmp_path, Forms(rows=1, a_scale_to_a_column=True, small=True))
    reference = integer_spec.Reference(arrays)
    assert isinstance(reference.feed, integer_spec.Mixture) and "floor_mlp" in arrays and np.ndim(arrays["G_mlp.f"]) == 2 and int(arrays["rows"][0]) == 1
    results = engine.checked(loaded(arrays, lib, pool), arrays, reference, SHORT, LONG, threads=THREADS)
    assert not [what for what, same in results if not same]
    wider = {**arrays, "resid.bits": np.array([32])}
    with pytest.raises(ValueError, match="32 bits in a model with"):
        integer_spec.Reference(wider)
    with pytest.raises(ValueError, match="32 bits in a model with a mixture of experts"):
        shifts.of(wider, forward.COMPUTES)


def test_a_model_kept_in_runs_written_in_every_one_of_these_forms(tmp_path, lib, pool):  # noqa: F811
    """A token's row multiplied out of a table kept in runs enters a stream as wide as the file keeps it."""
    import json

    import gguf
    from gguf_files import a_gguf_of
    from test_integer_forward import IN_RUNS

    random_weights(tmp_path, inner=512, heads=4, kv_heads=2, width=256)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of(tmp_path, tmp_path / "model.gguf", {**IN_RUNS, "embed_tokens.weight": "Q4_K"})), said)
    arrays = written(source, EVERY, run=32)
    reference = integer_spec.Reference(arrays)
    assert "embed.runs" in arrays and reference.most == 2**31 - 1
    results = engine.checked(loaded(arrays, lib, pool, from_=1), arrays, reference, SHORT, LONG, threads=THREADS)
    assert not [what for what, same in results if not same]


def test_a_positions_inner_values_are_on_the_finest_grid_its_largest_fits(one, lib, pool):  # noqa: F811
    """Where a file says so, what goes into a feed-forward step's last product is halved, a position at a time, as
    many times as brings the position's largest product within 15 bits (15 times at most: a curve's value times an
    up is under 2^30), and rounded once. Gates and ups no text brings: a largest product on either side of each
    such power of two, on it where the curve has a value that gives it, and past every limit."""
    name, arrays = one
    if "inner" not in arrays:
        pytest.skip("the layer has one grid for these values")
    model, curve = loaded(arrays, lib, pool), torch.from_numpy(arrays["0.curve"]).to(torch.int64)
    top, seen, drawn = integer_spec.TOP, set(), np.random.default_rng(23)
    best = int(curve.abs().argmax()) - top  # the gate whose curve is largest
    high = int(curve.abs().max())
    rows = [(np.zeros(64, dtype=np.int64), np.zeros(64, dtype=np.int64)), (np.full(64, 2**40), np.full(64, -(2**40))), (np.full(64, -(2**40)), np.full(64, 2**40))]
    for times in range(18):
        for edge in (-1, 0, 1):  # an up that brings the largest product just under, onto and just over 2^(15 + times) (as near as the curve's value lets it)
            up = max(1, min(top, (2 ** (15 + times) + edge * high) // high))
            gate, ups = drawn.integers(-200, 200, size=64), drawn.integers(-3, 4, size=64)
            gate[11], ups[11] = best, up
            rows.append((gate, ups))
    exact = set()
    for power in range(15):  # a curve's value that is a power of two, times an up that is one: the largest product is the power of two itself
        at = (curve.abs() == 2**power).nonzero()
        for other in range(15) if len(at) else ():
            gate, ups = np.zeros(64, dtype=np.int64), np.zeros(64, dtype=np.int64)
            gate[5], ups[5] = int(at[0]) - top, -(2**other)
            rows.append((gate, ups))
            exact.add(power + other)
    assert exact >= set(range(15, 24)), exact
    for gate, up in rows:
        product = curve[torch.from_numpy(gate).clamp(-top, top) + top] * torch.from_numpy(up).clamp(-top, top)
        halved = sum(int(product.abs().max()) >= 2 ** (15 + bit) for bit in range(17))
        want = integer_spec.shift(product, halved).clamp(-top, top).numpy()
        inner, times = model.curve_alone(0, gate, up, halved=True)
        assert times == halved and np.array_equal(inner, want), (halved, int(product.abs().max()))
        seen.add(times)
    assert seen >= set(range(0, 16)), seen


def test_positions_of_one_call_are_halved_each_as_often_as_it_needs(one, lib, pool):  # noqa: F811
    """The texts the model is set against the spec on have positions on grids of their own that differ (else one
    grid for a call would pass for a grid to a position)."""
    name, arrays = one
    if "inner" not in arrays:
        pytest.skip("the layer has one grid for these values")
    reference, products = integer_spec.Reference(arrays), []
    kept = reference.inner

    class Watched:
        @staticmethod
        def of(ref, product, f):
            products.append(product)
            return kept.of(ref, product, f)

    reference.inner = Watched
    with torch.no_grad():
        reference.forward(LONG, at=[len(LONG) - 1])
    assert len(products) == 2
    for product in products:
        halvings = {sum(int(row.abs().max()) >= 2 ** (15 + bit) for bit in range(17)) for row in product}
        assert len(halvings) > 1, halvings


@pytest.mark.parametrize("kinds", [["full_attention"] * 3, None], ids=["attention with a gate", "layers that keep a matrix among them"])
@pytest.mark.parametrize("name", [name for name in WRITTEN if name != "all of them"] + ["all of them"])
def test_layers_of_the_other_kinds_written_in_these_forms(kinds, name, tmp_path, lib, pool):  # noqa: F811
    """How a stream is kept and read, and where a step's inner values stand, is not the layer's that mixes the
    positions to say: a model whose layers mix them by a gate, or keep a matrix, is the spec's in each form too."""
    a_model_with_layers_of_two_kinds(tmp_path, **({"kinds": kinds} if kinds else {}))
    arrays = written(tmp_path, WRITTEN[name][0])
    reference = integer_spec.Reference(arrays)
    assert set(arrays["kinds"].tolist()) == ({1} if kinds else {1, 2})
    results = engine.checked(loaded(arrays, lib, pool), arrays, reference, SHORT, LONG, threads=THREADS)
    assert not [what for what, same in results if not same]
