"""The forms a file can say its stream is kept and read in, each on its own on a processor's core and on a card's:
a stream of 32 bits; the original's small number under the root; gains with a scale to each column; and a row
multiplied by its gains as the division leaves it, rounded once. With them, the form in which what goes into a
feed-forward step's last product is on a grid of each position's own. A small model of a family that is written
in none of them is written in one at a time (and in all together), and each core is set against the spec on that
file: every step, and each reading of the stream on rows no text brings. What computes none of them refuses each
in words."""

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
from test_integer_forward import (CARDS, LONG, SHORT, THREADS, WHERE_IT_LIES, WIDTH, a_model_with_layers_of_two_kinds, cards_core, lib, loaded, pool,  # noqa: E402, F401
                                  random_mixture, random_weights, read_on_a_card_as_the_reference_reads, tokens, ways_for)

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
    most = reference.most
    assert int(model.model.most) == most == (2**31 - 1 if name in ("a stream of 32 bits", "all of them") else 2**23 - 1)
    for which, layer in (("attn", 0), ("mlp", 1), ("last", 0)):
        for row in rows_of_every_size(most):
            with torch.no_grad():
                want = reference.norm(torch.from_numpy(row.astype(np.int64)), which, layer).numpy()
            assert np.array_equal(model.norm_alone(which, layer, row), want), (which, int(np.abs(row).max()))


def rows_of_every_size(most):
    """Rows of a stream whose limit is ``most``: of nothing, at the limit either way, a single column, and columns of every size."""
    drawn = np.random.default_rng(17)
    rows = [np.zeros(WIDTH, dtype=np.int64), np.full(WIDTH, most), np.full(WIDTH, -most), drawn.integers(-3, 4, size=WIDTH), np.where(np.arange(WIDTH) == 7, 1, 0)]
    for size in [2**n for n in range(1, most.bit_length())]:
        rows += [drawn.integers(-size, size + 1, size=WIDTH), np.where(np.arange(WIDTH) == 5, size, 0), np.where(np.arange(WIDTH) == 9, -size, 0),
                 np.where(np.arange(WIDTH) % 2, size - 1, -size), np.where(np.arange(WIDTH) == 3, size, drawn.integers(-2, 3, size=WIDTH))]
    return rows


def test_what_computes_none_of_these_refuses_the_file(one):
    """What computes the first form of each step alone says which of the file's forms it does not; a processor's
    core and a card's compute them all."""
    name, arrays = one
    assert shifts.of(arrays, forward.COMPUTES).layers and shifts.of(arrays, card.COMPUTES).layers
    with pytest.raises(ValueError, match=WRITTEN[name][1]):
        shifts.of(arrays)


@pytest.mark.parametrize("how", CARDS)
def test_a_model_written_in_one_form_is_the_references_on_a_cards_core(one, how):
    """A card's core computes each form by the library's steps: a text read in calls of several sizes, several
    jobs sharing passes after texts of their own (each position's inner values halved on its own, whoever's
    pass it is in) and a job read in two parts of the model give the spec's scores, each way the core can go.
    The kernels made of runs of small steps know the first form of each step only, so where they are there such
    a model goes without them."""
    name, arrays = one
    reference = integer_spec.Reference(arrays)
    model = cards_core(how).open(arrays)
    assert type(model) is card.OnCard and (model.most, model.wide) == (reference.most, name in ("a stream of 32 bits", "all of them"))
    assert (model.to_gains is card.RowsAsTheyAre) == (name in ("rounded once after the gains", "all of them")) and model.to_gains in card.ROWS
    assert (model.inner_on is card.APositionsGrid) == (name in ("an inner grid to each position", "all of them")) and model.inner_on in card.INNERS
    assert model.inner == arrays["0.gate.w"].shape[0]  # (the step's inner size is still what the kernels' own checks size their rows by)
    assert bool(model.floors) == (name in ("a small number under the root", "all of them")) == (not card.in_the_first_forms(arrays) and "floor_last" in arrays)
    assert ("each_attn" in model.always) == ("each_last" in model.always) == (name in ("a scale to each column", "all of them"))
    read_on_a_card_as_the_reference_reads(model, reference, how)


def test_each_reading_of_the_stream_on_rows_of_every_size_on_a_cards_core(one):
    name, arrays = one
    reference, model = integer_spec.Reference(arrays), card.Card("cpu", kept=None).open(arrays)
    rows = torch.from_numpy(np.stack(rows_of_every_size(reference.most)).astype(np.int64))
    for which, layer in (("attn", 0), ("mlp", 1), ("last", 0)):
        with torch.no_grad():
            got, want = model._reads(rows, which, layer), reference.norm(rows, which, layer)
        assert torch.equal(got, want), (which, [int(row.abs().max()) for row, mine, theirs in zip(rows, got, want) if not torch.equal(mine, theirs)])


def test_a_columns_scale_far_from_the_others_is_rounded_as_the_spec_says_on_both_cores(one, lib, pool):  # noqa: F811
    """A gain's own scale is part of the one shift a row takes where it is rounded once, and no file is kept from
    saying any: a column whose shift comes to more than 62 bits is left nothing, and one doubled past the limit
    is the limit, on a card's core and a processor's as the spec has it."""
    name, arrays = one
    if name != "all of them":
        pytest.skip("where a row is rounded once and a column has its own scale")
    far = dict(arrays)
    for key in ("G_attn.f", "G_mlp.f", "G_last.f"):
        scales = np.array(arrays[key])
        for column, by in enumerate((70, -70, 62, -62, 63, -63, 40, -40, 20, -20, 100, -100, 30, -30)):
            scales[:, column] += by
        far[key] = scales
    reference, model, processor = integer_spec.Reference(far), card.Card("cpu", kept=None).open(far), loaded(far, lib, pool)
    given = rows_of_every_size(reference.most)
    rows = torch.from_numpy(np.stack(given).astype(np.int64))
    for which, layer in (("attn", 0), ("mlp", 1), ("last", 0)):
        with torch.no_grad():
            got, want = model._reads(rows, which, layer), reference.norm(rows, which, layer)
        assert torch.equal(got, want), which
        assert int(want[:, 0].abs().max()) == 0 and int(want[:, 1].abs().max()) == integer_spec.TOP  # (nothing left of one column, another at the limit)
        for row, theirs in zip(given, want):
            assert np.array_equal(processor.norm_alone(which, layer, row), theirs.numpy()), (which, int(np.abs(row).max()))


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
    on_a_card = card.Card("cpu", kept=None).open(arrays)
    top, seen = integer_spec.TOP, set()
    for gate, up in gates_and_ups(curve):
        product = curve[torch.from_numpy(gate).clamp(-top, top) + top] * torch.from_numpy(up).clamp(-top, top)
        halved = sum(int(product.abs().max()) >= 2 ** (15 + bit) for bit in range(17))
        want = integer_spec.shift(product, halved).clamp(-top, top).numpy()
        inner, times = model.curve_alone(0, gate, up, halved=True)
        assert times == halved and np.array_equal(inner, want), (halved, int(product.abs().max()))
        its, less = card.APositionsGrid.of(on_a_card, product[None], None)  # (a card's core: the same values, and how many times they were halved)
        assert less.tolist() == [[halved]] and np.array_equal(its[0].numpy(), want), (halved, int(product.abs().max()))
        seen.add(times)
    assert seen >= set(range(0, 16)), seen


def gates_and_ups(curve):
    """A gate's and an up's sums for a position (64 of each), no text brings: a largest product of the curve's
    value and the up on either side of each power of two from 2^15, on it where the curve has a value that gives
    it, and past every limit."""
    top, drawn = integer_spec.TOP, np.random.default_rng(23)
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
    return rows


def test_a_last_products_sums_are_put_on_their_grid_a_position_by_its_own_shift_on_a_cards_core(one):
    """Where each position's inner values are on a grid of its own, the last product's sums take the rows' shifts
    less the position's halvings: downward for most, by nothing or upward where a position was halved more
    than a row's shift (no text here brings that, so the halvings are given)."""
    name, arrays = one
    if "inner" not in arrays:
        pytest.skip("the layer has one grid for these values")
    reference, model = integer_spec.Reference(arrays), card.Card("cpu", kept=None).open(arrays)
    model.hold(0)
    held, top, drawn = model.kept[0]["down"], integer_spec.TOP, np.random.default_rng(29)
    count, wide = 48, int(arrays["0.down.w"].shape[-1]) if "0.down.w" in arrays else None
    wide = wide or model.shapes["0.down.w"][1]
    values = np.stack([drawn.integers(-size, size + 1, size=wide) for size in [top, 3000, 40, 1, 0, top] * (count // 6)])
    values[5] = top
    x = torch.from_numpy(values.astype(np.int64))
    on, after = int(arrays["curve.f"][0]) + int(arrays["up.f"][0]), int(arrays["resid.f"][2])
    seen = set()
    for most in (16, 45):
        less = torch.from_numpy(drawn.integers(0, most + 1, size=(count, 1)).astype(np.int64))
        with torch.no_grad():
            want = reference.product(x, 0, "down", on - less, after, None)
            got = model._product_of(model._narrowed(x), held, None, less=less)
        assert torch.equal(got, want), most
        seen |= {int(n) for n in torch.sign(held["by"][None, :] - less).unique()}
    assert seen == {-1, 0, 1}, seen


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


@pytest.mark.parametrize("how", CARDS)
@pytest.mark.parametrize("named", [False, True], ids=["experts in one array", "experts named apart, and one every position goes through"])
def test_a_mixture_of_experts_written_in_these_forms_is_the_references_on_a_cards_core(named, how, tmp_path):
    """A card's core reads the stream the experts' sums are added to in each of these forms; and a file that keeps
    such a model's stream to 32 bits it refuses in the words a processor's core has."""
    random_mixture(tmp_path, named=named)
    arrays = written(tmp_path, Forms(rows=1, a_scale_to_a_column=True, small=True))
    model = cards_core(how).open(arrays)
    assert type(model) is card.OnCard and model.experts and model.to_gains is card.RowsAsTheyAre and "mlp" in model.floors and "each_mlp" in model.always
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(arrays), how)
    with pytest.raises(ValueError, match="32 bits in a model with a mixture of experts"):
        cards_core(how).open({**arrays, "resid.bits": np.array([32])})


@pytest.mark.parametrize("how", ["step by step", "weights as bytes", "memory where it lies"])
def test_a_model_kept_in_runs_written_in_every_one_of_these_forms_is_the_references_on_a_cards_core(how, tmp_path):
    """A token's row multiplied out of a table kept in runs enters a stream as wide as the file keeps it, on a card's core too."""
    import json

    import gguf
    from gguf_files import a_gguf_of
    from test_integer_forward import IN_RUNS

    random_weights(tmp_path, inner=512, heads=4, kv_heads=2, width=256)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of(tmp_path, tmp_path / "model.gguf", {**IN_RUNS, "embed_tokens.weight": "Q4_K"})), said)
    arrays = written(source, EVERY, run=32)
    reference = integer_spec.Reference(arrays)
    model = cards_core(how).open(arrays)
    assert "embed.runs" in arrays and model.most == reference.most == 2**31 - 1
    read_on_a_card_as_the_reference_reads(model, reference, how)


@pytest.mark.parametrize("how", WHERE_IT_LIES)
@pytest.mark.parametrize("kinds", [["full_attention"] * 3, None], ids=["attention with a gate", "layers that keep a matrix among them"])
@pytest.mark.parametrize("name", list(WRITTEN))
def test_layers_of_the_other_kinds_written_in_these_forms_are_the_references_on_a_cards_core(kinds, name, how, tmp_path):
    """A model whose layers mix their positions by a gate, or keep a matrix (which a card's core computes by the
    card's own kernels, reading what a job remembers where it lies), is the spec's in each form on a card's core:
    how a stream is kept and read is not such a layer's to say."""
    a_model_with_layers_of_two_kinds(tmp_path, **({"kinds": kinds} if kinds else {}))
    arrays = written(tmp_path, WRITTEN[name][0])
    reference = integer_spec.Reference(arrays)
    model = cards_core(how).open(arrays)
    assert type(model) is card.OnCard and model.lies is not None and set(model.kinds) == ({1} if kinds else {1, 2})
    read_on_a_card_as_the_reference_reads(model, reference, how)


@pytest.mark.parametrize("first_on", ["a processor", "a card"])
def test_a_job_and_a_cut_model_go_between_a_cards_core_and_a_processors(one, tmp_path, first_on):
    """What a job remembers is handed from a processor's core to a card's or the other way and the job goes on
    there exactly; and a model cut between the two hands its stream on as wide as the file keeps it (past 24 bits
    where it is of 32), and gives what one core gives."""
    from fjotur.contract import ChunkRef, Part
    from fjotur.engines.whole.engine import WholeEngine
    from fjotur.engines.whole.forward import Processor

    name, arrays = one
    np.savez(tmp_path / "model.npz", **arrays)
    reference, ref = integer_spec.Reference(arrays), ChunkRef("model")
    cores = [lambda: Processor((2, 3), laid=None), lambda: card.Card("cpu", kept=None)]
    here, other = (WholeEngine(lambda weights: tmp_path / "model.npz", core(), room=128) for core in (cores if first_on == "a processor" else cores[::-1]))

    def scores(out):
        return np.frombuffer(out.scores.data, dtype=np.float32).reshape(out.scores.shape)

    def wanted(read, at):
        with torch.no_grad():
            return reference.forward(read, at=at).numpy().astype(np.float32) / 4096.0

    try:
        here.load(ref)
        other.load(ref)
        first = here.run(ref, "here", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(scores(first), wanted(SHORT, list(range(len(SHORT)))))
        other.import_state(ref, "moved", here.export_state(ref, "here"))
        feed, read = list(first.tokens), list(SHORT)
        for _ in range(3):
            mine, theirs = here.run(ref, "here", tokens=feed, with_scores=True), other.run(ref, "moved", tokens=feed, with_scores=True)
            read += feed
            assert np.array_equal(scores(mine), scores(theirs)) and np.array_equal(scores(mine), wanted(read, [len(read) - 1]))
            feed = list(mine.tokens)
        front, back = ChunkRef("model", Part(0, 1, reads_tokens=True, gives_scores=False)), ChunkRef("model", Part(1, None, reads_tokens=False, gives_scores=True))
        here.load(front)
        other.load(back)
        for part in (LONG[:70], LONG[70:75]):
            passed = here.run(front, "cut", tokens=part).hidden
            stream = np.frombuffer(passed.data, dtype=np.int32)
            out = other.run(back, "cut", hidden=passed, last=len(part), with_scores=True)
        assert (int(np.abs(np.frombuffer(here.run(front, "seen", tokens=LONG[:70]).hidden.data, dtype=np.int32).astype(np.int64)).max()) > 2**23) == (reference.most > 2**23)
        assert stream.dtype == np.int32 and np.array_equal(scores(out), wanted(LONG[:75], list(range(70, 75))))
    finally:
        here.close()
        other.close()


def test_a_card_is_given_no_stream_past_what_the_file_keeps_it_to(one):
    """A part of a model on a card takes a stream at its limit either way, and refuses one past it (the least a
    32-bit number can be is one past a stream of 32 bits)."""
    name, arrays = one
    model = card.Card("cpu", kept=None).open(arrays)
    for piece in (1, "scores"):
        model.hold(piece)
    most = model.most
    for edge in (most, -most):
        model.part(model.job(8, 1, model.layers, reads_tokens=False), hidden=np.full((1, WIDTH), edge, dtype=np.int64), scores=True)
    for past in (most + 1, -most - 1):
        with pytest.raises(ValueError, match="past what a stream holds"):
            model.part(model.job(8, 1, model.layers, reads_tokens=False), hidden=np.full((1, WIDTH), past, dtype=np.int64), scores=True)


def test_scores_are_cut_off_at_24_bits_however_wide_the_stream_is(one, lib, pool):  # noqa: F811
    """The scores have a limit of their own, which is not the stream's: a model whose scores pass it (here the
    file's scale of the rows they are summed against is moved, which is another model) has them cut off at 24
    bits on a card's core and a processor's, as the spec has it, where its stream is of 32 as where it is of 24."""
    name, arrays = one
    key = integer_spec.Reference(arrays).head_key + ".f"
    large = {**arrays, key: np.array(arrays[key]) - 14}
    reference = integer_spec.Reference(large)
    with torch.no_grad():
        want = reference.forward(SHORT, at=list(range(len(SHORT)))).numpy()
    assert int(want.max()) == integer_spec.STREAM == -int(want.min()) and len(np.unique(want)) > 100  # (some are cut off, either way, and not all)
    model = card.Card("cpu", kept=None).open(large)
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
    assert np.array_equal(model.part(model.job(64), tokens=SHORT, wanted=len(SHORT), scores=True)[1], want)
    results = engine.checked(loaded(large, lib, pool), large, reference, SHORT, LONG, threads=THREADS)
    assert not [what for what, same in results if not same]


def test_a_kernels_step_takes_what_the_librarys_step_it_stands_for_takes():
    """A card's core with kernels (``card_fused.Fused``) puts a step of its own in place of the library's step of
    the same name, and the rest of the core calls either the same way: so every parameter the library's step has,
    the kernel's has too, in the same order. (A machine without a card opens no model that way: nothing else here
    would see a step handed what its stand-in does not take, as the last product's shift a position was.)"""
    import inspect

    from fjotur.engines.whole import card_fused

    stand_ins = {name: (getattr(card.OnCard, name), mine) for name, mine in vars(card_fused.Fused).items()
                 if name != "__init__" and callable(mine) and callable(getattr(card.OnCard, name, None))}
    assert {"_product_of", "_norm", "_over_root", "_shift", "_narrowed", "_attend", "_turn", "_length_one", "_read_to_length_one", "hold"} <= set(stand_ins)
    for name, (base, mine) in stand_ins.items():
        takes = list(inspect.signature(base).parameters)
        assert list(inspect.signature(mine).parameters)[:len(takes)] == takes, name
