"""A model's shifts, worked out once (``fjotur.engines.whole.shifts``), are the differences of grids the
model is defined by, and each core hands on exactly those: none adds grids up for itself.

Skipped only where torch or numpy is missing.
"""

import ctypes

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

from test_integer_forward import FORMATS, exported, lib, loaded, pool  # noqa: E402, F401  (it puts the spec's folder on the path)

import integer_spec  # noqa: E402, I001

from fjotur.engines.whole import card, forward, shifts  # noqa: E402

KINDS = ("g_attn", "g_mlp", "q", "k", "v", "o_in", "gate", "up", "curve", "down_in", "x_attn", "x_mlp", "G_attn", "G_mlp")


def grids(layers, seed, own_scores):
    """A file's grids and nothing else: every kind on a grid of its own in every layer, some of them 0, some
    below it, some far up, so that no two shifts are the same number by chance."""
    made = np.random.default_rng(seed)
    some = lambda count: np.where(made.random(count) < 0.15, 0, made.integers(-9, 60, count))  # noqa: E731
    arrays = {kind + ".f": some(layers) for kind in KINDS}
    arrays.update({"shape": np.array([layers, 64, 4, 2]), "resid.f": some(2 * layers + 1), "x_last.f": some(1), "G_last.f": some(1), "g_last.f": some(1)})
    if own_scores:
        arrays["score.f"] = made.integers(4, 11, layers)
    return arrays


@pytest.mark.parametrize("own_scores", [False, True], ids=["every layer's scores on the usual grid", "layers with a grid of their own for scores"])
def test_each_shift_is_the_difference_of_grids_the_model_is_defined_by(own_scores):
    """Set against the reference's own words for each step (``integer_spec.Reference``: ``product``, ``norm``,
    ``attend``, ``curved``, ``forward``), on grids no model has: where two grids are equal in every real model a
    shift taken between the wrong two would not show."""
    layers = 7
    a = grids(layers, 5, own_scores)
    got = shifts.of(a)
    f = lambda kind, at=0: int(a[kind + ".f"][at])  # noqa: E731
    assert len(got.layers) == layers
    for n, layer in enumerate(got.layers):
        before, middle, after = f("resid", 2 * n), f("resid", 2 * n + 1), f("resid", 2 * n + 2)
        fine = int(a["score.f"][n]) if own_scores else integer_spec.SCORE
        # a product: its rows' own grid + the grid its values come on - the grid its sums go to
        assert layer.products == {"q": f("g_attn", n) - f("q", n), "k": f("g_attn", n) - f("k", n), "v": f("g_attn", n) - f("v", n),
                                  "o": f("o_in", n) - middle, "gate": f("g_mlp", n) - f("gate", n), "up": f("g_mlp", n) - f("up", n),
                                  "down": f("down_in", n) - after}
        assert (layer.bare_attn, layer.by_attn) == (f("x_attn", n), f("x_attn", n) + f("G_attn", n) - f("g_attn", n))
        assert (layer.bare_mlp, layer.by_mlp) == (f("x_mlp", n), f("x_mlp", n) + f("G_mlp", n) - f("g_mlp", n))
        assert layer.by_scores == f("q", n) + f("k", n) + 3 - fine and layer.fine == fine
        assert layer.by_mixed == 16 + f("v", n) - f("o_in", n)
        assert layer.by_inner == f("curve", n) + f("up", n) - f("down_in", n)
        assert (layer.stream_in, layer.stream_mid) == (before - middle, middle - after)
    assert got.first == f("resid") and (got.bare_last, got.by_last) == (f("x_last"), f("x_last") + f("G_last") - f("g_last"))
    assert got.scores == f("g_last") - integer_spec.LOGIT


@pytest.mark.parametrize("shared", [False, True], ids=["chosen experts only", "with an expert every position goes through"])
def test_a_mixtures_shifts_are_the_differences_of_grids_too(shared):
    """Set against the reference's own words for a mixture's steps (``integer_spec.Mixture.forward``): the router,
    an expert's gate, up and down (its sums finer than the stream), the experts added up, and a shared expert's
    on its grids of its own; on grids no model has."""
    layers = 5
    a = grids(layers, 9, False)
    made = np.random.default_rng(10)
    a.update({"moe": np.array([6, 2, 0, 1] if shared else [6, 2, 1]), "route.f": made.integers(3, 14, layers)})
    if shared:
        a.update({f"shared_{kind}.f": made.integers(-9, 60, layers) for kind in integer_spec.SHARED})
    f = lambda kind, at=0: int(a[kind + ".f"][at])  # noqa: E731
    assert shifts.mixture_said(a) == (6, 2, 0 if shared else 1, shared) and shifts.mixture_said(grids(layers, 9, False)) is None
    for n, layer in enumerate(shifts.of(a).layers):
        after, mixed = f("resid", 2 * n + 2), layer.mixture
        assert (mixed.route, mixed.fine) == (f("g_mlp", n) - f("route", n), f("route", n))
        assert mixed.products == {"gate": f("g_mlp", n) - f("gate", n), "up": f("g_mlp", n) - f("up", n), "down": f("down_in", n) - (after + integer_spec.FINER)}
        assert mixed.joined == 16 + integer_spec.FINER and layer.by_inner == f("curve", n) + f("up", n) - f("down_in", n)
        if not shared:
            assert mixed.shared is None
            continue
        own = {kind: f("shared_" + kind, n) for kind in integer_spec.SHARED}
        assert mixed.shared.products == {"gate": f("g_mlp", n) - own["gate"], "up": f("g_mlp", n) - own["up"], "down": own["down_in"] - (after + integer_spec.FINER)}
        assert (mixed.shared.share, mixed.shared.by_inner) == (f("g_mlp", n) - integer_spec.SHARE, own["curve"] + own["up"] - own["down_in"])
    assert all(layer.mixture is None for layer in shifts.of(grids(layers, 9, False)).layers)


def test_the_shifts_of_several_streams_are_the_differences_of_grids_too(tmp_path):
    """A model that keeps several streams to a position: at each place where they are mixed (two to a layer, one
    before the scores) the shifts are the grids' differences as the reference takes them; what a step makes comes
    six bits finer than the stream (its last product's shift, an expert's, and the mixture's joining say so), and
    goes back to a stream by a shift of that and 15 more; a layer that keeps a matrix sums its gate onto the
    table's grid where the file says the gate goes through a sigmoid. A number of streams that is not a power of
    two, or a gate through something else, is a file from a later program."""
    import numpy as np
    import torch
    import integer_model
    from test_integer_forward import with_several_streams_and_no_table

    model = integer_model.Model(with_several_streams_and_no_table(tmp_path))
    generator = np.random.default_rng(3)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(model, [[int(token) for token in generator.integers(8, 150, size=19)] for _ in range(6)], run=16)[0]
    said = shifts.of(arrays)
    f = lambda kind, at=0: int(arrays[kind + ".f"][at])  # noqa: E731
    assert (said.streams, said.finer, said.back, len(said.mixings), said.bare_last, said.by_last) == (4, 6, 21, 9, 0, 0) and said.scores == f("g_last") - 12
    for place, mixing in enumerate(said.mixings):
        read = f("g_last") if place == 8 else f(("g_attn", "g_mlp")[place % 2], place // 2)
        assert (mixing.bare, mixing.by) == (f("hc.x", place), f("hc.x", place) + f("hc.G", place) - f("hc.g", place)), place
        assert mixing.products == {"down": f("hc.g", place) - f("hc.low", place), "up": f("hc.low", place) - 11, **({"back": f("hc.g", place) - 11} if place < 8 else {})}, place
        assert (mixing.to_table, mixing.by_curve, mixing.read) == (f("hc.low", place) - 11, 16, 16 + 2 + f("hc.g", place) - read), place
    for n, layer in enumerate(said.layers):
        before, middle, after = (f("resid", 2 * n + i) for i in range(3))
        assert layer.products["o"] == f("o_in", n) - middle - 6 and (layer.stream_in, layer.stream_mid) == (before - middle, middle - after), n
        assert layer.mixture.joined == 16 and layer.mixture.products["down"] == f("down_in", n) - after - 6 and layer.mixture.shared.products["down"] == f("shared_down_in", n) - after - 6, n
        if layer.kind == shifts.MATRIX:
            assert layer.products["z"] == f("g_attn", n) - 11 and layer.matrix.gate_to_table == 0 and layer.matrix.by_given == 15 + int(arrays[f"{n}.read.gain.f"][0]) + 16 - f("o_in", n), n
    assert [layer.kind for layer in said.layers] == [shifts.MATRIX] * 3 + [shifts.GATED]
    for change, refused in (({"streams": np.array([3])}, "streams"), ({"streams": np.array([4, 4])}, "streams"), ({"streams": np.array([1])}, "streams"), ({"kept.gate": np.array([2])}, "kept.gate")):
        with pytest.raises(ValueError, match=f"the file's '{refused}'"):
            shifts.of({**arrays, **change})
    curve = shifts.of({**arrays, "kept.gate": np.array([0])}).layers[0]  # (the same file saying the curve: the gate on its own grid again)
    assert curve.products["z"] == f("g_attn", 0) - f("z", 0) and curve.matrix.gate_to_table == f("z", 0) - 11 and curve.matrix.by_given == 15 + int(arrays["0.read.gain.f"][0]) + f("z", 0) - f("o_in", 0)


def test_the_grids_that_are_not_in_a_file_are_said_once():
    assert shifts.SCORE == integer_spec.SCORE == forward.SCORE and shifts.LOGIT == integer_spec.LOGIT == forward.LOGIT
    # (how much finer an expert's sums are kept, and the grid a shared expert's score is on: the loader's and the reference's own, each said once)
    assert shifts.FINER == forward.FINER == integer_spec.FINER and shifts.SHARE == forward.SHARE == integer_spec.SHARE and shifts.UNIT == integer_spec.UNIT
    assert shifts.GATE == integer_spec.SHARE  # (a shared expert's score is on the grid every gate's sigmoid is read by)
    assert not hasattr(card, "SCORE") and not hasattr(card, "LOGIT")  # a card's core has none of its own: it reads the shifts


def rows(address, count):
    return np.ctypeslib.as_array((ctypes.c_int32 * count).from_address(address)).astype(np.int64)


@pytest.mark.parametrize("name", FORMATS)
def test_the_processors_core_loads_these_shifts(exported, lib, pool, name):  # noqa: F811
    """What the loader of the processor's core hands the C side, layer by layer and row by row."""
    arrays = exported[name]
    want, model = shifts.of(arrays), loaded(arrays, lib, pool)
    for n, layer in enumerate(want.layers):
        made = model.made[n]
        for short, more in layer.products.items():
            product = getattr(made, short)
            assert np.array_equal(rows(product.by, product.outs), np.asarray(arrays[f"{n}.{short}.f"]).astype(np.int64) + more), (n, short)
        for field in ("bare_attn", "by_attn", "bare_mlp", "by_mlp", "by_scores", "by_mixed", "by_inner", "stream_in", "stream_mid", "fine"):
            assert getattr(made, field) == getattr(layer, field), (n, field)
    assert (model.model.bare_last, model.model.by_last) == (want.bare_last, want.by_last)
    tokens = np.asarray(arrays["embed.f"]).astype(np.int64)
    assert np.array_equal(rows(model.model.embed_in, len(tokens)), tokens - want.first)
    scored = np.asarray(arrays["head.f" if "head.w" in arrays else "embed.f"]).astype(np.int64)
    assert np.array_equal(rows(model.model.scores.by, len(scored)), scored + want.scores)


@pytest.mark.parametrize("name", FORMATS)
def test_a_cards_core_takes_these_shifts(exported, name):  # noqa: F811
    """What a card's core holds with its weights, and what it says looking back shifts by. (The shifts it takes
    in the middle of a pass are not kept anywhere to be read: those are told by every step's numbers being the
    reference's.)"""
    arrays = exported[name]
    want, model = shifts.of(arrays), card.Card("cpu", kept=None).open(arrays)
    for piece in ["table", "scores", *range(model.layers)]:
        model.hold(piece)
    for n, layer in enumerate(want.layers):
        assert model._shifts(n) == (layer.by_scores, layer.fine, layer.by_mixed), n
        for short, more in layer.products.items():
            assert np.array_equal(model.kept[n][short]["by"].numpy(), np.asarray(arrays[f"{n}.{short}.f"]).astype(np.int64) + more), (n, short)
    assert np.array_equal(model.kept["table"]["by"].numpy(), np.asarray(arrays["embed.f"]).astype(np.int64) - want.first)
    scored = np.asarray(arrays["head.f" if "head.w" in arrays else "embed.f"]).astype(np.int64)
    assert np.array_equal(model.kept["scores"]["head"]["by"].numpy(), scored + want.scores)


def test_a_layer_of_a_kind_not_known_is_refused(exported):  # noqa: F811
    """A file that says a layer mixes its positions in a way this program has no number for was written by a later
    one: asked for its shifts, this one says so, where it would otherwise take the grids of steps the layer does
    not have."""
    arrays = dict(exported["runs of 16"])
    count = int(arrays["shape"][0])
    assert shifts.of({**arrays, "kinds": np.zeros(count, dtype=np.int64)}).layers  # every layer the first kind: as a file that says nothing
    with pytest.raises(ValueError, match="does not know"):
        shifts.of({**arrays, "kinds": np.array([0] * (count - 1) + [3])})


def test_what_a_layer_that_keeps_a_matrix_reads_cannot_be_kept_finer_than_its_sums_hold(exported):  # noqa: F811
    """The grid of what such a layer reads against its values' is the file's; one so fine that a matrix's column
    summed against a query would not fit 64 bits is refused when the shifts are worked out, by the same limit the
    reference refuses it by."""
    assert shifts.FINEST_READ == integer_spec.FINEST_READ and shifts.FADE == integer_spec.FADE and shifts.MATRIX == integer_spec.KINDS.index("a matrix kept")
    arrays = dict(exported["runs of 16"])
    count = int(arrays["shape"][0])
    grids = {name + ".f": np.full(count, 12) for name in ("q_sum", "k_sum", "v_sum", "z", "value", "read")}
    kept = {**arrays, **grids, "kinds": np.array([2] + [0] * (count - 1)), "0.read.gain.f": np.array([9])}
    of = shifts.of(kept).layers[0]
    assert of.kind == shifts.MATRIX and of.matrix.finer_read == 0 and shifts.of(kept).layers[1].matrix is None
    assert shifts.of({**kept, "read.f": np.full(count, 12 - shifts.FINEST_READ)}).layers[0].matrix.finer_read == shifts.FINEST_READ
    with pytest.raises(ValueError, match="do not fit 64 bits"):
        shifts.of({**kept, "read.f": np.full(count, 13 - shifts.FINEST_READ)})


def test_the_shifts_of_a_table_read_by_tokens_are_the_differences_of_grids_too(tmp_path):
    """A model that adds to its streams what it reads from a table by its tokens: the shifts of that step are the
    grids' differences as the reference takes them (``integer_spec.Table.forward``), and a model without one says none."""
    import numpy as np
    import torch
    import integer_model
    from test_integer_forward import SEVERAL_STREAMS

    generator = np.random.default_rng(3)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(SEVERAL_STREAMS), [[int(token) for token in generator.integers(8, 150, size=19)] for _ in range(6)], run=16)[0]
    said = shifts.of(arrays).table
    f = lambda kind: int(arrays[f"table.{kind}.f"][0])  # noqa: E731
    gain = lambda kind: int(arrays[f"1.table.{kind}.G.f"][0])  # noqa: E731
    stream = int(arrays["resid.f"][2])
    assert arrays["table"].tolist()[0] == 1 and said.layer == 1
    assert said.products == {"key": int(arrays["table.f"][0]) - f("key_sum"), "value": int(arrays["table.f"][0]) - f("value")}
    assert said.bare == {kind: f(kind + "_x") for kind in ("key", "asked", "again")} and said.by == {kind: f(kind + "_x") + gain(kind) - f(kind) for kind in ("key", "asked", "again")}
    assert (said.told, said.added, said.by_taps) == (f("key") + f("asked") + 15 - 22, 16 + f("value") - f("added"), f("again") - f("summed"))
    assert (said.to_table, said.by_curve, said.to_stream) == (f("summed") - 11, 16, (f("added") - stream, f("summed") - stream))
    assert shifts.of({key: value for key, value in arrays.items() if key != "table"}).table is None
