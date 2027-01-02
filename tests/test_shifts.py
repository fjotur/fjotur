"""A model's shifts, worked out once (``fjotur.engines.whole.shifts``), are the differences of grids the
model is defined by, and each core hands on exactly those: none adds grids up for itself.

Skipped only where torch or numpy is missing.
"""

import ctypes
import dataclasses

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

from test_integer_forward import FORMATS, exported, exported_choosing, exported_in_runs, exported_several_streams, exported_several_streams_in_runs, exported_with_a_table, lib, loaded, pool  # noqa: E402, F401  (it puts the spec's folder on the path)

import integer_spec  # noqa: E402, I001

from fjotur.engines.whole import card, forward, shifts  # noqa: E402

KINDS = ("g_attn", "g_mlp", "q", "k", "v", "o_in", "gate", "up", "curve", "down_in", "x_attn", "x_mlp", "G_attn", "G_mlp")


def grids(layers, seed, own_scores):
    """A file's grids and nothing else: every kind on a grid of its own in every layer, some of them 0, some
    below it, some above, so that no two shifts are the same number by chance; and none so far from another that
    a step's numbers would have no room to be shifted between them (a file like that is refused)."""
    made = np.random.default_rng(seed)
    some = lambda count: np.where(made.random(count) < 0.15, 0, made.integers(-4, 9, count))  # noqa: E731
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
        a.update({f"shared_{kind}.f": made.integers(-4, 9, layers) for kind in integer_spec.SHARED})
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
    # Each place has room for the numbers of its own steps, by their sizes as written out here: a stream over its
    # root (31 bits) onto its grid, by a shift between 10 and 35 less the grid: the grid 41 at most; then with its
    # gains (a value of at most 32767 times the largest gain the file has there); the narrow product's sums (15 bits)
    # onto the grid of the sigmoid's table, 11: up by 47 places at most; the four streams weighed and added up (31
    # bits and 3 more), shifted by 16 + 2 + hc.g less the grid the step reads on: up by 28 at most.
    place, reads_on = 3, f("g_mlp", 1)

    def at(key, number, more=None):
        grid = np.array(arrays[key]).astype(np.int64)
        grid[place] = number
        return shifts.of({**arrays, key: grid, **(more or {})}).mixings[place]

    assert at("hc.low.f", 11 - 47).to_table == -47 and at("hc.x.f", 41).bare == 41
    with pytest.raises(ValueError, match="place 3: the narrow product's sums.*shifted by -48 places"):
        at("hc.low.f", 11 - 48)
    with pytest.raises(ValueError, match="place 3: a stream over its root"):
        at("hc.x.f", 42)
    small = {"hc.G": np.where(np.arange(np.asarray(arrays["hc.G"]).size).reshape(np.asarray(arrays["hc.G"]).shape) % 5, 3, -1000)}
    least = f("hc.g", place) - f("hc.x", place) - 38  # (32767 * 1000 * 2^38 is below 2^63, and twice that is not)
    assert at("hc.G.f", least, small).by == -38
    with pytest.raises(ValueError, match="place 3: a stream with its gains.*shifted by -39 places"):
        at("hc.G.f", least - 1, small)
    assert at("hc.g.f", reads_on - 18 - 28, {"hc.G.f": np.array(arrays["hc.G.f"]) - 40}).read == -28  # (its gains' scale moved with it: that shift stays where it has room)
    with pytest.raises(ValueError, match="place 3: the streams weighed and added up.*shifted by -29 places"):
        at("hc.g.f", reads_on - 18 - 29, {"hc.G.f": np.array(arrays["hc.G.f"]) - 40})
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
    reference refuses it by. That limit is reckoned for keys of 128 numbers; the sum's room is asked for the key's
    width the file says, at both ends of the shift (a matrix not halved, and one halved as often as it can be), so a
    file of wider keys that reads as fine as the limit lets it is refused too."""
    assert shifts.FINEST_READ == integer_spec.FINEST_READ and shifts.FADE == integer_spec.FADE and shifts.MATRIX == integer_spec.KINDS.index("a matrix kept")
    arrays = dict(exported["runs of 16"])
    count = int(arrays["shape"][0])
    grids = {name + ".f": np.full(count, 12) for name in ("q_sum", "k_sum", "v_sum", "z", "value", "read")}
    kept = {**arrays, **grids, "kinds": np.array([2] + [0] * (count - 1)), "0.read.gain.f": np.array([9]), "kept": np.array([2, 4, 16, 24])}
    of = shifts.of(kept).layers[0]
    assert of.kind == shifts.MATRIX and of.matrix.finer_read == 0 and shifts.of(kept).layers[1].matrix is None
    assert shifts.of({**kept, "read.f": np.full(count, 12 - shifts.FINEST_READ)}).layers[0].matrix.finer_read == shifts.FINEST_READ
    with pytest.raises(ValueError, match="do not fit 64 bits"):
        shifts.of({**kept, "read.f": np.full(count, 13 - shifts.FINEST_READ)})
    # A column of the matrix (numbers of 32 bits) summed against a query of length one is shifted by 25 places and
    # by how much finer a value's grid is than what is read, less up to 12 halvings of the matrix: up by 13 places
    # where what is read is 26 bits finer. The sum is 2^31 times what a query's sizes add up to: for a key of 128
    # numbers 401,920 at most (12 * 33,280 and 20 a number more), and 2^31 * 401,920 * 2^13 is under 2^63; for one
    # of 256 numbers 537,600, which has room for 12 places up and not for 13.
    assert shifts.COARSEST == integer_spec.COARSEST == 12 and shifts.FINEST_READ == -26
    assert [shifts.length_one_most(wide) for wide in (0, 1, 2, 16, 128, 256, 1024)] == [0, 32767, 65534, 133440, 401920, 537600, 1085440]
    assert 2**31 * 401920 * 2**13 < 2**63 < 2**31 * 401920 * 2**14 and 2**31 * 537600 * 2**12 < 2**63 < 2**31 * 537600 * 2**13
    sizes = lambda key_wide: {"kept": np.array([2, 4, key_wide, 24])}  # noqa: E731
    finest = {"read.f": np.full(count, 12 - shifts.FINEST_READ)}
    assert all(shifts.of({**kept, **finest, **sizes(key_wide)}).layers[0].matrix.finer_read == -26 for key_wide in (16, 128))
    assert shifts.of({**kept, **sizes(256), "read.f": np.full(count, 12 + 25)}).layers[0].matrix.finer_read == -25
    with pytest.raises(ValueError, match=r"layer 0: a column of its matrix summed against a query, the matrix halved 12 times .*as much as 1154487209164800 .*shifted by -13 places"):
        shifts.of({**kept, **finest, **sizes(256)})
    assert 2**31 * 537600 == 1154487209164800
    with pytest.raises(ValueError, match="layer 0: it keeps a matrix, and the file does not say such layers' sizes"):
        shifts.of({key: value for key, value in kept.items() if key != "kept"})
    # And down: where what is read is 38 bits coarser the sum is shifted down by 63 places, half of the last (2^62)
    # added first. A key of 80,000,000 numbers (their sizes add up to 1,897,689,600 at most: 8,945 * 33,280 and 20 a
    # number more) leaves that room, and one of 110,000,000 (2,549,073,920) does not while the matrix is not halved;
    # halved 12 times, it is shifted by 51 places and has room.
    coarse = {"read.f": np.full(count, 12 - 38)}
    assert [shifts.length_one_most(wide) for wide in (80_000_000, 110_000_000)] == [1897689600, 2549073920] == [8945 * 33280 + 20 * 80_000_000, 10489 * 33280 + 20 * 110_000_000]
    assert 2**31 * 1897689600 + 2**62 < 2**63 < 2**31 * 2549073920 + 2**62 and 2**31 * 2549073920 + 2**50 < 2**63
    assert shifts.of({**kept, **coarse, **sizes(80_000_000)}).layers[0].matrix.finer_read == 38
    with pytest.raises(ValueError, match=r"the matrix halved 0 times .*shifted by 63 places"):
        shifts.of({**kept, **coarse, **sizes(110_000_000)})
    # its values through their sigmoid (39 bits) go onto the grid they are kept on by 16 + v_sum - value: up by 23 places at most
    def kept_on(value):
        return shifts.of({**kept, "value.f": np.full(count, value), "read.f": np.full(count, value)}).layers[0].matrix

    assert kept_on(12 + 16 + 23).by_value == -23
    with pytest.raises(ValueError, match="layer 0: its values through their sigmoid.*shifted by -24 places"):
        kept_on(12 + 16 + 24)
    # its queries and keys summed over positions (23 bits) go onto the grid of the sigmoid's table, 11: up by 39 places at most
    for place, name in enumerate(("q_sum", "k_sum")):
        assert shifts.of({**kept, name + ".f": np.full(count, 11 - 39)}).layers[0].matrix.to_table[place] == -39
        with pytest.raises(ValueError, match="layer 0: its .* summed over positions.*shifted by -40 places"):
            shifts.of({**kept, name + ".f": np.full(count, 11 - 40)})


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
    # The step's own shifts have room for its numbers, by their sizes as written out here: a row over its root (31
    # bits) onto its grid, the grid 41 at most; a value by its share (31 bits), shifted by 16 + value - added: up by
    # 31 places at most; what goes into the stream beside another (17 bits), by its grid less the stream's: up by 45.

    def at(kind, number):
        return shifts.of({**arrays, f"table.{kind}.f": np.array([number])}).table

    for kind in ("key", "asked", "again"):
        assert at(kind + "_x", 41).bare[kind] == 41
        with pytest.raises(ValueError, match=f"what is read from a table before layer 1: its {kind} over its root"):
            at(kind + "_x", 42)
    small = {f"1.table.{kind}.G": np.where(np.arange(np.asarray(arrays[f"1.table.{kind}.G"]).size) % 3, 7, -1000) for kind in ("key", "asked", "again")}
    for kind in ("key", "asked", "again"):  # (with gains of 1000 at most: 32767 * 1000 * 2^38 is below 2^63, and twice that is not)
        assert shifts.of({**arrays, **small, f"1.table.{kind}.G.f": np.array([gain(kind) - said.by[kind] - 38])}).table.by[kind] == -38
        with pytest.raises(ValueError, match=f"its {kind} with its gains.*shifted by -39 places"):
            shifts.of({**arrays, **small, f"1.table.{kind}.G.f": np.array([gain(kind) - said.by[kind] - 39])})
    assert at("added", 16 + f("value") + 31).added == -31
    with pytest.raises(ValueError, match="a value by its share.*shifted by -32 places"):
        at("added", 16 + f("value") + 32)
    assert at("added", stream - 45).to_stream[0] == -45
    with pytest.raises(ValueError, match="what goes into the stream.*shifted by -46 places"):
        at("added", stream - 46)
    # What was summed over positions (15 bits) goes onto the grid of the sigmoid's table, 11: up by 47 places at most
    # (seen where the stream's grid is low enough for that to run out of room first); a key against what was asked,
    # as many products of two values as the model is wide, times the root the file says, 2^12: 64 * 32767^2 * 4096 is
    # below 2^48, and is shifted by key + asked + 15 - 22: up by 15 places at most.
    assert int(arrays["shape"][1]) == 64 and int(arrays["1.table.root"][0]) == 4096 and 64 * 32767**2 * 4096 * 2**15 < 2**63 < 64 * 32767**2 * 4096 * 2**16
    low = np.array(arrays["resid.f"])
    low[2] = 0
    assert shifts.of({**arrays, "resid.f": low, "table.summed.f": np.array([11 - 47])}).table.to_table == -47
    with pytest.raises(ValueError, match="summed over positions onto the grid of the sigmoid's table.*shifted by -48 places"):
        shifts.of({**arrays, "resid.f": low, "table.summed.f": np.array([11 - 48])})
    assert at("key", 22 - 15 - f("asked") - 15).told == -15
    with pytest.raises(ValueError, match="a key against what was asked.*shifted by -16 places"):
        at("key", 22 - 15 - f("asked") - 16)


def test_where_positions_are_chosen_the_small_queries_and_keys_have_room(exported_choosing):  # noqa: F811
    """A small query against a group's key, as many products of two values as the model is wide, is below 2^36 at
    a width of 64: up by 27 places at most; a small query or key of length one with its gains (at most 1000
    here): up by 38."""
    arrays = exported_choosing
    n = next(n for n in range(int(arrays["shape"][0])) if f"{n}.choose.q.gain" in arrays)
    chooses = shifts.of(arrays).layers[n]
    assert "choose.f" in arrays and int(arrays["shape"][1]) == 64 and 64 * 32767**2 * 2**27 < 2**63 < 64 * 32767**2 * 2**28

    def chosen(key, moved, more=None):
        grid = np.array(arrays[key]).astype(np.int64)
        grid[n if key == "choose.f" else 0] += moved
        return shifts.of({**arrays, key: grid, **(more or {})}).layers[n]

    assert chosen("choose.f", chooses.by_choose + 27).by_choose == -27
    with pytest.raises(ValueError, match=f"layer {n}: a small query against a group's key.*shifted by -28 places"):
        chosen("choose.f", chooses.by_choose + 28)
    for which, was in (("q", chooses.by_gain_cq), ("k", chooses.by_gain_ck)):
        small = {f"{n}.choose.{which}.gain": np.where(np.arange(np.asarray(arrays[f"{n}.choose.{which}.gain"]).size) % 3, 7, -1000)}
        assert getattr(chosen(f"{n}.choose.{which}.gain.f", -was - 38, small), "by_gain_c" + which) == -38
        with pytest.raises(ValueError, match=f"layer {n}: a small (query|key) of length one with its gains.*shifted by -39 places"):
            chosen(f"{n}.choose.{which}.gain.f", -was - 39, small)


def with_a_mixture(layers, shared):
    a = grids(layers, 9, False)
    made = np.random.default_rng(10)
    a.update({"moe": np.array([6, 2, 0, 1] if shared else [6, 2, 1]), "route.f": made.integers(3, 14, layers)})
    if shared:
        a.update({f"shared_{kind}.f": made.integers(-4, 9, layers) for kind in integer_spec.SHARED})
    return a


@pytest.mark.parametrize("made", [lambda: grids(3, 5, False), lambda: grids(3, 5, True), lambda: with_a_mixture(3, False), lambda: with_a_mixture(3, True)],
                         ids=["scores on the usual grid", "scores on grids of their own", "a mixture of experts", "a mixture with an expert every position goes through"])
def test_a_grid_far_from_the_others_is_refused_whichever_it_is(made):
    """Every grid a file says, set far either way (past what a core shifts by, past the 32 bits a core is handed a
    shift in, at the ends of 64 bits), in every layer or in the first: the file is refused as no model's. None is
    read with a shift cut short, and none makes the reckoning itself run past 64 bits."""
    arrays = made()
    assert shifts.of(arrays) is not None
    keys = sorted(key for key in arrays if key.endswith(".f"))
    assert len(keys) >= 18
    for key in keys:
        for number in (-(2**63), -(2**32) - 3, -200, 200, 2**32 + 3, 2**63 - 1):
            for everywhere in (True, False):
                far = np.array(arrays[key]).astype(np.int64)
                far[... if everywhere else 0] = number
                with pytest.raises(ValueError, match="not a model's"):
                    shifts.of({**arrays, key: far})


def test_a_layers_shifts_run_out_of_room_where_64_bits_do():
    """Every grid at nothing but one: the ends between which that one is taken, written out here from the size of
    the number each step shifts (not from the module): the least and the most it is accepted at, and refused one
    past either.

    - "v.f": the values a head's keys give, weighed, come to 46 bits (a value of 15 bits, weights that add up to
      under 2^31), and are shifted by 16 + v - o_in: up by 16 places at most, down by 63.
    - "curve.f": a curve's value times an up's is 30 bits, shifted by curve + up - down_in: up by 32 at most.
    - "x_attn.f": the stream over its root, 31 bits, goes onto this grid by a shift between 10 and 35 less the
      grid, up by 31 places at most and down by 63; and with its gain (a value of at most 32767 times a gain of at
      most 2^19, where the file has no gains to look at) by x + G - g, up by 29 at most.
    - "G_mlp.f": with its gain alone, up by 29; and with gains of 1000 at most in the file, up by 38.
    - "resid.f" after a layer's attention: the stream, 31 bits, is brought there from the grid before and from
      there to the grid after, up by 31 places at most either time."""
    layers = 2
    nothing = {kind + ".f": np.zeros(layers, dtype=np.int64) for kind in KINDS}
    nothing.update({"shape": np.array([layers, 64, 4, 2]), "resid.f": np.zeros(2 * layers + 1, dtype=np.int64),
                    "x_last.f": np.zeros(1, dtype=np.int64), "G_last.f": np.zeros(1, dtype=np.int64), "g_last.f": np.zeros(1, dtype=np.int64)})
    assert shifts.of(nothing).layers[0].by_mixed == 16
    for (key, place), (least, most) in {("v.f", 0): (-32, 47), ("curve.f", 1): (-32, 63), ("x_attn.f", 0): (-28, 41), ("G_mlp.f", 1): (-29, 63), ("resid.f", 1): (-31, 31)}.items():
        def at(number, key=key, place=place):
            grid = nothing[key].copy()
            grid[place] = number
            return shifts.of({**nothing, key: grid})

        assert at(least) is not None and at(most) is not None, key
        for past in (least - 1, most + 1):
            with pytest.raises(ValueError, match="not a model's"):
                at(past)
    small = {**nothing, "G_mlp": np.stack([np.full(64, 2**19), np.where(np.arange(64) % 7, 3, -1000)])}  # (the first layer's are larger: each layer by its own)
    assert 32767 * 1000 * 2**38 < 2**63 < 32767 * 1000 * 2**39
    assert shifts.of({**small, "G_mlp.f": np.array([0, -38])}).layers[1].by_mlp == -38
    with pytest.raises(ValueError, match="layer 1: the stream before its feed-forward step with its gains.*not a model's"):
        shifts.of({**small, "G_mlp.f": np.array([0, -39])})
    # a gain is 2^19 at most either way, whichever array of the file it is in and whether a step here looks at it
    for name in ("G_mlp", "G_back_attn", "G_beside_dense", "1.q.gain", "0.choose.k.gain", "1.read.gain", "hc.G", "0.table.key.G", "enter.token.G"):
        assert shifts.a_gain(name) and not shifts.a_gain(name + ".f")
        shifts.refuse_gains({name: np.array([[2**19, -(2**19)], [0, 7]])})
        for past in (2**19 + 1, -(2**19) - 1, 2**31, -(2**63)):
            with pytest.raises(ValueError, match=f"{name}: a gain of {abs(past)} either way"):
                shifts.refuse_gains({name: np.array([[3, past], [0, 7]])})
    assert not any(shifts.a_gain(name) for name in ("g_attn.f", "resid.f", "0.q.w", "gate", "floor_mlp", "1.fade.A", "embed.f", "shape", "0.taps.f", "G"))
    with pytest.raises(ValueError, match="G_back_attn: a gain of 524289 either way"):  # (and it is asked where a file's shifts are reckoned)
        shifts.of({**nothing, "G_back_attn": np.where(np.arange(layers * 64).reshape(layers, 64) == 70, 2**19 + 1, 5)})
    shifts.refuse_gains({"1.fade.A": np.array([2**31 - 1, -(2**31)])})
    for past in (2**31, -(2**31) - 1):
        with pytest.raises(ValueError, match="1.fade.A: a number past the 32 bits"):
            shifts.refuse_gains({"1.fade.A": np.array([0, past])})


def test_a_column_of_a_row_rounded_once_may_have_any_shift_32_bits_hold():
    """Where a row goes to its gains as the division leaves it, each column's shift is taken by a step that takes
    any (one past 62 places leaves nothing, or the limit): a file may say any scale for a column's gain. Every
    other shift is one a core does, -62 to 63."""

    @dataclasses.dataclass(frozen=True)
    class Said:
        by_attn: int
        each_attn: tuple

    shifts.refuse_shifts_past_a_core(Said(63, (100, -100, 2**31 - 1, -(2**31))))
    shifts.refuse_shifts_past_a_core(Said(-62, ()))
    for of in (Said(64, ()), Said(-63, ()), Said(0, (0, 2**31)), Said(0, (-(2**31) - 1,))):
        with pytest.raises(ValueError, match="not a model's"):
            shifts.refuse_shifts_past_a_core(of)

    # Where the router of a dense step beside experts reads the stream, the core adds the row's own places to the
    # column's in 32 bits: 29, less the root's (0 at the least), and the row's (18 at most, of a row of 32 bits).
    # 2,147,483,600 and 47 more are the last 32 bits hold; the other readings add theirs in 64.
    @dataclasses.dataclass(frozen=True)
    class Beside:
        asked: tuple
        read: tuple

    @dataclasses.dataclass(frozen=True)
    class Layer:
        beside: Beside

    @dataclasses.dataclass(frozen=True)
    class Model:
        layers: tuple

    shifts.refuse_shifts_past_a_core(Model((Layer(Beside((2147483600, -(2**31)), (2**31 - 1, -(2**31)))),)))
    with pytest.raises(ValueError, match=r"a shift of 2147483601 places \(the steps' layers\[0\]\.beside\.asked\[1\]\), past the 32 bits"):
        shifts.refuse_shifts_past_a_core(Model((Layer(Beside((0, 2147483601), (0, 0))),)))
    assert 2147483600 + 29 + 18 == 2**31 - 1


def test_a_tokens_row_and_a_products_rows_have_room_for_their_own_shifts():
    """A token's row (weights of 23 bits at most) is shifted by its own grid less the stream's first: up by 39 places at most. A row of a
    product whose sums are shifted by the row's grid and the step's shift together, less what a position takes off
    again: every row has room both ways. Grids too far to be added up in 64 bits are refused, not wrapped round."""
    assert shifts.of_tokens(np.array([-39, 0, 63]), 0).tolist() == [-39, 0, 63] and shifts.of_tokens(np.array([5, 7]), 9).tolist() == [-4, -2]
    for grid, first in ((-40, 0), (64, 0), (0, 40), (2**63 - 1, -(2**62)), (-(2**63), 2**62), (2**63 - 1, -1)):
        with pytest.raises(ValueError, match="not a model's"):
            shifts.of_tokens(np.array([0, grid]), first)
    reach = 64 * 127 * 32767  # (under 2^28)
    assert shifts.of_rows("a product", np.array([3, -30, 60]), 3, reach).tolist() == [6, -27, 63]
    assert shifts.of_rows("a product", np.array([3, -18]), 0, reach, taken=17).tolist() == [3, -18]  # (up by 35 places at most, less 17: 28 bits have room)
    assert shifts.of_rows("a product", np.array([1, 2, 3]), np.array([10, 20, 30]), reach).tolist() == [11, 22, 33]
    for grids_, own, taken in (([3, -36], 0, 0), ([3, -19], 0, 17), ([61], 3, 0), ([-45], -1, 17), ([2**40], 0, 0), ([-(2**63)], 5, 0), ([2**63 - 1], 5, 0),
                               ([-(2**63)], -5, 0), ([2**63 - 1], -63, 17)):
        with pytest.raises(ValueError, match="not a model's"):
            shifts.of_rows("a product", np.array(grids_), own, reach, taken=taken)
    # (a number of 62 bits shifted down by 63 places has half of the last place added first, which 64 bits have no room for)
    shifts.refuse_shift_without_room("a number", 62, 62)
    shifts.refuse_shift_without_room("a number", 30, -32)
    for bits, by in ((62, 63), (30, -33), (62, -1), (10, 64), (10, -63)):
        with pytest.raises(ValueError, match="not a model's"):
            shifts.refuse_shift_without_room("a number", bits, by)
    # ... and for what the step that takes the sums does with them: in a model of one stream, added to the stream
    assert (shifts.room_after("3.o", 1), shifts.room_after("12.down", 1), shifts.room_after("3.o", 4), shifts.room_after("12.down", 2)) == (2, 2, 1, 1)
    assert all(shifts.room_after(name, streams) == 1 for name in ("3.q", "3.e2.down", "hc3.down", "scores", "embed", "3.table.key", "o") for streams in (1, 4))
    by = np.array([-30, 4])
    forward.by_runs.refuse_without_room("a product", 2**31, by)
    forward.by_runs.refuse_without_room("a product", 2**31, by, times=2)  # (2^32, up by 30 places: below 2^63)
    with pytest.raises(ValueError, match="row 0's sum"):
        forward.by_runs.refuse_without_room("a product", 2**31, by, times=2**17)
    with pytest.raises(ValueError, match="needs room for 131072 times that"):
        forward.by_runs.refuse_without_room("a product", 2**47, np.array([20]), times=2**17)
    # What multiplies a sum, a stream's share and the shift after it are whole numbers of any size while they are
    # reckoned with: given as numbers of 64 bits, they are held to the same limits (a product of two of those wraps
    # round), and a number that is not whole is none of them.
    for times in (4, np.int64(4), np.uint8(4), np.int32(4)):
        with pytest.raises(ValueError, match="needs room for 4 times that"):
            forward.by_runs.refuse_without_room("a product", 2**62, np.array([-1, 0]), times=times)
    with pytest.raises(ValueError, match="needs room for 8 times that"):
        forward.by_runs.refuse_without_room("a product", 2**61, np.array([0, 0]), times=np.int64(8))
    for shared, back in ((2**16, 21), (np.int64(2**16), np.int64(21)), (np.uint32(2**16), np.int8(21))):
        forward.by_runs.refuse_without_room("a product", 2**40, np.array([10, 12]), shared=shared, back=back)
        with pytest.raises(ValueError, match="a stream's share of it"):
            forward.by_runs.refuse_without_room("a product", 2**60, np.array([1, 1]), shared=shared, back=back)
    with pytest.raises(ValueError, match="shifted by 64 places"):
        forward.by_runs.refuse_without_room("a product", 2**40, np.array([10, 12]), shared=np.int64(2), back=np.int64(64))
    for other in ({"times": 2.0}, {"times": 2.5}, {"shared": 2.0}, {"back": 1.5}, {"times": "2"}, {"times": None}, {"times": np.float64(2)},
                  {"times": True}, {"shared": True}, {"back": False}, {"times": np.bool_(True)}):
        with pytest.raises(TypeError):
            forward.by_runs.refuse_without_room("a product", 5, np.array([3, 3]), **other)
    # A size is never below nothing. One that is (reckoned from a width a file says so) would be a large number in
    # the 64 bits without a sign the sizes are added up in, which a bias brings round to a small one: refused as it comes.
    for reach, bias in ((-1, np.array([1])), (-(2**20), None), (np.array([5, -3]), np.array([0, 3]))):
        with pytest.raises(ValueError, match="below nothing.*not a model's"):
            forward.by_runs.refuse_without_room("a product", reach, np.full(np.size(reach), 4), bias)


@pytest.mark.parametrize("kept", ["as they come", "in runs"])
def test_both_cores_ask_room_for_the_stream_a_layers_last_sums_are_added_to(exported, exported_in_runs, exported_with_a_table, exported_several_streams,  # noqa: F811
                                                                            exported_several_streams_in_runs, lib, pool, monkeypatch, kept):  # noqa: F811
    """Each core, as it opens a model of one stream, asks for every layer's last product of each step room for
    twice its sums (the stream they are added to), and for every other product room for the sums alone: of a
    model whose matrices are kept as they come, and of one that keeps them in runs. Of a model that reads a
    table by its tokens, each asks room for the rows of the table's taps. Of a model of several streams, each asks
    for what a layer's attention makes room, once it is shifted, for a stream's share of it (2^16 at most) and the
    21 places that is then shifted down by, and for no other product."""
    arrays = exported["runs of 16"] if kept == "as they come" else exported_in_runs
    assert (len(forward.by_runs.names(arrays)) > 0) == (kept == "in runs")
    layers, really = int(arrays["shape"][0]), forward.by_runs.refuse_without_room
    asked = {}

    def recording(name, reach, by, bias=None, times=1, shared=1, back=0):
        asked.setdefault(name, set()).add((times, shared, back))
        really(name, reach, by, bias, times, shared, back)

    monkeypatch.setattr(forward.by_runs, "refuse_without_room", recording)
    monkeypatch.setattr(shifts, "refuse_without_room", recording)
    its_own = forward.Checked.without_room  # (the processor's core asks its compiled library, which asks for the same)

    def recording_its_own(self, name, reach, by, bias=None, times=1, shared=1, back=0):
        asked.setdefault(name, set()).add((times, shared, back))
        its_own(self, name, reach, by, bias, times, shared, back)

    monkeypatch.setattr(forward.Checked, "without_room", recording_its_own)
    for core in ("a processor's", "a card's"):
        asked.clear()
        if core == "a processor's":
            loaded(arrays, lib, pool)
        else:
            model = card.Card("cpu", kept=None).open(arrays)
            for piece in [*range(model.layers), "table", "scores"]:
                model.hold(piece)
        last = {f"{n}.{short}" for n in range(layers) for short in ("o", "down")}
        assert last <= set(asked) and all(asked[name] == {(2, 1, 0)} for name in last), (core, {name: asked.get(name) for name in last})
        others = {name: times for name, times in asked.items() if name not in last}
        assert {f"{n}.{short}" for n in range(layers) for short in ("q", "up")} <= set(others) and all(times == {(1, 1, 0)} for times in others.values()), (core, others)
        asked.clear()
        if core == "a processor's":
            loaded(exported_with_a_table, lib, pool)
        else:
            model = card.Card("cpu", kept=None).open(exported_with_a_table)
            for piece in [*range(model.layers), "table", "scores"]:
                model.hold(piece)
        assert [name for name in asked if name.endswith(".table.taps")] == [f"{int(exported_with_a_table['table'][0])}.table.taps"], (core, sorted(asked))
        several = exported_several_streams if kept == "as they come" else exported_several_streams_in_runs
        assert (len(forward.by_runs.names(several)) > 0) == (kept == "in runs")
        asked.clear()
        if core == "a processor's":
            loaded(several, lib, pool)
        else:
            model = card.Card("cpu", kept=None).open(several)
            for piece in [*range(model.layers), "table", "scores"]:
                model.hold(piece)
        back = {name for name in asked if name.split(".")[0].isdigit() and name.split(".", 1)[1] in ("o", "down")}  # (a step of experts has no "down" of its own)
        assert {f"{n}.o" for n in range(int(several["shape"][0]))} <= back and all(asked[name] == {(1, 2**16, 21)} for name in back), (core, {name: asked[name] for name in back})
        assert len(asked) > len(back) and all(how == {(1, 1, 0)} for name, how in asked.items() if name not in back), (core, {n: h for n, h in asked.items() if h != {(1, 1, 0)}})
        assert shifts.of(several).back == 21 and shifts.of(arrays).back == 0  # (the places a core shifts a stream's share by are the ones asked room for)


def test_a_sum_that_goes_back_to_several_streams_has_room_for_a_streams_share_of_it():
    """Where what a step makes goes back to several streams, each takes it times its share, 2^16 at most, and shifts
    that down by 21 places, half of the last place (2^20) added first: a row's sum, shifted and rounded as the cores
    do it, has room for both in 64 bits, or the file is refused. The ends are written out:
    140,737,488,355,311 * 65,536 + 1,048,576 is 2^63 - 65,536, and one more makes it 2^63."""
    ask, share = shifts.refuse_without_room, 2**16
    refused = "has no room to be multiplied by a stream's share of it"
    assert 140737488355311 * 65536 + 1048576 == 2**63 - 65536 and 140737488355312 * 65536 + 1048576 == 2**63
    ask("3.o", 140737488355311, 0, shared=share, back=21)
    with pytest.raises(ValueError, match=rf"3\.o: row 0's sum, as much as 140737488355312 once it is shifted by 0 places, {refused} \(up to 65536\) and shifted by 21 places in 64 bits"):
        ask("3.o", 140737488355312, 0, shared=share, back=21)
    # shifted down, half of the last place is added first: (2^51 - 265 + 8) >> 4 is 140,737,488,355,311
    assert (2**51 - 265 + 8) >> 4 == 140737488355311 and (2**51 - 264 + 8) >> 4 == 140737488355312
    ask("3.o", 2**51 - 265, 4, shared=share, back=21)
    with pytest.raises(ValueError, match=rf"as much as 140737488355312 once it is shifted by 4 places, {refused}"):
        ask("3.o", 2**51 - 264, 4, shared=share, back=21)
    assert (2**44 - 3) * 8 == 140737488355304 and (2**44 - 2) * 8 == 140737488355312  # shifted up
    ask("3.o", 2**44 - 3, -3, shared=share, back=21)
    with pytest.raises(ValueError, match=rf"once it is shifted by -3 places, {refused}"):
        ask("3.o", 2**44 - 2, -3, shared=share, back=21)
    ask("3.o", 140737488355301, 0, np.array([-10]), shared=share, back=21)  # a bias is part of the sum, whichever way it goes
    with pytest.raises(ValueError, match=refused):
        ask("3.o", 140737488355301, 0, np.array([-11]), shared=share, back=21)
    with pytest.raises(ValueError, match=rf"3\.o: row 1's sum.*once it is shifted by 0 places, {refused}"):  # each row by its own shift
        ask("3.o", np.array([2**51 - 265, 140737488355312]), np.array([4, 0]), shared=share, back=21)
    # The shift after the share, whichever it is: down by one place, the half is 1 and (2^47 - 1) * 2^16 + 1 is the
    # last that fits; by none, or up, what is left is added to a stream's number of 2^62 at most, so it is below
    # 2^62 itself: (2^46 - 1) * 2^16, or (2^44 - 1) * 2^16 * 4.
    for back, last in ((1, 2**47 - 1), (0, 2**46 - 1), (-2, 2**44 - 1), (63, 2**46 - 1), (22, 2**47 - 33)):
        ask("3.o", last, 0, shared=share, back=back)
        with pytest.raises(ValueError, match=rf"{refused} \(up to 65536\) and shifted by {back} places"):
            ask("3.o", last + 1, 0, shared=share, back=back)
    assert (2**47 - 1) * 2**16 + 1 < 2**63 <= 2**47 * 2**16 + 1 and (2**46 - 1) * 2**16 + 2**62 < 2**63 <= 2**46 * 2**16 + 2**62
    assert (2**46 - 1) * 2**16 + 2**62 < 2**63 <= 2**46 * 2**16 + 2**62 and (2**47 - 33) * 2**16 + 2**21 < 2**63 <= (2**47 - 32) * 2**16 + 2**21
    for back in (64, -63):
        with pytest.raises(ValueError, match=rf"a stream's share of a row's sum is shifted by {back} places"):
            ask("3.o", 5, 0, shared=share, back=back)
    ask("3.o", 2**62, 0)  # (what goes back to nothing is asked no such room)
    ask("3.o", 2**62, 0, back=21)
    names = (("3.o", 4), ("3.down", 2), ("3.o", 1), ("3.down", 1), ("3.e0.down", 4), ("3.shared.down", 4), ("hc2.down", 4), ("3.q", 4), ("3.table.taps", 4))
    assert [shifts.shared_after(name, streams) for name, streams in names] == [(65536, 21), (65536, 21), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0), (1, 0)]
    assert shifts.BACK == 21


def test_the_experts_added_up_have_room_whatever_a_file_says():
    """What an expert makes is cut off at the stream's limit, 6 bits finer and 8 past it; the chosen ones count for
    2^16 and one part in 2048 more together at most, an expert every position goes through for 2^16 more; the sum
    is shifted down by places the program fixes (22, or 16 where it goes back to several streams, each taking it
    times its share). None of that is a file's to say, and all of it has room in 64 bits."""
    assert shifts.expert_most(shifts.REACH) == (2**23 - 1) * 2**14 == 137438937088
    assert [shifts.of(with_a_mixture(3, shared)).layers[0].mixture.joined for shared in (False, True)] == [22, 22]
    assert {shifts.of(with_a_mixture(3, shared)).layers[0].mixture.reach for shared in (False, True)} == {8}
    added_up = 137438937088 * (65536 + 32 + 65536)
    assert added_up == 18018794407985152 < 2**55
    assert ((added_up + 2**15) >> 16) * 2**16 < 2**55  # what goes back to one of several streams
    assert ((added_up + 2**21) >> 22) + 2**62 < 2**63  # what is added to the one stream, itself shifted with room (``OF_A_STREAM``)


def test_what_enters_a_layer_for_guessing_has_room_for_its_shifts_too():
    """Its two rows (a token's and the streams') go over their roots and take gains as a model's stream does: the
    same ends, hard-written (a grid for the row over its root up to 41; with gains as large as one may be, up by 29
    places at most), and each with the gains that are its own."""
    said = {"enter.kind": np.array([shifts.ENTERING]), "resid.f": np.zeros(3, dtype=np.int64), "enter.in.f": np.zeros(3, dtype=np.int64),
            **{"enter." + what: np.zeros(2, dtype=np.int64) for what in ("x.f", "G.f", "g.f")}}
    assert shifts.entering_said(said).by == (0, 0) and shifts.entering_said({"shape": np.array([1])}) is None

    def at(key, place, number):
        grid = said[key].copy()
        grid[place] = number
        return shifts.entering_said({**said, key: grid})

    assert at("enter.x.f", 1, 41).bare == (0, 41) and at("enter.G.f", 1, -29).by == (0, -29) and at("enter.G.f", 0, 63).by == (63, 0)
    for key, place, number in (("enter.x.f", 1, 42), ("enter.G.f", 1, -30), ("enter.G.f", 0, 64), ("enter.x.f", 0, 2**40), ("enter.G.f", 1, -(2**63)), ("enter.in.f", 0, 2**33)):
        with pytest.raises(ValueError, match="not a model's"):
            at(key, place, number)
    with pytest.raises(ValueError, match="3 grids for what enters it"):
        shifts.entering_said({**said, "enter.x.f": np.zeros(3, dtype=np.int64), "enter.G.f": np.zeros(3, dtype=np.int64), "enter.g.f": np.zeros(3, dtype=np.int64)})
    small = {**said, "enter.token.G": np.array([3, -(2**19)]), "enter.stream.G": np.array([7, -1000])}  # (the token's are larger: each row by its own)
    assert shifts.entering_said({**small, "enter.G.f": np.array([0, -38])}).by == (0, -38)
    with pytest.raises(ValueError, match="what enters the layer for guessing: the streams with its gains"):
        shifts.entering_said({**small, "enter.G.f": np.array([0, -39])})
    assert shifts.entering_said({**small, "enter.G.f": np.array([-29, 0])}).by == (-29, 0)
    with pytest.raises(ValueError, match="what enters the layer for guessing: a token's row with its gains"):
        shifts.entering_said({**small, "enter.G.f": np.array([-30, 0])})


def test_what_stands_under_a_root_comes_with_its_root():
    """The pair a file says for a root (a number, and its root rounded up, as the program that writes the files
    makes them: the root of 5 is 3, of 4 is 2 or 3, of nothing 0 or 1) is held to being one: the steps that take a
    root reckon how far to bring a row down from the second and add the first."""
    plain = grids(2, 5, False)
    for name, pairs in (("floor_attn", [[5, 3], [4, 2]]), ("0.q.floor", [4, 3]), ("floor_mlp", [[0, 0], [0, 1]]), ("1.table.floor", [[1, 1], [2**62, 2**31], [2**40 + 1, 2**20 + 1]])):
        shifts.refuse_floors({**plain, name: np.array(pairs)})
    for name, pairs in (("floor_attn", [[5, 3], [10, 3]]), ("0.q.floor", [3, 3]), ("floor_last", [[-1, 0]]), ("floor_mlp", [[0, 2]]), ("0.read.floor", [4, -2]),
                        ("enter.floor", [[2**62, 3]]), ("floor_route", [[9, 2], [9, 3]]), ("hc.floor", [5, 3, 1]), ("1.k.floor", 7)):
        with pytest.raises(ValueError, match=name + ".*not a model's"):
            shifts.refuse_floors({**plain, name: np.array(pairs)})
        with pytest.raises(ValueError, match="not a model's"):  # (asked wherever a file's shifts are)
            shifts.of({**plain, name: np.array(pairs)}, forward.COMPUTES)

