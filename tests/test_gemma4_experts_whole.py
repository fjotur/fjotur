"""Gemma 4 with experts as whole numbers (``reference/integer_spec.py``: ``DenseBesideExperts``), on a small
random model the library makes: against the float original's reading of the same model.

Which experts a position goes through is a choice, and a small random model's scores for them are often nearly
equal: a difference of a hundredth then changes the choice, and everything after it. So the arithmetic is
measured with the original's choices given, and the choices themselves are counted apart."""
import math
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reference"))
import integer_model  # noqa: E402
import integer_spec  # noqa: E402
from test_gemma4 import a_gemma4  # noqa: E402
from test_gemma4_whole import PLAIN, asking_softly, tokens, uncapped  # noqa: E402

F = torch.float64
CALIBRATION = [tokens(40, seed) for seed in range(10, 18)]


def made(directory, small=1e-6, change=None, mix=0):
    a_gemma4(directory, experts=True, change={**asking_softly(), **(change or {})}, small=small)
    torch.manual_seed(0)
    with torch.no_grad():
        model = integer_model.Model(directory)
        return model, integer_spec.whole_numbers(model, CALIBRATION, run=16, mix=mix, positions=64)[0]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("gemma4 with experts")


@pytest.fixture(scope="module")
def written(folder):
    """A small Gemma 4 with experts (saved in ``folder``): its float original, and its whole-number file."""
    return made(folder)


def read_both(model, arrays, text, own_choices=False):
    """The float original and the specification read ``text``: the original's values by site, its choices layer
    by layer and its scores; the specification's values by name, its choices and its scores. The specification
    goes through the experts the original chose, unless ``own_choices``."""
    seen, site = {}, model.site

    def keep(kind, number, x, bits):
        seen.setdefault((kind, number), x.clone())  # (an expert's sites come once for every expert: the first is kept)
        return site(kind, number, x, bits)

    reference = integer_spec.Reference(arrays)
    reference.seen, reference.feed.picked, reference.checking, model.site, model.feed.picked = [], [], True, keep, []
    try:
        with torch.no_grad():
            theirs = model.forward(text, PLAIN, at=list(range(len(text))))
            chosen = model.feed.picked
            if not own_choices:
                given = iter(chosen)
                reference.feed.choose = lambda scores: next(given)
            mine = reference.forward(text, at=list(range(len(text))))
    finally:
        model.site, model.feed.picked = site, None
    assert reference.checked
    return seen, chosen, theirs, dict(reference.seen), reference.feed.picked, mine


def first_layer(model, arrays, text):
    """How far the specification's values of the first layer's feed-forward step are from the float original's,
    with the original's choices: the largest difference over the original's largest value."""
    seen, _, _, noted, _, _ = read_both(model, arrays, text)

    def off(name, grid, kind, number=0):  # (the stream's grids and sites are numbered by place: 2 is after the first layer)
        mine, theirs = noted[name].to(F) / 2.0 ** int(arrays[grid][number]), seen[kind, number]
        return float((mine - theirs.reshape(mine.shape)).abs().max() / theirs.abs().max())

    return {"routed": off("0 routed", "route.f", "route"), "read for the experts": off("0 x_experts", "g_experts.f", "norm_experts"),
            "the experts' total": off("0 mixture", "beside_experts.f", "beside_experts_made"), "experts, normalised": off("0 beside, experts", "made_mlp.f", "beside_experts"),
            "dense, normalised": off("0 beside, dense", "made_mlp.f", "beside_dense"), "added": float((noted["0 mlp back"].to(F) / 2.0 ** int(arrays["resid.f"][2]) - seen["back_mlp", 0]).abs().max() / seen["back_mlp", 0].abs().max()),
            "stream after": off("0 stream", "resid.f", "resid", 2)}


def test_a_gemma4_with_experts_as_whole_numbers(written):
    """The file says its feed-forward step is the one with experts beside a dense step. With the experts the
    original chose, every value of the first layer's step is the original's to a few hundredths of the largest
    (8-bit weights and values, in a model 32 wide), and the scores keep up as a dense model's do. Its own
    choices are the original's at nearly every position of the first layer; where they differ, the original's
    third and fourth scores were nearly equal."""
    model, arrays = written
    assert [int(arrays[key][0]) for key in ("feed", "resid.bits", "inner", "rows", "back")] == [1, 32, 1, 1, 1] and arrays["moe"].tolist() == [8, 3, 0, 0]
    assert arrays["G_route"].shape == arrays["G_route.f"].shape == arrays["G_beside_experts"].shape == (6, model.width) and "expert_down_in.f" not in arrays
    assert np.array_equal(arrays["floor_route"], arrays["floor_mlp"]) and np.array_equal(arrays["floor_experts"], arrays["floor_mlp"])
    assert arrays["0.e7.gate.w"].shape == (12, model.width) and arrays["0.e7.down.w"].shape == (model.width, 12) and arrays["0.route.w"].shape == (8, model.width)
    worst, same, apart, best, close, gaps = {}, [0, 0], [], [0, 0], [0, 0], {True: [], False: []}
    for seed in range(30, 38):
        text = tokens(40, seed)
        for step, off in first_layer(model, arrays, text).items():
            worst[step] = max(worst.get(step, 0.0), off)
        seen, chosen, theirs, _, _, mine = read_both(model, arrays, text)
        apart.append(float((mine.to(F) / 4096 - uncapped(model, theirs)).abs().mean()))
        best = [best[0] + int((mine.argmax(-1) == theirs.argmax(-1)).sum()), best[1] + len(text)]
        _, _, _, _, picked, own = read_both(model, arrays, text, own_choices=True)
        close = [close[0] + int((own.argmax(-1) == theirs.argmax(-1)).sum()), close[1] + len(text)]
        as_theirs = (chosen[0].sort(-1).values == picked[0].sort(-1).values).all(-1)
        same = [same[0] + int(as_theirs.sum()), same[1] + len(text)]
        ranked = seen["route", 0].sort(-1, descending=True).values
        for agreed in (True, False):
            gaps[agreed] += (ranked[:, 2] - ranked[:, 3])[as_theirs == agreed].tolist()
    assert max(worst.values()) < 0.1 and worst["routed"] < 0.03 and worst["read for the experts"] < 0.03, worst
    assert sum(apart) / len(apart) < 0.2 and best[0] / best[1] > 0.85, (apart, best)
    assert same[0] / same[1] > 0.95 and close[0] / close[1] > 0.6, (same, close)
    assert not gaps[False] or max(gaps[False]) < float(np.median(gaps[True])), (gaps[False], float(np.median(gaps[True])))


def test_each_number_of_the_experts_step_decides_it(written, folder, monkeypatch):
    """What the step is made of, one thing made wrong at a time: the two normalisations' gains exchanged, the
    router reading through the experts' gains, the chosen weighted by the softmax over every expert, the
    experts' curve read from the dense step's table, an expert's own number left out of its down. Each leaves
    the first layer's values far from the original's where that thing is used."""
    model, arrays = written
    text = tokens(40, 31)
    as_written = first_layer(model, arrays, text)
    assert max(as_written.values()) < 0.1, as_written

    def with_(changed):
        return first_layer(model, {**arrays, **changed}, text)

    exchanged = with_({"G_beside_dense": arrays["G_beside_experts"], "G_beside_dense.f": arrays["G_beside_experts.f"], "G_beside_experts": arrays["G_beside_dense"], "G_beside_experts.f": arrays["G_beside_dense.f"]})
    assert exchanged["dense, normalised"] > 0.3 and exchanged["experts, normalised"] > 0.3 and exchanged["the experts' total"] == as_written["the experts' total"]
    assert with_({"G_route": arrays["G_experts"], "G_route.f": arrays["G_experts.f"]})["routed"] > 0.3
    assert with_({"G_experts": arrays["G_route"], "G_experts.f": arrays["G_route.f"]})["read for the experts"] > 0.3
    assert with_({"0.experts.curve": arrays["0.curve"]})["the experts' total"] > 0.3  # (the experts' gate and curve are on grids of their own)
    monkeypatch.setattr(integer_spec, "softmax_of_chosen", integer_spec.softmax_of_all)
    assert with_({})["the experts' total"] > 0.3
    monkeypatch.undo()
    assert first_layer(model, arrays, text) == as_written
    # The number a model multiplies an expert's weight by: a file written of the same model with every such number 1.
    numbers = [model.raw[f"layers.{layer}.router.per_expert_scale"] for layer in range(model.layers)]
    assert all(float(each.max() / each.min()) > 1.5 for each in numbers)
    torch.manual_seed(0)
    with torch.no_grad():
        other = integer_model.Model(folder)
        other.take_recorded(model.recorded())
        for layer in range(model.layers):
            other.raw[f"layers.{layer}.router.per_expert_scale"] = torch.ones_like(numbers[layer])
        without = integer_spec.whole_numbers(other, CALIBRATION, run=16, mix=0, positions=64, recorded=True)[0]
    different = [key for key in arrays if not np.array_equal(arrays[key], without[key])]
    assert different and all(".down." in key and ".e" in key for key in different), different[:5]
    assert first_layer(model, without, text)["the experts' total"] > 0.2


@pytest.mark.parametrize("mix", [0, 4])
def test_a_router_reads_the_small_columns_of_a_stream_with_a_few_large_ones(tmp_path, mix):
    """A model whose stream has three columns 300 times the rest from the first layer's attention on (what
    attention makes comes back through gains that large), whose readings' gains bring those columns down again,
    and whose router, with its flat gains, does not look at them: what a real Gemma 4's stream and gains are
    like. The router's scores are the original's as nearly as the other readings are, and its choices the
    original's at nearly every position of the first layer. With the router's reading 18 bits coarser (8 bits,
    as a product's values are where they are summed) the scores are several times as far; 10 bits coarser (16,
    as the other readings are kept) they are not yet. So too in a file whose values are mixed before they are
    narrowed (``mix``): the router's rows are summed against its reading as it is, and are the unmixed file's."""
    from test_gemma4 import WIDTH

    drawn, change, large = torch.Generator().manual_seed(77), {}, [3, 11, 20]
    for layer in range(6):
        back = torch.rand(WIDTH, generator=drawn) * 1.5 + 0.25
        back[large] *= 300
        change[f"model.layers.{layer}.post_attention_layernorm.weight"] = back
        for which in ("pre_feedforward_layernorm", "pre_feedforward_layernorm_2") + (("input_layernorm",) if layer else ()):
            gains = torch.rand(WIDTH, generator=drawn) * 1.5 + 0.25
            gains[large] /= 300
            change[f"model.layers.{layer}.{which}.weight"] = gains
        rows = torch.randn(8, WIDTH, generator=drawn) / math.sqrt(WIDTH) * 2
        rows[:, large] = 0
        change[f"model.layers.{layer}.router.proj.weight"] = rows
    model, arrays = made(tmp_path, change=change, mix=mix)
    assert int(arrays["g_route.f"][0]) > 16 and arrays["0.route.w"][:, large].any() == 0
    assert ("mix.signs" in arrays) == bool(mix) and int(arrays["values.mix"][0] if mix else 0) == mix
    in_8_bits, in_16_bits = {**arrays, "g_route.f": arrays["g_route.f"] - 18}, {**arrays, "g_route.f": arrays["g_route.f"] - 10}
    same, routed, kept_coarser, kept_to_16 = [0, 0], [], [], []
    for seed in range(30, 38):
        text = tokens(40, seed)
        seen, chosen, _, noted, _, _ = read_both(model, arrays, text)
        stream = seen["resid", 1].abs()
        assert float(stream[:, large].median() / stream.median()) > 50  # (the stream is as said)
        routed.append(first_layer(model, arrays, text)["routed"])
        kept_coarser.append(first_layer(model, in_8_bits, text)["routed"])
        kept_to_16.append(first_layer(model, in_16_bits, text)["routed"])
        _, _, _, _, picked, _ = read_both(model, arrays, text, own_choices=True)
        same = [same[0] + int((chosen[0].sort(-1).values == picked[0].sort(-1).values).all(-1).sum()), same[1] + len(text)]
    assert max(routed) < 0.1 and same[0] / same[1] > 0.95, (routed, same)
    assert sum(kept_coarser) > 3 * sum(routed) and sum(kept_to_16) < 1.2 * sum(routed), (routed, kept_coarser, kept_to_16)


def test_the_small_numbers_of_the_experts_step(tmp_path):
    """A model whose small number is as large as its rows' mean squares: each of the step's four small numbers
    decides the value it stands under. Made nothing, that value is several times as far from the original's."""
    model, arrays = made(tmp_path, small=3.0)
    text = tokens(40, 31)
    as_written = first_layer(model, arrays, text)
    assert max(as_written.values()) < 0.1, as_written
    for key, step in (("floor_route", "routed"), ("floor_experts", "read for the experts"), ("floor_beside_dense", "dense, normalised"), ("floor_beside_experts", "experts, normalised")):
        assert arrays[key].all()
        far = first_layer(model, {**arrays, key: np.zeros_like(arrays[key])}, text)
        assert far[step] > 3 * as_written[step] and far[step] > 0.1, (key, far[step], as_written[step])


def test_a_file_that_says_another_feed_forward_step_or_half_of_this_one_is_refused(written):
    from fjotur.engines.whole import shifts

    _, arrays = written
    with pytest.raises(ValueError, match="a feed-forward step numbered 2, where 2 are known: the file was written by a later program"):
        integer_spec.Reference({**arrays, "feed": np.array([2])})
    with pytest.raises(ValueError, match="does not say how many experts"):
        integer_spec.Reference({key: value for key, value in arrays.items() if key != "moe"})
    earlier = dict(np.load(pathlib.Path(__file__).parent / "whole_files" / "dense_mixed.npz"))
    assert isinstance(integer_spec.Reference(earlier).feed, integer_spec.Dense)
    with pytest.raises(ValueError, match="'feed'.*later"):  # (the engines compute the first form alone)
        shifts.of({**earlier, "feed": np.array([1])})


def test_a_feed_forward_step_of_no_known_kind_is_not_written(written):
    model, _ = written
    feed = model.feed
    model.feed = type("AnotherStep", (), {"curve": feed.curve})()
    try:
        with torch.no_grad(), pytest.raises(NotImplementedError, match="AnotherStep"):
            integer_spec.export(model, CALIBRATION, positions=64)
    finally:
        model.feed = feed


def test_experts_of_equal_scores_are_chosen_by_their_number(written):
    """Whole-number scores can be equal, where floating point's hardly ever are: the lower-numbered expert is then
    the one chosen, at every position, so that every engine chooses the same. Here the first layer's router has one
    row for all its experts (every score equal), and then one row for experts 5 and 2 alone."""
    _, arrays = written
    keys = [key for key in arrays if key.startswith("0.route.") and arrays[key].ndim and arrays[key].shape[0] == int(arrays["moe"][0])]
    assert "0.route.w" in keys  # the router's rows, an expert a row (and whatever else is kept a row beside them)
    text, chosen = tokens(24, 31), int(arrays["moe"][1])

    def first_choices(same):
        changed = dict(arrays)
        for key in keys:  # (a row's numbers and whatever is kept a row beside them)
            changed[key] = arrays[key].copy()
            changed[key][same[1:]] = arrays[key][same[0]]
        reference = integer_spec.Reference(changed)
        reference.feed.picked = []
        with torch.no_grad():
            reference.forward(text, at=list(range(len(text))))
        return reference.feed.picked[0]

    everyone = first_choices(list(range(int(arrays["moe"][0]))))
    assert everyone.tolist() == [list(range(chosen))] * len(text)
    two = first_choices([5, 2])
    both = [(row.index(2), row.index(5)) for row in two.tolist() if 2 in row and 5 in row]
    only = [row for row in two.tolist() if (2 in row) != (5 in row)]
    assert both and all(first + 1 == second for first, second in both)  # equal: side by side, the lower number first
    assert all(2 in row and row[-1] == 2 for row in only)  # where one place is left for the two, the lower number has it


def test_a_gemma4_with_experts_written_with_its_values_mixed(tmp_path, written):
    """The same model with its values mixed in blocks before they are narrowed, as large models are written: every
    sum is still exact, the first layer's step is as near the original's, and the router's rows are the unmixed
    file's to the number (they take the reading as it is)."""
    _, plain = written
    model, arrays = made(tmp_path, mix=4)
    assert int(arrays["values.mix"][0]) == 4 and "mix.signs" in arrays and "mix.signs" not in plain
    assert all(np.array_equal(arrays[key], plain[key]) for key in plain if ".route." in key)
    assert not np.array_equal(arrays["0.e0.gate.w"], plain["0.e0.gate.w"])  # (an expert's rows are laid against mixed values)
    worst, same, apart = {}, [0, 0], []
    for seed in range(30, 38):
        text = tokens(40, seed)
        for step, off in first_layer(model, arrays, text).items():
            worst[step] = max(worst.get(step, 0.0), off)
        _, chosen, theirs, _, _, mine = read_both(model, arrays, text)
        apart.append(float((mine.to(F) / 4096 - uncapped(model, theirs)).abs().mean()))
        _, _, _, _, picked, _ = read_both(model, arrays, text, own_choices=True)
        same = [same[0] + int((chosen[0].sort(-1).values == picked[0].sort(-1).values).all(-1).sum()), same[1] + len(text)]
    assert max(worst.values()) < 0.1 and worst["routed"] < 0.03, worst
    assert sum(apart) / len(apart) < 0.25 and same[0] / same[1] > 0.95, (apart, same)
