"""Gemma 4's text model as whole numbers (``integer_spec``): a small model written and read back, and the steps its
files have that no earlier file had, set against plain arithmetic on rows made for it (a row of nothing, a row far
under the small number, a column a thousand times the rest, the edge of a window)."""
import math
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reference"))
import integer_model  # noqa: E402
import integer_spec  # noqa: E402
from test_gemma4 import VOCAB, a_gemma4  # noqa: E402

PLAIN = integer_model.How("as the library computes it")
F = torch.float64


def tokens(count, seed):
    return torch.randint(3, VOCAB, (count,), generator=torch.Generator().manual_seed(seed)).tolist()


def asking_softly(layers=6, seed=11):
    """Gains for every layer's queries and keys that leave attention soft, and a layer's own number not far under
    1. As ``a_gemma4`` starts them a query times a key reaches past 20, a position's attention is all on one other,
    and a difference of a thousandth in the first layer has changed which by the last: such a model says how far
    differences are blown up, not how near two computations of it are."""
    drawn, change = torch.Generator().manual_seed(seed), {}
    for layer in range(layers):
        head = 16 if layer % 3 == 2 else 8
        for short in "qk":
            change[f"model.layers.{layer}.self_attn.{short}_norm.weight"] = (torch.rand(head, generator=drawn) * 1.5 + 0.25) * 0.4
        change[f"model.layers.{layer}.layer_scalar"] = torch.rand(1, generator=drawn) * 0.3 + 0.6
    return change


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """A small Gemma 4, its float original, and its whole-number file."""
    directory = tmp_path_factory.mktemp("gemma4")
    a_gemma4(directory, change=asking_softly())
    torch.manual_seed(0)
    with torch.no_grad():
        model = integer_model.Model(directory)
        arrays = integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 18)], run=16, mix=0, positions=64)[0]
    return model, arrays


def uncapped(model, scores):
    """The scores before the model bends them towards its limit: what a file's scores are."""
    return torch.atanh(scores / model.cap) * model.cap


def test_a_gemma4_as_whole_numbers(written):
    """The file says the forms it is in, every sum the specification takes of it is exact, and the scores keep
    up with the float original's (the measure the other kinds of model are held to)."""
    model, arrays = written
    assert [int(arrays[key][0]) for key in ("resid.bits", "inner", "rows", "back")] == [32, 1, 1, 1]
    assert not {"down_in.f", "x_attn.f", "x_mlp.f", "x_last.f"} & set(arrays)  # the grids of the forms it is not in
    assert arrays["kinds"].tolist() == [3] * 6 and arrays["G_attn.f"].shape == arrays["G_attn"].shape == (6, model.width)
    # a layer's own numbers: heads, a head's width, heads of keys, columns turned, which table of turnings, the window, a value from the key's sum
    assert arrays["layout"].tolist() == [[4, 8, 2, 8, 0, 5, 0], [4, 8, 2, 8, 0, 5, 0], [4, 16, 1, 4, 1, 0, 1]] * 2
    assert "0.v.w" in arrays and "2.v.w" not in arrays and "cos.1" in arrays and arrays["cos"].shape[1] == 4 and arrays["cos.1"].shape[1] == 2
    reference = integer_spec.Reference(arrays)
    reference.checking, reference.cut = True, {}
    same = []
    with torch.no_grad():
        for seed in range(30, 40):
            text = tokens(40, seed)
            whole = reference.forward(text, at=list(range(len(text))))
            theirs = uncapped(model, model.forward(text, PLAIN, at=list(range(len(text)))))
            same.append((whole.argmax(-1) == theirs.argmax(-1)).double())
            assert float((whole.double() / 4096 - theirs).abs().mean()) < 0.2
    assert float(torch.cat(same).mean()) > 0.85
    assert reference.checked > 300  # every sum against weights was taken in whole numbers too, and was the same
    assert not reference.cut.get("what a step makes", [0])[0] and "inner" not in reference.cut  # nothing a step made was past 32 bits; a position's own grid cuts nothing off


def test_the_last_reading_sampled_at_every_position_has_a_grid_no_position_passes(tmp_path):
    """The grid of the last reading of the stream, before the scores, is chosen on what the original has there
    while it reads the calibration texts. It is asked for scores at a text's last position, so that one grid is
    chosen on eight positions, and at other positions a column of the reading is past it and is cut off. Sampled
    at every position (``ends_everywhere``), the grid is a bit coarser, no reading is cut off, on the calibration
    texts or on others, the scores are nearer the original's, and no other number of the file is another: the
    samples of every other site are the very ones drawn without it, whichever way the texts are read and whether
    or not a site's samples are thinned as they come."""
    a_gemma4(tmp_path, change=asking_softly())
    texts, others = [tokens(40, seed) for seed in range(10, 18)], [tokens(40, seed) for seed in range(30, 38)]
    files, cut, held, off, drawn = {}, {}, {}, {}, {}
    for everywhere in (False, True):
        torch.manual_seed(0)
        with torch.no_grad():
            model = integer_model.Model(tmp_path)
            files[everywhere] = integer_spec.whole_numbers(model, texts, run=16, mix=0, positions=64, ends_everywhere=everywhere)[0]
            assert model.recording is False and model.ends_everywhere is False and not model.apart  # (as it was before the texts were read: scores asked of it later are read as asked)
            held[everywhere], drawn[everywhere] = [len(part) for part in model.samples["norm_last", 0]], model.samples
            reference, far = integer_spec.Reference(files[everywhere]), []
            reference.cut = {}
            for text in texts + others:
                whole = reference.forward(text, at=list(range(len(text))))
                far.append((whole.double() / 4096 - uncapped(model, model.forward(text, PLAIN, at=list(range(len(text)))))).abs().mean(-1))
            cut[everywhere], off[everywhere] = reference.cut.get("a reading of the stream", [0, 0])[0], float(torch.cat(far).mean())
    width = int(files[False]["shape"][1])
    # a position of each text (and the largest of what was seen there, each time); and after those, every position of each
    assert held[False] == [width, 1] * 8 and held[True] == [width, 1] * 8 + [40 * width, 1] * 8
    assert set(drawn[False]) == set(drawn[True]) and len(drawn[False]) > 100
    last = [site for site in drawn[False] if site[0].startswith("norm_last")]  # the reading itself, and before its gain
    assert len(last) >= 2 and all(len(drawn[True][site]) == 2 * len(drawn[False][site]) for site in last)
    assert all(len(kept) == len(drawn[True][site]) or site in last for site, kept in drawn[False].items())
    assert all(torch.equal(one, other) for site, kept in drawn[False].items() for one, other in zip(kept, drawn[True][site]))  # (the last reading's too, as far as those go)
    assert {key for key in files[False] if not np.array_equal(files[False][key], files[True][key])} == {"g_last.f"}
    assert int(files[True]["g_last.f"][0]) == int(files[False]["g_last.f"][0]) - 1
    assert cut[False] > 20 and cut[True] == 0
    assert off[True] < off[False]
    # The same of texts read a layer at a time, and of sites whose samples are thinned as they come (where a site's
    # share decides how many are drawn of it from then on): every other site keeps what it kept.
    for each, most in ((True, None), (False, 100), (True, 100)):
        kept = {}
        for everywhere in (False, True):
            torch.manual_seed(0)
            with torch.no_grad():
                model = integer_model.Model(tmp_path)
                model.samples_most = most
                integer_spec.record(model, texts, each, everywhere)
            kept[everywhere] = model.samples, dict(model.samples_share)
        (without, share), (within, share_within) = kept[False], kept[True]
        assert share == share_within and (most is None) == (not share)
        assert all(len(parts) == len(within[site]) and all(torch.equal(one, other) for one, other in zip(parts, within[site])) for site, parts in without.items() if site not in last)
        assert all(sum(len(part) for part in within[site]) == sum(len(part) for part in without[site]) + 8 * (40 * width + 1) for site in last if site in without)
        assert ("norm_last", 0) in without


def test_a_window_in_whole_numbers_is_the_positions_a_layer_looks_at(written):
    """Another token where a position's window no longer reaches leaves the position's scores as they were, to the
    last bit; one at the window's far edge does not. (Layers 0 and 1 look at 5 positions, layer 2 at all: so this
    is of a file cut down to the first two layers' kind, every layer read as layer 0 is.)"""
    _, arrays = written
    narrow = {**arrays, "layout": np.tile(arrays["layout"][0], (6, 1))}
    for layer in (2, 5):  # the layers that looked at everything, given the first layer's numbers and weights: a model whose every layer has a window of 5
        for key in [key for key in arrays if key.startswith(f"{layer}.")]:
            del narrow[key]
        narrow.update({f"{layer}.{key.split('.', 1)[1]}": value for key, value in arrays.items() if key.startswith("0.")})
    for key, value in arrays.items():  # (and the first layer's grids)
        if key.endswith(".f") and value.shape == (6,):
            narrow[key] = np.where(np.isin(np.arange(6), (2, 5)), value[0], value)
    reference, text = integer_spec.Reference(narrow), tokens(40, 3)
    other = list(text)
    other[10] = (text[10] + 1) % VOCAB or 3
    with torch.no_grad():
        first, second = reference.forward(text, at=list(range(40))), reference.forward(other, at=list(range(40)))
    # six layers of a window of 5 reach 24 positions back, itself among them: position 10 is seen up to position 34
    assert torch.equal(first[:10], second[:10]) and torch.equal(first[35:], second[35:])
    assert not torch.equal(first[34], second[34]) and not torch.equal(first[10], second[10])


def plain_norm(rows, f, small, gains=None):
    """A row over the root of its mean square and the small number, times gains: in floating point."""
    values = rows.to(F) / 2.0**f
    out = values * torch.rsqrt((values * values).mean(-1, keepdim=True) + small)
    return out if gains is None else out * gains


class Rows:
    """What ``Reference.bare`` needs of a model, and no more."""

    bare, over_its_root = integer_spec.Reference.bare, integer_spec.Reference.over_its_root
    counted, note = lambda self, *said: None, lambda self, what, value: value
    most, wide = 2**31 - 1, True


@pytest.mark.parametrize("bits, f", [(31, 20), (24, 14), (12, 9)])
def test_a_row_at_any_size_against_the_small_number_is_brought_to_length_one(bits, f):
    """Rows from a thousand times under the small number to far above it, a row of nothing, a row of one number:
    over the root of the squares and the small number, to a part in a thousand of the row's length, and a row
    of nothing stays nothing."""
    width, small, drawn = 64, 1e-6, torch.Generator().manual_seed(bits)
    floor = integer_spec.small_or_nothing(small, width, f)
    assert floor[0] > 0 and (floor[1] - 1) ** 2 < floor[0] <= floor[1] ** 2
    level = math.sqrt(small) * 2.0**f  # a row of this size has a mean square of the small number
    rows = [torch.zeros(width, dtype=torch.int64), torch.zeros(width, dtype=torch.int64)]
    rows[1][5] = 1
    for times in (0.001, 0.03, 0.3, 1.0, 3.0, 30.0, 1000.0, 2.0 ** (bits - 1) / level / 4):
        row = torch.round(torch.randn(width, generator=drawn, dtype=F) * level * times).to(torch.int64).clamp(-(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1)
        rows += [row, -row]
    rows = torch.stack(rows)
    for lifted in (False, True):
        unit = Rows().bare(rows, integer_spec.UNIT, floor=floor, lifted=lifted, wide=True).to(F) / 2.0**integer_spec.UNIT
        want = plain_norm(rows, f, small) / math.sqrt(width)  # (over the root of the sum, as a file has it)
        assert not unit[0].any()
        # to 12 bits of the root's reciprocal and the last bit kept; a row of numbers so small that its squares' sum is under 2^20 comes out short unless it is lifted first
        large = (rows.abs().amax(-1).to(F) ** 2 * 1.0 + floor[0]) >= 2.0**20
        for row in range(len(rows)):
            if lifted or bool(large[row]):
                assert float((unit[row] - want[row]).abs().max()) < 1.5e-3, (row, lifted)


def test_a_small_number_too_small_for_its_grid_is_nothing_and_says_so():
    assert integer_spec.small_or_nothing(1e-6, 8, 3) == [0, 0]
    assert integer_spec.small_or_nothing(1e-6, 8, 12) == [134, 12]
    rows = torch.tensor([[0] * 8, [3, -1, 0, 2, 0, 0, 1, -2]])
    unit = Rows().bare(rows, integer_spec.UNIT, floor=[0, 0], lifted=True).to(F) / 2.0**integer_spec.UNIT
    assert not unit[0].any() and float((unit[1] - rows[1].to(F) / math.sqrt(19)).abs().max()) < 1e-3


def test_gains_with_a_scale_to_a_column_keep_twelve_bits_of_each():
    """Gains from a hundred-thousandth of the largest to it: one scale to the normalisation leaves the small ones a
    bit or two, or nothing; a scale to each leaves every one within a part in two thousand."""
    gains = torch.tensor([[0.004, -0.03, 0.5, 3.9, 0.0, 1e-9, 250.0, -0.11]], dtype=F)
    for to_a_column, worst in ((False, 1.0), (True, 2.0**-11)):
        whole, f = integer_spec.gains_as_whole(gains, to_a_column)
        assert np.abs(whole).max() <= 2047 and f.shape == ((1, 8) if to_a_column else (1,))
        kept = torch.from_numpy(whole).to(F) / 2.0 ** torch.from_numpy(f).to(F).reshape(1, -1)
        off = ((kept - gains).abs() / gains.abs().clamp_min(1e-300))[0, [0, 1, 2, 3, 6, 7]]
        assert float(off.max()) <= worst and (to_a_column or float(off.max()) > 0.1)
    assert whole[0, 4] == 0 and whole[0, 5] in (0, 1)  # a gain of nothing is nothing; one next to nothing is at most the last bit of the finest scale


def test_a_positions_own_grid_cuts_nothing_off_and_follows_its_largest_number():
    """A position whose products are small keeps them whole; one with a product of 31 bits is halved until that
    fits 15, and every other number of it with it; a position of nothing stays so. The grid that comes back is
    the product's, so many bits coarser."""
    form, f = integer_spec.APositionsGrid(), {"curve": 9, "up": 7}
    product = torch.tensor([[0, 0, 0, 0], [5, -3, 32767, 100], [5, -3, 32768, 100], [2**30 + 12345, -(2**20), 77, 2**16 + 2**15], [-(2**30) - 2**29 - 2**28 - 2**27 - 2**26, 1, 2, 3]])
    inner, on = form.of(Rows(), product, f)
    halved = 16 - on.reshape(-1)
    assert halved.tolist() == [0, 0, 1, 16, 16]
    assert int(inner.abs().max()) <= integer_spec.TOP and torch.equal(inner[1], product[1]) and not inner[0].any()
    assert inner[2].tolist() == [3, -1, 16384, 50]  # halves upward, as every rounding here
    assert inner[3].tolist() == [16384, -16, 0, 2]  # 2^16 + 2^15 is 1.5 of 2^16: upward
    assert int(inner[4][0]) == -31744  # (2^26 under -2^31, sixteen times halved)


def test_what_a_step_makes_is_added_through_its_gains_onto_the_streams_grid():
    """What a step makes, brought to length one with the small number under its root and multiplied by gains a
    column its own scale, against the same in floating point: rows of ordinary size, a row far under the small
    number (which adds next to nothing, where without the small number it would add a row of full length) and a
    row of nothing. The stream it is added to is cut off at 32 bits."""
    width, layers, drawn = 32, 1, torch.Generator().manual_seed(4)
    made_f, stream_f, small = 12, 20, 1e-6
    gains = torch.cat([torch.rand(width - 2, generator=drawn, dtype=F) * 1.5 + 0.25, torch.tensor([400.0, 0.002], dtype=F)]) * math.sqrt(width)
    whole, f = integer_spec.gains_as_whole(gains[None], True)

    class Model(Rows):
        a = {"G_back_attn": torch.from_numpy(whole), "G_back_attn.f": torch.from_numpy(f),
             "floor_back_attn": torch.tensor([integer_spec.small_or_nothing(small, width, made_f)])}

    level = math.sqrt(small) * 2.0**made_f
    made = torch.stack([torch.round(torch.randn(width, generator=drawn, dtype=F) * size).to(torch.int64) for size in (level * 3000, level * 40, level * 0.02, 0.0)])
    streams = integer_spec.OneStreamNormedBack()
    after = streams.after(Model(), (torch.zeros(4, width, dtype=torch.int64), 0, "attn"), made, stream_f, stream_f).to(F) / 2.0**stream_f
    want = plain_norm(made, made_f, small, gains / math.sqrt(width))
    assert float((after[:2] - want[:2]).abs().max() / want[:2].abs().max()) < 2e-3
    assert float(after[2].abs().max()) < 0.03 * float(want[0].abs().max()) and float((after[2] - want[2]).abs().max()) < 2e-3 * float(want[0].abs().max())
    assert not after[3].any()
    # ... and a stream already near its limit stays within it
    near = torch.full((1, width), 2**31 - 5, dtype=torch.int64)
    assert int(streams.after(Model(), (near, 0, "attn"), made[:1].abs(), stream_f, stream_f).max()) == 2**31 - 1


def test_a_file_in_a_form_this_does_not_know_is_refused(written):
    _, arrays = written
    for key, value, said in (("inner", 2, "last product"), ("rows", 2, "its gains"), ("back", 2, "added to the stream"), ("resid.bits", 28, "28 bits"), ("kinds", 5, None)):
        changed = {**arrays, key: np.full_like(arrays[key], value)}
        with pytest.raises((ValueError, IndexError), match=said):
            integer_spec.Reference(changed)
    with pytest.raises(ValueError, match="numbers of attention"):
        integer_spec.Reference({**arrays, "layout": arrays["layout"][:, :6]})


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
            "mixed": off(noted["0 mixed"].transpose(0, 1).reshape(len(text), -1), f["o_in"], seen["o_in", 0]),
            "attention added": off(noted["0 attn back"], stream[1], seen["back_attn", 0]),
            "stream after attention": off(noted["0 stream after attention"], stream[1], seen["resid", 1]),
            "read for the feed-forward": off(noted["0 x_mlp"], f["g_mlp"], seen["norm_mlp", 0]),
            "feed-forward added": off(noted["0 mlp back"], stream[2], seen["back_mlp", 0]),
            "stream after the layer": off(noted["0 stream"], stream[2], seen["resid", 2])}


@pytest.mark.parametrize("kinds", [["sliding_attention", "full_attention"], ["full_attention", "sliding_attention", "full_attention"]], ids=["a window first", "all positions first"])
def test_the_first_layer_step_by_step(tmp_path, kinds):
    """Every value of the first layer is the float original's to a few hundredths of the largest (8-bit weights
    and inputs, in a model 32 wide), with gains as ``a_gemma4`` draws them: attention all on one position, which
    a wrong weight changes wholly. And the layer's own numbers are what decide it: with the table of turnings
    made as the other kind of layer's is, a window one longer, or a query not times 8, what attention mixes is
    another row altogether."""
    a_gemma4(tmp_path, kinds=kinds)
    torch.manual_seed(0)
    with torch.no_grad():
        model = integer_model.Model(tmp_path)
        arrays = integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 18)], run=16, mix=0, positions=64)[0]
    text, first, other = tokens(40, 31), model.mix[0].at, model.mix[1].at
    as_written = stepped(model, arrays, text)
    assert max(as_written.values()) < 0.1 and max(as_written[step] for step in ("read for attention", "queries", "read for the feed-forward", "stream after the layer")) < 0.04, as_written

    def mixed(changed):
        return stepped(model, {**arrays, **changed}, text)["mixed"]

    cos, sin = integer_spec.turnings(2 * first.pairs, other.theta, 64, first.head // 2)  # the angles' base of the other kind of layer
    assert mixed({"cos": cos, "sin": sin}) > 2 * as_written["mixed"]
    if first.window is None:
        cos, sin = integer_spec.turnings(2 * first.pairs, first.theta, 64)  # a pair's number counted against the pairs turned, not against half the head
        assert mixed({"cos": cos, "sin": sin}) > 0.5
    layout = arrays["layout"].copy()
    layout[0, 5] = layout[0, 5] + 1 if first.window else 5
    assert mixed({"layout": layout}) > 0.5
    assert mixed({"0.q.gain": arrays["0.q.gain"] // 8}) > 0.5


def test_the_small_numbers_under_the_roots_decide_where_rows_are_near_them(tmp_path):
    """A model whose small number is as large as its rows' mean squares (and two of whose feed-forward steps make
    rows far under it): the whole numbers keep up with the float original only with each small number of the
    file as it was written. Each group made nothing, the two steps' exchanged, or the stream's moved a layer
    over, is three times as far from the original or more."""
    drawn, change = torch.Generator().manual_seed(21), asking_softly()
    for layer in (1, 4):
        change[f"model.layers.{layer}.mlp.down_proj.weight"] = torch.randn(32, 48, generator=drawn) / math.sqrt(48) * 0.2
    a_gemma4(tmp_path, change=change, small=3.0)
    torch.manual_seed(0)
    with torch.no_grad():
        model = integer_model.Model(tmp_path)
        arrays = integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 18)], run=16, mix=0, positions=64)[0]
        texts = [tokens(40, seed) for seed in range(30, 40)]
        theirs = [uncapped(model, model.forward(text, PLAIN, at=list(range(40)))) for text in texts]
        streams = model.streams
        assert max(streams.small) / min(streams.small) > 10 and len(set(streams.small_back)) == 2 and streams.own == 3.0  # (a layer its own small number, and attention's another than the feed-forward's: one read for another would show)

    def apart(changed):
        reference = integer_spec.Reference({**arrays, **changed})
        with torch.no_grad():
            return float(torch.cat([(reference.forward(text, at=list(range(40))).to(F) / 4096 - want).abs().mean(-1) for text, want in zip(texts, theirs)]).mean())

    def nothing(*keys):
        return {key: np.zeros_like(arrays[key]) for key in keys}

    as_written = apart({})
    assert as_written < 0.03
    heads = {short: [key for key in arrays if key.endswith(f".{short}.floor")] for short in "qkv"}
    assert all(len(keys) == 6 for keys in heads.values())
    changes = {"the stream's": nothing("floor_attn", "floor_mlp", "floor_last"), "the last one": nothing("floor_last"),
               "of what attention makes": nothing("floor_back_attn"), "of what the feed-forward makes": nothing("floor_back_mlp"),
               "the queries'": nothing(*heads["q"]), "the keys'": nothing(*heads["k"]), "the values'": nothing(*heads["v"]),
               "the two steps' exchanged": {"floor_back_attn": arrays["floor_back_mlp"], "floor_back_mlp": arrays["floor_back_attn"]},
               "the stream's a layer over": {"floor_attn": np.roll(arrays["floor_attn"], 1, 0), "floor_mlp": np.roll(arrays["floor_mlp"], 1, 0)}}
    found = {name: apart(changed) for name, changed in changes.items()}
    assert all(far > 3 * as_written for far in found.values()), (as_written, found)


def test_a_small_column_with_a_large_gain_reaches_its_gain_whole():
    """Columns a thousand times smaller than the rest, with gains a thousand times larger (what Gemma 4's
    normalisations have): multiplied as the division leaves the row, they come out to a part in a thousand; put
    on a 16-bit grid of the row's first, they come out to a tenth, however fine the gains."""
    width, drawn, stream_f, out_f = 64, torch.Generator().manual_seed(9), 20, 12  # (the gained row within 16 bits on its grid)
    sizes = torch.ones(width, dtype=F)
    sizes[::8] = 0.001
    rows = torch.round(torch.randn(12, width, generator=drawn, dtype=F) * sizes * 2.0**18).to(torch.int64)
    gains = (torch.rand(width, generator=drawn, dtype=F) + 0.5) / sizes
    whole, f = integer_spec.gains_as_whole(gains[None] * math.sqrt(width), True)
    want = plain_norm(rows, stream_f, 0.0, gains)[:, ::8]

    class Model(Rows):
        a = {"x_attn.f": torch.tensor([15])}  # (a row of length one on a grid of 2^-15: nothing of it is cut off)

    def off(form):
        got = form.gained(Model(), rows, "attn", 0, None, torch.from_numpy(whole[0]), torch.from_numpy(f[0]), out_f).to(F) / 2.0**out_f
        return float(((got[:, ::8] - want).abs() / want.abs().clamp_min(0.05 * float(want.abs().max()))).max())

    assert off(integer_spec.ROWS[1]) < 5e-3 < 0.05 < off(integer_spec.ROWS[0])


def test_a_shift_past_what_64_bits_hold_is_said():
    """A column's shift is its row's, its gain's scale and a grid's together, and a model's gains decide how far
    that goes: past 62 bits down nothing is left, and a number doubled past its limit is the limit, with its
    sign. Within those it is the rounding every step here has."""
    n = torch.tensor([2**54 + 5, -(2**54) - 5, 12345, -12345, 1, -1, 0])
    for by in (0, 1, 13, 40):
        assert torch.equal(integer_spec.onto(n, torch.tensor(by), 2**62), integer_spec.shift(n, torch.tensor(by)))
    for by in (56, 62, 63, 64, 70, 500):
        assert not integer_spec.onto(n, torch.tensor(by), 2**31 - 1).any()
    most = 2**31 - 1
    assert integer_spec.onto(n, torch.tensor(-3), most).tolist() == [most, -most, 98760, -98760, 8, -8, 0]
    assert integer_spec.onto(n, torch.tensor(-17), most).tolist() == [most, -most, 12345 << 17, -(12345 << 17), 2**17, -(2**17), 0]
    for by in (-18, -31, -62, -63, -64, -500):  # 12345 doubled 18 times is past 31 bits
        got = integer_spec.onto(n, torch.tensor(by), most).tolist()
        assert got[:4] == [most, -most, most, -most] and got[6] == 0 and got[4] == -got[5] == min(most, 2 ** min(-by, 40))
    each = integer_spec.onto(torch.tensor([[7, -7, 2**40]]), torch.tensor([[1, 64, -30]]), most)  # an element its own
    assert each.tolist() == [[4, 0, most]]


def test_a_gain_next_to_nothing_and_a_gain_past_all_measure_are_carried():
    """A row as large as 32 bits hold, read through gains of which one is a billionth of the rest and one a
    billion times them: the first column comes out nothing, the second at the limit with the row's sign there,
    and the rest are as the floating-point product has them."""
    width, drawn = 32, torch.Generator().manual_seed(2)
    rows = torch.round(torch.randn(6, width, generator=drawn, dtype=F) * 2.0**28).to(torch.int64).clamp(-(2**31 - 1), 2**31 - 1)
    gains = torch.rand(width, generator=drawn, dtype=F) + 0.5
    gains[3], gains[9] = 1e-9, 1e9
    whole, f = integer_spec.gains_as_whole(gains[None] * math.sqrt(width), True)
    assert f[0, 3] == 30 and f[0, 9] < -20
    want = plain_norm(rows, 24, 0.0, gains)
    ordinary = [column for column in range(width) if column not in (3, 9)]
    got = integer_spec.ROWS[1].gained(Rows(), rows, "attn", 0, None, torch.from_numpy(whole[0]), torch.from_numpy(f[0]), 12)
    assert not got[:, 3].any() and torch.equal(got[:, 9], torch.sign(rows[:, 9]) * integer_spec.TOP)
    assert float((got[:, ordinary].to(F) / 2.0**12 - want[:, ordinary]).abs().max()) < 2e-3

    class Model(Rows):
        a = {"G_back_attn": torch.from_numpy(whole), "G_back_attn.f": torch.from_numpy(f), "floor_back_attn": torch.tensor([[0, 0]])}

    after = integer_spec.OneStreamNormedBack().after(Model(), (torch.zeros(6, width, dtype=torch.int64), 0, "attn"), rows, 20, 20)
    assert not after[:, 3].any() and torch.equal(after[:, 9], torch.sign(rows[:, 9]) * (2**31 - 1))
    assert float((after[:, ordinary].to(F) / 2.0**20 - want[:, ordinary]).abs().max()) < 2e-3


def test_the_engines_refuse_a_file_in_forms_they_do_not_compute(written):
    """A core that computes only the first form of each step (a card's, for one): a Gemma 4's file is refused for
    its kind of layer, and a file of the kinds it does compute is refused as soon as it names a later form of any
    step, in words that say which. (What a processor's core computes of them: ``test_gemma4_on_the_processor``.)"""
    from fjotur.engines.whole import shifts

    with pytest.raises(ValueError, match="'kinds'.*later"):
        shifts.of(written[1])
    earlier = dict(np.load(pathlib.Path(__file__).parent / "whole_files" / "dense_mixed.npz"))
    shifts.of(earlier)
    for key, value in (("inner", 1), ("rows", 1), ("back", 1), ("resid.bits", 32)):
        with pytest.raises(ValueError, match=f"'{key}'.*later"):
            shifts.of({**earlier, key: np.array([value])})
    shifts.of({**earlier, "inner": np.array([0]), "resid.bits": np.array([24])})  # (the first forms, said)


def test_the_table_scores_are_bent_by_is_the_function_to_the_last_bit():
    """tanh(score / limit) x limit on the scores' grid, every entry the nearest whole number of the function
    itself (set against 50 digits), never falling, ending at the first entry the grid cannot tell from the limit."""
    import decimal

    table = integer_spec.bent_towards(30.0)
    assert table.dtype == np.int32 and 800_000 < len(table) < 810_000 and table[0] == 0 and table[-1] == 30 * 4096
    assert table[-2] == table[-1] - 1 and (np.diff(table) >= 0).all() and (np.diff(table) <= 1).all()
    drawn = np.random.default_rng(3)
    with decimal.localcontext() as context:
        context.prec = 50
        for at in [1, 2, 4095, 4096, len(table) - 2, len(table) - 1, *drawn.integers(0, len(table), 300).tolist()]:
            twice = (2 * decimal.Decimal(at) / (30 * 4096)).exp()
            assert abs((twice - 1) / (twice + 1) * 30 * 4096 - int(table[at])) <= decimal.Decimal("0.5"), at
    assert len(integer_spec.bent_towards(2.5)) < len(table) / 10 and integer_spec.bent_towards(2.5)[-1] == 10240


def test_a_gemma4s_scores_are_bent_as_the_model_bends_them(written):
    """The file of a model that bends its scores has the table, and scores read through it are the float
    original's own (which are bent) as nearly as the ones before were the unbent ones; a score under 0 is bent
    as its size is, one past the table is the limit, and the best token is the one it was."""
    model, arrays = written
    assert model.cap == 30.0 and np.array_equal(arrays["cap"], integer_spec.bent_towards(30.0))
    reference, text = integer_spec.Reference(arrays), tokens(40, 33)
    with torch.no_grad():
        before = reference.forward(text, at=list(range(40)))
        theirs = model.forward(text, PLAIN, at=list(range(40)))
    bent = reference.bent(before)
    assert float((bent.to(F) / 4096 - theirs).abs().mean()) < 0.2 and float((bent.to(F) / 4096 - theirs).abs().mean()) <= float((before.to(F) / 4096 - uncapped(model, theirs)).abs().mean())
    assert torch.equal(bent.argmax(-1), before.argmax(-1)) and int(bent.abs().max()) < int(before.abs().max())
    edges = torch.tensor([0, 1, -1, 4096, -4096, 30 * 4096, 900_000, -900_000, 2**40])
    assert reference.bent(edges).tolist() == [0, 1, -1, 4094, -4094, 93585, 122880, -122880, 122880]  # (a score of 1 is bent to 1 - 1/2700 and a bit; one of 30 to 30 tanh 1)
    assert round(math.tanh(1.0) * 30 * 4096) == 93585


def test_a_model_that_does_not_bend_its_scores_has_no_table_and_an_engine_refuses_one_that_does():
    from fjotur.engines.whole import shifts

    earlier = dict(np.load(pathlib.Path(__file__).parent / "whole_files" / "dense_mixed.npz"))
    assert "cap" not in earlier and integer_spec.Reference(earlier).cap is None
    scores = torch.tensor([[5, -7, 2**30]])
    assert integer_spec.Reference(earlier).bent(scores) is scores
    with pytest.raises(ValueError, match="'cap'.*later"):
        shifts.of({**earlier, "cap": integer_spec.bent_towards(30.0)})


@pytest.mark.parametrize("mix", [8, 16])
def test_a_gemma4_written_with_its_values_mixed(tmp_path, mix):
    """The same model with its values mixed in blocks before they are narrowed, as large models are written: every
    sum the specification takes is still exact, and the scores keep up with the float original's as the unmixed
    file's do."""
    a_gemma4(tmp_path, change=asking_softly())
    torch.manual_seed(0)
    with torch.no_grad():
        model = integer_model.Model(tmp_path)
        arrays = integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 18)], run=16, mix=mix, positions=64)[0]
    assert int(arrays["values.mix"][0]) == mix and "mix.signs" in arrays
    reference, same = integer_spec.Reference(arrays), []
    reference.checking = True
    with torch.no_grad():
        for seed in range(30, 40):
            text = tokens(40, seed)
            whole = reference.forward(text, at=list(range(len(text))))
            theirs = uncapped(model, model.forward(text, PLAIN, at=list(range(len(text)))))
            same.append((whole.argmax(-1) == theirs.argmax(-1)).double())
            assert float((whole.double() / 4096 - theirs).abs().mean()) < 0.2
    assert float(torch.cat(same).mean()) > 0.85 and reference.checked > 300


def test_a_token_is_drawn_from_bent_scores_and_equals_stand_by_the_scores_before(written):
    """Bending makes equals of scores that were not. A draw goes by the bent scores, and among equals the one
    that scored better before bending stands first, then the lower number: so with nothing asked for, the token
    chosen is the best before bending, and what stays among the best few does not turn on tokens' numbers."""
    _, arrays = written
    reference, table = integer_spec.Reference(arrays), arrays["cap"]
    bent = lambda raw: reference.bent(torch.tensor(raw)).tolist()  # noqa: E731
    near = next(i for i in range(20 * 4096, 21 * 4096) if table[i] == table[i + 1] and table[i - 1] < table[i])
    raw = [near, 0, near + 1, near + 1, -3000, near - 1]
    row, hot = bent(raw), integer_spec.temperature_of(1.0)
    assert row[0] == row[2] == row[3] > row[5] and row[4] < 0
    assert integer_spec.best_of(row, raw=raw) == 2 == integer_spec.best_of(raw)  # the better before bending; of those, the lower number
    assert integer_spec.best_of(row) == 0  # (by numbers alone it would be another token: the rule decides)
    assert [token for token, _ in integer_spec.stays(row, hot, top_k=1, raw=raw)] == [2]
    assert [token for token, _ in integer_spec.stays(row, hot, top_k=2, raw=raw)] == [2, 3] and [token for token, _ in integer_spec.stays(row, hot, top_k=2)] == [0, 2]
    assert [token for token, _ in integer_spec.stays(row, hot, top_k=3, raw=raw)] == [0, 2, 3]
    everyone = dict(integer_spec.stays(row, hot, raw=raw))
    assert everyone == dict(integer_spec.stays(row, hot)) and everyone[0] == everyone[2] == everyone[3] > everyone[5] > everyone[1]  # equals weigh the same; the rule changes no weight
    numbers = [integer_spec.drawn(5, position) for position in range(200)]
    assert [integer_spec.sampled(row, hot, u, raw=raw) for u in numbers] == [integer_spec.sampled(row, hot, u) for u in numbers]  # all stay: the same draw
    few = [integer_spec.sampled(row, hot, u, top_k=2, raw=raw) for u in numbers]
    assert set(few) == {2, 3} and set(integer_spec.sampled(row, hot, u, top_k=2) for u in numbers) == {0, 2}
    part = integer_spec.top_p_of(0.2)  # a fifth of the chance, where four tokens weigh nearly all of it alike: the first by standing alone
    assert {integer_spec.sampled(row, hot, u, top_p=part, raw=raw) for u in numbers} == {2} and {integer_spec.sampled(row, hot, u, top_p=part) for u in numbers} == {0}
    assert {integer_spec.sampled(row, hot, u, top_p=integer_spec.top_p_of(0.4), raw=raw) for u in numbers} == {2, 3}
    # past the table's end every score bends to one number: the standing is the one before bending
    far = [len(table) + 5, len(table) + 900, len(table) + 5, 0]
    assert len(set(bent(far)[:3])) == 1 and integer_spec.best_of(bent(far), raw=far) == 1 and integer_spec.best_of(bent(far)) == 0
    assert bent([-n for n in far]) == [-n for n in bent(far)] and integer_spec.best_of(bent([-n for n in far]), raw=[-n for n in far]) == 3
    # a penalty is taken from the bent score; where that makes equals, the scores before bending decide too
    high, low = 9 * 4096, 8 * 4096
    cost = bent([high])[0] - bent([low])[0]
    raw = [low, high, 0]
    after = integer_spec.penalized(bent(raw), [1], presence=cost)
    assert after[0] == after[1] and integer_spec.best_of(after, raw=raw) == 1 and integer_spec.best_of(after) == 0
    assert integer_spec.best_of(integer_spec.penalized(bent(raw), [1], presence=cost + 1), raw=raw) == 0  # (a step more and the bent scores decide)
    # with nothing asked for, the choice is the best before bending, whatever the row
    drawn = torch.Generator().manual_seed(3)
    for _ in range(50):
        wide = torch.randint(-len(table) - 2000, len(table) + 2000, (64,), generator=drawn)
        close = near + torch.randint(-3, 4, (64,), generator=drawn)
        for raw in (wide.tolist(), close.tolist(), torch.where(torch.rand(64, generator=drawn) < 0.5, wide, close).tolist()):
            assert integer_spec.best_of(bent(raw), raw=raw) == integer_spec.best_of(raw)
    # a model that does not bend its scores: nothing to stand equals by, and nothing changes
    plain = [5, 9, 9, 2]
    assert integer_spec.best_of(plain) == 1 and dict(integer_spec.stays(plain, hot, top_k=2)) == dict(integer_spec.stays(plain, hot, top_k=2, raw=None))
