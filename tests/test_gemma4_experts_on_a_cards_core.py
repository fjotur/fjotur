"""A small Gemma 4 with experts on a card's core, set against the spec: its scores however the core is used, the
tokens it chooses, and every station of the step such a model has that no earlier one had (what the router reads,
its scores, the experts chosen, what they read and make, each half over its root). What a whole model does not
bring is on rows made for it: a router's sums where a sum in floating point holds no more, rows no text brings
over each of the roots. A job goes on between a card's core and a processor's."""

import dataclasses
import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "reference"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import integer_spec  # noqa: E402, I001
from test_gemma4_experts_on_the_processor import ASKED_MOST, CHOSEN, EXPERTS, LAYERS, LONG, SHORT, a_small_one, pushed, rows_no_text_brings  # noqa: E402
from test_gemma4_on_the_processor import scores, wanted  # noqa: E402
from test_gemma4_whole import tokens  # noqa: E402
from test_integer_forward import CARDS, cards_core, read_on_a_card_as_the_reference_reads  # noqa: E402
from test_scores_bent_before_they_are_given import NARROWED, by_the_spec  # noqa: E402
from test_scores_bent_on_a_cards_core import DEVICES, chooses_as_the_spec  # noqa: E402

from fjotur.contract import ChunkRef  # noqa: E402
from fjotur.engines.whole import card, shifts  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    return a_small_one(tmp_path_factory.mktemp("gemma4 with experts, on a card"))


@pytest.fixture(scope="module", params=["as it is written", "pushed to where a small model does not come"])
def gemma(request, written):
    """Six layers, each with a dense step and eight experts beside it, three to a position: as it is written, and
    with what the router reads, its scores, an expert's sums and what each half makes pushed past their limits and
    a number of the rows' own size under each of the four roots (``pushed``)."""
    return written if request.param == "as it is written" else pushed(written)


def same(mine, theirs) -> bool:
    return torch.equal(mine.cpu().to(torch.int64), torch.as_tensor(theirs).to(torch.int64))


def test_the_file_is_a_gemma4s_with_experts_and_a_cards_core_says_it_computes_it(gemma):
    said = shifts.of(gemma, card.COMPUTES)
    assert [int(n) for n in gemma["feed"]] == [shifts.BESIDE] and shifts.BESIDE in card.COMPUTES.forms["feed"] and "cap" in gemma
    assert all(of.beside is not None and of.mixture is None for of in said.layers) and len(said.layers) == LAYERS
    assert gemma["0.route.w"].shape == (EXPERTS, int(gemma["shape"][1])) and gemma["0.e0.gate.w"].shape[0] != gemma["0.gate.w"].shape[0]
    assert int(gemma["shape"][1]) < card.ROUTED  # (a router's row is one piece here: rows of several are made below)


@pytest.mark.parametrize("how", CARDS)
def test_a_gemma4_with_experts_is_the_specs_on_a_cards_core(gemma, how):
    """A text read in calls of several sizes, several jobs sharing passes after texts of their own and a job read
    in two parts of the model, cut in three places, give the spec's scores, each way the core can go; and a token
    chosen on the card is the spec's, from the bent scores. Such a model goes without a card's kernels, as any
    whose stream is not kept in the first forms."""
    reference = integer_spec.Reference(gemma)
    for split in (1, 3, 5):
        model = cards_core(how).open(gemma)
        assert type(model) is card.OnCard and model.lies is None and model.beside and model._feed == model._beside
        read_on_a_card_as_the_reference_reads(model, reference, how, split=split, tokens=tokens)
    assert model.fed == max(CHOSEN * gemma["0.e0.gate.w"].shape[0], gemma["0.gate.w"].shape[0])
    chooses_as_the_spec(model, reference, list(LONG[:24]), [tokens(length, 60 + length) for length in (5, 9, 12)], tokens)


@pytest.mark.parametrize("run, mix", [(16, 4), (1024, 4), (1024, 0)], ids=["runs of 16, mixed by 4", "one run, mixed by 4", "one run"])  # (an expert's 12 inner values divide into blocks of 4)
@pytest.mark.parametrize("how", DEVICES)
def test_one_written_as_a_large_one_is_the_specs_on_a_cards_core(run, mix, how, tmp_path):
    """With its values mixed in blocks and scaled a run at a time: the dense step's and the experts' products take
    them so, and the router's rows are still summed against what it reads as it is."""
    arrays = a_small_one(tmp_path, run, mix)
    assert int(arrays["values.run"][0]) == run and (int(arrays["values.mix"][0]) if "values.mix" in arrays else 0) == mix
    read_on_a_card_as_the_reference_reads(cards_core(how).open(arrays), integer_spec.Reference(arrays), how, split=3, tokens=tokens)


@pytest.mark.parametrize("inner, expert_inner", [(24, 12), (24, 40), (48, 64)], ids=["both under the width", "the experts' above the dense step's and the width", "both above the width"])
@pytest.mark.parametrize("how", DEVICES)
def test_inner_sizes_in_every_order_are_the_specs_on_a_cards_core(inner, expert_inner, how, tmp_path):
    """The dense step's inner size, an expert's and the model's width in the three orders a pass's room goes by."""
    arrays = a_small_one(tmp_path, inner=inner, expert_inner=expert_inner)
    model = cards_core(how).open(arrays)
    assert (arrays["0.gate.w"].shape[0], arrays["0.e0.gate.w"].shape[0], model.fed) == (inner, expert_inner, max(inner, CHOSEN * expert_inner))
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(arrays), how, split=3, tokens=tokens)


@pytest.mark.parametrize("how", DEVICES)
def test_every_station_of_the_step_is_the_specs(gemma, request, how):
    """Not the scores alone: what the router reads of the stream, every expert's score, the experts a position
    goes through (in the pushed file more stand at the limit than a position goes through, so their numbers
    choose), what the experts read, what they make together before it is cut off, and each half over its root."""
    is_pushed = "pushed" in request.node.callspec.id
    reference = integer_spec.Reference(gemma)
    reference.seen, reference.feed.picked = [], []
    with torch.no_grad():
        reference.forward(LONG[:64], at=list(range(64)))
    seen, picked = dict(reference.seen), reference.feed.picked
    model = cards_core(how).open(gemma)
    there = lambda values: values.to(model.card.device)  # noqa: E731
    at_the_limit, cut = 0, 0
    for layer in range(LAYERS):
        model.hold(layer)
        held, of, h, halves = model.kept[layer], model.shifts.layers[layer], there(seen[f"{layer} stream after attention"]), {}
        asked = model._asked(h, layer)
        assert same(asked, seen[f"{layer} asked"]), layer
        routed = model._routed(asked, held["route"])
        assert same(routed, seen[f"{layer} routed"]) and same(model._chosen(routed), picked[layer]), layer
        assert same(model._read_by_experts(h, layer), seen[f"{layer} x_experts"]), layer
        halved = model._half

        def noting(made, which, at, halved=halved, halves=halves):
            halves[which] = (made, halved(made, which, at))
            return halves[which][1]

        model._half = noting
        try:
            made = model._beside(model._narrowed(there(seen[f"{layer} x_mlp"])), held, of, h, layer)
        finally:
            del model._half
        assert same(halves["beside_experts"][0], seen[f"{layer} mixture"]) and same(halves["beside_experts"][1], seen[f"{layer} beside, experts"]), layer
        assert same(halves["beside_dense"][1], seen[f"{layer} beside, dense"]) and same(made, seen[f"{layer} beside, dense"] + seen[f"{layer} beside, experts"]), layer
        at_the_limit += int(((routed == integer_spec.TOP).sum(-1) > CHOSEN).sum())
        cut += int((asked.abs() == ASKED_MOST).sum()) + int((halves["beside_experts"][0].abs() > integer_spec.WRITTEN).sum())
    assert (at_the_limit > 0) == is_pushed and (cut > 0) == is_pushed


@pytest.mark.parametrize("how", DEVICES)
def test_rows_no_text_brings_go_over_each_root_as_the_spec_has_them(gemma, how):
    """The three divisions by a root the step has are not alike: the router's reading and the experts' are of the
    row as it is, what a half makes is of a row doubled first where it is small, always of up to 32 bits and cut
    off there. A stream a text brings has no small row, so here are rows made for it: the largest there can be,
    one far under any small number, nothing at all, a few columns far above the rest. With the file's numbers
    under the roots no row is small enough to be doubled, so the same rows also go through a file with nothing
    under the two readings' roots: there a small row read as a half is made would come out otherwise."""
    for file in (gemma, {**gemma, "floor_route": np.zeros_like(gemma["floor_route"]), "floor_experts": np.zeros_like(gemma["floor_experts"])}):
        over_each_root(file, how)


def over_each_root(gemma, how):
    reference, model = integer_spec.Reference(gemma), cards_core(how).open(gemma)
    width, a = int(gemma["shape"][1]), reference.a
    rows = torch.from_numpy(rows_no_text_brings(width, reference.most))
    made = torch.from_numpy(np.concatenate([rows_no_text_brings(width, integer_spec.WRITTEN), 4 * rows_no_text_brings(width, integer_spec.WRITTEN)[4:]]))
    for layer in range(LAYERS):
        model.hold(layer)
        reference.seen = []
        with torch.no_grad():
            routed = reference.feed.route(reference, rows, layer)
            read = reference.norm(rows, "experts", layer)
            on, finer = reference.streams.given_on(reference, layer, 1, int(a["resid.f"][2 * layer + 2]))
            halves = {branch: reference.feed.beside(reference, made, branch, layer, on + finer) for branch in ("dense", "experts")}
        asked = model._asked(rows.to(model.card.device), layer)
        assert same(asked, dict(reference.seen)[f"{layer} asked"]) and same(model._routed(asked, model.kept[layer]["route"]), routed), layer
        assert same(model._read_by_experts(rows.to(model.card.device), layer), read), layer
        for branch, theirs in halves.items():
            assert same(model._half(made.to(model.card.device), "beside_" + branch, layer), theirs), (layer, branch)


@pytest.mark.parametrize("width", [card.ROUTED - 1, card.ROUTED, card.ROUTED + 1, 2816, 3 * card.ROUTED], ids=lambda width: f"{width} columns")
@pytest.mark.parametrize("how", DEVICES)
def test_a_routers_sums_are_whole_numbers_where_one_sum_in_floating_point_holds_no_more(written, width, how):
    """A router's reading has 26 bits and its rows 8, against the 24 a sum in floating point holds: readings whose
    every byte is the largest against rows whose every weight is, in pieces of columns that stand at the bound (a
    piece of 514 columns of 255 times 128 is 16,776,960; one column more passes 2^24, and with a weight of 127
    among them the sum is odd, which floating point no longer has there), give what whole numbers of any size
    give. So do the largest reading either way and any."""
    model, drawn = cards_core(how).open(written), np.random.default_rng(width)
    largest = np.where(np.arange(width) % 5, -128, -127)
    rows = np.stack([largest, -largest, np.where(np.arange(width) % 3, 127, -128), drawn.integers(-128, 128, size=width), np.full(width, -128)]).astype(np.int8)
    asked = np.stack([np.full(width, 2**24 - 1), np.full(width, ASKED_MOST), np.full(width, -ASKED_MOST), np.where(np.arange(width) % 2, ASKED_MOST, -ASKED_MOST),
                      np.full(width, 255), np.full(width, 255 << 8), np.full(width, 255 << 16), np.full(width, -(2**24)), *drawn.integers(-ASKED_MOST, ASKED_MOST + 1, size=(8, width))])
    summed = model._summed(torch.from_numpy(asked).to(model.card.device), {"w": model._in_pieces(rows)})
    assert np.array_equal(summed.cpu().numpy(), asked @ rows.astype(np.int64).T)
    assert int(np.abs(asked @ rows.astype(np.int64).T).max()) > 2**40 or width < 2816  # (far past what one sum in floating point, or two, would hold)


def test_what_a_cards_core_does_not_compute_of_it_is_refused_in_words(written, tmp_path):
    """A core told that it does not compute such a step refuses the file by the form it lacks; a router kept in
    runs of small whole numbers, which no file has had, and one that is not of the stream's width, are refused
    where the model is opened."""
    without = dataclasses.replace(card.COMPUTES, forms={**card.COMPUTES.forms, "feed": (shifts.DENSE_OR_MIXTURE,)})
    with pytest.raises(ValueError, match="'feed'.*later"):
        shifts.of(written, without)
    with pytest.raises(ValueError, match="is not of 8 rows by the stream's"):
        card.Card("cpu", kept=None).open({**written, "3.route.w": written["3.route.w"][:, :-1]})
    in_runs = a_small_one(tmp_path, run=32)
    assert int(in_runs["shape"][1]) == 32  # (one run of the kind below to a row)
    kept_so = {key: value for key, value in in_runs.items() if key != "2.route.w"}
    kept_so.update({"2.route.runs": np.array([3]), "2.route.small": np.zeros((EXPERTS, 32), dtype=np.uint8), "2.route.block.scale": np.ones((EXPERTS, 1), dtype=np.int32)})
    with pytest.raises(ValueError, match="router of a dense step beside a mixture of experts is kept in runs"):
        card.Card("cpu", kept=None).open(kept_so)


@pytest.mark.parametrize("how", DEVICES)
@pytest.mark.parametrize("asked", ["the best", "a temperature and a seed"])
def test_an_engine_with_a_card_writes_what_the_spec_chooses_and_a_job_goes_on_on_a_processor(gemma, tmp_path, asked, how):
    """Through the engine: ``generate`` on a card's core writes the tokens the spec chooses from the bent scores;
    and what a job remembers there goes to a processor's core (and back), where the job goes on to the same
    scores, a token at a time."""
    np.savez(tmp_path / "gemma.npz", **gemma)
    files = lambda weights: tmp_path / "gemma.npz"  # noqa: E731
    reference, sampling, ref = integer_spec.Reference(gemma), NARROWED[asked], ChunkRef("gemma")
    on_card, beside = WholeEngine(files, cards_core(how), room=128), WholeEngine(files, Processor((2, 3)), room=128)
    try:
        on_card.load(ref)
        beside.load(ref)
        assert type(on_card._models[("gemma", "", "", "base")].whole) is card.OnCard
        prompt, free = list(LONG[:9]), list(LONG[:9])
        for _ in range(8):
            free.append(by_the_spec(reference, free, sampling))
        assert list(on_card.generate(ref, "written", prompt, 8, sampling)) == free[len(prompt):]
        first = on_card.run(ref, "here", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(scores(first), wanted(reference, SHORT, list(range(len(SHORT)))))
        beside.import_state(ref, "moved", on_card.export_state(ref, "here"))
        feed, read = list(first.tokens), list(SHORT)
        for step in range(6):
            mine, theirs = on_card.run(ref, "here", tokens=feed, with_scores=True), beside.run(ref, "moved", tokens=feed, with_scores=True)
            read += feed
            assert np.array_equal(scores(mine), scores(theirs)) and np.array_equal(scores(mine), wanted(reference, read, [len(read) - 1])), step
            feed = list(mine.tokens)
        on_card.import_state(ref, "back", beside.export_state(ref, "moved"))
        assert np.array_equal(scores(on_card.run(ref, "back", tokens=feed, with_scores=True)), wanted(reference, read + feed, [len(read)]))
    finally:
        on_card.close()
        beside.close()
