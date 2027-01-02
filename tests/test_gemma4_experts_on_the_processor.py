"""A small Gemma 4 with experts on a processor's core, set against the spec: every whole number of every step of
the dense step and of the experts beside it, however the core is used (a token at a time, many in a call, several
jobs in a pass, on one thread and several, experts handed out to threads or taken in turn), handed over and cut in
two. A core that does not compute such a step says so."""

import dataclasses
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
from test_gemma4 import a_gemma4  # noqa: E402
from test_gemma4_on_the_processor import pushed as pushed_without_experts, scores, wanted  # noqa: E402
from test_gemma4_whole import asking_softly, tokens  # noqa: E402
from test_integer_forward import THREADS, curve_of_a_layer_refused, lib, loaded, pool, ways_for  # noqa: E402, F401

from fjotur.contract import ChunkRef, Part  # noqa: E402
from fjotur.engines.whole import card, forward, image, shifts  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402

SHORT, LONG = tokens(24, 1), tokens(320, 2)
LAYERS, EXPERTS, CHOSEN = 6, 8, 3
ASKED_MOST = 2 ** (integer_spec.ASKED - 1) - 1


def a_small_one(directory, run=16, mix=0, **sizes):
    """A small Gemma 4 with experts as whole numbers, with room for texts as long as the checks read."""
    a_gemma4(directory, experts=True, change=asking_softly(), small=1e-6, **sizes)
    torch.manual_seed(0)
    with torch.no_grad():
        return integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 18)], run=run, mix=mix, positions=384)[0]


def pushed(arrays):
    """The file with numbers a small random model does not come to by itself (another model, as good as any: what
    the file says is what is computed). Besides what the file without experts is pushed to: what each half makes
    is summed onto a finer grid, a layer and a half its own, so that it passes 24 bits and in some layers the 32
    it is cut off at, and an expert's sums pass their own limit; what the router reads is on a finer grid in some
    layers, so that it passes its 26 bits there; its scores are on a finer grid, so that several experts stand at
    the limit together; and under each of the four roots stands a number of the size of the rows there, each its
    own, so that it counts and one read for another shows."""
    out = pushed_without_experts(arrays)
    for half, finer in (("dense", (10, 5, 15, 7, 12, 3)), ("experts", (4, 9, 13, 16, 6, 11))):
        out[f"beside_{half}.f"] = out[f"beside_{half}.f"] + np.array(finer)
        for layer in range(LAYERS):
            root = 2 ** min(19 + finer[layer] - (half == "dense"), 30)
            out[f"floor_beside_{half}"][layer] = (root * root, root)
    out["g_route.f"] = out["g_route.f"] + np.array((0, 3, 1, 5, 2, 0))
    out["route.f"] = out["route.f"] + np.array((0, 1, 3, 0, 5, 2))
    for layer in range(LAYERS):
        for which, root in (("route", 2**22 + 12345 * layer), ("experts", 2**21 + 54321 * layer)):
            out[f"floor_{which}"][layer] = (root * root, root)
    return out


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    return a_small_one(tmp_path_factory.mktemp("gemma4 with experts"))


@pytest.fixture(scope="module", params=["as it is written", "pushed to where a small model does not come"])
def gemma(request, written):
    """Six layers as the small Gemma 4 without experts has them, each with a dense step and eight experts beside
    it, three to a position."""
    return written if request.param == "as it is written" else pushed(written)


def test_the_file_is_a_gemma4s_with_experts(gemma):
    said = shifts.of(gemma, forward.COMPUTES)
    assert [int(n) for n in gemma["feed"]] == [shifts.BESIDE] and shifts.mixture_said(gemma) == (EXPERTS, CHOSEN, 0, False)
    assert (said.bits, said.rows, said.inner, said.normed_back) == (32, 1, 1, 1) and len(said.layers) == LAYERS
    assert all(of.beside is not None and of.mixture is None and len(of.beside.asked) == int(gemma["shape"][1]) for of in said.layers)
    assert gemma["0.route.w"].shape == (EXPERTS, int(gemma["shape"][1])) and gemma["0.e0.gate.w"].shape[0] != gemma["0.gate.w"].shape[0]


def test_every_step_is_the_specs_however_the_core_is_used(gemma, lib, pool):  # noqa: F811
    reference = integer_spec.Reference(gemma)
    for way, handle in ways_for(lib, gemma):
        model = loaded(gemma, lib, pool, way, handle, from_=1)
        results = engine.checked(model, gemma, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"
        assert all(model.held(piece) == model.room_for(piece) > 0 for piece in [*range(LAYERS), "table", "scores"])


@pytest.mark.parametrize("run, mix", [(16, 4), (1024, 4), (1024, 0)], ids=["runs of 16, mixed by 4", "one run, mixed by 4", "one run"])  # (an expert's 12 inner values divide into blocks of 4)
def test_one_written_as_a_large_one_is(run, mix, tmp_path, lib, pool):  # noqa: F811
    """With its values mixed in blocks and scaled a run at a time, as a model too large for them to go into a
    product as they are: the dense step's and the experts' products take them so, and the router's rows are still
    summed against what it reads as it is."""
    arrays = a_small_one(tmp_path, run, mix)
    assert int(arrays["values.run"][0]) == run and (int(arrays["values.mix"][0]) if "values.mix" in arrays else 0) == mix
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        results = engine.checked(loaded(arrays, lib, pool, way, handle, from_=1), arrays, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"


@pytest.mark.parametrize("inner, expert_inner", [(24, 12), (24, 40), (48, 64)], ids=["both under the width", "the experts' above the dense step's and the width", "both above the width"])
def test_inner_sizes_in_every_order_are(inner, expert_inner, tmp_path, lib, pool):  # noqa: F811
    """The model the other tests read has a dense step wider inside than the model, and experts narrower: one
    order of the three sizes a pass's room goes by. The real model's is another (both under the width); so are
    experts wider inside than the dense step."""
    from test_gemma4 import WIDTH

    arrays = a_small_one(tmp_path, inner=inner, expert_inner=expert_inner)
    assert (arrays["0.gate.w"].shape[0], arrays["0.e0.gate.w"].shape[0], int(arrays["shape"][1])) == (inner, expert_inner, WIDTH)
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        model = loaded(arrays, lib, pool, way, handle, from_=1)
        results = engine.checked(model, arrays, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"
        assert all(model.held(piece) == model.room_for(piece) > 0 for piece in [*range(LAYERS), "table", "scores"])


def test_the_model_is_not_an_empty_one(gemma, request):
    """Numbers that are all nothing, or all at their limit, or experts that are always the same three, would agree
    whatever the core did. As written: every expert is gone through somewhere, positions differ in their choices,
    and nothing of the step is cut off. Pushed: what the router reads, its scores, an expert's sums and what each
    half makes are each cut off at some places and not at most; and at some positions more experts stand at the
    scores' limit than a position goes through, so that their numbers choose."""
    is_pushed = "pushed" in request.node.callspec.id
    reference = integer_spec.Reference(gemma)
    reference.seen, reference.cut, reference.feed.picked = [], {}, []
    with torch.no_grad():
        reference.forward(LONG[:64], at=list(range(64)))
    seen, picked = dict(reference.seen), torch.stack(reference.feed.picked)
    assert picked.shape == (LAYERS, 64, CHOSEN) and all(len(torch.unique(layer)) == EXPERTS for layer in picked)
    assert all(len({tuple(sorted(row.tolist())) for row in layer}) > 8 for layer in picked)
    asked = torch.stack([seen[f"{layer} asked"] for layer in range(LAYERS)]).abs()
    routed = torch.stack([seen[f"{layer} routed"] for layer in range(LAYERS)])
    assert 2**16 < int(asked.float().median()) and bool((asked == ASKED_MOST).any()) == is_pushed and float((asked == ASKED_MOST).float().mean()) < 0.2
    at_the_limit = (routed == integer_spec.TOP).sum(-1)
    assert bool((at_the_limit > CHOSEN).any()) == is_pushed and float((routed.abs() == integer_spec.TOP).float().mean()) < 0.5
    for kind in ("an expert's sums", "route", "what a step makes"):
        past, of = reference.cut[kind]
        assert (0 < past < of // 3) == is_pushed, (kind, past, of)
    for name in ("mixture", "beside, dense", "beside, experts", "x_experts", "inner"):
        values = torch.cat([seen[f"{layer} {name}"].reshape(-1) for layer in range(LAYERS)]).abs()
        assert 0 < int(values.float().median()), name
    mixture = torch.cat([seen[f"{layer} mixture"].reshape(-1) for layer in range(LAYERS)]).abs()
    assert bool((mixture > integer_spec.WRITTEN).any()) == is_pushed


def rows_no_text_brings(width, most):
    """Rows of a stream: the largest there can be, of one sign and in turn; a row far under any small number; one
    with a few columns far larger than the rest; and any."""
    drawn = np.random.default_rng(11)
    few_large = drawn.integers(-2**12, 2**12, size=width)
    few_large[[3, 11, 20]] = (most, -most, most // 3)
    return np.stack([np.full(width, most), np.where(np.arange(width) % 2, -most, most), drawn.integers(-3, 4, size=width), np.zeros(width, dtype=np.int64), few_large,
                     drawn.integers(-2**23, 2**23, size=width), drawn.integers(-most, most, size=width)])


def test_what_the_router_reads_and_its_sums_alone_are_the_specs(gemma, request, lib, pool):  # noqa: F811
    """The router's reading of rows no text brings, and its sums of that reading; and its sums of the largest
    reading there can be, signed as each row is so that they add up: what whole numbers of any size give. (As a
    file is written no row reaches the reading's limit: its grid is the finest on which the largest gain's column
    cannot. In the file that is pushed some do.)"""
    reference, model = integer_spec.Reference(gemma), loaded(gemma, lib, pool)
    width = int(gemma["shape"][1])
    rows, at_the_limit = rows_no_text_brings(width, reference.most), 0
    for layer in range(LAYERS):
        reference.seen = []
        with torch.no_grad():
            theirs = reference.feed.route(reference, torch.from_numpy(rows), layer).numpy()
        asked = dict(reference.seen)[f"{layer} asked"].numpy()
        mine = np.stack([model.asked_alone(layer, row) for row in rows])
        assert np.array_equal(mine, asked), layer
        at_the_limit += int((np.abs(asked) == ASKED_MOST).sum())
        assert np.array_equal(np.clip(np.stack([model.routed_alone(layer, row) for row in mine]), -integer_spec.TOP, integer_spec.TOP), theirs), layer
        weights, by = gemma[f"{layer}.route.w"].astype(np.int64), gemma[f"{layer}.route.f"].astype(np.int64) + int(gemma["g_route.f"][layer]) - int(gemma["route.f"][layer])
        for expert in range(EXPERTS):
            largest = ASKED_MOST * np.where(weights[expert] < 0, -1, 1)
            total, shift = sum(int(w) * int(v) for w, v in zip(weights[expert], largest)), int(by[expert])
            expected = (total + (1 << (shift - 1))) >> shift if shift > 0 else total << -shift
            assert int(model.routed_alone(layer, largest)[expert]) == expected, (layer, expert)
    assert (0 < at_the_limit < rows.size * LAYERS // 4) == ("pushed" in request.node.callspec.id), at_the_limit


def test_the_experts_own_curve_that_is_short_or_past_a_value_is_refused_by_both_cores(written, lib, pool):  # noqa: F811
    """The experts beside a dense step put their gates through a curve of their own, read from a table by the gate
    cut to a value, as the dense step's is from the layer's: a file in which either, in whichever layer, has not a
    number for every value, or has one that is no value, is refused by both cores as they open it."""
    last = int(written["shape"][0]) - 1
    assert last > 0
    for name in (f"{last}.experts.curve", "0.experts.curve", f"{last}.curve"):
        curve_of_a_layer_refused(written, name, lib, pool)


def test_a_core_that_does_not_compute_it_says_so(gemma):
    with pytest.raises(ValueError, match="'kinds'"):
        shifts.of(gemma, shifts.EARLIEST)
    assert type(card.Card("cpu", kept=None).open(gemma)) is card.OnCard  # (a card's core computes it too)
    for computes in (forward.COMPUTES, card.COMPUTES):  # one that computes all the rest of a Gemma 4, and not experts beside a dense step: said by that
        without = dataclasses.replace(computes, forms={**computes.forms, "feed": (shifts.DENSE_OR_MIXTURE,)})
        with pytest.raises(ValueError, match="'feed'.*later"):
            shifts.of(gemma, without)


def test_what_no_file_has_together_is_refused(written, tmp_path, lib, pool):  # noqa: F811
    """Such a step is a Gemma 4's in every file there is. A file that says it with another way of reading the
    stream, of keeping a position's inner values or of weighting the experts, or without saying its experts, has
    been set against nothing; so has a mixture alone in a file of these forms, and a router kept in runs."""
    with pytest.raises(ValueError, match="does not say how many experts"):
        shifts.of({key: value for key, value in written.items() if key != "moe"}, forward.COMPUTES)
    for changed in ({"moe": np.array([EXPERTS, CHOSEN, 1, 0])}, {"moe": np.array([EXPERTS, CHOSEN, 0, 1])}, {"inner": np.array([0])}, {"rows": np.array([0])}):
        with pytest.raises(ValueError, match="this file says otherwise"):
            shifts.of({**written, **changed}, forward.COMPUTES)
    without_floor = {key: value for key, value in written.items() if key != "floor_route"}
    with pytest.raises(ValueError, match="this file says otherwise"):
        shifts.of(without_floor, forward.COMPUTES)
    with pytest.raises(ValueError, match="normalised before it is added, in a model with a mixture of experts"):
        shifts.of({**written, "feed": np.array([shifts.DENSE_OR_MIXTURE])}, forward.COMPUTES)
    in_runs = a_small_one(tmp_path, run=32)
    width = int(in_runs["shape"][1])
    assert width == 32  # (one run of the kind below to a row)
    kept_so = {key: value for key, value in in_runs.items() if key != "2.route.w"}
    kept_so.update({"2.route.runs": np.array([3]), "2.route.small": np.zeros((EXPERTS, 32), dtype=np.uint8), "2.route.block.scale": np.ones((EXPERTS, 1), dtype=np.int32)})
    with pytest.raises(ValueError, match="router of a dense step beside a mixture of experts is kept in runs"):
        loaded(kept_so, lib, pool)


def test_a_job_is_handed_over_and_the_model_cut_in_two(gemma, tmp_path):
    """What a job remembers goes to another device and the job goes on there exactly; and the model cut between
    two devices gives what one gives, wherever the cut lies. Such a model is not laid out in a file: an engine
    holds it from its numbers."""
    np.savez(tmp_path / "gemma.npz", **gemma)
    core = Processor((1, 1))
    with pytest.raises(ValueError, match="mixture of experts is not written as one file yet"):
        image.lay(core, tmp_path / "gemma.npz")
    core.close()

    def files(weights):
        return tmp_path / "gemma.npz"

    reference = integer_spec.Reference(gemma)
    here, other = WholeEngine(files, Processor((2, 3)), room=128), WholeEngine(files, Processor((2, 3)), room=128)
    try:
        ref = ChunkRef("gemma")
        here.load(ref)
        other.load(ref)
        assert isinstance(other._models[("gemma", "", "", "base")].whole, forward.Whole)
        first = here.run(ref, "here", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(scores(first), wanted(reference, SHORT, list(range(len(SHORT)))))
        other.import_state(ref, "moved", here.export_state(ref, "here"))
        feed, read = list(first.tokens), list(SHORT)
        for _ in range(8):
            mine, theirs = here.run(ref, "here", tokens=feed, with_scores=True), other.run(ref, "moved", tokens=feed, with_scores=True)
            read += feed
            assert np.array_equal(scores(mine), scores(theirs)) and np.array_equal(scores(mine), wanted(reference, read, [len(read) - 1]))
            feed = list(mine.tokens)
        for cut in (1, 3, 5):
            front, back = ChunkRef("gemma", Part(0, cut, reads_tokens=True, gives_scores=False)), ChunkRef("gemma", Part(cut, None, reads_tokens=False, gives_scores=True))
            here.load(front)
            other.load(back)
            job = f"cut {cut}"
            for part in (LONG[:70], LONG[70:75]):
                out = other.run(back, job, hidden=here.run(front, job, tokens=part).hidden, last=len(part), with_scores=True)
            assert np.array_equal(scores(out), wanted(reference, LONG[:75], list(range(70, 75))))
            here.unload(front)
            other.unload(back)
    finally:
        here.close()
        other.close()
