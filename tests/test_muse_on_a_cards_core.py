"""A small Muse Glimmer on a card's core, set against the spec: its scores however the core is used (a text read
in calls of several sizes, several jobs in a pass, a job read in two parts of the model, each way a card's core can
go), with its matrices as bytes and as its files' runs, and a job carried between a card's core and a
processor's."""

import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "reference"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import integer_model  # noqa: E402, I001
import integer_spec  # noqa: E402
import runs  # noqa: E402
from test_integer_forward import CARDS, FROM_TEXT, cards_core, read_on_a_card_as_the_reference_reads  # noqa: E402
from test_muse import a_muse  # noqa: E402
from test_muse_on_the_processor import LONG, SHORT, KeptInRuns, as_whole_numbers, pushed, scores, wanted  # noqa: E402
from test_muse_whole import AS_FAR, SOFTLY, tokens  # noqa: E402

from fjotur.contract import ChunkRef, Part  # noqa: E402
from fjotur.engines.whole import card, forward, shifts  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    return as_whole_numbers(tmp_path_factory.mktemp("muse_card"))


@pytest.fixture(scope="module", params=["as it is written", "pushed to where a small model does not come", "with scores as far as the model's own reach"])
def muse(request, written, tmp_path_factory):
    """Six layers, of which the second and the last look at everything and turn nothing and the rest look at their
    last 5 positions; every layer's values as their matrix gives them, and a gate of its own on what attention
    gives: as it is written; pushed (``test_muse_on_the_processor.pushed``); and with a query multiplied so far
    that a score reaches where the model's own do."""
    if request.param == "with scores as far as the model's own reach":
        return as_whole_numbers(tmp_path_factory.mktemp("far_card"), factor=AS_FAR)
    return written if request.param == "as it is written" else pushed(written)


def test_the_file_is_a_muses_and_both_cores_say_they_compute_it(muse):
    for computes in (card.COMPUTES, forward.COMPUTES):
        said = shifts.of(muse, computes)
        assert {of.kind for of in said.layers} == {shifts.NORMED_LET} and (said.bits, said.rows, said.inner, said.normed_back) == (32, 1, 0, 1)
        assert all(of.lets and not of.values_normed for of in said.layers)
    assert [layer.window for layer in shifts.layouts(muse)] == [5, 0, 5, 5, 5, 0] and shifts.NORMED_LET in card.COMPUTES.windows and "cap" in muse


@pytest.mark.parametrize("how", [*CARDS, FROM_TEXT, FROM_TEXT + ", step by step"])
def test_a_muse_is_the_specs_on_a_cards_core(muse, how):
    """A card's core computes such a model by the library's steps: a text read in calls of several sizes (longer
    than the layers that look at their last 5 positions look at), several jobs sharing passes after texts of
    their own and a job read in two parts of the model, cut before and after a layer that looks at everything,
    give the spec's scores, each way the core can go. Where a card has kernels of its own such a model goes
    without them, and says so with each reason."""
    reference = integer_spec.Reference(muse)
    for split in (1, 2, 5):
        model = cards_core(how).open(muse)
        assert type(model) is card.OnCard and model.lies is None
        read_on_a_card_as_the_reference_reads(model, reference, how, split=split, tokens=tokens)
    # what it goes without on a card that has kernels of its own, each reason in words (layers of one size, turned otherwise; a value as it is)
    # What it goes without where a card has kernels of its own, each reason in words: the kernels that look back
    # where memory lies (its layers are of one size, turned otherwise; a value is as its sum left it), and the
    # kernels made of runs of small steps (those, and each form that is not the first).
    sizes = ("its layers do not all turn the same columns of a head by the position", "4 of its 6 layers look at their last positions only")
    without = dict(model.goes_without)
    assert (card.WHERE_IT_LIES in without) == hasattr(model.card.own, "remembered") and (card.RUNS_OF_STEPS in without) == model.card.fused
    assert without.pop(card.WHERE_IT_LIES, None) in (None, (*sizes, "it has layers that bring each head's query and key to length one"))
    steps = without.pop(card.RUNS_OF_STEPS, None)
    assert steps is None or (steps[:2] == sizes and any("'rows' is 1" in why for why in steps) and not any("'inner'" in why for why in steps))
    assert not without and ("memory where it lies" in how or how.startswith(FROM_TEXT)) <= bool(model.goes_without)  # (so the reasons are looked at here, without a card)
    job = model.job(64)  # what a job remembers, in bytes: each layer's own
    assert job.a_position_takes() == sum(2 * 2 * at.kept for at in model.at) == model.a_jobs_sizes()[0]


@pytest.mark.parametrize("run, mix", [(16, 8), (1024, 16), (1024, 0)], ids=["runs of 16, mixed by 8", "one run, mixed by 16", "one run"])
def test_a_muse_written_as_a_large_one_is_the_specs_on_a_cards_core(run, mix, tmp_path):
    """Written as a large model is, its values mixed in blocks and scaled a run at a time: the same steps with that
    under them give the spec's scores (the gate's sums taken of the mixed values, like any product's)."""
    arrays = as_whole_numbers(tmp_path, run=run, mix=mix)
    assert int(arrays["values.run"][0]) == run and (int(arrays["values.mix"][0]) if "values.mix" in arrays else 0) == mix
    read_on_a_card_as_the_reference_reads(cards_core("step by step").open(arrays), integer_spec.Reference(arrays), "step by step", split=2, tokens=tokens)


@pytest.mark.parametrize("how", ["step by step", "weights as bytes"])
def test_a_muse_whose_matrices_are_its_files_runs_is_the_specs_on_a_cards_core(tmp_path, how):
    """As the model's own files are read: its matrices in the source's runs of small whole numbers, which stay
    packed on the card, the gate's among them."""
    a_muse(tmp_path, factor=SOFTLY, cap=20.0, inner=64)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(KeptInRuns(tmp_path)), [tokens(40, seed) for seed in range(10, 18)], run=runs.VALUES_RUN, mix=0, positions=384)[0]
    model = cards_core(how).open(arrays)
    assert {"0.let", "0.q", "5.down", "head", "embed"} <= set(model.in_runs)
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(arrays), how, split=2, tokens=tokens)


@pytest.fixture(scope="module")
def files(muse, tmp_path_factory):
    directory = tmp_path_factory.mktemp("muse_card_files")
    np.savez(directory / "muse.npz", **muse)
    return lambda weights: directory / "muse.npz"


@pytest.mark.parametrize("first_on", ["a processor", "a card"])
def test_a_job_goes_between_a_cards_core_and_a_processors(muse, files, first_on):
    """What a job remembers of each layer (keys over their roots, values as their sums) is handed from a
    processor's core to a card's or the other way, and the job goes on there exactly, past what the layers that
    look at their last 5 positions look at, and with tokens taken back; a job long enough for the processor to
    have let go of some positions comes to the card with what the processor kept, and goes on; and the model cut
    between the two, wherever the cut lies, gives what one core gives."""
    reference, at = integer_spec.Reference(muse), shifts.layouts(muse)
    cores = [lambda: Processor((2, 3), laid=None), lambda: card.Card("cpu", kept=None)]
    here, other = (WholeEngine(files, core(), room=128) for core in (cores if first_on == "a processor" else cores[::-1]))
    try:
        ref = ChunkRef("muse")
        here.load(ref)
        other.load(ref)
        on_card = other if first_on == "a processor" else here
        assert isinstance(on_card._models[("muse", "", "", "base")].whole, card.OnCard)
        first = here.run(ref, "here", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(scores(first), wanted(reference, SHORT, list(range(len(SHORT)))))
        state = here.export_state(ref, "here")
        assert [tuple(state.layers[n].keys.shape) for n in range(len(at))] == [(1, len(SHORT), layer.kv_heads, layer.head) for layer in at]
        other.import_state(ref, "moved", state)
        feed, read = list(first.tokens), list(SHORT)
        for _ in range(8):  # (past the window of the layers that look at their last 5)
            mine, theirs = here.run(ref, "here", tokens=feed, with_scores=True), other.run(ref, "moved", tokens=feed, with_scores=True)
            read += feed
            assert np.array_equal(scores(mine), scores(theirs)) and np.array_equal(scores(mine), wanted(reference, read, [len(read) - 1]))
            feed = list(mine.tokens)
        other.rewind(ref, "moved", 3)
        again = other.run(ref, "moved", tokens=read[-3:], last=3, with_scores=True)
        assert np.array_equal(scores(again), wanted(reference, read, list(range(len(read) - 3, len(read)))))
        here.run(ref, "long", tokens=LONG[:100])
        state = here.export_state(ref, "long")
        kept = [state.layers[n].keys.shape[1] for n in range(len(at))]
        # (a processor has let go of the earliest positions of the layers that look at their last 5; a card of none)
        assert all(count == 100 for count, layer in zip(kept, at) if not layer.window) and all((count < 100) == (first_on == "a processor") for count, layer in zip(kept, at) if layer.window)
        other.import_state(ref, "long", state)
        out = other.run(ref, "long", tokens=LONG[100:104], last=4, with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, LONG[:104], list(range(100, 104))))
        for cut in (1, 2, 5):
            front, end = ChunkRef("muse", Part(0, cut, reads_tokens=True, gives_scores=False)), ChunkRef("muse", Part(cut, None, reads_tokens=False, gives_scores=True))
            here.load(front)
            other.load(end)
            job = f"cut {cut}"
            for part in (LONG[:70], LONG[70:75]):
                out = other.run(end, job, hidden=here.run(front, job, tokens=part).hidden, last=len(part), with_scores=True)
            assert np.array_equal(scores(out), wanted(reference, LONG[:75], list(range(70, 75))))
            here.unload(front)
            other.unload(end)
    finally:
        here.close()
        other.close()
