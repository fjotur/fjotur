"""A model whose layers differ in their heads, a head's width, what a job remembers of a position and the table a
head is turned by (a file's "layout"), on a processor's core: every step is the spec's, a job's memory is handed
over layer by layer in each layer's own size, the model laid out in a file is mapped, and a core that does not
compute such layers refuses the file in words."""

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
from test_integer_forward import (CARDS, LAYERS, LONG, SHORT, THREADS, cards_core, lib, loaded, pool, random_weights,  # noqa: E402, F401
                                  read_on_a_card_as_the_reference_reads, tokens)

from fjotur.contract import ChunkRef, Part  # noqa: E402
from fjotur.engine import EngineError  # noqa: E402
from fjotur.engines.whole import card, forward, image, shifts  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402

# Each layer's heads, a head's width, heads of keys, columns turned, and which table turns them: the middle one
# is narrower across its heads (96 numbers, where the others have 128) and keeps half as much of a position.
LAYOUT = [[8, 16, 4, 16, 0, 0, 0], [3, 32, 1, 8, 1, 0, 0], [8, 16, 4, 16, 0, 0, 0]]
KEPT = [kv_heads * head for _, head, kv_heads, *_ in LAYOUT]
WINDOWS = {"every position before": (0, 0, 0), "the last positions only": (0, 5, 40)}  # how many positions each layer looks at, itself among them (0: all)
NAME = "layers of their own sizes"


def of_their_own_sizes(arrays) -> dict:
    """A file of two layers alike made into one of three that differ: the second layer once with fewer rows of its
    queries, keys and values (and as many fewer columns of what attention's last product takes), and once as it
    was. What the file says is the model: the spec and a core read the same numbers."""
    assert int(arrays["shape"][0]) == LAYERS == 2
    made = {key: np.asarray(value) for key, value in arrays.items()}
    for key in [key for key in made if key.startswith("1.")]:
        made["2." + key[2:]] = made[key]
    heads, head, kv_heads, *_ = LAYOUT[1]
    for product, rows in (("q", heads * head), ("k", kv_heads * head), ("v", kv_heads * head)):
        for kind in ("w", "f", "b"):
            made[f"1.{product}.{kind}"] = made[f"1.{product}.{kind}"][:rows]
    made["1.o.w"] = made["1.o.w"][:, :heads * head]
    for key, value in list(made.items()):  # what the file says layer by layer: the new last layer's as the second's
        if not key[0].isdigit() and key != "shape" and len(value) == LAYERS:
            made[key] = value[[0, 1, 1]]
    made["resid.f"] = np.concatenate([made["resid.f"], made["resid.f"][-1:].repeat(2)])  # (the stream stays on the grid it was left on)
    made["shape"] = np.array([3, *made["shape"][1:]])
    made["layout"] = np.array(LAYOUT)
    made["cos.1"], made["sin.1"] = made["cos"][:, 4:8], made["sin"][:, 4:8]  # a table of its own for the four pairs the middle layer turns
    return made


@pytest.fixture(scope="module", params=list(WINDOWS))
def own(request, tmp_path_factory):
    directory = tmp_path_factory.mktemp("own_sizes")
    random_weights(directory, heads=LAYOUT[0][0], kv_heads=LAYOUT[0][2])
    torch.manual_seed(0)
    made = of_their_own_sizes(integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 16)], run=16)[0])
    made["layout"][:, 5] = WINDOWS[request.param]
    return made


@pytest.fixture(scope="module")
def files(own, tmp_path_factory):
    directory = tmp_path_factory.mktemp("own_sizes_files")
    np.savez(directory / "own.npz", **own)
    core = Processor((1, 1))
    image.lay(core, directory / "own.npz")
    core.close()
    return lambda weights: directory / "own.npz"


def wanted(reference, read, at):
    with torch.no_grad():
        return reference.forward(read, at=at).numpy().astype(np.float32) / 4096.0


def scores(out):
    return np.frombuffer(out.scores.data, dtype=np.float32).reshape(out.scores.shape)


def test_every_step_of_layers_of_their_own_sizes(own, lib, pool):  # noqa: F811
    reference = integer_spec.Reference(own)
    assert [(at.heads * at.head, at.kv_heads * at.head, at.turned, at.table) for at in reference.at] == [(128, 64, 16, ""), (96, 32, 8, ".1"), (128, 64, 16, "")]
    model = loaded(own, lib, pool)
    assert [(at.across, at.kept, at.turned, at.table) for at in model.at] == [(128, 64, 16, ""), (96, 32, 8, ".1"), (128, 64, 16, "")]
    assert model.noted[1] == model.noted[0] - 3 * 32  # (a layer notes its queries twice and what its heads gave: each as wide as its own heads together)
    assert [at.window for at in model.at] == [at.window for at in reference.at] == [int(n) for n in own["layout"][:, 5]]
    results = engine.checked(model, own, reference, SHORT, LONG, threads=THREADS)
    assert not [what for what, same in results if not same]


def test_a_head_is_turned_by_its_layers_own_table(own, lib, pool):  # noqa: F811
    reference, model = integer_spec.Reference(own), loaded(own, lib, pool)
    drawn = np.random.default_rng(3)
    for layer, at in enumerate(reference.at):
        x = drawn.integers(-integer_spec.TOP, integer_spec.TOP + 1, size=(at.heads, at.head))
        for position in (0, 1, 77, 2047):
            want = reference.turn(torch.from_numpy(x)[:, None, :].expand(-1, position + 1, -1), position + 1, by=at)[:, position].numpy()
            assert np.array_equal(model.turn_alone(x, position, layer), want), (layer, position)


@pytest.mark.parametrize("there", ["loaded", "mapped"])
def test_a_job_is_handed_over_and_a_model_cut_in_two_with_each_layers_own_memory(own, files, there):
    """What a job remembers goes to another device layer by layer, each in its own size, and the job goes on there
    exactly; a model cut between two devices gives what one gives, wherever the cut lies; and the other device
    computes from the model laid out in a file as from its numbers."""
    reference = integer_spec.Reference(own)
    here, other = WholeEngine(files, Processor((2, 3), laid=None), room=128), WholeEngine(files, Processor((2, 3), **({"laid": None} if there == "loaded" else {})), room=128)
    try:
        ref = ChunkRef(NAME)
        here.load(ref)
        other.load(ref)
        assert isinstance(other._models[(NAME, "", "", "base")].whole, forward.Mapped if there == "mapped" else forward.Whole)
        first = here.run(ref, "here", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(scores(first), wanted(reference, SHORT, list(range(len(SHORT)))))
        state = here.export_state(ref, "here")
        assert state.nbytes == len(SHORT) * 2 * 2 * sum(KEPT)
        assert [tuple(state.layers[n].keys.shape) for n in range(3)] == [(1, len(SHORT), kv_heads, head) for _, head, kv_heads, *_ in LAYOUT]
        other.import_state(ref, "moved", state)
        feed = list(first.tokens)
        read = list(SHORT)
        for _ in range(4):
            mine, theirs = here.run(ref, "here", tokens=feed, with_scores=True), other.run(ref, "moved", tokens=feed, with_scores=True)
            read += feed
            assert np.array_equal(scores(mine), scores(theirs)) and np.array_equal(scores(mine), wanted(reference, read, [len(read) - 1]))
            feed = list(mine.tokens)
        swapped = type(state)(state.tokens_read, {**state.layers, 1: state.layers[0]}, state.weights, state.quantization, state.compute_dtype, state.version)
        with pytest.raises(EngineError, match="layer 1"):
            other.import_state(ref, "swapped", swapped)  # (a layer's memory in another layer's size is not taken)
        for cut in (1, 2):
            front, back = ChunkRef(NAME, Part(0, cut, reads_tokens=True, gives_scores=False)), ChunkRef(NAME, Part(cut, None, reads_tokens=False, gives_scores=True))
            here.load(front)
            other.load(back)
            job = f"cut {cut}"
            for part in (LONG[:70], LONG[70:75]):
                out = other.run(back, job, hidden=here.run(front, job, tokens=part).hidden, last=len(part), with_scores=True)
            assert np.array_equal(scores(out), wanted(reference, LONG[:75], list(range(70, 75))))
            # (a layer that looks at its last positions only hands over what it keeps: those and the ones a pass gives back)
            handed = [min(75, int(window) - 1 + forward.MOST_TAKEN_BACK) if window else 75 for window in own["layout"][cut:, 5]]
            assert other.export_state(back, job).nbytes == 2 * 2 * sum(count * kept for count, kept in zip(handed, KEPT[cut:]))
            here.unload(front)
            other.unload(back)
    finally:
        here.close()
        other.close()


@pytest.mark.parametrize("how", CARDS)
def test_layers_of_their_own_sizes_are_the_references_on_a_cards_core(own, how):
    """A card's core computes such layers by the library's steps, each layer's heads cut, turned and remembered in
    its own size: a text read in calls of several sizes, several jobs sharing passes after texts of their own and
    a job read in two parts of the model (cut before and after the layer that differs) give the spec's scores,
    each way the core can go. The card's own kernels are told one size for every layer, so where they are there
    such a model goes without them, as a model of one size goes on a card that has none. Layers that look at their
    last positions only it does not compute, and says so."""
    if any(int(n) for n in own["layout"][:, 5]):
        assert not card.COMPUTES.windows
        with pytest.raises(ValueError, match="look at their last positions only"):
            cards_core(how).open(own)
        return
    reference = integer_spec.Reference(own)
    for split in (1, 2):
        model = cards_core(how).open(own)
        assert model.lies is None and not model.alike and [(at.across, at.kept, at.turned, at.table) for at in model.at] == [(128, 64, 16, ""), (96, 32, 8, ".1"), (128, 64, 16, "")]
        read_on_a_card_as_the_reference_reads(model, reference, how, split=split)
    # what a job remembers, in bytes: each layer's own, as the processor's core counts them
    job = model.job(64)
    assert job.a_position_takes() == sum(2 * 2 * kept for kept in KEPT) and model.a_jobs_sizes()[0] == job.a_position_takes()
    assert model.remembers(0, 3, 64) == sum(2 * 2 * kept * 65 for kept in KEPT) and model.remembers(1, 2, 10) == 2 * 2 * KEPT[1] * 11


@pytest.mark.parametrize("first_on", ["a processor", "a card"])
def test_a_job_of_layers_of_their_own_sizes_goes_between_a_cards_core_and_a_processors(own, files, first_on):
    """What a job remembers is handed over a layer at a time in the layer's own size, from a processor's core to a
    card's or the other way, and the job goes on there exactly; and a model cut between the two, before or after
    the layer that differs, gives what one core gives. A card's chunk of such layers says of itself what one of
    layers of one size says: every position is kept, so a job may be taken back any number of tokens."""
    if any(int(n) for n in own["layout"][:, 5]):
        pytest.skip("a card's core does not compute layers that look at their last positions only")
    reference = integer_spec.Reference(own)
    cores = [lambda: Processor((2, 3), laid=None), lambda: card.Card("cpu", kept=None)]
    here, other = (WholeEngine(files, core(), room=128) for core in (cores if first_on == "a processor" else cores[::-1]))
    try:
        ref = ChunkRef(NAME)
        here.load(ref)
        other.load(ref)
        on_card = other if first_on == "a processor" else here
        assert on_card.keeps_last(ref) == {} and on_card.goes_back(ref) is None and on_card.given_back(ref) is None
        first = here.run(ref, "here", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(scores(first), wanted(reference, SHORT, list(range(len(SHORT)))))
        state = here.export_state(ref, "here")
        assert state.nbytes == len(SHORT) * 2 * 2 * sum(KEPT)
        assert [tuple(state.layers[n].keys.shape) for n in range(3)] == [(1, len(SHORT), kv_heads, head) for _, head, kv_heads, *_ in LAYOUT]
        other.import_state(ref, "moved", state)
        feed, read = list(first.tokens), list(SHORT)
        for _ in range(4):
            mine, theirs = here.run(ref, "here", tokens=feed, with_scores=True), other.run(ref, "moved", tokens=feed, with_scores=True)
            read += feed
            assert np.array_equal(scores(mine), scores(theirs)) and np.array_equal(scores(mine), wanted(reference, read, [len(read) - 1]))
            feed = list(mine.tokens)
        other.rewind(ref, "moved", 3)  # (what it was brought and what it read since are all there to go back over)
        again = other.run(ref, "moved", tokens=read[-3:], last=3, with_scores=True)
        assert np.array_equal(scores(again), wanted(reference, read, list(range(len(read) - 3, len(read)))))
        other.fork(ref, "moved", "copied")  # (a copy of it, as a queue makes one each turn: every layer's memory in the layer's own size)
        one, copy = (other.run(ref, job, tokens=feed, with_scores=True) for job in ("moved", "copied"))
        assert np.array_equal(scores(one), scores(copy)) and np.array_equal(scores(copy), wanted(reference, read + feed, [len(read)]))
        swapped = type(state)(state.tokens_read, {**state.layers, 1: state.layers[0]}, state.weights, state.quantization, state.compute_dtype, state.version)
        with pytest.raises(EngineError):
            other.import_state(ref, "swapped", swapped)  # (a layer's memory in another layer's size is not taken)
        for cut in (1, 2):
            front, back = ChunkRef(NAME, Part(0, cut, reads_tokens=True, gives_scores=False)), ChunkRef(NAME, Part(cut, None, reads_tokens=False, gives_scores=True))
            here.load(front)
            other.load(back)
            job = f"cut {cut}"
            for part in (LONG[:70], LONG[70:75]):
                out = other.run(back, job, hidden=here.run(front, job, tokens=part).hidden, last=len(part), with_scores=True)
            assert np.array_equal(scores(out), wanted(reference, LONG[:75], list(range(70, 75))))
            assert other.export_state(back, job).nbytes == 2 * 2 * 75 * sum(KEPT[cut:])
            here.unload(front)
            other.unload(back)
    finally:
        here.close()
        other.close()


def test_a_core_that_does_not_compute_such_layers_refuses_the_file(own):
    """Read by the file's "shape" alone the middle layer would be cut in the wrong heads, with no word. So what a
    core computes is its own to say, and the file is refused by one that does not say it computes such layers."""
    assert shifts.of(own, forward.COMPUTES).layers and card.COMPUTES.own_sizes
    with pytest.raises(ValueError, match="its layers have sizes of their own"):
        shifts.of(own, dataclasses.replace(card.COMPUTES, own_sizes=False))
    layout = np.array(own["layout"])
    layout[1, 1] = 512  # a head too wide for a card's sums of halves, in one layer only: looked for in every layer, and said
    with pytest.raises(ValueError, match="a head of 512 columns is too wide"):
        card.Card("cpu", kept=None).open({**own, "layout": layout})
    everywhere = {**own, "layout": np.array(LAYOUT)}  # (every layer looking at every position: what a card's core computes)
    for short in ({"cos.1": own["cos.1"][:-1]}, {"sin.1": own["sin.1"][:, :-1]}):  # a layer's own table with a position or a column too few
        with pytest.raises(ValueError, match="layer 1 turns 8 columns .* its table of turnings"):
            card.Card("cpu", kept=None).open({**everywhere, **short})
    layout = np.array(own["layout"])
    layout[1, 6] = 1  # values that are the key's sums: of a layer of normalised attention only, on a core that computes that
    with pytest.raises(ValueError, match="takes its values from the key's sum .* is not of normalised attention"):
        shifts.of({**own, "layout": layout}, forward.COMPUTES)
    with pytest.raises(ValueError, match="take their values from the key's sum"):
        shifts.of({**own, "layout": layout}, dataclasses.replace(forward.COMPUTES, values_from_keys=False))
    layout = np.array(own["layout"])
    layout[0, 5] = 7  # a window where this core looks at every position: said, not passed over
    with pytest.raises(ValueError, match="look at their last positions only"):
        shifts.of({**own, "layout": layout}, dataclasses.replace(forward.COMPUTES, windows=()))
    assert shifts.of({**own, "layout": layout}, forward.COMPUTES).layers
    with pytest.raises(ValueError, match="written by a later one"):
        shifts.layouts({**own, "layout": np.array(LAYOUT)[:, :6]})
