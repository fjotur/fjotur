"""A model whose layers differ in their heads, a head's width, what a job remembers of a position and the table a
head is turned by (a file's "layout"), on a processor's core: every step is the spec's, a job's memory is handed
over layer by layer in each layer's own size, the model laid out in a file is mapped, and a core that does not
compute such layers refuses the file in words. And on a card's core, with layers that look at their last positions
only among them: those keep every position there and are not shown the earlier ones, and a job brought from where
such a layer keeps only its last goes on, and back as far as what came reaches."""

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
from test_integer_forward import (CARDS, LAYERS, LONG, SHORT, THREADS, WHERE_IT_LIES, cards_core, lib, loaded, pool,  # noqa: E402, F401
                                  random_weights, read_on_a_card_as_the_reference_reads, tokens)

from fjotur.contract import ChunkRef, Part  # noqa: E402
from fjotur.engine import CannotTakeBack, EngineError  # noqa: E402
from fjotur.engines.whole import card, forward, image, shifts  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402

# Each layer's heads, a head's width, heads of keys, columns turned, and which table turns them: the middle one
# is narrower across its heads (96 numbers, where the others have 128) and keeps half as much of a position.
LAYOUT = [[8, 16, 4, 16, 0, 0, 0], [3, 32, 1, 8, 1, 0, 0], [8, 16, 4, 16, 0, 0, 0]]
KEPT = [kv_heads * head for _, head, kv_heads, *_ in LAYOUT]
WINDOWS = {"every position before": (0, 0, 0), "the last positions only": (0, 5, 40)}  # how many positions each layer looks at, itself among them (0: all)
NAME = "layers of their own sizes"
WINDOW = 5  # what every layer of the model of layers alike looks at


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
def one_window(tmp_path_factory):
    """A model of layers alike, each looking at its last 5 positions: what the card's kernels would be given, had
    they a way to be told where a position's looking begins."""
    directory = tmp_path_factory.mktemp("one_window")
    random_weights(directory, heads=LAYOUT[0][0], kv_heads=LAYOUT[0][2])
    torch.manual_seed(0)
    made = dict(integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 16)], run=16)[0])
    made["layout"] = np.array([[*LAYOUT[0][:5], WINDOW, 0]] * LAYERS)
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
            assert other.export_state(back, job).nbytes == 2 * 2 * sum(count * kept for count, kept in zip(handed_of(own, 75)[cut:], KEPT[cut:]))
            here.unload(front)
            other.unload(back)
    finally:
        here.close()
        other.close()


def handed_of(own, read):
    """How many positions of each layer a processor's job that has read ``read`` hands over: all of them, or, of a
    layer that looks at its last positions only, what it keeps (those and the ones a pass gives back)."""
    return [min(read, int(window) - 1 + forward.MOST_TAKEN_BACK) if window else read for window in own["layout"][:, 5]]


def holding_every_piece(model):
    """A card's model with each of its pieces held, as a device holds the ones it serves."""
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
    return model


def read_on(model, job, text, sizes):
    """The scores of every position of passes of these sizes over ``text``, read on from where the job stands."""
    out = []
    for size in sizes:
        out += list(model.part(job, tokens=text[job.read:job.read + size], wanted=size, scores=True)[1])
    return np.stack(out)


@pytest.mark.parametrize("how", CARDS)
def test_layers_of_their_own_sizes_are_the_references_on_a_cards_core(own, how):
    """A card's core computes such layers by the library's steps, each layer's heads cut, turned and remembered in
    its own size: a text read in calls of several sizes, several jobs sharing passes after texts of their own and
    a job read in two parts of the model (cut before and after the layer that differs) give the spec's scores,
    each way the core can go. The card's own kernels are told one size for every layer, so where they are there
    such a model goes without them, as a model of one size goes on a card that has none. A layer that looks at its
    last positions only keeps every position as the others do, and is not shown the earlier ones (the text read
    here is longer than both such layers look at)."""
    assert shifts.ATTENTION in card.COMPUTES.windows
    reference = integer_spec.Reference(own)
    for split in (1, 2):
        model = cards_core(how).open(own)
        assert model.lies is None and not model.alike and [(at.across, at.kept, at.turned, at.table) for at in model.at] == [(128, 64, 16, ""), (96, 32, 8, ".1"), (128, 64, 16, "")]
        read_on_a_card_as_the_reference_reads(model, reference, how, split=split)
    # what a job remembers, in bytes: each layer's own, as the processor's core counts them
    job = model.job(64)
    assert job.a_position_takes() == sum(2 * 2 * kept for kept in KEPT) and model.a_jobs_sizes()[0] == job.a_position_takes()
    assert model.remembers(0, 3, 64) == sum(2 * 2 * kept * 65 for kept in KEPT) and model.remembers(1, 2, 10) == 2 * 2 * KEPT[1] * 11
    assert [at.window for at in model.at] == [int(n) for n in own["layout"][:, 5]]
    # a layer that looks at its last positions only: a job keeps those and as many more as a pass reads at the most
    windows = [int(n) for n in own["layout"][:, 5]]
    assert model.last_only() == [number for number, window in enumerate(windows) if window] and model.last_only(0, 1) == [] and model.kept_beyond == card.AT_ONCE == 256
    assert model.keeps_last() == {number: window + 255 for number, window in enumerate(windows) if window}
    assert [card.kept_of(window, size) for window, size in ((0, 64), (0, 100000), (5, 64), (5, 259), (5, 260), (5, 261), (5, 100000), (1024, 1024), (1024, 2048))] == [
        64, 100000, 64, 259, 260, 260, 260, 1024, 1279]


@pytest.mark.parametrize("how", CARDS)
def test_layers_alike_that_look_at_their_last_positions_only_are_the_references_on_a_cards_core(one_window, how):
    """A model whose layers are all of one size, each looking at its last 5 positions, on a card's core: it goes by
    the library's steps whatever kernels the card has (those take a position to look at every place up to its
    own), and gives the spec's scores where a text is shorter than what a layer looks at, as long, one longer and
    several times as long, read a position at a time, at once, and in passes that end at, before and after the
    place where a position first has one it is not shown; and so do jobs of such lengths sharing passes."""
    reference = integer_spec.Reference(one_window)
    everywhere = {**one_window, "layout": np.array([LAYOUT[0]] * LAYERS)}
    model = holding_every_piece(cards_core(how).open(one_window))
    assert type(model) is card.OnCard and model.alike and model.lies is None and [at.window for at in model.at] == [WINDOW] * LAYERS
    if how in WHERE_IT_LIES and not torch.cuda.is_available():  # (the same file with every position looked at is read where it lies)
        assert cards_core(how).open(everywhere).lies is not None
    text = tokens(3 * WINDOW + 2, 5)
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
        of_every_position = integer_spec.Reference(everywhere).forward(text, at=list(range(len(text)))).numpy()
    # (up to the fifth position nothing is kept from it; from the sixth on the scores are other ones)
    assert np.array_equal(want[:WINDOW], of_every_position[:WINDOW]) and not any(np.array_equal(one, other) for one, other in zip(want[WINDOW:], of_every_position[WINDOW:]))
    rest = len(text) - 2 * WINDOW
    for sizes in ((len(text),), (1,) * len(text), (WINDOW - 1, 1, 1, WINDOW - 1, rest), (WINDOW, WINDOW, rest), (WINDOW + 1, WINDOW - 1, rest), (2, len(text) - 2)):
        assert sum(sizes) == len(text)
        assert np.array_equal(read_on(model, model.job(64), text, sizes), want), (how, sizes)
    texts = [tokens(length + 3, 70 + length) for length in (WINDOW - 2, WINDOW - 1, WINDOW, WINDOW + 1, 2 * WINDOW + 3, 1)]
    jobs = [model.job(64) for _ in texts]
    for job, mine in zip(jobs, texts):
        model.part(job, tokens=mine[:-3], wanted=0)
    for back in (3, 2, 1):
        _, rows = model.together(jobs, [mine[-back] for mine in texts], scores=True)
        with torch.no_grad():
            for mine, row in zip(texts, rows):
                assert np.array_equal(row, reference.forward(mine[:len(mine) - back + 1])[0].numpy()), (how, len(mine), back)
    read_on_a_card_as_the_reference_reads(model, reference, how)


# What a file may say once for its model where each of its layers is LAYOUT[0]: heads, a head's width, heads
# remembered, columns turned. The first four differ from the layers' in one of them only.
SAID_ONCE = [(4, 16, 4, 16), (8, 32, 4, 16), (8, 16, 2, 16), (8, 16, 4, 8), (8, 8, 4, 16), (8, 32, 2, 16), (8, 24, 4, 16), (8, 8, 8, 16), (8, 16, 8, 16)]


@pytest.mark.parametrize("once", SAID_ONCE)
def test_layers_of_other_sizes_than_the_file_says_once_go_by_the_librarys_steps(one_window, once):
    """The card's own kernels are told one size for every layer: the one the file says once for its model. A file
    whose layers, all alike, say another (in any one of a layer's heads, a head's width, the heads it remembers
    and the columns turned) goes by the library's steps, says so, and gives what a card without such kernels gives
    of the same file; one whose layers say the model's sizes is read where its jobs' memory lies."""
    import warnings

    warnings.filterwarnings("ignore", "the card maker's product of bytes")  # (looked for where steps are made one kernel, and not found here; undone after the test)
    heads, head, kv_heads, turned = LAYOUT[0][:4]
    layers, width = (int(n) for n in one_window["shape"][:2])
    assert [sum(one != other for one, other in zip(sizes, (heads, head, kv_heads, turned))) for sizes in SAID_ONCE[:4]] == [1, 1, 1, 1]
    assert [next(at for at in range(4) if sizes[at] != (heads, head, kv_heads, turned)[at]) for sizes in SAID_ONCE[:4]] == [0, 1, 2, 3]
    said = lambda heads, head, kv_heads, turned: {**one_window, "layout": np.array([LAYOUT[0]] * LAYERS),  # noqa: E731
                                                  "shape": np.array([layers, width, heads, kv_heads]), "head": np.array([head, turned])}
    as_its_layers, other = said(heads, head, kv_heads, turned), said(*once)
    assert shifts.said_once(as_its_layers) == shifts.layouts(as_its_layers)[0] and shifts.said_once(other) != shifts.layouts(other)[0]
    lying = cards_core("memory where it lies")
    model = lying.open(other)
    assert model.lies is None and model.goes_without[card.WHERE_IT_LIES] == (card.OTHER_THAN_ONCE,)  # (before any pass: nothing is read or written by them)
    assert card.OTHER_THAN_ONCE in card.Card("cpu", kept=card.computed_again, fused=True).open(other).goes_without[card.RUNS_OF_STEPS]
    whole = lying.open(as_its_layers)
    assert whole.lies is not None and card.WHERE_IT_LIES not in whole.goes_without
    plain = cards_core("passes kept").open(other)
    text = tokens(12, 3)
    assert np.array_equal(read_on(holding_every_piece(model), model.job(64), text, (5, 1, 6)), read_on(holding_every_piece(plain), plain.job(64), text, (5, 1, 6)))


def test_a_pass_has_before_a_layer_that_looks_at_its_last_positions_only_the_stretch_they_can_see():
    """A pass on a card gives a layer that looks at its last so many positions the stretch of remembered places
    its positions can see between them, not every place the job remembers: what such a pass gathers then stops
    growing with the text. Whatever the place the job stands at, the count of the pass's positions that are
    real, and the places looked over: the stretch lies within what is remembered; each position is shown in
    it exactly the places it was shown among them all (its last so many, up to its own), one that is not real
    its own place at the least; and where the stretch would be all of them, it is. A layer that looks at
    every place has them all. The same of positions that are each of a text of its own."""
    import types

    import torch

    def model_of(*windows):
        return types.SimpleNamespace(at=[types.SimpleNamespace(window=window) for window in windows])

    assert [card.looked_over(window, n, 64) for window, n in ((0, 1), (5, 1), (5, 4), (5, 60), (5, 61), (40, 30), (1, 1))] == [64, 5, 8, 64, 64, 64, 1]
    seen = 0
    for looks_over in (8, 64, 128):
        for window in (1, 2, 5, 40):
            for n in (1, 3, 16, 64):
                for start in sorted({0, 1, window - 2, window - 1, window, looks_over - n - 1, looks_over - n, looks_over - 2, looks_over - 1} & set(range(looks_over))):
                    own = torch.clamp(torch.tensor(start) + torch.arange(n), max=looks_over - 1)  # (as a pass of one job's positions has it: the ones past the end stand at the last place)
                    each = card._looked_at(model_of(0, window), torch, torch.tensor(start).reshape(1), own, n, looks_over)
                    places, hidden = each[0]
                    assert places is None and hidden.shape == (n, looks_over)
                    everywhere = (torch.arange(looks_over)[None, :] > own[:, None]) | (torch.arange(looks_over)[None, :] <= own[:, None] - window)
                    places, hidden = each[window]
                    if card.looked_over(window, n, looks_over) == looks_over:
                        assert places is None and torch.equal(hidden, everywhere)
                        continue
                    seen += 1
                    assert places.shape == (1, card.looked_over(window, n, looks_over)) and hidden.shape == (n, places.shape[1])
                    assert 0 <= int(places.min()) and int(places.max()) < looks_over and torch.equal(places[0], places[0, 0] + torch.arange(places.shape[1]))
                    for position in range(n):
                        shown = set(places[0][~hidden[position]].tolist())
                        assert shown == set(torch.arange(looks_over)[~everywhere[position]].tolist()) and int(own[position]) in shown, (looks_over, window, n, start, position)
    assert seen > 100
    # positions each of a text of its own: every one its own stretch
    for looks_over, window in ((64, 5), (64, 1), (128, 40), (8, 5)):
        stand = torch.tensor(sorted({0, 1, window - 1, window, looks_over - 2, looks_over - 1, looks_over + 3} - {-1}))
        own = torch.clamp(stand, max=looks_over - 1)
        places, hidden = card._looked_at(model_of(window), torch, own, own, 1, looks_over)[window]
        assert places.shape == hidden.shape == (len(stand), min(looks_over, window)) and 0 <= int(places.min()) and int(places.max()) < looks_over
        for job in range(len(stand)):
            assert set(places[job][~hidden[job]].tolist()) == set(range(max(int(own[job]) - window + 1, 0), int(own[job]) + 1)), (looks_over, window, job)


@pytest.mark.parametrize("stretch", [7, 16, 31])
def test_a_layer_with_many_places_before_it_takes_them_a_stretch_at_a_time_and_gives_the_same(own, stretch, monkeypatch):
    """A layer that looks at every place of a long text has more before it than a card has room to gather for a
    pass. Where there are more than two stretches of them, attention takes them a stretch at a time, going over
    them three times (the best score, the sum of the weights, the values), and holds no more than a stretch's:
    the numbers that come out are the same, whatever the stretch, where the last stretch is short, for one
    job's positions and for several jobs' side by side, and beside layers that look at their last positions
    (which have only those before them). The step by itself is held against the one that takes them all at
    once; the models are held against the spec."""
    monkeypatch.setattr(card, "STRETCH", stretch)
    assert [card.at_a_time(places) for places in (1, stretch, 2 * stretch, 2 * stretch + 1, 100 * stretch)] == [1, stretch, 2 * stretch, stretch, stretch]
    taken, whole = [], card.OnCard._attend_in_stretches

    def counted(self, q, keys, values, layer, hidden, a_stretch):
        taken.append((keys.shape[1], a_stretch, hidden.ndim))
        return whole(self, q, keys, values, layer, hidden, a_stretch)

    monkeypatch.setattr(card.OnCard, "_attend_in_stretches", counted)
    how = "step by step"
    model = cards_core(how).open(own)
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(own), how)
    assert taken and all(a_stretch == stretch < places / 2 for places, a_stretch, _ in taken)
    assert {ndim for _, _, ndim in taken} == {2, 4} or stretch > 20  # (one job's positions, and several jobs' side by side)
    assert any(places % stretch for places, _, _ in taken)  # (a last stretch that is short)
    # the step itself: against the one that takes every place at once, on numbers as large as they come
    made, t = np.random.default_rng(stretch), torch
    at = model.at[0]
    for places, positions in ((2 * stretch + 1, 3), (5 * stretch, 1), (4 * stretch + 3, 6)):
        q = t.from_numpy(made.integers(-32768, 32768, (at.kv_heads, at.heads // at.kv_heads, positions, at.head)))
        keys, values = (t.from_numpy(made.integers(-32768, 32768, (at.kv_heads, places, at.head)).astype(np.int16)) for _ in range(2))
        own_place = t.from_numpy(made.integers(0, places, positions))
        hidden = t.arange(places)[None, :] > own_place[:, None]
        with t.no_grad():
            assert t.equal(whole(model, q, keys, values, 0, hidden, stretch), model._attend(q, keys.long(), values.long(), 0, hidden)), (places, positions)
            assert t.equal(whole(model, q, keys, values, 0, hidden, places + 5), model._attend(q, keys.long(), values.long(), 0, hidden))  # (one stretch: all of them)
    # a core whose own kernels attend takes the places as they are handed over
    from fjotur.engines.whole import card_fused

    assert card.OnCard.in_stretches and not card_fused.Fused.in_stretches


@pytest.mark.parametrize("at_once", [4, 8, 32])
@pytest.mark.parametrize("how", CARDS)
def test_a_cards_job_keeps_of_a_layer_that_looks_at_its_last_positions_those_and_a_passes_more(own, lib, pool, how, at_once, monkeypatch):  # noqa: F811
    """A card's job has places, for a layer that looks at its last so many positions, for those before the one
    read and as many more as a pass reads at the most: however long its text, and each position at the place its
    number leaves when divided by them, as on the processor's core. Here a pass reads 4, 8 or 32 positions at the
    most, so a text of 160 goes round such a layer's places many times (and, with 32, the layer that looks at 40
    first has a place for every position and then not). Read in calls of several sizes it gives the spec's
    scores, each way the core can go; so do jobs sharing passes after texts of their own. The job says the
    earliest position it still has of each such layer, hands over what it has from there (to the byte what a job
    that keeps every position has of those), goes back as far as a pass reads and is refused past that, in
    words; what is brought to another job of a card or of a processor goes on there; a job that stands as it
    does, and a mark of it, are held to the same."""
    windows = [int(n) for n in own["layout"][:, 5]]
    if not any(windows):
        pytest.skip("every layer looks at every position: a place for each")
    monkeypatch.setattr(card, "AT_ONCE", at_once)
    for name in ("ALL_SCORES_UP_TO", "FILLED_TO"):  # (no pass is larger than that, whatever it is for)
        monkeypatch.setattr(card, name, min(getattr(card, name), at_once))
    reference = integer_spec.Reference(own)
    model = holding_every_piece(cards_core(how).open(own))
    on_processor = loaded(own, lib, pool)
    assert model.kept_beyond == at_once and model.keeps_last() == {1: 4 + at_once, 2: 39 + at_once} and model.last_only() == [1, 2]
    text = LONG[:160]
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
    every = forward.Job(on_processor, 256)  # (a processor's job that keeps every position of every layer)
    assert np.array_equal(read_on(on_processor, every, text, (120,)), want[:120])
    whole = [[np.array(kept) for kept in every.layer(number)] for number in range(3)]

    def taken(job, source, read):
        for number in range(3):
            job.put(number, *source.layer(number), read)
        job.stands_at(read)
        return job

    for sizes in ((120,), (1,) * 120, (7, 1, 30, 2, 80), (63, 1, 56), (64, 56)):
        job = model.job(256)
        assert np.array_equal(read_on(model, job, text, sizes), want[:120]), (how, sizes)
        places = [128, min(128, 4 + at_once), min(128, 39 + at_once)]
        assert job.size == 128 and [keys.shape[1] - 1 for keys, _ in model.seats.where(job)] == places
        assert job.nbytes == model.remembers(0, 3, 128) == sum(2 * 2 * kept * (rows + 1) for kept, rows in zip(KEPT, places))
        assert job.oldest == {1: 120 - places[1], 2: 120 - places[2]} and job.goes_back_to() == 120 - at_once
        # what it hands over: of each such layer from the earliest it has, as the job that kept every position has them
        for number in range(3):
            for mine, theirs in zip(job.layer(number), whole[number], strict=True):
                assert np.array_equal(mine, theirs[job.oldest.get(number, 0):]), (how, sizes, number)
        # ... which another job goes on from, on a card or on a processor
        assert np.array_equal(read_on(model, taken(model.job(256), job, 120), text, (9, 31)), want[120:160]), (how, sizes)
        assert np.array_equal(read_on(on_processor, taken(forward.Job(on_processor, 256, gives_back=3), job, 120), text, (40,)), want[120:160]), (how, sizes)
        # a job that stands as it does; and a mark of it, put back after as many positions as a pass reads, and refused after more
        copy = model.job(256)
        copy.stands_as(job)
        assert copy.oldest == job.oldest and np.array_equal(read_on(model, copy, text, (40,)), want[120:160])
        mark = job.marked()
        assert np.array_equal(read_on(model, job, text, (at_once,)), want[120:120 + at_once])
        job.back_to(mark)
        assert job.read == 120 and job.goes_back_to() == 120
        assert np.array_equal(read_on(model, job, text, (at_once + 1,)), want[120:121 + at_once])
        with pytest.raises(ValueError, match="cannot go back to the 120 tokens read when it was marked: its layers that look at their last positions only keep "
                                             f"those and {at_once - 1} more .or were brought here with fewer., and what a job that has read 120 tokens looks at "
                                             f"is not among them .it goes back to 121 tokens read at the least, or to none."):
            job.back_to(mark)
        # taken back: as many positions as a pass reads, and no more; or all of them, to a job that has every position again
        furthest = job.read
        job.take_back(at_once)
        assert np.array_equal(read_on(model, job, text, (at_once, 160 - furthest)), want[furthest - at_once:160]), (how, sizes)
        assert job.read == 160 and job.goes_back_to() == 160 - at_once  # (the furthest it has read is what it goes back from)
        with pytest.raises(ValueError, match=f"cannot take back {at_once + 1} of the 160 tokens read: its layers that look"):
            job.take_back(at_once + 1)
        job.take_back(at_once)
        with pytest.raises(ValueError, match=f"cannot take back 1 of the {160 - at_once} tokens read: its layers that look"):
            job.take_back(1)
        assert np.array_equal(read_on(model, job, text, (at_once,)), want[160 - at_once:]), (how, sizes)
        job.take_back(job.read)
        assert job.oldest == {} and job.goes_back_to() == 0
        assert np.array_equal(read_on(model, job, text, (160,)), want), (how, sizes)
    # a processor's job that keeps fewer positions than a card's, or more, comes to a card's as it is, and goes on
    for gives_back in (1, 3, at_once + 20, None):
        ring = forward.Job(on_processor, 256, gives_back=gives_back) if gives_back else forward.Job(on_processor, 256)
        assert np.array_equal(read_on(on_processor, ring, text, (100,)), want[:100])
        mine = taken(model.job(256), ring, 100)
        had = {1: min(100, 4 + max(gives_back or 1000, 1), 4 + at_once), 2: min(100, 39 + max(gives_back or 1000, 1), 39 + at_once)}
        assert mine.oldest == {number: 100 - kept for number, kept in had.items() if kept < 100}, (how, gives_back)
        assert np.array_equal(read_on(model, mine, text, (1, 59)), want[100:160]), (how, gives_back)
    # jobs sharing passes after texts of their own, shorter and longer than what such a layer keeps
    texts = [tokens(length + 3, 40 + length) for length in (2, 4 + at_once, 5 + at_once, 39 + at_once, 40 + at_once, 2 * (39 + at_once) + 1, 117)]
    jobs = [model.job(256) for _ in texts]
    for job, mine in zip(jobs, texts):
        model.part(job, tokens=mine[:-3], wanted=0)
    for back in (3, 2, 1):
        _, rows = model.together(jobs, [mine[-back] for mine in texts], scores=True)
        with torch.no_grad():
            for mine, row in zip(texts, rows):
                assert np.array_equal(row, reference.forward(mine[:len(mine) - back + 1])[0].numpy()), (how, len(mine), back)
    read_on_a_card_as_the_reference_reads(model, reference, how)


@pytest.mark.parametrize("fails_in", [1, 2, 3])
def test_a_read_that_fails_half_way_leaves_a_job_of_such_layers_where_it_can_read_on_from(own, fails_in, monkeypatch):
    """A call that reads many positions is several passes, and each writes over the places of positions a pass's
    reach before. A pass that finds no memory half way has written in the layers it came through. Where the
    passes of the call, that one among them, have written no further than the places such layers have to spare,
    the job stands where it began and reads on from there as the spec does; where they have, what the position
    it began at looks at is gone in some layers: the job stands at nothing read, that is said, and it is not
    read on as if it stood where it did."""
    if not any(int(n) for n in own["layout"][:, 5]):
        pytest.skip("for layers that look at their last positions only")
    for name in ("AT_ONCE", "ALL_SCORES_UP_TO", "FILLED_TO"):
        monkeypatch.setattr(card, name, 4)
    reference = integer_spec.Reference(own)
    model = holding_every_piece(card.Card("cpu", kept=None).open(own))
    text = LONG[:80]
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
    job = model.job(128)
    assert np.array_equal(read_on(model, job, text, (40,)), want[:40]) and job.goes_back_to() == 36
    attended, attend = [], model._attend

    def failing(*given):
        attended.append(1)
        if len(attended) == 3 * (fails_in - 1) + 3:  # (in the last layer of that pass: the two before it have written)
            raise MemoryError("none left")
        return attend(*given)

    monkeypatch.setattr(model, "_attend", failing)
    said = "the card has no memory left for this pass" + ("" if fails_in == 1 else
                                                         "; what its layers that look at their last positions only kept before these is written over: it stands at nothing read")
    with pytest.raises(MemoryError, match=f"^{said}$"):
        model.part(job, tokens=text[40:52], wanted=0)
    monkeypatch.setattr(model, "_attend", attend)
    if fails_in == 1:  # the first pass of the call: the four places it wrote are of positions nothing from 40 on looks at
        assert job.read == 40 and job.goes_back_to() == 40
        assert np.array_equal(read_on(model, job, text, (40,)), want[40:])
    else:
        assert job.read == 0 and job.oldest == {} and job.goes_back_to() == 0
        assert np.array_equal(read_on(model, job, text, (80,)), want)
        return
    # A pass of one position of each of several jobs that fails so has written that position's place in the layers
    # before: the job stands where it did, and goes back one position less far than it did.
    other = model.job(128)
    assert np.array_equal(read_on(model, other, text, (60,)), want[:60]) and (job.read, job.goes_back_to(), other.goes_back_to()) == (80, 76, 56)
    attended.clear()
    monkeypatch.setattr(model, "_attend", failing)
    with pytest.raises(MemoryError, match="the card has no memory left for this pass$"):
        model.together([job, other], [text[60], text[60]])
    monkeypatch.setattr(model, "_attend", attend)
    assert (job.read, other.read) == (80, 60) and (job.goes_back_to(), other.goes_back_to()) == (77, 57)
    with pytest.raises(ValueError, match="cannot take back 4 of the 60 tokens read"):
        other.take_back(4)
    other.take_back(3)
    assert np.array_equal(read_on(model, other, text, (23,)), want[57:])


def test_a_layers_last_positions_come_to_a_cards_job_and_go_from_it(own, lib, pool):  # noqa: F811
    """A processor's job that keeps only the last positions of the layers that look at those hands them to a
    card's job, which goes on as the spec does, gives out what it has of each layer (from the earliest that came)
    and goes back no further than every layer still has what the position looks at, in words. A job that stands
    as it does is held to the same; taken back to nothing it is a job that has every position again. What does
    not hold what the next position looks at is not taken."""
    if not any(int(n) for n in own["layout"][:, 5]):
        pytest.skip("for layers that look at their last positions only")
    reference, on_processor, on_card = integer_spec.Reference(own), loaded(own, lib, pool), holding_every_piece(card.Card("cpu", kept=None).open(own))
    text = LONG[:120]
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
    ring = forward.Job(on_processor, 128, gives_back=3)  # rows for the last 7 of the layer that looks at 5, and 42 of the one that looks at 40
    assert np.array_equal(read_on(on_processor, ring, text, (60,)), want[:60])
    assert [len(ring.layer(number)[0]) for number in range(3)] == [60, 7, 42]

    def taken(job, source, read):
        for number in range(3):
            job.put(number, *source.layer(number), read)
        job.stands_at(read)
        return job

    mine = taken(on_card.job(128), ring, 60)
    assert mine.oldest == {1: 53, 2: 18} and mine.goes_back_to() == 57  # (the last 39 before it of the one, the last 4 of the other)
    assert np.array_equal(read_on(on_card, mine, text, (1, 14)), want[60:75])
    assert [len(mine.layer(number)[0]) for number in range(3)] == [75, 22, 57]
    for how in ({"gives_back": 3}, {"gives_back": 20}, {}):  # and on to a processor's job again: with fewer rows, more, or one for every position
        assert np.array_equal(read_on(on_processor, taken(forward.Job(on_processor, 128, **how), mine, 75), text, (5,)), want[75:80]), how
    with pytest.raises(ValueError, match="cannot take back 19 of the 75 tokens read: its layers that look at their last positions only keep those and 255 more .or were "
                                         "brought here with fewer., and what a job that has read 56 tokens looks at is not among them .it goes back to 57 tokens read"):
        mine.take_back(19)
    copy = on_card.job(128)
    copy.stands_as(mine)
    assert copy.oldest == mine.oldest and copy.oldest is not mine.oldest
    mine.take_back(18)
    assert np.array_equal(read_on(on_card, mine, text, (3, 20)), want[57:80])
    with pytest.raises(ValueError, match="cannot take back 19 of the 75 tokens read"):
        copy.take_back(19)
    assert np.array_equal(read_on(on_card, copy, text, (2,)), want[75:77])
    mark = copy.marked()  # where it stands, with what it lacks: put there again, it lacks the same
    assert mark[4] == {1: 53, 2: 18} and mark[4] is not copy.oldest  # (the mark's own: what the job is brought later does not change it)
    copy.take_back(copy.read)
    assert copy.oldest == {} and copy.read == 0
    copy.back_to(mark)
    assert copy.read == 77 and copy.oldest == {1: 53, 2: 18} and copy.oldest is not mark[4] and [len(copy.layer(number)[0]) for number in range(3)] == [77, 24, 59]
    with pytest.raises(ValueError, match="cannot take back 21 of the 77 tokens read"):
        copy.take_back(21)
    assert np.array_equal(read_on(on_card, copy, text, (3,)), want[77:80])
    copy.take_back(copy.read)  # to nothing: what it reads from here on is all kept
    assert copy.oldest == {} and copy.goes_back_to() == 0
    copy.oldest = {1: 53}
    copy.stands_at_nothing()  # (what a pass that failed leaves of a job whose memory stands only as it is: it begins again whole)
    assert (copy.read, copy.reads_to, copy.oldest) == (0, None, {})
    assert np.array_equal(read_on(on_card, copy, text, (70,)), want[:70])
    copy.take_back(69)
    assert np.array_equal(read_on(on_card, copy, text, (50,)), want[1:51])
    keys, values = ring.layer(1)
    for number, cut, said in ((1, slice(len(keys) - 3, None), "layer 1 came with 3 of the 60 positions read: it looks at its last 5, so the last 4 at least"),
                              (0, slice(1, None), "layer 0 came with 59 of the 60 positions read: it looks at every one, so all of them")):
        had = ring.layer(number)
        with pytest.raises(ValueError, match=said):
            on_card.job(128).put(number, had[0][cut], had[1][cut], 60)
    with pytest.raises(ValueError, match="layer 1 came with 7 of the 6 positions read"):
        on_card.job(128).put(1, keys, values, 6)
    least = on_card.job(128)  # the last 4 and the last 39 are enough to read on from
    for number, at in enumerate(on_card.at):
        least.put(number, *(kept[len(kept) - (at.window - 1 if at.window else 60):] for kept in ring.layer(number)), 60)
    least.stands_at(60)
    assert least.oldest == {1: 56, 2: 21} and least.goes_back_to() == 60
    assert np.array_equal(read_on(on_card, least, text, (15,)), want[60:75])
    whole = taken(on_card.job(128), taken(forward.Job(on_processor, 128), mine, 80), 80)  # (from one that has every position: nothing is missing)
    assert whole.oldest == {1: 53, 2: 18}  # (but what the job it came from never had)
    every = forward.Job(on_processor, 128)
    read_on(on_processor, every, text, (80,))
    assert taken(on_card.job(128), every, 80).oldest == {}


@pytest.mark.parametrize("first_on", ["a processor", "a card"])
def test_a_job_of_layers_of_their_own_sizes_goes_between_a_cards_core_and_a_processors(own, files, first_on):
    """What a job remembers is handed over a layer at a time in the layer's own size, from a processor's core to a
    card's or the other way, and the job goes on there exactly; and a model cut between the two, before or after
    the layer that differs, gives what one core gives. A card's chunk of layers that look at every position says of
    itself what one of layers of one size says: every position is kept, so a job may be taken back any number of
    tokens; of layers that look at their last positions only it says which they are, how many positions a job
    keeps of each (those and as many more as a pass reads at the most), and that a job at rest goes back so many.
    With such layers, a job long enough for the processor to have let go of some comes to
    the card with what the processor kept: it goes on there, is taken back as far as that reaches and refused
    past it, is copied as it is, and goes to a processor again."""
    windowed = any(int(n) for n in own["layout"][:, 5])
    reference = integer_spec.Reference(own)
    cores = [lambda: Processor((2, 3), laid=None), lambda: card.Card("cpu", kept=None)]
    here, other = (WholeEngine(files, core(), room=128) for core in (cores if first_on == "a processor" else cores[::-1]))
    try:
        ref = ChunkRef(NAME)
        here.load(ref)
        other.load(ref)
        on_card = other if first_on == "a processor" else here
        if windowed:
            assert on_card.keeps_last(ref) == {1: 5 + 255, 2: 40 + 255} and on_card.goes_back(ref) == on_card.given_back(ref) == 256
        else:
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
        if windowed:
            here.run(ref, "long", tokens=LONG[:100])
            state = here.export_state(ref, "long")
            # (the processor has let go of the earliest positions of the layer that looks at its last 5; the card of none)
            assert [state.layers[n].keys.shape[1] for n in range(3)] == (handed_of(own, 100) if first_on == "a processor" else [100] * 3) and handed_of(own, 100)[1] == 68
            other.import_state(ref, "long", state)
            out = other.run(ref, "long", tokens=LONG[100:104], last=4, with_scores=True)
            assert np.array_equal(scores(out), wanted(reference, LONG[:104], list(range(100, 104))))
            if first_on == "a processor":
                assert [other.export_state(ref, "long").layers[n].keys.shape[1] for n in range(3)] == [104, 72, 104]
                other.fork(ref, "long", "long too")
                for job in ("long", "long too"):  # (it has the layer's places from 32 on: a job that has read 36 looks at those, one that has read 35 at one before)
                    with pytest.raises(CannotTakeBack, match="cannot take back 69 of the 104 tokens read: its layers that look at their last positions only "
                                                             "keep those and 255 more .or were brought here with fewer."):
                        other.rewind(ref, job, 69)
                other.rewind(ref, "long", 68)
                again = other.run(ref, "long", tokens=LONG[36:40], last=4, with_scores=True)
                assert np.array_equal(scores(again), wanted(reference, LONG[:40], list(range(36, 40))))
                here.import_state(ref, "long again", other.export_state(ref, "long too"))
                one, copy = (engine_.run(ref, job, tokens=LONG[104:106], last=2, with_scores=True) for engine_, job in ((other, "long too"), (here, "long again")))
                assert np.array_equal(scores(one), scores(copy)) and np.array_equal(scores(one), wanted(reference, LONG[:106], [104, 105]))
                other.rewind(ref, "long too", 106)  # to nothing, and it is a job that has every position again
                other.run(ref, "long too", tokens=LONG[:90])
                other.rewind(ref, "long too", 80)
                again = other.run(ref, "long too", tokens=LONG[10:12], last=2, with_scores=True)
                assert np.array_equal(scores(again), wanted(reference, LONG[:12], [10, 11]))
        for cut in (1, 2):
            front, back = ChunkRef(NAME, Part(0, cut, reads_tokens=True, gives_scores=False)), ChunkRef(NAME, Part(cut, None, reads_tokens=False, gives_scores=True))
            here.load(front)
            other.load(back)
            job = f"cut {cut}"
            for part in (LONG[:70], LONG[70:75]):
                out = other.run(back, job, hidden=here.run(front, job, tokens=part).hidden, last=len(part), with_scores=True)
            assert np.array_equal(scores(out), wanted(reference, LONG[:75], list(range(70, 75))))
            handed = [75] * 3 if first_on == "a processor" else handed_of(own, 75)  # (what the device with the model's end keeps: a card every position)
            assert other.export_state(back, job).nbytes == 2 * 2 * sum(count * kept for count, kept in zip(handed[cut:], KEPT[cut:]))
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
    layout[1, 1] = 512  # sizes a layer's matrices are not of, in one layer only: looked for in every layer, and said
    with pytest.raises(ValueError, match="1.q.w: by what the file says of its model it is of 1536 x .*: the file is not a model's"):
        card.Card("cpu", kept=None).open({**own, "layout": layout})
    with pytest.raises(ValueError, match="1.o.w: by what the file says of its model it is of .* x 96, and it is of .* x 95: the file is not a model's"):
        card.Card("cpu", kept=None).open({**own, "1.o.w": own["1.o.w"][:, :-1]})  # (the last product's columns, which are the heads' too)
    everywhere = {**own, "layout": np.array(LAYOUT)}  # (every layer looking at every position: what a card's core computes)
    for short in ({"cos.1": own["cos.1"][:-1]}, {"sin.1": own["sin.1"][:, :-1]}):  # a layer's own table with a position or a column too few
        with pytest.raises(ValueError, match="(cos|sin).*: by what the file says of its model it is of .*: the file is not a model's"):
            card.Card("cpu", kept=None).open({**everywhere, **short})
    layout = np.array(own["layout"])
    layout[1, 6] = 1  # values that are the key's sums: of a layer of normalised attention only, on a core that computes that
    with pytest.raises(ValueError, match="takes its values from the key's sum .* is not one that brings its values to length one"):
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
