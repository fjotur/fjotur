"""A small Gemma 4 on a processor's core, set against the spec: every whole number of every step, however the
core is used (a token at a time, many in a call, several jobs in a pass, on one thread and several), handed over,
cut in two, and laid out in a file and mapped. A core that does not compute such a model says so."""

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
from test_gemma4 import VOCAB, a_gemma4  # noqa: E402
from test_gemma4_whole import asking_softly, tokens  # noqa: E402
from test_integer_forward import THREADS, lib, loaded, pool, ways_for  # noqa: E402, F401

from fjotur.contract import ChunkRef, Part  # noqa: E402
from fjotur.engine import EngineError  # noqa: E402
from fjotur.engines.whole import card, forward, image, shifts  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402

SHORT, LONG = tokens(24, 1), tokens(320, 2)


def pushed(arrays):
    """The file with numbers a small random model does not come to by itself (another model, as good as any: what
    the file says is what is computed). What each step makes is summed onto a finer grid, a layer its own, so that
    it passes 24 bits and, in two layers, the 32 it is cut off at; and under every root stands a number of the
    size of the rows there, each its own, so that it counts and one read for another shows."""
    out = {key: np.array(value) for key, value in arrays.items()}
    layers = int(out["shape"][0])
    for step, finer in (("attn", (4, 9, 13, 16, 6, 11)), ("mlp", (10, 5, 15, 7, 12, 3))):
        out[f"made_{step}.f"] = out[f"made_{step}.f"] + np.array(finer[:layers])
        for layer in range(layers):
            root = 2 ** min(19 + finer[layer] - (step == "mlp"), 30)  # (a root past 31 bits has no square in 64)
            out[f"floor_back_{step}"][layer] = (root * root, root)
    for layer in range(layers):
        for short, root in (("q", 2**11 + layer), ("k", 2**9 + 3 * layer), ("v", 2**12 + 5 * layer)):
            out[f"{layer}.{short}.floor"] = np.array([root * root, root])
    return out


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    directory = tmp_path_factory.mktemp("gemma4")
    a_gemma4(directory, change=asking_softly())
    torch.manual_seed(0)
    with torch.no_grad():
        return integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 18)], run=16, mix=0, positions=384)[0]


@pytest.fixture(scope="module", params=["as it is written", "pushed to where a small model does not come"])
def gemma(request, written):
    """A small Gemma 4 as whole numbers: six layers, two that look at their last 5 positions to one that looks at
    all, heads of two widths, and in the layers that look at all, values that are their keys' sums. Its scores are
    bent towards a limit where they are given out (the file's table: ``test_scores_bent_before_they_are_given``)."""
    return written if request.param == "as it is written" else pushed(written)


def test_the_file_is_a_gemma4s(gemma):
    """What the test is of: every form that is not the first, layers of two sizes, a window, values from keys."""
    said = shifts.of(gemma, forward.COMPUTES)
    assert {of.kind for of in said.layers} == {shifts.NORMED} and (said.bits, said.rows, said.inner, said.normed_back) == (32, 1, 1, 1)
    at = shifts.layouts(gemma)
    assert len({layer.sizes for layer in at}) > 1 and {layer.window for layer in at} == {0, 5} and {layer.v_from_k for layer in at} == {False, True}
    assert all(of.each_attn is not None and of.each_back_mlp is not None and ("v" in of.products) != layer.v_from_k for of, layer in zip(said.layers, at))
    assert "floor_attn" in gemma and "0.q.floor" in gemma and (VOCAB, gemma["shape"][1]) == gemma["embed.w"].shape


def test_every_step_is_the_specs_however_the_core_is_used(gemma, lib, pool):  # noqa: F811
    reference = integer_spec.Reference(gemma)
    for way, handle in ways_for(lib, gemma):
        results = engine.checked(loaded(gemma, lib, pool, way, handle, from_=1), gemma, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"


@pytest.mark.parametrize("run, mix", [(16, 8), (1024, 16), (1024, 0)], ids=["runs of 16, mixed by 8", "one run, mixed by 16", "one run"])
def test_a_gemma_written_as_a_large_one_is(run, mix, tmp_path, lib, pool):  # noqa: F811
    """A model too large for its values to go into a product as they are is written with them mixed in blocks
    and scaled a run at a time: every form above, with that under it, is the spec's at every step too (the inner
    values on a grid of each position's own are mixed like any others, and a head's query, key and value are
    summed from mixed values of the stream)."""
    a_gemma4(tmp_path, change=asking_softly())
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(tmp_path), [tokens(40, seed) for seed in range(10, 18)], run=run, mix=mix, positions=384)[0]
    assert int(arrays["values.run"][0]) == run and (int(arrays["values.mix"][0]) if "values.mix" in arrays else 0) == mix
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        results = engine.checked(loaded(arrays, lib, pool, way, handle, from_=1), arrays, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"


def test_the_model_is_not_an_empty_one(gemma, request):
    """Numbers that are all nothing, or all at their limit, would agree whatever the core did: the texts end in
    different tokens, a stream passes 24 bits, and what a step makes is neither nothing nor cut off. In the file
    that is pushed, what a step makes passes 24 bits in every layer and 32 in some, and is not all cut off."""
    reference = integer_spec.Reference(gemma)
    reference.seen, reference.cut = [], {}
    with torch.no_grad():
        scores = reference.forward(LONG[:64], at=list(range(64)))
    seen = dict(reference.seen)
    assert len({int(row.argmax()) for row in scores}) > 8
    past, of = reference.cut["what a step makes"]
    assert (0 < past < of // 4) == ("pushed" in request.node.callspec.id), (past, of)
    streams = torch.cat([seen[f"{layer} stream"].reshape(-1) for layer in range(6)]).abs()
    assert 2**23 < int(streams.max()) < reference.most
    backs = torch.cat([seen[f"{layer} {step} back"].reshape(-1) for layer in range(6) for step in ("attn", "mlp")]).abs()
    assert 0 < int(backs.float().median()) and int(backs.max()) < reference.most
    q = torch.cat([seen[f"{layer} q"].reshape(-1) for layer in range(6)]).abs()
    assert 0 < int(q.float().median()) and float((q >= integer_spec.TOP).float().mean()) < 0.01


def test_a_core_that_does_not_compute_it_says_so(gemma):
    """A core that does not know this kind of layer refuses the file by that; a card's core computes the layers
    (``test_gemma4_on_a_cards_core``) and not yet the bending of the scores, and refuses it by that."""
    with pytest.raises(ValueError, match="'kinds'"):
        shifts.of(gemma, shifts.EARLIEST)
    for refused in (lambda: shifts.of(gemma, card.COMPUTES), lambda: card.Card("cpu", kept=None).open(gemma)):
        with pytest.raises(ValueError, match="the file's 'cap'"):
            refused()


def test_what_no_file_has_together_is_refused(written):
    """This kind of layer and this way back to the stream come together, in every layer, in every file there is.
    A file with one and not the other, or with layers of another kind among these, is set against nothing: said."""
    for changed in ({"back": np.array([0])}, {"kinds": np.array([3, 3, 0, 3, 3, 3])}, {"kinds": np.array([0] * 6), "layout": np.array(written["layout"]) * [1, 1, 1, 1, 1, 1, 0]}):
        with pytest.raises(ValueError, match="computed together and in every layer"):
            shifts.of({**written, **changed}, forward.COMPUTES)


def test_a_row_over_its_root_rounded_once_is_the_specs_at_every_size(written, lib):  # noqa: F811
    """What every head's query, key and value and everything a step makes goes through, on rows no text brings:
    of nothing, of every size to 16, 24 and 32 bits, a single column, with a number under the root far over the
    row and far under it, by gains of either sign and none, onto grids far finer and far coarser (shifts past
    what 64 bits hold), cut off at 16 bits and at 32."""
    reference, drawn = integer_spec.Reference(written), np.random.default_rng(31)
    for n, wide, bits in ((8, 0, 16), (16, 0, 24), (48, 1, 32)):
        rows = [np.zeros(n, dtype=np.int64), np.full(n, 2 ** (bits - 1) - 1), np.full(n, -(2 ** (bits - 1) - 1)), np.where(np.arange(n) == 3, 1, 0)]
        for size in [2**k for k in range(1, bits)]:
            rows += [drawn.integers(-size, size + 1, size=n), np.where(np.arange(n) == 5, -size, 0), np.where(np.arange(n) == 2, size, drawn.integers(-2, 3, size=n))]
        for row in rows:
            largest = max(int(np.abs(row).max()), 1)
            over = min(largest * 37, 2**31 - 1)  # (a root past 31 bits has no square in 64)
            for floor in (None, (0, 0), (1, 1), (largest * largest, largest), (over * over, over), (max(largest // 61, 1) ** 2, max(largest // 61, 1))):
                for gains in (None, drawn.integers(-2047, 2048, size=n), np.full(n, 2047)):
                    for each in (None, drawn.integers(-70, 70, size=n)):
                        for by, most in ((int(drawn.integers(-8, 30)), 2**15 - 1), (int(drawn.integers(-30, 8)), 2**31 - 1)):
                            with torch.no_grad():
                                z, f = reference.over_its_root(torch.from_numpy(row.astype(np.int64)), None if floor is None else list(floor), lifted=True, wide=bool(wide))
                                if gains is not None:
                                    z = z * torch.from_numpy(gains.astype(np.int64))
                                want = integer_spec.onto(z, f + by + (0 if each is None else torch.from_numpy(each.astype(np.int64))), most).numpy()
                            out, kept = np.zeros(n, dtype=np.int64), [np.ascontiguousarray(row, dtype=np.int64)]
                            for given, kind in ((floor, np.int64), (gains, np.int32), (each, np.int32)):
                                kept.append(None if given is None else np.ascontiguousarray(given, dtype=kind))
                            lib.once_over_root_alone(kept[0].ctypes.data, n, *(None if one is None else one.ctypes.data for one in kept[1:2]), wide,
                                                     *(None if one is None else one.ctypes.data for one in kept[2:]), by, most, out.ctypes.data)
                            assert np.array_equal(out, want), (bits, largest, floor, by, most)


def wanted(reference, read, at):
    """The scores as the model gives them out: bent by its table."""
    with torch.no_grad():
        return reference.bent(reference.forward(read, at=at)).numpy().astype(np.float32) / 4096.0


def scores(out):
    return np.frombuffer(out.scores.data, dtype=np.float32).reshape(out.scores.shape)


@pytest.mark.parametrize("there", ["loaded", "mapped"])
def test_a_job_is_handed_over_and_the_model_cut_in_two(gemma, tmp_path, there):
    """What a job remembers of each layer (in the layer's own size: keys and values over their roots) goes to
    another device and the job goes on there exactly; the model cut between two devices gives what one gives,
    wherever the cut lies, the stream passing between them as wide as the file keeps it; and the other device
    computes from the model laid out in a file as from its numbers."""
    np.savez(tmp_path / "gemma.npz", **gemma)
    core = Processor((1, 1))
    image.lay(core, tmp_path / "gemma.npz")
    core.close()

    def files(weights):
        return tmp_path / "gemma.npz"

    reference, at = integer_spec.Reference(gemma), shifts.layouts(gemma)
    here, other = WholeEngine(files, Processor((2, 3), laid=None), room=128), WholeEngine(files, Processor((2, 3), **({"laid": None} if there == "loaded" else {})), room=128)
    try:
        ref = ChunkRef("gemma")
        here.load(ref)
        other.load(ref)
        assert isinstance(other._models[("gemma", "", "", "base")].whole, forward.Mapped if there == "mapped" else forward.Whole)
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
        swapped = type(state)(state.tokens_read, {**state.layers, 1: state.layers[2]}, state.weights, state.quantization, state.compute_dtype, state.version)
        with pytest.raises(EngineError, match="layer 1"):
            other.import_state(ref, "swapped", swapped)  # (a layer's memory in another layer's size is not taken)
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
