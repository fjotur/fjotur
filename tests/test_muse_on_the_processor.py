"""A small Muse Glimmer on a processor's core, set against the spec: every whole number of every step, however the
core is used (a token at a time, many in a call, several jobs in a pass, on one thread and several), handed over,
cut in two, and with tokens taken back past a layer's window. A core that does not compute such a model says so."""

import dataclasses
import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "reference"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import gguf  # noqa: E402, I001
import integer_forward as engine  # noqa: E402
import integer_model  # noqa: E402
import integer_spec  # noqa: E402
import runs  # noqa: E402
from test_integer_forward import THREADS, lib, loaded, pool, ways_for  # noqa: E402, F401
from test_muse import HEAD, VOCAB, a_muse  # noqa: E402
from test_muse_whole import AS_FAR, SOFTLY, tokens  # noqa: E402

from fjotur.contract import ChunkRef, Part  # noqa: E402
from fjotur.engines.whole import card, forward, image, shifts  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402

SHORT, LONG = tokens(24, 1), tokens(320, 2)


def as_whole_numbers(directory, run=16, mix=0, **how):
    a_muse(directory, **{"factor": SOFTLY, "cap": 20.0, **how})
    torch.manual_seed(0)
    with torch.no_grad():
        return integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 18)], run=run, mix=mix, positions=384)[0]


def pushed(arrays):
    """The file with numbers a small random model does not come to by itself (another model, as good as any: what
    the file says is what is computed). What each step makes is summed onto a finer grid, a layer its own, so that
    it passes 24 bits and, in two layers, the 32 it is cut off at; under every root stands a number of the size
    of the rows there, each its own, so that it counts and one read for another shows; and the gates' sums are
    eight times what they were, so that many a gate is shut or open altogether (the ends of the sigmoid's table)."""
    out = {key: np.array(value) for key, value in arrays.items()}
    layers = int(out["shape"][0])
    for step, finer in (("attn", (4, 9, 13, 16, 6, 11)), ("mlp", (10, 5, 15, 7, 12, 3))):
        out[f"made_{step}.f"] = out[f"made_{step}.f"] + np.array(finer[:layers])
        for layer in range(layers):
            root = 2 ** min(19 + finer[layer] - (step == "mlp"), 30)  # (a root past 31 bits has no square in 64)
            out[f"floor_back_{step}"][layer] = (root * root, root)
    for layer in range(layers):
        for short, root in (("q", 2**11 + layer), ("k", 2**9 + 3 * layer)):
            out[f"{layer}.{short}.floor"] = np.array([root * root, root])
        out[f"{layer}.let.f"] = out[f"{layer}.let.f"] - 3
    return out


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    return as_whole_numbers(tmp_path_factory.mktemp("muse"))


@pytest.fixture(scope="module", params=["as it is written", "pushed to where a small model does not come", "with scores as far as the model's own reach"])
def muse(request, written, tmp_path_factory):
    """A small Muse Glimmer as whole numbers: six layers, of which the second and the last look at everything and
    turn nothing and the rest look at their last 5 positions; every layer's values as their matrix gives them and
    a gate of its own on what attention gives. Its scores are bent towards a limit where they are given out."""
    if request.param == "with scores as far as the model's own reach":
        return as_whole_numbers(tmp_path_factory.mktemp("far"), factor=AS_FAR)
    return written if request.param == "as it is written" else pushed(written)


def test_the_file_is_a_muses(muse):
    """What the test is of: the kind of layer, its forms, a window in some layers, layers that turn nothing."""
    said = shifts.of(muse, forward.COMPUTES)
    assert {of.kind for of in said.layers} == {shifts.NORMED_LET} and (said.bits, said.rows, said.inner, said.normed_back) == (32, 1, 0, 1)
    at = shifts.layouts(muse)
    assert [layer.window for layer in at] == [5, 0, 5, 5, 5, 0] and [layer.turned for layer in at] == [HEAD, 0, HEAD, HEAD, HEAD, 0] and not any(layer.v_from_k for layer in at)
    assert all(of.lets and not of.values_normed and {"let", "v"} <= set(of.products) and of.by_mixed == 16 for of in said.layers)
    assert "floor_attn" in muse and "0.q.floor" in muse and "0.v.floor" not in muse and "sigmoid" in muse and (VOCAB, muse["shape"][1]) == muse["head.w"].shape


def test_every_step_is_the_specs_however_the_core_is_used(muse, lib, pool):  # noqa: F811
    reference = integer_spec.Reference(muse)
    for way, handle in ways_for(lib, muse):
        results = engine.checked(loaded(muse, lib, pool, way, handle, from_=1), muse, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"


@pytest.mark.parametrize("run, mix", [(16, 8), (1024, 16), (1024, 0)], ids=["runs of 16, mixed by 8", "one run, mixed by 16", "one run"])
def test_a_muse_written_as_a_large_one_is(run, mix, tmp_path, lib, pool):  # noqa: F811
    """A model too large for its values to go into a product as they are is written with them mixed in blocks
    and scaled a run at a time: with that under it every step is the spec's too (the gate is summed from the
    mixed values of the stream beside the query, like any product)."""
    arrays = as_whole_numbers(tmp_path, run=run, mix=mix)
    assert int(arrays["values.run"][0]) == run and (int(arrays["values.mix"][0]) if "values.mix" in arrays else 0) == mix
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        results = engine.checked(loaded(arrays, lib, pool, way, handle, from_=1), arrays, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"


class KeptInRuns:
    """A model's files as a source that keeps every matrix in runs of 32 small whole numbers with a scale each (as
    a GGUF file of 8-bit blocks does), and gives them in floating point as those runs say them."""

    heads_out, turning = 0, None

    def __init__(self, directory):
        self.under = integer_model.Files(directory)
        self.said, self.shapes = self.under.said, self.under.shapes

    def blocks(self, name):
        if len(self.shapes[name]) != 2 or self.shapes[name][1] % 32:
            return None
        whole = self.under.read(name).numpy().reshape(-1, 32)
        scale = np.maximum(np.abs(whole).max(1) / 127.0, 2.0**-20).astype(np.float16).astype(np.float64)  # (a half-precision number, as such a file has it)
        return gguf.Blocks(runs.KINDS[3], self.shapes[name], np.rint(whole / scale[:, None]).clip(-127, 127).astype(np.int8).view(np.uint8), scale, None, None, None)

    def read(self, name):
        blocks = self.blocks(name)
        if blocks is None:
            return self.under.read(name)
        return torch.from_numpy(blocks.small.view(np.int8).astype(np.float64) * blocks.d[:, None]).reshape(self.shapes[name])

    def rows(self, name, which):
        return self.read(name)[torch.as_tensor(which)]

    def turned(self, name):
        return None


def test_a_muse_whose_files_keep_its_matrices_in_runs_is(tmp_path, lib, pool):  # noqa: F811
    """As the model's own files are read (a GGUF file's blocks): every matrix the reading leaves as it is goes into
    the whole-number file as the source's runs of small numbers, the gate's among them and the scores' own; the
    table of tokens, whose rows the reading divides, is written in runs of its own; and every step is the
    spec's, the query and its gate summed in one hand-out of such weights."""
    a_muse(tmp_path, factor=SOFTLY, cap=20.0, inner=64)
    torch.manual_seed(0)
    with torch.no_grad():
        model = integer_model.Model(KeptInRuns(tmp_path))
        assert model.source.kept_in_runs and model.source.blocks("embed_tokens.weight") is None and model.source.blocks("layers.0.self_attn.gate_proj.weight") is not None
        arrays = integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 18)], run=runs.VALUES_RUN, mix=0, positions=384)[0]
    in_runs = {key[:-len(".runs")] for key in arrays if key.endswith(".runs")}
    assert {f"{layer}.{short}" for layer in range(6) for short in ("q", "let", "k", "v", "o", "gate", "up", "down")} | {"embed", "head"} == in_runs
    source = model.source.source.blocks("layers.3.self_attn.gate_proj.weight")
    assert np.array_equal(arrays["3.let.small"], source.small.reshape(arrays["3.let.small"].shape))  # (the source's own small numbers, not ones made again)
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        results = engine.checked(loaded(arrays, lib, pool, way, handle, from_=1), arrays, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"


def test_a_muse_read_from_a_gguf_file_of_4_bits_is(tmp_path, lib, pool, monkeypatch):  # noqa: F811
    """As its makers' own file of 4 bits a weight is read: the small numbers of every matrix but the token table's go
    into the whole-number file as they lie there, the queries' and keys' in the original's order of rows, and every
    step is the spec's. (Wide enough for such blocks, which are 256 columns.)"""
    import json

    import test_muse
    from gguf_files import a_gguf_of_a_muse

    for name, wide in (("WIDTH", 256), ("HEADS", 8), ("HEAD", 32)):
        monkeypatch.setattr(test_muse, name, wide)
    a_muse(tmp_path, layers=4, factor=SOFTLY, cap=20.0, inner=512)
    file = gguf.File(a_gguf_of_a_muse(tmp_path, tmp_path / "model.gguf", kinds={"weight": "Q4_K"}))
    torch.manual_seed(0)
    with torch.no_grad():
        model = integer_model.Model(gguf.AsItsOriginal(file, json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))))
        arrays = integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 18)], run=runs.VALUES_RUN, mix=0, positions=384)[0]
    four = {key[:-len(".runs")] for key in arrays if key.endswith(".runs") and arrays[key].tolist() == arrays["0.q.runs"].tolist()}
    assert four == {f"{layer}.{short}" for layer in range(4) for short in ("q", "let", "k", "v", "o", "gate", "up", "down")} | {"head"}
    assert runs.KINDS[int(arrays["0.q.runs"][0])].columns == 256 and arrays["embed.runs"].tolist() != arrays["0.q.runs"].tolist()
    lying, row = file.blocks("blk.2.attn_q.weight"), 3 * 32 + 16 + 5  # the fourth head's sixth row of those half a head further on ...
    assert np.array_equal(arrays["2.q.small"].reshape(256, -1)[row], lying.small.reshape(256, -1)[3 * 32 + 2 * 5 + 1])  # ... lies beside the one it is turned with
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        results = engine.checked(loaded(arrays, lib, pool, way, handle, from_=1), arrays, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"


def test_the_model_is_not_an_empty_one(muse, request):
    """Numbers that are all nothing, or all at their limit, would agree whatever the core did: the texts end in
    different tokens, a stream passes 24 bits, what a step makes is neither nothing nor all cut off, and the gates
    are neither all shut nor all open (in the file that is pushed, many are one or the other and not all)."""
    reference = integer_spec.Reference(muse)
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
    lets = torch.cat([seen[f"{layer} let"].reshape(-1) for layer in range(6)])
    through = torch.from_numpy(np.asarray(muse["sigmoid"]))[lets + integer_spec.TOP].double() / 2**16
    ends = float(((through < 0.01) | (through > 0.99)).double().mean())
    assert (0.2 < ends < 0.95) if "pushed" in request.node.callspec.id else (ends < 0.2), ends
    assert 0.2 < float(through.mean()) < 0.8 and int(lets.min()) < 0 < int(lets.max())
    mixed = torch.cat([seen[f"{layer} mixed"].reshape(-1) for layer in range(6)]).abs()
    assert 0 < int(mixed.float().median()) and float((mixed >= integer_spec.TOP).float().mean()) < 0.01


def test_a_core_that_does_not_compute_it_says_so(muse, tmp_path):
    """A core that does not know this kind of layer refuses the file by that, and reads it as no other kind: the
    cores of the first forms, a core that computes Gemma 4's layers and not these (whose number this is not), and
    a model laid out in a file to be mapped (which has no place for a gate yet). A card's core computes it
    (``test_muse_on_a_cards_core``)."""
    gemmas_only = dataclasses.replace(card.COMPUTES, kinds=tuple(kind for kind in card.COMPUTES.kinds if kind != shifts.NORMED_LET))
    for computes in (shifts.EARLIEST, gemmas_only):
        with pytest.raises(ValueError, match="'kinds'"):
            shifts.of(muse, computes)
    np.savez(tmp_path / "muse.npz", **muse)
    core = Processor((1, 1))
    try:
        with pytest.raises(ValueError, match="by a gate or a matrix"):
            image.lay(core, tmp_path / "muse.npz")
    finally:
        core.close()


def test_what_no_file_has_together_is_refused(written):
    """This kind of layer and this way back to the stream come together, in every layer, in every file there is.
    A file with one and not the other, with Gemma 4's layers among these, or with a value said to be its key's sum
    where a layer has a matrix for it, is set against nothing: said."""
    for changed in ({"back": np.array([0])}, {"kinds": np.array([4, 4, 3, 4, 4, 4])}, {"kinds": np.array([4, 4, 0, 4, 4, 4])}):
        with pytest.raises(ValueError, match="computed together and in every layer"):
            shifts.of({**written, **changed}, forward.COMPUTES)
    with pytest.raises(ValueError, match="brings its values to length one"):
        shifts.of({**written, "layout": np.array(written["layout"]) + [0, 0, 0, 0, 0, 0, 1]}, forward.COMPUTES)


def wanted(reference, read, at):
    """The scores as the model gives them out: bent by its table."""
    with torch.no_grad():
        return reference.bent(reference.forward(read, at=at)).numpy().astype(np.float32) / 4096.0


def scores(out):
    return np.frombuffer(out.scores.data, dtype=np.float32).reshape(out.scores.shape)


def test_a_job_is_handed_over_taken_back_and_the_model_cut_in_two(muse, tmp_path):
    """What a job remembers of each layer (keys over their roots, values as they are, of the layer's last positions
    where it has a window) goes to another device and the job goes on there exactly; tokens are taken back, more
    of them than a layer's window is long, and others read in their place; and the model cut between two devices
    gives what one gives, wherever the cut lies."""
    np.savez(tmp_path / "muse.npz", **muse)

    def files(weights):
        return tmp_path / "muse.npz"

    reference, at = integer_spec.Reference(muse), shifts.layouts(muse)
    here, other = WholeEngine(files, Processor((2, 3), laid=None), room=128), WholeEngine(files, Processor((2, 3), laid=None), room=128)
    try:
        ref = ChunkRef("muse")
        here.load(ref)
        other.load(ref)
        first = here.run(ref, "here", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(scores(first), wanted(reference, SHORT, list(range(len(SHORT)))))
        state = here.export_state(ref, "here")
        assert [tuple(state.layers[n].keys.shape)[2:] for n in range(len(at))] == [(layer.kv_heads, layer.head) for layer in at]
        other.import_state(ref, "moved", state)
        feed, read = list(first.tokens), list(SHORT)
        for _ in range(8):  # (past the window of the layers that look at their last 5)
            mine, theirs = here.run(ref, "here", tokens=feed, with_scores=True), other.run(ref, "moved", tokens=feed, with_scores=True)
            read += feed
            assert np.array_equal(scores(mine), scores(theirs)) and np.array_equal(scores(mine), wanted(reference, read, [len(read) - 1]))
            feed = list(mine.tokens)
        # seven tokens taken back (two more than a window is long), and others read where they stood
        here.rewind(ref, "here", 7)
        read = read[:-7] + tokens(9, 77)
        again = here.run(ref, "here", tokens=read[-9:], last=9, with_scores=True)
        assert np.array_equal(scores(again), wanted(reference, read, list(range(len(read) - 9, len(read)))))
        for cut in (1, 2, 5):
            front, back = ChunkRef("muse", Part(0, cut, reads_tokens=True, gives_scores=False)), ChunkRef("muse", Part(cut, None, reads_tokens=False, gives_scores=True))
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
