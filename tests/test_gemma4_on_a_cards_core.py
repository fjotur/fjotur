"""A small Gemma 4 on a card's core, set against the spec: its scores however the core is used (a text read in
calls of several sizes, several jobs in a pass, a job read in two parts of the model, each way a card's core can
go), a job carried between a card's core and a processor's, and the steps such a model has that no earlier one
had, on rows made for them: a row over its root rounded once at every size, and a head's scores where a head is
wider than one sum in floating point holds. The file here has no table for bending its scores (a card's core does
not bend them yet, and refuses a file that has one)."""

import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "reference"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import integer_model  # noqa: E402, I001
import integer_spec  # noqa: E402
from test_gemma4 import a_gemma4  # noqa: E402
from test_gemma4_on_the_processor import LONG, SHORT, pushed, scores, wanted  # noqa: E402
from test_gemma4_whole import asking_softly, tokens  # noqa: E402
from test_integer_forward import CARDS, cards_core, random_weights, read_on_a_card_as_the_reference_reads  # noqa: E402
from test_integer_forward import tokens as first_kind_tokens  # noqa: E402

from fjotur.contract import ChunkRef, Part  # noqa: E402
from fjotur.engine import EngineError  # noqa: E402
from fjotur.engines.whole import card, forward, shifts  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402

WIDE = 512  # a head of the layers that look at everything, in the real models


def wide_heads(arrays, heads=2, coarser=0):
    """The file with heads of ``WIDE`` columns in the layers that look at everything (another model, as good as
    any: what the file says is what is computed). Each new column of a head is one of the columns the head had,
    with its row of the query's, the key's and the value's matrix (and bias), its gain and its column of the last
    product's; the first are the ones it had, in order, the turned ones among them. ``heads``: how many heads
    such a layer then has (None: as many as it had). ``coarser``: by how many bits those layers' scores are kept
    less finely, where a query and a key are not brought to length one and their sum grows with the head."""
    out, drawn, at = {key: np.array(value) for key, value in arrays.items()}, np.random.default_rng(7), shifts.layouts(arrays)
    layout = np.array(out["layout"]) if "layout" in out else np.array([[layer.heads, layer.head, layer.kv_heads, layer.turned, 0, 0, 0] for layer in at])
    fine = np.array(out["score.f"]) if "score.f" in out else np.full(len(at), integer_spec.SCORE)
    widest = 0
    for layer in [number for number, of in enumerate(at) if not of.window]:
        had_heads, had, kv_heads = at[layer].heads, at[layer].head, at[layer].kv_heads
        now = had_heads if heads is None else heads
        columns = np.concatenate([np.arange(had), drawn.integers(0, had, size=WIDE - had)])
        asked, kept = (np.concatenate([(head % among) * had + columns for head in range(count)]) for among, count in ((had_heads, now), (kv_heads, kv_heads)))
        for short, rows in (("q", asked), ("k", kept), ("v", kept)):
            for part in ("w", "f", "b"):
                if f"{layer}.{short}.{part}" in out:  # (a layer whose values are its keys' sums has no matrix for them; not every model has biases)
                    out[f"{layer}.{short}.{part}"] = out[f"{layer}.{short}.{part}"][rows]
            if f"{layer}.{short}.gain" in out:
                out[f"{layer}.{short}.gain"] = out[f"{layer}.{short}.gain"][columns]
        out[f"{layer}.o.w"] = out[f"{layer}.o.w"][:, asked]
        layout[layer, :2], fine[layer], widest = (now, WIDE), fine[layer] - coarser, max(widest, now * WIDE)
    out["layout"] = layout
    if coarser:
        out["score.f"] = fine
    if "mix.signs" in out and len(out["mix.signs"]) < widest:  # (where values are mixed in blocks: a sign for every column of the widest product)
        more = drawn.choice([-1, 1], size=widest - len(out["mix.signs"])).astype(out["mix.signs"].dtype)
        out["mix.signs"] = np.concatenate([out["mix.signs"], more])
    return out


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    """A small Gemma 4 as whole numbers, with the table its scores are bent by before they are given out."""
    directory = tmp_path_factory.mktemp("gemma4_card")
    a_gemma4(directory, change=asking_softly())
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 18)], run=16, mix=0, positions=384)[0]
    assert "cap" in arrays
    return arrays


FILES = {"as it is written": lambda arrays: arrays, "pushed to where a small model does not come": pushed, "heads of 512 columns": wide_heads}


@pytest.fixture(scope="module", params=list(FILES))
def gemma(request, written):
    """Six layers, two that look at their last 5 positions to one that looks at all, heads of two widths, and in
    the layers that look at all, values that are their keys' sums: as it is written; with what each step makes
    pushed past 24 and 32 bits and a number of the rows' own size under every root (``pushed``); and with heads
    of 512 columns in the layers that look at all (``wide_heads``)."""
    return FILES[request.param](written)


def test_the_file_is_a_gemma4s_and_a_cards_core_says_it_computes_it(gemma, request):
    """What the test is of: every form that is not the first, layers of two sizes, a window, values from keys, and
    in one file a head wider than one sum holds; and its scores are bent before they are given out."""
    said = shifts.of(gemma, card.COMPUTES)
    assert {of.kind for of in said.layers} == {shifts.NORMED} and (said.bits, said.rows, said.inner, said.normed_back) == (32, 1, 1, 1)
    at = shifts.layouts(gemma)
    assert len({layer.sizes for layer in at}) > 1 and {layer.window for layer in at} == {0, 5} and {layer.v_from_k for layer in at} == {False, True}
    assert all(of.each_attn is not None and of.each_back_mlp is not None and ("v" in of.products) != layer.v_from_k for of, layer in zip(said.layers, at))
    wide = "512" in request.node.callspec.id
    assert max(layer.head for layer in at) == (WIDE if wide else 16) and WIDE > card.SCORED  # (so the wide heads are summed in pieces)
    assert shifts.NORMED in card.COMPUTES.kinds and {shifts.ATTENTION, shifts.NORMED} <= set(card.COMPUTES.windows) and card.COMPUTES.values_from_keys
    assert card.COMPUTES.capped and "cap" in gemma


def test_the_wide_heads_are_neither_nothing_nor_cut_off(written):
    """Numbers all nothing or all at their limit would agree whatever a core did: in the file with heads of 512
    columns the queries are spread over their 16 bits, few at the limit, the stream passes 24 bits, and the
    positions end in different tokens."""
    reference = integer_spec.Reference(wide_heads(written))
    reference.seen = []
    with torch.no_grad():
        given = reference.forward(LONG[:64], at=list(range(64)))
    seen = dict(reference.seen)
    assert len({int(row.argmax()) for row in given}) > 8
    for layer in (2, 5):
        q = seen[f"{layer} q"].abs()
        assert q.shape[-1] == WIDE and 0 < int(q.float().median()) and float((q >= integer_spec.TOP).float().mean()) < 0.01
        assert int(seen[f"{layer} mixed"].abs().float().median()) > 0
    assert int(torch.cat([seen[f"{layer} stream"].reshape(-1) for layer in range(6)]).abs().max()) > 2**23


@pytest.mark.parametrize("how", CARDS)
def test_a_gemma4_is_the_specs_on_a_cards_core(gemma, how):
    """A card's core computes such a model by the library's steps: a text read in calls of several sizes (longer
    than the layers that look at their last 5 positions look at), several jobs sharing passes after texts of
    their own and a job read in two parts of the model, cut in three places, give the spec's scores, each way the
    core can go. Where a card has kernels of its own such a model goes without them: they are told one size for
    every layer and sum a head's scores as the first kinds of attention have them."""
    reference = integer_spec.Reference(gemma)
    for split in (1, 3, 5):
        model = cards_core(how).open(gemma)
        assert type(model) is card.OnCard and model.lies is None and not model.alike
        read_on_a_card_as_the_reference_reads(model, reference, how, split=split, tokens=tokens)
    job = model.job(64)  # what a job remembers, in bytes: each layer's own
    assert job.a_position_takes() == sum(2 * 2 * at.kept for at in model.at) == model.a_jobs_sizes()[0]


@pytest.mark.parametrize("run, mix", [(16, 8), (1024, 16), (1024, 0)], ids=["runs of 16, mixed by 8", "one run, mixed by 16", "one run"])
def test_a_gemma_written_as_a_large_one_is_the_specs_on_a_cards_core(run, mix, tmp_path):
    """Written as a large model is, its values mixed in blocks and scaled a run at a time: the same steps with that
    under them give the spec's scores."""
    a_gemma4(tmp_path, change=asking_softly())
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(tmp_path), [tokens(40, seed) for seed in range(10, 18)], run=run, mix=mix, positions=384)[0]
    assert int(arrays["values.run"][0]) == run and (int(arrays["values.mix"][0]) if "values.mix" in arrays else 0) == mix
    for file in (arrays, wide_heads(arrays)):
        read_on_a_card_as_the_reference_reads(cards_core("step by step").open(file), integer_spec.Reference(file), "step by step", split=3, tokens=tokens)


@pytest.fixture(scope="module", params=["in a Gemma's forms", "its stream in the first forms"])
def alike(request, tmp_path_factory):
    """A model of this kind whose layers are all of one size and look at everything: written as a Gemma 4 is, and with its stream kept and read in the first form of each (24 bits,
    on the normalisation's grid before the gains, one inner grid), which leaves nothing but its kind of attention
    and its way back to the stream between it and what the card's kernels were written for."""
    directory, drawn, change = tmp_path_factory.mktemp("gemma4_alike"), torch.Generator().manual_seed(11), {}
    for layer in range(3):  # (gains that leave attention soft, as ``asking_softly`` gives a model of both kinds of layer)
        for short in "qk":
            change[f"model.layers.{layer}.self_attn.{short}_norm.weight"] = (torch.rand(16, generator=drawn) * 1.5 + 0.25) * 0.4
        change[f"model.layers.{layer}.layer_scalar"] = torch.rand(1, generator=drawn) * 0.3 + 0.6
    a_gemma4(directory, kinds=["full_attention"] * 3, change=change)
    model, before = integer_model.Model(directory), dict(integer_spec.FORMS)
    if request.param == "its stream in the first forms":
        integer_spec.FORMS[type(model.family)] = integer_spec.Forms()
    try:
        torch.manual_seed(0)
        with torch.no_grad():
            arrays = integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 18)], run=16, mix=0, positions=384)[0]
    finally:
        integer_spec.FORMS.clear()
        integer_spec.FORMS.update(before)
    assert card.in_the_first_forms({**arrays, "back": np.array([0])}) == (request.param == "its stream in the first forms") and int(arrays["back"][0]) == 1
    return arrays


@pytest.mark.parametrize("how", CARDS)
def test_layers_alike_that_bring_their_heads_to_length_one_go_without_a_cards_kernels(alike, how):
    """A model of this kind whose layers are all of one size and look at everything is what the card's kernels
    take of the first kinds of attention: of this kind they have been set against nothing, so it goes by the
    library's steps there too, with its stream in whichever forms, and gives the spec's scores."""
    model = cards_core(how).open(alike)
    assert model.alike and not any(at.window for at in model.at) and set(model.kinds) == {shifts.NORMED}
    assert type(model) is card.OnCard and model.lies is None
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(alike), how, tokens=tokens)


@pytest.fixture(scope="module")
def first_kind_wide(tmp_path_factory):
    """A model of the first kind of attention (a query and a key are their sums, cut off) with heads of 512 columns
    in every layer: one a card's core refused until a head's scores were summed in pieces."""
    directory = tmp_path_factory.mktemp("first_kind_wide")
    random_weights(directory)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(directory), [first_kind_tokens(40, seed) for seed in range(10, 16)], run=16)[0]
    return wide_heads(arrays, heads=None, coarser=5)


@pytest.mark.parametrize("how", CARDS)
def test_heads_wider_than_one_sum_holds_are_the_specs_in_the_first_kind_of_attention_too(first_kind_wide, how):
    """Heads of 512 columns in a model whose layers are alike and look at everything: the scores are the spec's
    each way the core can go, and where a card has kernels of its own the model goes without them (they sum a
    head's scores in one piece). The scores are not all at their limit, where every sum would agree."""
    reference = integer_spec.Reference(first_kind_wide)
    model = cards_core(how).open(first_kind_wide)
    assert model.alike and {at.head for at in model.at} == {WIDE} and set(model.kinds) == {shifts.ATTENTION}
    assert type(model) is card.OnCard and model.lies is None
    read_on_a_card_as_the_reference_reads(model, reference, how, tokens=first_kind_tokens)
    reference.reach = [0] * model.layers
    with torch.no_grad():
        reference.forward(first_kind_tokens(40, 3))
    by = [int(first_kind_wide["q.f"][layer] + first_kind_wide["k.f"][layer]) + 3 - reference.score_f[layer] for layer in range(model.layers)]
    assert all(2**8 < (far >> shift) < integer_spec.STREAM // 2**8 for far, shift in zip(reference.reach, by)), (reference.reach, by)  # (far from nothing and from the limit)


STEP_BY_STEP = ["step by step"] + (["on a card, step by step"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("how", STEP_BY_STEP)
def test_a_row_over_its_root_rounded_once_is_the_specs_at_every_size_on_a_cards_core(written, how):
    """What every head's query, key and value and everything a step makes goes through, on rows no text brings:
    of nothing, of every size to 16, 24 and 32 bits, a single column, with a number under the root far over a row
    and far under it and none, by gains of either sign and none, onto grids far finer and far coarser (shifts
    past what 64 bits hold), a column its own, cut off at 16 bits and at 32."""
    reference, model, drawn = integer_spec.Reference(written), cards_core(how).open(written), np.random.default_rng(31)
    there, cut, nothing, between = model.card.device, 0, 0, 0
    for n, wide, bits in ((8, False, 16), (16, False, 24), (48, True, 32)):
        rows = [np.zeros(n, dtype=np.int64), np.full(n, 2 ** (bits - 1) - 1), np.full(n, -(2 ** (bits - 1) - 1)), np.where(np.arange(n) == 3, 1, 0)]
        for size in [2**k for k in range(1, bits)]:
            rows += [drawn.integers(-size, size + 1, size=n), np.where(np.arange(n) == 5, -size, 0), np.where(np.arange(n) == 2, size, drawn.integers(-2, 3, size=n))]
        rows = torch.from_numpy(np.stack(rows).astype(np.int64))
        for root in (None, 0, 1, 37, 2**9 + 3, 2**15 + 11, 2**22 + 5, 2**30):  # (a root past 31 bits has no square in 64)
            floor = (0, 0) if not root else (root * root, root)
            for gains in (None, drawn.integers(-2047, 2048, size=n), np.full(n, 2047)):
                for each in (None, drawn.integers(-70, 70, size=n)):
                    for by, most in ((int(drawn.integers(-8, 30)), 2**15 - 1), (int(drawn.integers(-30, 8)), 2**31 - 1), (int(drawn.integers(40, 90)), 2**15 - 1)):
                        gain, column = (None if given is None else torch.from_numpy(given.astype(np.int64)) for given in (gains, each))
                        with torch.no_grad():
                            z, f = reference.over_its_root(rows, None if root is None else list(floor), lifted=True, wide=wide)
                            want = integer_spec.onto(z if gain is None else z * gain, f + by + (0 if column is None else column), most)
                            got = model._once_over_root(rows.to(there), floor, None if gain is None else gain.to(there), by if column is None else by + column.to(there), most, wide=wide)
                        assert torch.equal(got.cpu(), want), (bits, root, by, most)
                        cut, nothing, between = cut + int((want.abs() == most).sum()), nothing + int((want == 0).sum()), between + int(((want != 0) & (want.abs() < most)).sum())
    assert min(cut, nothing, between) > 10000  # (numbers cut off, numbers of which nothing is left, and numbers between: each in plenty)


@pytest.mark.parametrize("how", STEP_BY_STEP)
def test_a_heads_scores_are_summed_to_the_last_unit_however_wide_the_head(written, how):
    """Every query against every key, over heads from one column to 1024, of numbers at the ends of their 16 bits
    and of any: the sum of the products to the last unit, as whole numbers of 64 bits add it up. A head of all
    -1 (each half of each number as large as a half gets) is what one sum in floating point holds 258 columns of
    and not 259: that is where a head is taken in pieces, and what says so here."""
    model, drawn, top = cards_core(how).open(written), np.random.default_rng(5), integer_spec.TOP
    there = model.card.device
    assert 258 * 255 * 255 < 2**24 < 259 * 255 * 255
    for head in (1, 2, 257, 258, 259, 300, WIDE, 516, 517, 1024):
        ends = [np.full(head, -1), np.full(head, top), np.full(head, -top), np.full(head, 255), np.where(np.arange(head) % 2, -1, top), np.where(np.arange(head) % 3, 255, -top)]
        positions = np.stack(ends + [drawn.integers(-top, top + 1, size=head) for _ in range(6)] + [drawn.integers(-300, 301, size=head) for _ in range(3)])
        q = torch.from_numpy(np.stack([positions, positions[::-1], drawn.permutation(positions)]).astype(np.int64)).reshape(1, 3, len(positions), head)
        keys = torch.from_numpy(drawn.permutation(positions).astype(np.int64)).reshape(1, len(positions), head)
        want = torch.matmul(q, keys.swapaxes(1, 2)[:, None])  # (whole numbers of 64 bits, on the processor)
        assert int(want.abs().max()) >= head * 255 * 255 and torch.equal(model._asked_of(q.to(there), keys.to(there)).cpu(), want), head
    # (and one sum over all of a head's columns is not it: what the pieces are for)
    alone = [torch.matmul(part.float(), other.float().swapaxes(1, 2)[:, None]).long() for part in model._halves(q) for other in model._halves(keys)]
    assert not torch.equal(alone[0] * 65536 + (alone[1] + alone[2]) * 256 + alone[3], want)


@pytest.fixture(scope="module")
def files(gemma, tmp_path_factory):
    directory = tmp_path_factory.mktemp("gemma_card_files")
    np.savez(directory / "gemma.npz", **gemma)
    return lambda weights: directory / "gemma.npz"


@pytest.mark.parametrize("first_on", ["a processor", "a card"])
def test_a_job_goes_between_a_cards_core_and_a_processors(gemma, files, first_on):
    """What a job remembers of each layer (in the layer's own size: keys and values over their roots, a value the
    key's sum where the layer has no matrix for it) is handed from a processor's core to a card's or the other
    way, and the job goes on there exactly, past what the layers that look at their last 5 positions look at; a
    job long enough for the processor to have let go of some of those comes to the card with what the processor
    kept, and goes on; and the model cut between the two, wherever the cut lies, gives what one core gives."""
    reference, at = integer_spec.Reference(gemma), shifts.layouts(gemma)
    cores = [lambda: Processor((2, 3), laid=None), lambda: card.Card("cpu", kept=None)]
    here, other = (WholeEngine(files, core(), room=128) for core in (cores if first_on == "a processor" else cores[::-1]))
    try:
        ref = ChunkRef("gemma")
        here.load(ref)
        other.load(ref)
        on_card = other if first_on == "a processor" else here
        assert isinstance(on_card._models[("gemma", "", "", "base")].whole, card.OnCard)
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
        swapped = type(state)(state.tokens_read, {**state.layers, 1: state.layers[2]}, state.weights, state.quantization, state.compute_dtype, state.version)
        with pytest.raises(EngineError):
            other.import_state(ref, "swapped", swapped)  # (a layer's memory in another layer's size is not taken)
        here.run(ref, "long", tokens=LONG[:100])
        state = here.export_state(ref, "long")
        kept = [state.layers[n].keys.shape[1] for n in range(len(at))]
        # (a processor has let go of the earliest positions of the layers that look at their last 5; a card of none)
        assert all(count == 100 for count, layer in zip(kept, at) if not layer.window) and all((count < 100) == (first_on == "a processor") for count, layer in zip(kept, at) if layer.window)
        other.import_state(ref, "long", state)
        out = other.run(ref, "long", tokens=LONG[100:104], last=4, with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, LONG[:104], list(range(100, 104))))
        back = here.export_state(ref, "long")
        here.import_state(ref, "long again", other.export_state(ref, "long"))
        one, copy = (engine.run(ref, job, tokens=LONG[104:106], last=2, with_scores=True) for engine, job in ((other, "long"), (here, "long again")))
        assert back.tokens_read == 100 and np.array_equal(scores(one), scores(copy)) and np.array_equal(scores(one), wanted(reference, LONG[:106], [104, 105]))
        for cut in (1, 3, 5):
            front, end = ChunkRef("gemma", Part(0, cut, reads_tokens=True, gives_scores=False)), ChunkRef("gemma", Part(cut, None, reads_tokens=False, gives_scores=True))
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


def test_a_processors_core_computes_the_same_files(gemma):
    """The files here are ones both cores say they compute (the processor's, bent scores too)."""
    assert shifts.of(gemma, forward.COMPUTES).layers and shifts.of(gemma, card.COMPUTES).layers


def test_what_a_model_goes_without_on_a_card_is_said_with_each_reason(gemma, alike, first_kind_wide):
    """A model the card's kernels were not written for goes by the library's steps, more slowly, and gives the
    same scores: which kernels it goes without, and each thing about it that keeps it from them, are kept with
    it in words, so a model made slow is not found out by its speed alone. A card with no such kernels has
    nothing to say, whatever the model."""
    import warnings

    warnings.filterwarnings("ignore", "the card maker's product of bytes")  # (looked for where steps are made one kernel, and not found here; undone after the test)
    fused = card.Card("cpu", kept=card.computed_again, fused=True)
    # the kernels made of runs of small steps: each form that is not the first of its kind, by the name the file gives it
    # (after the sizes: these layers are wider than the ones the file says once for its model, which a layer of another kind has)
    forms = fused.open(alike).goes_without[card.RUNS_OF_STEPS]
    assert list(forms) == [card.OTHER_THAN_ONCE] + card.not_the_first_forms(alike) and any("'back' is 1, not 0" in reason for reason in forms)
    assert [key for key, first, _ in card.FIRST_FORMS if any(f"'{key}'" in reason for reason in forms)] == [
        key for key, first, _ in card.FIRST_FORMS if key in alike and int(alike[key][0]) != first]
    assert bool(card.not_the_first_forms(alike)) != card.in_the_first_forms(alike)
    # layers of several sizes, some looking at their last positions only; and heads wider than one sum holds
    sizes = fused.open(gemma).goes_without[card.RUNS_OF_STEPS]
    windows = sum(bool(at.window) for at in shifts.layouts(gemma))
    assert sizes[:2] == ("its layers are not all of one size", f"{windows} of its {len(shifts.layouts(gemma))} layers look at their last positions only") and windows
    assert fused.open(first_kind_wide).goes_without == {card.RUNS_OF_STEPS: (card.OTHER_THAN_ONCE, f"a head is {WIDE} numbers wide, and its scores are summed in one piece of {card.SCORED} at most")}
    # the kernels that look back where what jobs remember lies, on a card that has them
    lying = cards_core("memory where it lies")
    assert lying.open(alike).goes_without == {card.WHERE_IT_LIES: (card.OTHER_THAN_ONCE, "it has layers that bring each head's query, key and value to length one")}
    assert lying.open(first_kind_wide).goes_without[card.WHERE_IT_LIES] == fused.open(first_kind_wide).goes_without[card.RUNS_OF_STEPS]
    assert all(cards_core("passes kept").open(arrays).goes_without == {} for arrays in (gemma, alike, first_kind_wide))  # no kernels there to go without


def test_an_engine_says_what_a_model_goes_without_when_it_is_loaded(gemma, files):
    """Loading a model its core computes without some of its faster steps says so once, by the model's name, with
    what it goes without and why; a core with nothing faster for any model says nothing."""
    import warnings

    slowly = WholeEngine(files, cards_core("memory where it lies, step by step"), room=128)
    try:
        with pytest.warns(UserWarning, match="gemma: it is computed more slowly here, without the kernels that look back where what jobs remember lies: its layers are not all of one size; ") as said:
            slowly.load(ChunkRef("gemma"))
        assert len(said) == 1
    finally:
        slowly.close()
    for core in (lambda: card.Card("cpu", kept=None), lambda: Processor((2, 3), laid=None)):
        engine = WholeEngine(files, core(), room=128)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                engine.load(ChunkRef("gemma"))
        finally:
            engine.close()
