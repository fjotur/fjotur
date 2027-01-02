"""The whole-number model as an engine of the pool (``fjotur.engines.whole.engine``), on the small
model that ``test_integer_forward.py`` makes: everything here is required to be the same whole numbers, not
close ones.

Skipped only where torch or numpy is missing.
"""

import gc
import dataclasses
from dataclasses import replace
import pathlib
import types
import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

from memory_held import within_memory  # noqa: E402, F401 (a fixture)
from test_integer_forward import LAYERS, LONG, SHORT, VOCAB, WIDTH, exported, exported_choosing, exported_in_runs, exported_mixture, exported_other_heads, exported_several_streams, exported_two_kinds, exported_with_a_table, its_text, its_tokens, random_mixture, random_weights, tokens  # noqa: E402, F401  (it puts the spec's folder on the path)

import integer_model  # noqa: E402, I001
import integer_spec  # noqa: E402

from fjotur.contract import Allowed, Array, ChunkRef, JobState, LayerState, MatrixState, Part, Sampling  # noqa: E402
from fjotur.engine import CannotTakeBack, EngineError, NoRoom  # noqa: E402
from fjotur.engines.layout import same_weights  # noqa: E402
from fjotur.engines.whole.engine import WholeEngine, lengths_read  # noqa: E402
from fjotur.engines import makers  # noqa: E402
from fjotur.engines.whole import card, chance, image  # noqa: E402
from fjotur.engines.whole.forward import Processor  # noqa: E402

SHORT_RUNS, AS_USED, UNEVEN = "runs of 16", "one run, mixed by 32", "runs of 24"  # the last: runs that are not a whole number of the pieces bytes are read in
NAMES = [SHORT_RUNS, AS_USED, UNEVEN]
MIXTURE = "a mixture, one run, mixed by 32"  # a model whose feed-forward step is a mixture of experts
SHARED = "a mixture named apart with a shared expert, one run, mixed by 32"  # the other family: an expert every position goes through as well
MIXTURES = (MIXTURE, SHARED)
RETIRED = "sums of 16-bit values"  # a file as the first form of the model was written: no 'values.run'
# What computes. The card's core runs wherever PyTorch does, so here it is checked on the processor: step by step,
# and with its passes kept at fixed sizes as a card's recordings are; on a machine with a card, recorded too.
def where_memory_lies(**said):
    """A card's core on the processor whose passes are told where each job's memory lies and read and write it
    there: by the card's own kernels, their text run on this processor (``kernels_on_a_processor``). What a card
    with those kernels does with what jobs remember, without a card."""
    import kernels_on_a_processor

    return said.pop("card", card.Card)("cpu", **{"kept": card.computed_again, **said}, own=kernels_on_a_processor.here(torch))


def with_its_own_kernels(**said):
    """A card's core whose passes read what jobs remember where it lies, by the card's own kernels: on a card where
    this machine has one; else as ``where_memory_lies`` has it, their text run on this processor."""
    return card.Card("cuda", **said) if torch.cuda.is_available() else where_memory_lies(**said)


CORES = {"processor": lambda: Processor((2, 3), laid=None),  # every model loaded from its numbers
         "processor, model mapped": lambda: Processor((2, 3)),  # from the file laid out beside them (``files`` writes one for each)
         "card, step by step": lambda: card.Card("cpu", kept=None),
         "card, passes kept": lambda: card.Card("cpu", kept=card.computed_again),
         "card, weights as bytes": lambda: card.Card("cpu", kept=card.computed_again, weights="bytes")}
if not torch.cuda.is_available():  # (where there is a card, its own kernels run on it below: the same path, many times faster than their text on a processor)
    CORES["card, memory where it lies"] = where_memory_lies
    CORES["card, memory where it lies, step by step"] = lambda: where_memory_lies(kept=None)
if torch.cuda.is_available():
    CORES["card, recorded"] = lambda: card.Card("cuda")  # with its runs of small steps made one kernel each, on weights kept as bytes
    CORES["card, recorded, weights both ways"] = lambda: card.Card("cuda", weights="both")
    CORES["card, recorded, separate steps"] = lambda: card.Card("cuda", fused=False)
    CORES["card, recorded, no product of bytes"] = lambda: card.Card("cuda", products=None)  # sums of several positions in floating point
    CORES["card, recorded, no kernel of its own"] = lambda: card.Card("cuda", own=None)  # one position's sums by the kernels of single steps


WHOLE = Part.whole()
FRONT, BACK = Part(0, 1, reads_tokens=True, gives_scores=False), Part(1, None, reads_tokens=False, gives_scores=True)


@pytest.fixture(scope="module")
def files(exported, exported_mixture, tmp_path_factory):  # noqa: F811
    """Each format saved as a file, under the name of a model."""
    directory = tmp_path_factory.mktemp("whole")
    for name in NAMES:
        np.savez(directory / (name.replace(" ", "_").replace(",", "") + ".npz"), **exported[name])
    for name in MIXTURES:
        np.savez(directory / (name.replace(" ", "_").replace(",", "") + ".npz"), **exported_mixture[name])
    np.savez(directory / (RETIRED.replace(" ", "_") + ".npz"), **{key: value for key, value in exported[SHORT_RUNS].items() if key != "values.run"})
    core = Processor((1, 1))
    for name in NAMES:  # and laid out beside it, for a processor's core that maps such files
        image.lay(core, directory / (name.replace(" ", "_").replace(",", "") + ".npz"))
    core.close()
    return directory


def locate_in(directory):
    return lambda weights: directory / (weights.replace(" ", "_").replace(",", "") + ".npz")


# (the mixtures of experts on the processor's core and on one of the card's: every core is set beside them as the other device, below)
@pytest.fixture(params=[(core, name) for core in CORES for name in NAMES] + [(core, name) for core in ("processor", "card, passes kept") for name in MIXTURES],
                ids=lambda param: " / ".join(param))
def held(request, files, exported, exported_mixture):  # noqa: F811
    core, name = request.param
    engine = WholeEngine(locate_in(files), CORES[core](), room=128)
    yield engine, name, integer_spec.Reference(exported_mixture[name] if name in MIXTURES else exported[name])
    engine.close()


def scores(out):
    return np.frombuffer(out.scores.data, dtype=np.float32).reshape(out.scores.shape)


def wanted(reference, tokens, at):
    with torch.no_grad():
        return reference.forward(tokens, at=at).numpy().astype(np.float32) / 4096.0


def test_a_whole_model_reads_and_writes_what_the_reference_does(held):
    engine, name, reference = held
    ref = ChunkRef(name)
    engine.load(ref)
    out = engine.run(ref, "a", tokens=SHORT, last=len(SHORT), with_scores=True)
    want = wanted(reference, SHORT, list(range(len(SHORT))))
    assert np.array_equal(scores(out), want) and list(out.tokens) == [int(row.argmax()) for row in want] and out.read == len(SHORT)
    text, feed = list(SHORT), [out.tokens[-1]]
    for _ in range(6):  # one at a time after it
        text += feed
        out = engine.run(ref, "a", tokens=feed, with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, text, [len(text) - 1])) and out.read == len(text)
        feed = [out.tokens[0]]
    assert engine.tokens_read(ref, "a") == len(text) and engine.tokens_read(ref, "nobody") == 0


def test_cutting_between_layers_changes_nothing_at_all(held):
    engine, name, reference = held
    whole, front, back = ChunkRef(name, WHOLE), ChunkRef(name, FRONT), ChunkRef(name, BACK)
    for ref in (whole, front, back):
        engine.load(ref)
    feed = list(LONG[:30])
    for _ in range(5):
        one = engine.run(whole, "whole", tokens=feed, with_scores=True)
        hidden = engine.run(front, "cut", tokens=feed).hidden
        two = engine.run(back, "cut", hidden=hidden, with_scores=True)
        assert hidden.dtype == "int32" and hidden.shape == (1, len(feed), WIDTH)
        assert np.array_equal(scores(one), scores(two)) and one.tokens == two.tokens and one.read == two.read
        feed = list(one.tokens)


def test_the_ends_of_a_model_can_be_parts_of_their_own(held):
    """The table alone, the layers alone, the scores alone: as a device is asked for them when it is measured."""
    engine, name, reference = held
    table, layers, last = (ChunkRef(name, part) for part in (Part(0, 0, reads_tokens=True, gives_scores=False),
                                                             Part(0, None, reads_tokens=False, gives_scores=False),
                                                             Part(LAYERS, None, reads_tokens=False, gives_scores=True)))
    for ref in (table, layers, last):
        engine.load(ref)
    text, feed = [], list(LONG[:70])
    for _ in range(3):
        text += feed
        hidden = engine.run(layers, "cut", hidden=engine.run(table, "cut", tokens=feed).hidden).hidden
        out = engine.run(last, "cut", hidden=hidden, last=min(len(feed), 2), with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, text, list(range(len(text) - min(len(feed), 2), len(text)))))
        feed = [out.tokens[-1]]
    assert engine.job_bytes(table, "cut") < engine.job_bytes(layers, "cut") > engine.job_bytes(last, "cut")


def test_jobs_do_not_touch_each_other_and_taking_tokens_back_leaves_no_trace(held):
    engine, name, reference = held
    ref = ChunkRef(name)
    engine.load(ref)
    alone = engine.run(ref, "alone", tokens=LONG[:20], with_scores=True)
    engine.run(ref, "b", tokens=LONG[40:55])
    one = engine.run(ref, "a", tokens=LONG[:12])
    engine.run(ref, "b", tokens=LONG[55:60])
    engine.run(ref, "a", tokens=LONG[60:70])  # read on, the wrong way
    engine.rewind(ref, "a", 4)
    back = engine.run(ref, "a", tokens=LONG[12:20], rewind=6, with_scores=True)  # the rest of the ten taken back with the pass
    assert np.array_equal(scores(back), scores(alone)) and back.read == alone.read == 20 and one.read == 12
    with pytest.raises(EngineError):
        engine.rewind(ref, "a", 21)
    assert engine.tokens_read(ref, "a") == 20


@pytest.mark.parametrize("other", list(CORES))
def test_a_job_handed_over_goes_on_exactly_where_it_stood(held, files, other):
    engine, name, reference = held
    there = WholeEngine(locate_in(files), CORES[other](), room=128)  # as another device would be, whatever computes there
    try:
        ref = ChunkRef(name)
        engine.load(ref)
        there.load(ref)
        first = engine.run(ref, "here", tokens=SHORT).tokens
        state = engine.export_state(ref, "here")
        kv = int(exported_kv(engine, ref))
        assert state.tokens_read == len(SHORT) and state.nbytes == len(SHORT) * LAYERS * 2 * kv * 2
        there.import_state(ref, "moved", state)
        feed = list(first)
        for _ in range(5):
            mine, theirs = engine.run(ref, "here", tokens=feed, with_scores=True), there.run(ref, "moved", tokens=feed, with_scores=True)
            assert np.array_equal(scores(mine), scores(theirs)) and mine.read == theirs.read
            feed = list(mine.tokens)
        stranger = ChunkRef(SHORT_RUNS if name != SHORT_RUNS else AS_USED)
        there.load(stranger)
        with pytest.raises(EngineError):
            there.import_state(stranger, "stranger", state)  # another model's
        short = type(state)(state.tokens_read, {0: state.layers[0]}, state.weights, state.quantization, state.compute_dtype, state.version)
        with pytest.raises(EngineError):
            there.import_state(ref, "half", short)
        with pytest.raises(EngineError):
            engine.export_state(ref, "nobody")
    finally:
        there.close()


@pytest.mark.parametrize("other", list(CORES))
def test_a_model_cut_between_two_devices_gives_what_one_gives(held, files, other):
    engine, name, reference = held
    there = WholeEngine(locate_in(files), CORES[other](), room=128)
    try:
        whole, front, back = ChunkRef(name, WHOLE), ChunkRef(name, FRONT), ChunkRef(name, BACK)
        engine.load(whole)
        engine.load(front)
        there.load(back)
        assert engine.numerics(front) == there.numerics(back)
        feed = list(LONG[:70])  # more than a kept pass is filled out to, and not a whole number of them
        for _ in range(4):
            one = engine.run(whole, "whole", tokens=feed, last=min(len(feed), 3), with_scores=True)
            two = there.run(back, "cut", hidden=engine.run(front, "cut", tokens=feed).hidden, last=min(len(feed), 3), with_scores=True)
            assert np.array_equal(scores(one), scores(two)) and one.tokens == two.tokens and one.read == two.read
            feed = [one.tokens[-1]]
    finally:
        there.close()


class Unwilling:
    """A core whose model cannot hold one of its pieces (no room on the card, or it will not serve it), while told so."""

    def __init__(self, core, piece):
        self.core, self.piece, self.fails = core, piece, True

    def open(self, arrays, beside=None):
        model, hold = self.core.open(arrays, beside=beside), None
        hold = model.hold

        def unwilling(piece):
            if self.fails and piece == self.piece:
                raise RuntimeError("no")
            hold(piece)

        model.hold = unwilling
        return model

    def close(self):
        self.core.close()


@pytest.mark.parametrize("core", list(CORES))
def test_loading_says_how_far_it_has_come(files, core):
    """Whoever loads a chunk can be told, piece by piece, how many of its bytes are in memory out of how many: it
    rises to the whole, and a chunk whose pieces another already holds says so at once."""
    name = AS_USED
    engine = WholeEngine(locate_in(files), CORES[core](), room=128)
    try:
        whole, front = ChunkRef(name, WHOLE), ChunkRef(name, FRONT)
        said = []
        engine.load(front, progress=lambda held, in_all: said.append((held, in_all)))
        assert said and said[-1][0] == said[-1][1] > 0 and len({in_all for _, in_all in said}) == 1
        assert [held for held, _ in said] == sorted(held for held, _ in said) and said[0][0] > 0
        again = []
        added = engine.load(whole, progress=lambda held, in_all: again.append((held, in_all)))
        assert again[-1][0] == again[-1][1] and again[-1][1] > said[-1][1] and len(again) > len(said)
        assert added == again[-1][1] - said[-1][1]  # what the second chunk added is what the first did not hold
        engine.unload(whole)
        assert engine.load(whole) == added  # and no one has to listen
    finally:
        engine.close()


@pytest.mark.parametrize("piece", [0, 1, "scores"])
def test_a_chunk_that_cannot_be_loaded_leaves_nothing_behind(files, exported, piece):  # noqa: F811
    name = AS_USED
    core = Unwilling(card.Card("cpu"), piece)
    engine = WholeEngine(locate_in(files), core, room=128)
    try:
        whole, front = ChunkRef(name, WHOLE), ChunkRef(name, FRONT)
        with pytest.raises(EngineError, match="could not be loaded"):
            engine.load(whole)
        assert engine.used_bytes() == 0 and not engine._models
        with pytest.raises(EngineError):
            engine.run(whole, "a", tokens=SHORT)  # it is not loaded
        if piece != 0:
            alone = engine.load(front)  # a chunk that does not need the piece is served, and stays when the other fails again
            with pytest.raises(EngineError, match="could not be loaded"):
                engine.load(whole)
            assert engine.used_bytes() == alone and engine.run(front, "a", tokens=SHORT).read == len(SHORT)
            assert set(next(iter(engine._models.values())).whole.kept) == {"table", 0}  # what the other had begun to hold was let go
            engine.unload(front)
        core.fails = False
        engine.load(whole)
        reference = integer_spec.Reference(exported[name])
        assert list(engine.run(whole, "a", tokens=SHORT).tokens) == [int(wanted(reference, SHORT, [len(SHORT) - 1])[0].argmax())]
    finally:
        engine.close()


def test_what_an_engine_holds_is_summed_from_what_was_open_at_one_moment_while_another_thread_opens_a_model(files):
    """A device says what its engine holds from the thread of whoever asks, while another loads a chunk or opens
    a model to say its size. The sum is over the models open, and the pieces of each in use, as they stood at
    one moment: one opened, or a piece taken into use, while the sum is made does not fail it."""
    from fjotur.engines.whole import engine as whole_engine

    ref = ChunkRef(AS_USED)
    engine = WholeEngine(locate_in(files), CORES["processor"](), room=128, guesses=None)
    try:
        engine.load(ref)
        (key, source), = engine._models.items()
        want, held, once = engine.used_bytes(), source.whole.held, []

        def held_as_another_thread_opens_and_loads(piece):  # (what another thread does between two steps of the sum)
            if not once:
                once.append(piece)
                engine._models[("another", *key[1:])] = whole_engine._Model(source.path, source.whole, source.arrays)
                source.users["a piece taken into use meanwhile"] = 1
            return held(piece)

        source.whole.held = held_as_another_thread_opens_and_loads
        assert engine.used_bytes() == want and once
        del source.whole.held, engine._models[("another", *key[1:])], source.users["a piece taken into use meanwhile"]
    finally:
        engine.close()


def test_a_weight_no_export_writes_is_refused_by_the_processor(exported, tmp_path):  # noqa: F811
    """Weights are within 127 either way, and some of the processor's instructions count on it: a file with a -128
    is not computed from at all, rather than differently on different processors."""
    arrays = dict(exported[AS_USED])
    arrays["1.gate.w"] = arrays["1.gate.w"].copy()
    arrays["1.gate.w"][3, 5] = -128
    np.savez(tmp_path / "odd.npz", **arrays)
    engine = WholeEngine(lambda weights: tmp_path / "odd.npz", Processor((1, 2)), room=128)
    try:
        with pytest.raises(EngineError, match="-128"):
            engine.load(ChunkRef("odd"))
        assert engine.used_bytes() == 0
        engine.load(ChunkRef("odd", FRONT))  # the layer before it is as any other
    finally:
        engine.close()


@pytest.mark.parametrize("core", list(CORES))
def test_the_scores_are_taken_against_a_table_of_their_own(core, tmp_path):
    """A model with its own table for the scores and values that are not mixed: the scores' weights are not the token
    table's, and are counted as memory of their own."""
    random_weights(tmp_path, own_scores=True)
    torch.manual_seed(0)
    arrays = integer_spec.whole_numbers(integer_model.Model(tmp_path), [tokens(40, seed) for seed in range(10, 16)], run=16)[0]
    np.savez(tmp_path / "own.npz", **arrays)
    reference = integer_spec.Reference(arrays)
    engine = WholeEngine(lambda weights: tmp_path / "own.npz", CORES[core](), room=128)
    try:
        ref = ChunkRef("own")
        worked_out = engine.bytes_together([ref])
        assert engine.load(ref) == worked_out == engine.used_bytes()
        out = engine.run(ref, "a", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, SHORT, list(range(len(SHORT)))))
    finally:
        engine.close()


@pytest.mark.parametrize("kept", [None, card.computed_again], ids=["step by step", "passes kept"])
@pytest.mark.parametrize("name", NAMES)
def test_jobs_sharing_a_pass_get_what_each_gets_alone(exported, kept, name, monkeypatch):  # noqa: F811
    """One position of each of several jobs in one pass: every job's token and every one of its scores are what
    its own pass gives, whatever it shares the pass with, however many do, and after jobs come and go."""
    monkeypatch.setattr(card, "LOOKS_OVER", (32, 64))
    arrays = exported[name]

    def opened(together=1 << 30):
        model = card.Card("cpu", kept=kept, together=together).open(arrays)
        for piece in ["table", "scores", *range(model.layers)]:
            model.hold(piece)
        return model

    prompts = [LONG[start:start + length] for start, length in ((0, 3), (5, 30), (40, 12), (9, 1), (60, 25), (20, 7))]
    alone = opened()
    apart = [alone.job(128) for _ in prompts]
    shared_by = opened()
    sharing = [shared_by.job(128) for _ in prompts]
    grown = shared_by.job(128)
    grown.hold(128)
    few = opened(together=3 * grown.nbytes)  # room for three jobs side by side: the others take turns
    crowded = [few.job(128) for _ in prompts]
    for job in crowded:
        job.hold(128)  # of their full size from the start: places are of one size of memory
    feeds = []
    for model, jobs in ((alone, apart), (shared_by, sharing), (few, crowded)):
        feeds.append([model.part(job, tokens=list(prompt))[0] for job, prompt in zip(jobs, prompts)])
    assert feeds[0] == feeds[1] == feeds[2]
    feed = feeds[0]
    for round_ in range(40):  # every job written on past where a pass has to look over more places
        want = [alone.part(job, tokens=[token], scores=True) for job, token in zip(apart, feed)]
        who = [at for at in range(len(prompts)) if (round_ + at) % 5]  # who shares this pass changes from one to the next
        chosen, rows = shared_by.together([sharing[at] for at in who], [feed[at] for at in who], scores=True)
        for at in set(range(len(prompts))) - set(who):  # the rest each alone, on the same model
            assert shared_by.part(sharing[at], tokens=[feed[at]], scores=True)[1].tolist() == want[at][1].tolist()
        assert chosen == [want[at][0][0] for at in who] and all(np.array_equal(row, want[at][1][0]) for row, at in zip(rows, who))
        for group in (range(0, 3), range(3, 6)):  # three at a time where only three fit: each group puts the other out
            assert few.together([crowded[at] for at in group], [feed[at] for at in group]) == [want[at][0][0] for at in group]
        feed = [given[0][0] for given in want]
    for at in (1, 4):  # and what a job remembers after sharing is what it remembers alone
        for layer in (0, alone.layers - 1):
            for one, other, third in zip(apart[at].layer(layer), sharing[at].layer(layer), crowded[at].layer(layer)):
                assert np.array_equal(one, other) and np.array_equal(one, third)
    with pytest.raises(ValueError):
        shared_by.together([sharing[0]], [1])
    with pytest.raises(ValueError):
        shared_by.together([sharing[0], sharing[0]], [1, 2])
    with pytest.raises(MemoryError):
        few.together(crowded[:4], [1, 2, 3, 4])  # four do not fit side by side
    assert [job.read for job in crowded] == [job.read for job in apart]  # and nothing was read by what was refused


def laid_out_on(core, arrays, way_name):
    """A model on this processor's core, its products going the way named whenever that way takes them (the
    core's own sums if none)."""
    from fjotur.engines.whole import forward

    ways = {way.name: (way, handle) for way, handle in forward.ways_here(core.lib, forward.run_of(arrays))}
    way, handle = ways[way_name] if way_name else (None, None)
    whole = forward.Whole(arrays, core.lib, core.threads, room=1, way=way, handle=handle, from_=1 if way else None, pool=core.pool)
    whole.model.least = 0  # these models are small: every step is handed out to the threads there are, or they are never used
    return whole


@pytest.mark.parametrize("threads", [(1, 1), (2, 3)], ids=["one thread", "several threads"])
@pytest.mark.parametrize("name", NAMES)
def test_jobs_sharing_a_processors_pass_get_what_each_gets_alone(exported, name, threads):  # noqa: F811
    """The same of the processor's core, every way it has of summing here: a job's token, every one of its
    scores and what it remembers are what its own pass gives, whoever shares the pass, however many do (every
    count from two to the most a pass takes), however far each has read, and with memories of different sizes.
    A pass that cannot be for one of them is for none."""
    arrays = exported[name]
    core = Processor(threads)
    try:
        from fjotur.engines.whole import forward

        ways = [None] + [found.name for found, _ in forward.ways_here(core.lib, forward.run_of(arrays))]
        assert forward.TOGETHER == 16
        prompts = [LONG[(7 * at) % 40:(7 * at) % 40 + length] for at, length in enumerate((3, 30, 12, 1, 25, 7, 50, 2, 18, 41, 5, 9, 33, 1, 14, 22, 6))]
        for way in dict.fromkeys(ways):
            def opened():
                model = laid_out_on(core, arrays, way)
                return model, [model.job(96 + 8 * at) for at in range(len(prompts))]

            (alone, apart), (shared_by, sharing) = opened(), opened()
            feed = [alone.part(job, tokens=list(prompt))[0] for job, prompt in zip(apart, prompts)]
            assert feed == [shared_by.part(job, tokens=list(prompt))[0] for job, prompt in zip(sharing, prompts)]
            for round_ in range(30):
                want = [alone.part(job, tokens=[token], scores=True) for job, token in zip(apart, feed)]
                count = 2 + round_ % 15  # 2 jobs, 3, ... 16, and round again
                who = sorted((5 * round_ + 3 * at) % len(prompts) for at in range(count))  # who shares this pass changes from one to the next
                assert len(set(who)) == count
                chosen, rows = shared_by.together([sharing[at] for at in who], [feed[at] for at in who], scores=True)
                assert chosen == [want[at][0][0] for at in who], (way, round_)
                assert all(np.array_equal(row, want[at][1][0]) for row, at in zip(rows, who)), (way, round_)
                for at in set(range(len(prompts))) - set(who):  # the rest each alone, on the same model
                    assert shared_by.part(sharing[at], tokens=[feed[at]], scores=True)[1].tolist() == want[at][1].tolist()
                feed = [given[0][0] for given in want]
            for one, other in zip(apart, sharing):  # what each remembers after sharing is what it remembers alone
                assert one.read == other.read
                for layer in range(alone.layers):
                    assert all(np.array_equal(mine, theirs) for mine, theirs in zip(one.layer(layer), other.layer(layer)))
            # what cannot be: nothing is read by anyone, and nothing a job remembers is touched
            full = shared_by.job(4)
            shared_by.part(full, tokens=list(LONG[:4]))
            before = [(job.read, job.keys.copy(), job.values.copy()) for job in sharing]
            for jobs, given in (([sharing[0]], [1]), ([sharing[0], sharing[0]], [1, 2]), ([sharing[0], sharing[1], full], [1, 2, 3]), (sharing, [1] * 17),
                                ([sharing[0], sharing[1]], [1, VOCAB]), ([sharing[0], sharing[1]], [-1, 2]), ([sharing[0], sharing[1]], [1]),
                                ([sharing[0], shared_by.job(64, 0, 1, gives_scores=False)], [1, 2])):
                with pytest.raises(ValueError):
                    shared_by.together(jobs, given)
            for job, (read, keys, values) in zip(sharing, before):
                assert job.read == read and np.array_equal(job.keys, keys) and np.array_equal(job.values, values)
            assert full.read == 4
            # the C side's own entry (what a device without Python calls) refuses a job that is there twice
            import ctypes

            twice, given, best = (ctypes.c_void_p * 2)(*[ctypes.addressof(sharing[0].state)] * 2), np.array([1, 2], dtype=np.int64), np.zeros(2, dtype=np.int64)
            assert core.lib.step_together(ctypes.byref(shared_by.model), twice, given.ctypes.data, 2, None, best.ctypes.data) == -1
            assert sharing[0].read == before[0][0]
    finally:
        core.close()


def test_jobs_writing_at_once_share_passes_and_write_what_each_writes_alone(held):
    """Jobs asked to write at the same time, sharing: each writes exactly what it writes alone, one stops at its
    stop token while the others go on, and a job that is forgotten meanwhile fails by itself."""
    import threading

    engine, name, reference = held
    ref = ChunkRef(name)
    engine.load(ref)
    prompts = [LONG[start:start + length] for start, length in ((0, 3), (5, 30), (40, 12), (9, 1), (60, 25))]
    alone = [list(engine.generate(ref, f"alone {at}", prompt, 14)) for at, prompt in enumerate(prompts)]
    stops = {2: {alone[2][5]}}  # the third job stops early
    written, failed, together = {}, {}, threading.Barrier(len(prompts) + 1)
    # That they are answered together is not left to how soon each thread gets to run (on a busy machine one job
    # writes all it has before the next has asked once): the first pass waits for all of them, as every pass after
    # it waits for the jobs of the one before, and for as long as a thread that is held up takes to ask.
    writing = [f"shared {at}" for at in range(len(prompts))] + ["one more"]
    for job in writing:
        engine._gathering.open(ref, job)
    engine._gathering._expected[ref], engine._gathering._quiet = set(writing), 30

    def write(at, job, prompt):
        try:
            taken = []
            for token in engine.generate(ref, job, prompt, 14, stop=stops.get(at, ()), shared=True):
                taken.append(token)
                if len(taken) == 1:
                    together.wait(10)  # every prompt has been read: from here they ask side by side
            written[at] = taken
        except EngineError as error:
            failed[at] = error

    threads = [threading.Thread(target=write, args=(at, f"shared {at}", prompt)) for at, prompt in enumerate(prompts)]
    threads.append(threading.Thread(target=write, args=(5, "one more", LONG[70:80])))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    for at, want in enumerate(alone):
        assert written[at] == (want[:want.index(alone[2][5]) + 1] if at == 2 else want), at
    assert sum(count for size, count in engine.pass_sizes.items() if size >= 3) >= 5  # they asked together
    one_pass = sum(count for size, count in engine.together_sizes.items() if size >= 3)
    assert one_pass >= 5 and engine.apart == 0  # and were computed together, in one pass
    engine.pass_sizes.clear()
    stuck = engine.generate(ref, "gone", LONG[:6], 5, shared=True)
    next(stuck)
    engine.drop(ref, "gone")
    with pytest.raises(EngineError, match="nothing remembered"):
        next(stuck)
    full = engine.generate(ref, "full", LONG[:127], 5, shared=True)
    assert len([next(full), next(full)]) == 2  # the 128th place is the last there is room for
    with pytest.raises(EngineError, match="no room"):
        next(full)


def test_where_the_card_makers_product_of_bytes_cannot_be_called_the_card_goes_without():
    """It needs the card maker's library: where there is none, nothing is offered (and nothing fails)."""
    if torch.cuda.is_available():
        pytest.skip("this machine has a card")
    products, why = makers.Nvidia(torch).byte_products("cuda")
    assert products is None and "not among the files" in why
    with pytest.warns(UserWarning, match="product of bytes cannot be called"):  # and it is said, where it was looked for
        core = card.Card("cpu", kept=card.computed_again, fused=True)
        assert core.products is ...
        with pytest.raises(Exception):  # (the kernels themselves are a card's: nothing is opened here)
            core.open({})
    assert core.products is None


class TakesSome:
    """A product of bytes that takes only every other product asked of it (the card maker's own gives those), or none."""

    def __init__(self, real) -> None:
        self.real, self.given, self.left = real, 0, 0

    def of(self, weights, values):
        if self.real is not None and (self.given + self.left) % 2 == 0:
            self.given += 1
            return self.real.of(weights, values)
        self.left += 1
        return None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the card's own kernels are made on a card")
@pytest.mark.parametrize("takes", ["nothing", "every other one"])
def test_a_product_of_bytes_the_library_does_not_take_is_summed_the_other_way(files, exported, takes):  # noqa: F811
    """What the card maker's product does not take goes in floating point, product by product, and comes out the same."""
    name = UNEVEN
    reference = integer_spec.Reference(exported[name])
    real = makers.for_device("cuda", torch, untried=True).byte_products("cuda")[0]
    assert real is not None
    products = TakesSome(None if takes == "nothing" else real)
    engine = WholeEngine(locate_in(files), card.Card("cuda", products=products), room=128)
    try:
        whole = ChunkRef(name, WHOLE)
        engine.load(whole)
        read = 0
        for more in (1, 3, 5, 6, 17, 64, 2, 9):  # one position goes by a kernel; more are asked of the product
            out = engine.run(whole, "a", tokens=LONG[read:read + more], with_scores=True)
            read += more
            assert np.array_equal(scores(out), wanted(reference, LONG[:read], [read - 1]))
        assert products.left > 0 and (takes == "nothing" or products.given > 0)
    finally:
        engine.close()


def alike(one, other) -> bool:
    """Whether two pieces a card holds are the same tensors by name: type, shape and every number."""
    if isinstance(one, dict):
        return isinstance(other, dict) and one.keys() == other.keys() and all(alike(one[key], other[key]) for key in one)
    if isinstance(one, torch.Tensor):
        return isinstance(other, torch.Tensor) and one.dtype == other.dtype and one.is_contiguous() and other.is_contiguous() and torch.equal(one, other)
    return one == other


class CardWithJustTheRoom(card.Card):
    """A card that says it has free exactly what it is told: for a piece that fits and no more."""

    says = None

    def free(self, settled: bool = False):
        return self.says


@pytest.mark.parametrize("weights", card.WEIGHTS)
@pytest.mark.parametrize("name", NAMES)
def test_a_cards_weights_are_the_same_however_they_come_to_it(files, exported, name, weights):  # noqa: F811
    """A model's weights go to a card as they lie in its file, mapped, and are laid out there; where the file's
    arrays cannot be had so (numbers handed over by name; a core told to read through the file) they are read
    first; and where the card has room for a piece but not for a product's weights twice, each run is sent by
    itself. Whichever way, a piece is the same tensors, and they are the weights run by run, each row filled
    out with nothing: as bytes runs x rows x columns, as floating point runs x columns x rows."""
    path = locate_in(files)(name)
    pieces = ["table", "scores", *range(LAYERS)]
    cores = {"mapped": card.Card("cpu", kept=None, weights=weights), "read through": card.Card("cpu", kept=None, weights=weights, stored=None),
             "handed over": card.Card("cpu", kept=None, weights=weights), "a run at a time": CardWithJustTheRoom("cpu", kept=None, weights=weights)}
    held, sent = {}, {}
    with np.load(path) as opened:
        for way, core in cores.items():
            model = core.open(exported[name], beside=None) if way == "handed over" else core.open(opened, beside=path)
            assert (model.stored is not None) == (way in ("mapped", "a run at a time")), way
            there, sent[way] = model._there, 0

            def counted(numbers, there=there, way=way):
                sent[way] += 1
                return there(numbers)

            model._there = counted
            for piece in pieces:
                if way == "a run at a time":
                    core.says = model.room_for(piece) + card.LEFT_FREE
                model.hold(piece)
                assert model.held(piece) == model.room_for(piece), (way, piece)
            held[way] = model.kept
            if model.stored is not None:
                assert model.stored.get("0.q.w") is not None and np.array_equal(opened["embed.f"], exported[name]["embed.f"])  # (and the file is still read through as it was)
    for way in cores:
        assert alike(held["mapped"], held[way]), way
    w, made = exported[name]["0.gate.w"], held["mapped"][0]["gate"]
    rows, columns = w.shape
    run = made["run"]
    runs = -(-columns // run)
    if runs > 1:
        assert sent["a run at a time"] > sent["mapped"]  # (with one run there is one thing to send either way)
    filled = np.zeros((rows, runs * (run + -run % card.PIECE)), dtype=np.int8).reshape(rows, runs, -1)
    for r in range(runs):
        part = w[:, r * run:(r + 1) * run]
        filled[:, r, :part.shape[1]] = part
    if weights != "floats":
        assert np.array_equal(made["bytes"].numpy(), filled.transpose(1, 0, 2))
    if weights != "bytes":
        assert np.array_equal(made["w"].numpy(), filled[:, :, :run].transpose(1, 2, 0).astype(np.float32))


def test_the_lines_a_device_is_held_to_are_said_from_a_models_file_and_kept(files, tmp_path, monkeypatch, capsys):  # noqa: F811
    """``experiments/device_hashes.py`` run as it is run: what the file holds and every other line, kept the first
    time; the model cut in two the second time, every line it shares the same."""
    import json
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "experiments"))
    import device_hashes

    texts, kept = tmp_path / "texts.json", tmp_path / "kept.json"
    texts.write_text(json.dumps({"short": [int(token) for token in LONG[:9]], "long": [int(token) for token in LONG[:40]]}), encoding="utf-8")
    said = ["device_hashes.py", str(locate_in(files)(AS_USED)), "--texts", str(texts), "--long", "long", "--write", "4", "--pieces", "16", "--threads", "1,2", "--kept", str(kept)]
    monkeypatch.setattr(sys, "argv", said)
    device_hashes.main()
    first = json.loads(kept.read_text(encoding="utf-8"))
    assert len(first["the file holds"]) == 16 and "what the layers remember of it" in first
    monkeypatch.setattr(sys, "argv", [*said, "--no-file-line", "--cuts", "1"])
    device_hashes.main()
    assert f"{len(first) - 1} lines the same" in capsys.readouterr().out and json.loads(kept.read_text(encoding="utf-8")) == first


def test_a_file_in_which_an_array_comes_twice_is_not_said_to_hold_anything(exported, tmp_path):  # noqa: F811
    """Asked what a model's numbers hold, the engine has a core open the file first: one in which an array comes
    twice is refused there, in the engine's own words for a model it cannot use, and nothing of it is read where
    it lies."""
    import io
    import warnings
    import zipfile

    def member(array):
        held = io.BytesIO()
        np.save(held, array)
        return held.getvalue()

    name = AS_USED
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # (the library that writes the file says a name comes twice)
        with zipfile.ZipFile(locate_in(tmp_path)(name), "w") as file:
            for key, value in exported[name].items():
                file.writestr(key + ".npy", member(value))
            file.writestr("0.q.w.npy", member(exported[name]["0.q.w"]))
    engine = WholeEngine(locate_in(tmp_path), card.Card("cpu"), room=128)
    try:
        with pytest.raises(EngineError, match=f"{name}: 0.q.w.npy: .* this one comes twice: the file is not a model's"):
            engine.numerics(ChunkRef(name, WHOLE))
    finally:
        engine.close()


def test_a_file_of_numbers_gives_its_arrays_where_they_lie(files, exported, tmp_path):  # noqa: F811
    """Every array of a model's file is given mapped, the numbers the file read through gives, and whoever reads
    through the file meanwhile reads on as before; one written to changes nothing in the file. Once the file is
    another, none is given from the places read in the old one. A file whose arrays are compressed gives none so
    (a card computes from it all the same, reading through it), and what is no such file gives nothing to ask."""
    import shutil

    from fjotur.engines.whole import stored

    path = tmp_path / "model.npz"
    shutil.copy(locate_in(files)(AS_USED), path)
    with np.load(path) as opened:
        first = opened[opened.files[0]]
        lying = stored.where_they_lie(path)
        assert set(lying.at) == set(opened.files) and lying.get("no such array") is None
        for name in opened.files:
            mapped, read = lying.get(name), opened[name]
            assert mapped.dtype == read.dtype and mapped.shape == read.shape and np.array_equal(mapped, read), name
        assert np.array_equal(opened[opened.files[0]], first)
        mapped = lying.get("0.q.w")
        mapped[0, 0] += 1
        del mapped
        assert np.array_equal(lying.get("0.q.w"), opened["0.q.w"])
        # all of them in one mapping of the file, which nothing writes through: for whoever takes thousands
        together = lying.together()
        for name in opened.files:
            mapped, read = together.get(name), opened[name]
            assert mapped.dtype == read.dtype and mapped.shape == read.shape and np.array_equal(mapped, read) and not mapped.flags.writeable, name
        weights = together.get("0.q.w", np.int8)
        assert np.array_equal(weights, opened["0.q.w"]) and together.get("0.q.w", np.int16) is None and together.get("no such array") is None
        with pytest.raises(ValueError):
            weights[0, 0] = 1
        wide = next(name for name in opened.files if opened[name].dtype.itemsize > 1 and opened[name].size)
        start = lying.at[wide][0]
        assert (together.get(wide, opened[wide].dtype) is None) == bool(start % opened[wide].dtype.itemsize)  # (only where such a number may start)
        # ... and what the file holds is said the same read there as read into memory
        from fjotur.engines.whole import holds

        with lying.read_through() as through:
            assert all(b"".join(bytes(piece) for piece in through.pieces(name)) == np.ascontiguousarray(opened[name]).tobytes() for name in opened.files)
            assert through.pieces("no such array") is None
            assert holds.of(opened, through) == holds.of(opened) == holds.of(exported[AS_USED])
        with lying.read_through() as through:  # ... in pieces smaller than an array, too
            through.piece = bytearray(5)
            assert holds.of(opened, through) == holds.of(opened)
        del weights, mapped, together
    np.savez(path, **{**exported[AS_USED], "one more": np.zeros(3)})
    assert lying.get("0.q.w") is None and lying.together() is None and lying.read_through() is None
    assert stored.where_they_lie(tmp_path / "not there.npz") is None
    (tmp_path / "not one.npz").write_bytes(b"something else")
    assert stored.where_they_lie(tmp_path / "not one.npz") is None
    np.savez_compressed(tmp_path / "pressed.npz", **exported[AS_USED])
    assert not stored.where_they_lie(tmp_path / "pressed.npz").at
    with np.load(tmp_path / "pressed.npz") as pressed, np.load(locate_in(files)(AS_USED)) as plain:
        held = []
        for arrays, beside in ((pressed, tmp_path / "pressed.npz"), (plain, locate_in(files)(AS_USED))):
            model = card.Card("cpu", kept=None).open(arrays, beside=beside)
            model.hold(0)
            held.append(model.kept)
        assert alike(*held)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="what a card's memory goes back to is seen on a card")
def test_a_model_let_go_leaves_the_card_its_memory(files):
    """A unit that lets its model go while idle is there to free the card: once the last piece is let go, PyTorch
    keeps nothing of the card to use again (what it holds is what is still in use: the core's own few tables,
    which stay till it is closed), and letting go a second time leaves no more than the first (and the model
    comes again as it was)."""
    name = AS_USED
    engine = WholeEngine(locate_in(files), card.Card("cuda"), room=128)
    try:
        whole = ChunkRef(name, WHOLE)
        left = []
        for _ in range(2):
            gc.collect()
            torch.cuda.empty_cache()
            before = torch.cuda.memory_reserved()  # (whatever else in this process holds of the card: not this model's)
            engine.load(whole)
            first = engine.run(whole, "a", tokens=SHORT, with_scores=True)
            assert engine.used_bytes() > 0
            engine.drop(whole, "a")
            engine.unload(whole)
            assert engine.used_bytes() == 0
            assert torch.cuda.memory_reserved() - torch.cuda.memory_allocated() <= 32 << 20  # nothing kept to use again
            left.append(torch.cuda.memory_reserved() - before)
        assert left[0] <= 64 << 20 and left[1] <= 2 << 20, left
        engine.load(whole)
        assert np.array_equal(scores(engine.run(whole, "a", tokens=SHORT, with_scores=True)), scores(first))
    finally:
        engine.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the card maker's library is where a card is")
@pytest.mark.parametrize("name", NAMES)
def test_the_card_makers_product_takes_every_product_of_these_models(files, exported, name):  # noqa: F811
    """Their scores are 301 rows, which the library does not take as they are for many positions: none is left to
    floating point all the same (and it would be said if one were)."""
    import warnings

    reference = integer_spec.Reference(exported[name])
    core = card.Card("cuda")
    engine = WholeEngine(locate_in(files), core, room=128)
    try:
        whole = ChunkRef(name, WHOLE)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            engine.load(whole)
            out = engine.run(whole, "a", tokens=LONG[:100], last=100, with_scores=True)  # a hundred positions' scores at once
        assert np.array_equal(scores(out), wanted(reference, LONG[:100], list(range(100))))
        assert core.products.described and core.products.refused == []
    finally:
        engine.close()


class WrongFor:
    """The card maker's product of bytes, but one off wherever the weights have so many rows."""

    def __init__(self, real, rows) -> None:
        self.real, self.rows, self.wrong = real, rows, 0

    def of(self, weights, values):
        sums = self.real.of(weights, values)
        if weights.shape[1] != self.rows or sums is None:
            return sums
        self.wrong += 1
        return sums + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the card's own kernels are made on a card")
@pytest.mark.parametrize("rows", [VOCAB, WIDTH], ids=["the scores'", "a layer's"])
@pytest.mark.parametrize("first", ["layers first", "scores first", "all at once"])
def test_a_card_whose_products_come_out_wrong_for_one_kind_serves_none_of_the_model(files, rows, first):
    """A layer's products and the scores' are each compared with the separate steps before they are served, whichever
    is held first: a product that is right for one and wrong for the other is found."""
    name = SHORT_RUNS
    products = WrongFor(makers.for_device("cuda", torch, untried=True).byte_products("cuda")[0], rows)
    engine = WholeEngine(locate_in(files), card.Card("cuda", products=products), room=128)
    try:
        pieces = {"layers first": [FRONT, BACK], "scores first": [BACK, FRONT], "all at once": [WHOLE]}[first]
        with pytest.raises(EngineError, match="could not be loaded"):
            for part in pieces:
                engine.load(ChunkRef(name, part))
        assert products.wrong > 0
    finally:
        engine.close()


def test_what_rounds_is_written_once_for_the_processor_and_for_a_cards_kernels():
    """The rules that round are functions in one file: halves upward, the cutting off at a limit, and what is worked
    out once a row (how far it is shifted to be squared, the root's reciprocal, what attention's weights are
    divided by, a run's scale). The processor's core includes the file; every kernel of a card that goes by one of
    them carries its text, word for word, and has no such line of its own. One kernel is named as still having its
    own. (Only that the text is the same: how a card's compiler reads it is checked on a card, before a model is
    served. And what each value is divided by when a run is narrowed is still each core's own way.)"""
    import re

    from fjotur.engines.whole import card_fused, forward

    text = forward.ROUNDING.read_text()
    source = forward.ROUNDING.with_name("forward.c").read_text()
    assert '#include "rounding.h"' in source and not re.search(r"static inline int64_t (shift|clamp)\(", source)
    assert text.startswith(card_fused.ON_A_CARD) and "ROUNDS whole summed(" in card_fused.ON_A_CARD  # the file's first part
    carried = card_fused.ON_A_CARD.replace("ROUNDS", "static")
    assert "static whole shift(" in carried and "static whole clamp(" in carried
    own_rounding = re.compile(r"<< \((by|after) - 1\)|\+ 8192\) >> 14|> (32767|8388607|top) \?")
    own_rows = re.compile(r"fits \*= [24]|fits /= 4|4194304 /|8388608 /|\+ 126\) / 127")
    rounds = {"summed", "normed", "turned", "scored", "under", "mixed", "squared", "step", "weighed", "narrow",
              "squared_of", "over", "squares", "rooted", "shifted", "shifted_by"}
    still_its_own = set()  # every kernel that works a row's or a run's scale out does it by the shared text
    for name, (_, _, code) in card_fused.KERNELS.items():
        assert (carried in code) == (name in rounds), name
        assert not own_rounding.search(code.replace(carried, "")), name
        assert bool(own_rows.search(code.replace(carried, ""))) == (name in still_its_own), name


# -- a model laid out beforehand as one file, for a device that has no Python -------------------------------

def laid_out(exported, name, way_name=None):  # noqa: F811
    """A test model loaded on the processor the way named (the own sums if none), and the C side it is loaded for."""
    from fjotur.engines.whole import forward

    lib = forward.build()
    arrays = exported[name]
    ways = {way.name: (way, handle) for way, handle in forward.ways_here(lib, forward.run_of(arrays))}
    way, handle = ways[way_name] if way_name else (None, None)
    return forward.Whole(arrays, lib, (1, 2), room=400, way=way, handle=handle, from_=1 if way else None), lib, sorted(ways)


def read_by(lib, model, state, tokens, vocab):
    """Tokens read through the C side's own entry: the scores after the last, and the best token."""
    import ctypes

    lib.read_tokens.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 2 + [ctypes.c_void_p] * 3
    feed, best, rows = np.array(tokens, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(vocab, dtype=np.int32)
    assert lib.read_tokens(model, state, feed.ctypes.data, len(feed), len(feed) - 1, rows.ctypes.data, best.ctypes.data, None) == 0
    return rows, int(best[0])


@pytest.mark.parametrize("name", NAMES)
def test_a_model_written_as_one_file_computes_what_the_loaded_one_does(exported, name, tmp_path):  # noqa: F811
    """Whatever way its products were laid out for: the file is that layout, and the C side opens it without the loader."""
    import ctypes

    from fjotur.engines.whole import image

    _, lib, ways = laid_out(exported, name)
    lib.state_new.argtypes, lib.state_new.restype = [ctypes.c_void_p, ctypes.c_int64], ctypes.c_void_p
    lib.state_free.argtypes = [ctypes.c_void_p]
    for way_name in [None, *ways]:
        whole, _, _ = laid_out(exported, name, way_name)
        path = tmp_path / "model.img"
        assert image.write(whole, path) == path.stat().st_size
        want, best = read_by(lib, ctypes.addressof(whole.model), ctypes.addressof(whole.state), LONG[:40], whole.vocab)
        with torch.no_grad():
            assert np.array_equal(want, integer_spec.Reference(exported[name]).forward(LONG[:40]).numpy()[0])  # and that is the reference's
        opened = image.opened(lib, path, (1, 2))
        try:
            model, state = lib.image_model(opened), lib.state_new(lib.image_model(opened), 64)
            got, best_there = read_by(lib, model, state, LONG[:40], whole.vocab)
            lib.state_free(state)
        finally:
            lib.image_close(opened)
        assert np.array_equal(got, want) and best_there == best, way_name


@pytest.mark.parametrize("name", NAMES)
def test_calls_of_fewer_positions_go_the_way_below_and_give_the_same(exported, name, tmp_path):  # noqa: F811
    """A model whose products go one way from six positions and another from two: a call of one position is this
    program's own sums, of two to five the way below, of six and more the way above; every one gives the
    reference's scores, alone and in a pass several jobs share, and the model written as one file goes the same."""
    import ctypes

    from fjotur.engines.whole import forward, image

    arrays, reference = exported[name], integer_spec.Reference(exported[name])
    core = Processor((2, 3))
    try:
        here = forward.ways_here(core.lib, forward.run_of(arrays))
        lower = [(way, handle) for way, handle in here if way.from_ < 6]
        if not lower:
            pytest.skip("this processor has no way that is worth it from fewer than six positions")
        with torch.no_grad():
            want = reference.forward(LONG[:23], at=list(range(23))).numpy()  # the whole numbers themselves, after each token
        for (above, handle), (below, below_handle) in [(one, other) for one in here for other in lower]:
            whole = forward.Whole(arrays, core.lib, core.threads, room=64, way=above, handle=handle, from_=6, pool=core.pool, below=(below, below_handle))
            assert whole.below is below and f"of {below.from_} or more by {below.label}" in whole.went()
            marked = sum(how != "own" for how in whole.goes.values()) > 0
            at = {found: whole.names.index(found) for found in ("own", above.name, below.name)}
            read = 0
            # one position goes the way below too where that way is worth it from one (then nothing is left to the own sums)
            for count, goes in ((1, below.name if below.from_ <= 1 else "own"), (2, below.name), (5, below.name), (6, above.name), (9, above.name)):
                before = whole.done.copy()
                rows = whole.part(whole.own, tokens=list(LONG[read:read + count]), wanted=count, scores=True)[1]
                assert np.array_equal(rows, want[read:read + count]), (above.name, below.name, count)
                gained = whole.done - before
                if marked:
                    assert gained[at[goes]] > 0 and all(gained[number] == 0 for number in set(at.values()) - {at[goes]} if number != at["own"]), (above.name, below.name, count)
                read += count
            jobs = [whole.job(48) for _ in range(5)]
            feed = [whole.part(job, tokens=list(LONG[start:start + 8]))[0] for start, job in enumerate(jobs)]
            alone = [whole.part(job, tokens=[token], scores=True) for job, token in zip(jobs, feed)]
            for job in jobs:
                job.take_back(1)
            before = whole.done.copy()
            chosen, rows = whole.together(jobs, feed, scores=True)  # five jobs: the way below
            assert chosen == [given[0][0] for given in alone] and all(np.array_equal(row, given[1][0]) for row, given in zip(rows, alone))
            assert not marked or (whole.done - before)[at[below.name]] > 0
            # written as one file, it goes the same ways
            path = tmp_path / "model.img"
            image.write(whole, path)
            opened = image.opened(core.lib, path, (1, 2))
            core.lib.state_new.argtypes, core.lib.state_new.restype = [ctypes.c_void_p, ctypes.c_int64], ctypes.c_void_p
            core.lib.state_free.argtypes = [ctypes.c_void_p]
            try:
                there = forward.Model.from_address(core.lib.image_model(opened))
                assert there.from_ == 6 and there.from_below == below.from_ and there.below == below_handle
                state = core.lib.state_new(core.lib.image_model(opened), 64)
                got, _ = read_by(core.lib, core.lib.image_model(opened), state, LONG[:4], whole.vocab)
                core.lib.state_free(state)
            finally:
                core.lib.image_close(opened)
            assert np.array_equal(got, want[3])  # the scores after four tokens: a call of four positions
        opened_usual = core.open(arrays)  # and where nobody says, the loader finds the way below by itself
        usual = forward.preferred(core.lib, arrays)
        found = forward.below_of(core.lib, arrays, usual)
        assert opened_usual.below is (found[0] if found else None)
        assert found is None or (found[0].from_ < usual.from_ and found[0].lay is usual.lay)
    finally:
        core.close()


def test_a_file_that_is_not_a_whole_model_is_refused_with_the_reason(exported, tmp_path):  # noqa: F811
    from fjotur.engines.whole import image, image_format

    whole, lib, _ = laid_out(exported, AS_USED)
    path = tmp_path / "model.img"
    image.write(whole, path)
    written = path.read_bytes()
    for changed, why in ((b"something" + written[9:], "not a model laid out for this engine"), (written[:-100], "the file is not whole"),
                         (written[:16] + bytes(8) + written[24:], "records are not this one's"), (written[:8] + bytes([image_format.VERSION + 1]) + written[9:], "another version"),
                         (b"short", "not a model laid out for this engine")):
        path.write_bytes(changed)
        with pytest.raises(ValueError, match=why):
            image.opened(lib, path)
    with pytest.raises(ValueError, match="could not be opened"):
        image.opened(lib, tmp_path / "none.img")
    with pytest.raises(ValueError, match="held whole"):
        partly, _, _ = laid_out(exported, AS_USED)
        partly.let_go(0)
        image.write(partly, path)


def test_the_check_a_phone_runs_gives_the_hashes_every_device_gives(exported, tmp_path):  # noqa: F811
    """A program with no Python in it: the file, the C side, and a few lines that read a fixed text, write after it
    and hash what came out. The hashes are the ones worked out here from the loaded model, as the engine hands
    scores out (32-bit floating point, the whole number over 2^12)."""
    import ctypes
    import hashlib
    import subprocess

    from fjotur.engines.whole import forward, image

    whole, lib, ways = laid_out(exported, AS_USED, "sixteens, 8-bit" if "sixteens, 8-bit" in laid_out(exported, AS_USED)[2] else None)
    path = tmp_path / "model.img"
    image.write(whole, path)
    text = [(7919 * n + 13) % whole.vocab for n in range(300)]
    lib.step.argtypes, lib.step.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p], ctypes.c_int64
    model, state = ctypes.addressof(whole.model), ctypes.addressof(whole.state)
    rows, token = read_by(lib, model, state, text, whole.vocab)
    said = lambda numbers: (numbers.astype(np.float32) / 4096.0).tobytes()  # noqa: E731
    after, written, theirs = hashlib.sha256(said(rows)).hexdigest()[:12], [], hashlib.sha256()
    for _ in range(48):
        written.append(token)
        token = lib.step(model, state, token, rows.ctypes.data, None)
        theirs.update(said(rows))
    want = f"scores after 300: {after}\n48 written: {hashlib.sha256(np.array(written, dtype=np.int64).tobytes()).hexdigest()[:12]} their scores: {theirs.hexdigest()[:12]}\n"

    compiler, native, system, _ = forward.compiling()
    root = pathlib.Path(__file__).resolve().parent.parent
    program = tmp_path / "check"
    subprocess.run(compiler + ["-O1", "-DCHECK_MAIN", "-o", str(program), str(root / "phone" / "check.c"), str(forward.ROUNDING.with_name("forward.c")), "-lm", "-lpthread"]
                   + native + system, check=True)
    ran = subprocess.run([str(program), str(path), "1", "3"], capture_output=True, text=True, timeout=300)
    assert ran.returncode == 0 and ran.stdout.startswith(want), ran.stdout + ran.stderr
    assert f"(the same: {want.split()[3]} " in ran.stdout and "3 thread(s): read 300 in" in ran.stdout  # and with another count of threads
    bad = subprocess.run([str(program), str(tmp_path / "none.img")], capture_output=True, text=True, timeout=60)
    assert bad.returncode == 1 and "could not be opened" in bad.stdout


class Told(card.Card):
    """A card that is told how much of its own memory is free (where there is none to ask)."""

    left = 1 << 40

    def free(self, settled=False):
        return self.left


class Driver:
    """What PyTorch says of a card's memory, for a test: the card's own total, what other programs use of it, what this
    process holds and what its tensors take. Once more is held than the card has, the driver lends the system's
    memory and goes on calling a little free."""

    def __init__(self, total, others, held, used):
        self.total, self.others, self.held, self.used, self.handed_back = total, others, held, used, 0
        self.put_aside = 0  # of what others use: what the system has put aside, which is not shown until there is no room for it
        self.cuda = self

    def mem_get_info(self, device):
        if self.put_aside and self.held + self.others >= self.total:
            return 0, self.total  # (what was put aside is there after all: nothing is free, at once)
        return max(self.total - (self.others - self.put_aside) - self.held, 8 << 20), self.total

    def memory_reserved(self, device):
        return self.held

    def memory_allocated(self, device):
        return self.used

    def empty_cache(self):
        self.handed_back += 1
        self.held = self.used + (64 << 20)  # what it holds in pieces partly in use stays


def test_what_a_card_has_free_is_of_its_own_memory_not_what_the_driver_lends():
    """A card's free memory is its own total less what others and this process use: what PyTorch holds unused
    counts as free (it is given out again), except for something large, before which it is handed back. Once
    the driver lends the system's memory it goes on saying a little is free; the card says how far past its own
    it is."""
    gib = 1 << 30
    core = card.Card.__new__(card.Card)
    core.device, core.others, core.unshown = torch.device("cuda"), None, 0
    core.t = driver = Driver(total=12 * gib, others=gib // 2, held=6 * gib, used=4 * gib)
    core.maker = makers.Nvidia(driver)  # (the driver stands for NVIDIA's runtime, as the card asks it)
    assert core.free() == 12 * gib - gib // 2 - 4 * gib and core.others == gib // 2 and driver.handed_back == 0
    assert core.free(settled=True) == 12 * gib - gib // 2 - 4 * gib - (64 << 20) and driver.handed_back == 1
    driver.held, driver.used = 13 * gib, 10 * gib  # more than the card has: the driver lends, and still calls 8 MB free
    assert driver.mem_get_info(None)[0] == 8 << 20
    assert core.others == gib // 2 and core.free() == 12 * gib - gib // 2 - 10 * gib  # what it holds unused it can give out again
    driver.used = 12 * gib
    assert core.free() == -gib // 2 and core.free(settled=True) == -gib // 2 - (64 << 20)
    driver.held, driver.used, driver.others = 3 * gib, 2 * gib, gib  # another program takes more, the card not lent: that is seen
    assert core.free() == 12 * gib - gib - 2 * gib and core.others == gib
    # what PyTorch holds unused fills the card as tensors do: where that leaves it nearly full, it is handed back, whoever asks
    back = driver.handed_back
    driver.held, driver.used = int(10.9 * gib), 5 * gib
    assert core.free() == 12 * gib - gib - 5 * gib and driver.handed_back == back + 1 and driver.held == 5 * gib + (64 << 20)
    assert core.free() == 12 * gib - gib - 5 * gib and driver.handed_back == back + 1  # nothing worth handing back now
    # Another program's memory that the system has put aside is not shown: the driver calls it free until this
    # process has filled the rest, then calls nothing free at once. From there on others are taken to use what
    # that came to, also when some is given back and the driver calls it free again.
    driver.others, driver.put_aside = 3 * gib, 2 * gib
    driver.held, driver.used = 8 * gib, 8 * gib - (32 << 20)
    assert core.free() == 12 * gib - gib - driver.used and core.others == gib  # (as the driver has it: 3 GiB free)
    driver.held, driver.used = 9 * gib, 9 * gib - (32 << 20)  # the card is full, by what is really there
    assert driver.mem_get_info(None)[0] == 0
    assert core.free() == 12 * gib - 3 * gib - driver.used and (core.others, core.unshown) == (3 * gib, 3 * gib)
    assert core.free(settled=True) < card.LEFT_FREE  # nothing large is to be put there now
    driver.held, driver.used = 7 * gib, 7 * gib - (32 << 20)  # some is given back: the driver calls 4 GiB free again
    assert driver.mem_get_info(None)[0] == 4 * gib
    assert core.free() == 12 * gib - 3 * gib - driver.used and core.others == 3 * gib  # there are 2
    # once the driver shows it (the other program is at work again), its word is followed again: down as well
    driver.put_aside = 0
    assert core.free() == 12 * gib - 3 * gib - driver.used and core.unshown == 0
    driver.others = gib
    assert core.free() == 12 * gib - gib - driver.used and core.others == gib


def test_a_card_takes_no_more_than_its_own_memory(files, exported):  # noqa: F811
    """A driver may lend the system's memory when the card's runs out, without a word. So the card is asked what is
    free before a piece is held and after a pass is kept: past it, the piece is refused and the pass not kept."""
    name = AS_USED
    reference = integer_spec.Reference(exported[name])
    core = Told("cpu", kept=card.computed_again)
    engine = WholeEngine(locate_in(files), core, room=128)
    try:
        whole, front = ChunkRef(name, WHOLE), ChunkRef(name, FRONT)
        alone = engine.load(front)
        core.left = card.LEFT_FREE + 1000  # room for next to nothing
        with pytest.raises(EngineError, match="its own memory free"):
            engine.load(whole)
        assert engine.used_bytes() == alone
        core.left = 1 << 40
        engine.load(whole)
        engine.run(whole, "a", tokens=LONG[:10])
        core.left = 0  # whatever is kept now has gone past the card
        with pytest.raises(NoRoom, match="memory"):
            engine.run(whole, "a", tokens=LONG[10:90])  # a pass of a size not kept yet
        assert engine.tokens_read(whole, "a") == 10
        core.left = 1 << 40
        out = engine.run(whole, "a", tokens=LONG[10:40], with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, LONG[:40], [39]))
    finally:
        engine.close()


@pytest.mark.parametrize("core", list(CORES))
def test_a_model_whose_sums_took_16_bit_values_is_refused_by_every_core(files, core):
    """The first form of the model: no core computes it any more, and each says so where the model is opened, before
    anything of it is laid out."""
    engine = WholeEngine(locate_in(files), CORES[core](), room=128)
    try:
        with pytest.raises(EngineError, match="16-bit values.*no longer computed"):
            engine.load(ChunkRef(RETIRED))
        with pytest.raises(EngineError, match="16-bit values.*no longer computed"):
            engine.numerics(ChunkRef(RETIRED))  # nor does it say which model that is: a front would count on a device that cannot load it
        assert engine.used_bytes() == 0
        engine.load(ChunkRef(SHORT_RUNS))  # and goes on serving what it does
    finally:
        engine.close()


@pytest.mark.parametrize("core", [core for core in CORES if core.startswith("card")])
def test_a_mixture_a_cards_core_does_not_compute_is_refused_where_it_is_opened(core, files, exported_mixture, tmp_path):  # noqa: F811
    """A card's core computes mixtures of experts weighted the ways it has. One weighted another way it refuses
    where the model is opened (to be loaded, or to say what it holds), in words a person can act on, and goes on
    serving the others."""
    np.savez(tmp_path / "another_way.npz", **{**exported_mixture[MIXTURE], "moe": np.array([*exported_mixture[MIXTURE]["moe"][:2], 2])})
    engine = WholeEngine(lambda weights: locate_in(tmp_path if weights == "another way" else files)(weights), CORES[core](), room=128)
    try:
        for ask in (engine.load, engine.numerics):
            with pytest.raises(EngineError, match="weighted the way numbered 2: a card's core does not compute that"):
                ask(ChunkRef("another way"))
        assert engine.used_bytes() == 0
        engine.load(ChunkRef(MIXTURE))
    finally:
        engine.close()


def test_a_model_of_several_streams_hands_all_of_them_on(exported_several_streams, tmp_path):  # noqa: F811
    """A model that keeps four streams to a position, through the engine on the processor's core: the whole model
    gives the reference's scores; cut between layers, what one part hands the next is a position's four streams
    side by side, and the two parts give what the whole gives; a stream of one stream's width is refused in words;
    and a job fills no more positions than the model's attention always looks at. A card's core takes the streams
    the processor's hands it and gives the same scores."""
    np.savez(tmp_path / "several_streams.npz", **exported_several_streams)
    reference, text = integer_spec.Reference(exported_several_streams), its_tokens(30, 7)
    whole, front, back = ChunkRef("several streams", WHOLE), ChunkRef("several streams", FRONT), ChunkRef("several streams", BACK)
    engine = WholeEngine(locate_in(tmp_path), CORES["processor"](), room=128)
    try:
        for ref in (whole, front, back):
            engine.load(ref)
        one = engine.run(whole, "whole", tokens=text, last=len(text), with_scores=True)
        assert np.array_equal(scores(one), wanted(reference, text, list(range(len(text)))))
        hidden = engine.run(front, "cut", tokens=text).hidden
        assert hidden.dtype == "int32" and hidden.shape == (1, len(text), 4 * 64)
        two = engine.run(back, "cut", hidden=hidden, last=len(text), with_scores=True)
        assert np.array_equal(scores(one), scores(two)) and one.tokens == two.tokens
        of_one_stream = Array((1, len(text), 64), "int32", np.zeros((len(text), 64), dtype=np.int32).tobytes())
        with pytest.raises(EngineError, match=r"this engine's is \(1, positions, 256\)"):
            engine.run(back, "narrow", hidden=of_one_stream)
        assert engine.positions(whole) == 515
    finally:
        engine.close()
    on_card = WholeEngine(locate_in(tmp_path), CORES["card, recorded" if torch.cuda.is_available() else "card, memory where it lies"](), room=128)
    try:
        for ref in (whole, back):
            on_card.load(ref)
        assert np.array_equal(scores(on_card.run(back, "cut", hidden=hidden, last=len(text), with_scores=True)), scores(one))
        assert np.array_equal(scores(on_card.run(whole, "whole", tokens=text, last=len(text), with_scores=True)), scores(one))
        assert on_card.positions(whole) == 515
    finally:
        on_card.close()


def test_a_job_that_only_reads_a_models_tokens_counts_them_forgets_them_and_has_room_as_any_job(tmp_path, exported_with_a_table):  # noqa: F811
    """A device that does not compute a model's table step is timed through a chunk of no layers that feeds its
    probes (``measure.time_layers``), and each piece of a prompt is read after that job, and the probe's, forgot
    all they had read. So such a job says how many tokens it has read, forgets them when told, has room for no more
    than any job, and gives the same streams when it reads the same tokens again; and the probe the same from them."""
    np.savez(tmp_path / "with_a_table.npz", **exported_with_a_table)
    text = its_text(40, 71, ends=(5, 22))
    feed = ChunkRef("with a table", Part(0, 0, reads_tokens=True, gives_scores=False))
    probe = ChunkRef("with a table", Part(2, 3, reads_tokens=False, gives_scores=False))
    engine = WholeEngine(locate_in(tmp_path), CORES["card, recorded" if torch.cuda.is_available() else "card, memory where it lies"](), room=64)

    def held(hidden):
        return hidden.shape, hidden.dtype, bytes(hidden.data)

    try:
        engine.load(feed), engine.load(probe)
        assert not engine.computes_table(probe)
        streams = engine.run(feed, "feed", tokens=text).hidden
        out = engine.run(probe, "probe", hidden=streams).hidden
        assert engine.tokens_read(feed, "feed") == engine.tokens_read(probe, "probe") == len(text)
        with pytest.raises(EngineError, match="no room"):  # (40 more, where it has room for 64)
            engine.run(feed, "feed", tokens=text)
        for _ in range(3):
            for ref, job in ((probe, "probe"), (feed, "feed")):
                engine.rewind(ref, job, engine.tokens_read(ref, job))
                assert engine.tokens_read(ref, job) == 0
            again = engine.run(feed, "feed", tokens=text).hidden
            assert held(again) == held(streams)
            assert held(engine.run(probe, "probe", hidden=again).hidden) == held(out)
    finally:
        engine.close()


def test_a_model_that_reads_a_table_through_the_engine(exported_with_a_table, tmp_path):  # noqa: F811
    """A model that adds to its streams what it reads from a table by its tokens, through the engine: on the
    processor's core a prompt read in several passes and tokens read one at a time after it give the reference's
    scores (the job remembers the last tokens and what the table's step keeps); the engine says before which layer
    the table is read and that it computes it. An engine on a card's core gives the same scores: of the whole
    model, read in passes and a token at a time, and of the layers after that one from the streams the processor's
    hands it. It does not say to a pool that it computes the step (that waits for a pool begun on a real card)."""
    np.savez(tmp_path / "with_a_table.npz", **exported_with_a_table)
    reference, text = integer_spec.Reference(exported_with_a_table), its_text(40, 71, ends=(5, 22))
    whole, first, rest = ChunkRef("with a table", WHOLE), ChunkRef("with a table", Part(0, 2, reads_tokens=True, gives_scores=False)), ChunkRef("with a table", Part(2, None, reads_tokens=False, gives_scores=True))
    engine = WholeEngine(locate_in(tmp_path), CORES["processor"](), room=128)
    on_card = WholeEngine(locate_in(tmp_path), CORES["card, recorded" if torch.cuda.is_available() else "card, memory where it lies"](), room=128)
    try:
        for ref in (whole, first):
            engine.load(ref)
        assert engine.table_before(whole) == 1 and engine.computes_table(whole) and engine.positions(whole) == 515
        want = wanted(reference, text, list(range(len(text))))
        got = [scores(engine.run(whole, "a", tokens=text[start:end], last=end - start, with_scores=True)) for start, end in ((0, 7), (7, 30))]
        got += [scores(engine.run(whole, "a", tokens=[token], with_scores=True)) for token in text[30:]]
        assert np.array_equal(np.concatenate(got), want)
        on_card.load(rest)
        assert on_card.table_before(rest) == 1 and not on_card.computes_table(rest)
        got = []
        for start, end in ((0, 9), (9, 40)):
            hidden = engine.run(first, "cut", tokens=text[start:end]).hidden
            got.append(scores(on_card.run(rest, "cut", hidden=hidden, last=end - start, with_scores=True)))
        assert np.array_equal(np.concatenate(got), want)
        on_card.load(whole)
        got = [scores(on_card.run(whole, "a", tokens=text[start:end], last=end - start, with_scores=True)) for start, end in ((0, 7), (7, 30))]
        got += [scores(on_card.run(whole, "a", tokens=[token], with_scores=True)) for token in text[30:]]
        assert np.array_equal(np.concatenate(got), want)
    finally:
        engine.close()
        on_card.close()


def test_a_job_on_a_model_with_a_table_moves_to_another_engine_with_what_the_table_step_keeps(exported_with_a_table, tmp_path):  # noqa: F811
    """Read part way on one engine, its state across the wire to another, the rest read there: the reference's scores.
    The table step's own (the last positions it read, the last tokens) goes with the layer before it; a state
    without it is refused, not taken as if the job began there. Between a processor's core and a card's likewise,
    either way: what each keeps of that step is the other's, to the byte."""
    import dataclasses

    from fjotur import wire

    np.savez(tmp_path / "with_a_table.npz", **exported_with_a_table)
    reference, text = integer_spec.Reference(exported_with_a_table), its_text(40, 71, ends=(5, 22))
    whole = ChunkRef("with a table", WHOLE)
    here, there = (WholeEngine(locate_in(tmp_path), CORES["processor"](), room=128) for _ in range(2))
    try:
        for engine in (here, there):
            engine.load(whole)
        want = wanted(reference, text, list(range(len(text))))
        here.run(whole, "a", tokens=text[:23])
        state = here.export_state(whole, "a")
        assert set(state.tables) == {1} and state.tables[1].last.dtype == "int64"
        moved = wire.decode(wire.encode({"state": state}))["state"]
        there.import_state(whole, "b", moved)
        got = [scores(there.run(whole, "b", tokens=[token], with_scores=True)) for token in text[23:]]
        assert np.array_equal(np.concatenate(got), want[23:])
        with pytest.raises(EngineError, match="lacks what layer 1 keeps for the table step"):
            there.import_state(whole, "c", dataclasses.replace(state, tables={}))
        on_card = WholeEngine(locate_in(tmp_path), CORES["card, recorded" if torch.cuda.is_available() else "card, memory where it lies"](), room=128)
        try:
            on_card.load(whole)
            on_card.import_state(whole, "from a processor", moved)  # read on a card from where a processor's core stood
            got = [scores(on_card.run(whole, "from a processor", tokens=text[23:31], last=8, with_scores=True))]
            assert np.array_equal(got[0], want[23:31])
            back = wire.decode(wire.encode({"state": on_card.export_state(whole, "from a processor")}))["state"]
            assert back.tables[1].last.dtype == "int64" and back.tables[1].tail.dtype == state.tables[1].tail.dtype and back.tables[1].tail.shape == state.tables[1].tail.shape
            there.import_state(whole, "from a card", back)  # ... and on the processor's from where the card's stood
            got = [scores(there.run(whole, "from a card", tokens=[token], with_scores=True)) for token in text[31:]]
            assert np.array_equal(np.concatenate(got), want[31:])
            with pytest.raises(EngineError, match="lacks what layer 1 keeps for the table step"):
                on_card.import_state(whole, "c", dataclasses.replace(state, tables={}))
        finally:
            on_card.close()
    finally:
        here.close()
        there.close()


def test_a_job_forked_reads_on_by_itself(held):
    """A job forked on the same engine has read what the first had, and from there on each has memory of its own:
    two different continuations give what the reference gives for each whole text, whichever is read first, and
    the first job taken back and read anew leaves the fork as it was. A job nobody knows cannot be forked, nor one
    into itself; forking onto a name in use replaces what was there."""
    engine, name, reference = held
    ref = ChunkRef(name)
    engine.load(ref)
    begun, one, other = list(LONG[:40]), list(LONG[40:52]), list(SHORT[:9])
    engine.run(ref, "first", tokens=begun)
    engine.fork(ref, "first", "second")
    assert engine.tokens_read(ref, "second") == 40 and engine.job_bytes(ref, "second") > 0
    mine = engine.run(ref, "first", tokens=one, last=len(one), with_scores=True)
    theirs = engine.run(ref, "second", tokens=other, last=len(other), with_scores=True)
    assert np.array_equal(scores(mine), wanted(reference, begun + one, list(range(40, 52))))
    assert np.array_equal(scores(theirs), wanted(reference, begun + other, list(range(40, 49))))
    engine.rewind(ref, "first", len(one))
    engine.run(ref, "first", tokens=other)  # (the first now reads what the second read: the second is not touched by it)
    more = engine.run(ref, "second", tokens=one[:3], last=3, with_scores=True)
    assert np.array_equal(scores(more), wanted(reference, begun + other + one[:3], list(range(49, 52))))
    engine.fork(ref, "second", "first")
    assert engine.tokens_read(ref, "first") == 52
    # as it stood after the first 40: what the second went on to read is not the fork's
    engine.fork(ref, "second", "early", upto=40)
    assert engine.tokens_read(ref, "early") == 40 and engine.tokens_read(ref, "second") == 52
    again = engine.run(ref, "early", tokens=one, last=len(one), with_scores=True)
    assert np.array_equal(scores(again), scores(mine))
    with pytest.raises(EngineError):
        engine.fork(ref, "second", "later", upto=53)
    for unknown, into in (("nobody", "third"), ("first", "first")):
        with pytest.raises(EngineError):
            engine.fork(ref, unknown, into)


def test_a_job_of_a_model_with_a_table_forked_reads_on_by_itself(exported_with_a_table, tmp_path):  # noqa: F811
    """The same for a model whose layers keep a matrix and that reads a table by its tokens (what such a job
    remembers cannot be taken back a token at a time, so a prompt's beginning read before is kept as a job to fork)."""
    np.savez(tmp_path / "with_a_table.npz", **exported_with_a_table)
    reference, ref = integer_spec.Reference(exported_with_a_table), ChunkRef("with a table")
    begun, one, other = its_text(30, 5, ends=(4, 28)), its_text(8, 6), its_text(11, 7, ends=(0,))
    engine = WholeEngine(locate_in(tmp_path), CORES["processor"](), room=128)
    try:
        engine.load(ref)
        engine.run(ref, "kept", tokens=begun)
        for job, text in (("a", one), ("b", other), ("c", one)):
            engine.fork(ref, "kept", job)
            out = engine.run(ref, job, tokens=text, last=len(text), with_scores=True)
            assert np.array_equal(scores(out), wanted(reference, begun + text, list(range(30, 30 + len(text))))), job
        assert engine.tokens_read(ref, "kept") == 30
        engine.fork(ref, "kept", "all of it", upto=30)
        with pytest.raises(CannotTakeBack):
            engine.fork(ref, "kept", "part of it", upto=12)  # (a matrix is not kept as it stood at each token)
        assert engine.tokens_read(ref, "all of it") == 30 and engine.tokens_read(ref, "part of it") == 0 and engine.job_bytes(ref, "part of it") == 0
    finally:
        engine.close()


def test_a_mixture_of_experts_is_not_written_as_one_file_yet(files, exported_mixture):  # noqa: F811
    """Laying such a model out as a file is not done yet, and says so; a device loads it from its numbers."""
    core = Processor((1, 2))
    whole = core.open(exported_mixture[MIXTURE])
    for piece in [*range(whole.layers), "table", "scores"]:
        whole.hold(piece)
    with pytest.raises(ValueError, match="mixture of experts.*not written as one file yet"):
        image.write(whole, files / "never.img")
    assert not (files / "never.img").exists()
    core.close()


def test_a_model_that_is_not_written_as_one_file_is_refused_before_any_of_it_is_held(files, monkeypatch):
    """Laying a model out brings the whole of it into memory. One that cannot be written says so once it is opened:
    none of its pieces is held for that, and nothing is left where the file would be."""
    numbers = files / (MIXTURE.replace(" ", "_").replace(",", "") + ".npz")
    held = []
    monkeypatch.setattr("fjotur.engines.whole.forward.Whole.hold", lambda self, piece: held.append(piece))
    its_core = Processor((1, 1))
    try:
        with pytest.raises(ValueError, match="mixture of experts.*not written as one file yet"):
            image.lay(its_core, numbers, to=files / "never.img")
    finally:
        its_core.close()
    assert held == [] and not list(files.glob("never.img*"))


def test_the_reference_refuses_it_too(exported):  # noqa: F811
    with pytest.raises(ValueError, match="16-bit values"):
        integer_spec.Reference({key: value for key, value in exported[SHORT_RUNS].items() if key != "values.run"})


@pytest.mark.parametrize("kept", [None, card.computed_again], ids=["step by step", "passes kept"])
def test_what_is_read_in_several_passes_is_what_one_pass_reads(files, exported, monkeypatch, kept):  # noqa: F811
    """A long read is several passes, and where many positions' scores are wanted, shorter ones still; jobs take
    turns on the memory kept passes are made on, with only one pass kept at a time."""
    monkeypatch.setattr(card, "FILLED_TO", 4)
    monkeypatch.setattr(card, "AT_ONCE", 8)
    monkeypatch.setattr(card, "ALL_SCORES_UP_TO", 4)
    monkeypatch.setattr(card, "LOOKS_OVER", (32, 64))
    monkeypatch.setattr(card, "KEPT", 1)
    passes, one_pass = [], card.OnCard._pass
    monkeypatch.setattr(card.OnCard, "_pass", lambda self, job, given, n, wanted: (passes.append((n, wanted)), one_pass(self, job, given, n, wanted))[1])
    name = AS_USED
    reference = integer_spec.Reference(exported[name])
    engine = WholeEngine(locate_in(files), card.Card("cpu", kept=kept), room=128)
    try:
        ref = ChunkRef(name)
        engine.load(ref)
        text = list(LONG[:40])
        engine.run(ref, "other", tokens=LONG[50:60])
        out = engine.run(ref, "a", tokens=text[:9], with_scores=True)  # two passes, the scores from the second
        assert np.array_equal(scores(out), wanted(reference, text[:9], [8]))
        out = engine.run(ref, "a", tokens=text[9:30], last=20, with_scores=True)  # one position, then two passes of scores
        assert np.array_equal(scores(out), wanted(reference, text[:30], list(range(10, 30))))
        engine.run(ref, "other", tokens=LONG[60:63], last=3)  # another job's turn
        out = engine.run(ref, "a", tokens=text[30:40], last=10, with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, text, list(range(30, 40))))
        state = engine.export_state(ref, "a")
        engine.import_state(ref, "b", state)
        one, two = (engine.run(ref, job, tokens=[7], with_scores=True) for job in ("a", "b"))
        assert np.array_equal(scores(one), scores(two)) and np.array_equal(scores(one), wanted(reference, text + [7], [40]))
        assert max(n for n, several in passes if several <= 1) == 8 and max(n for n, several in passes if several > 1) == 4  # no pass larger than said
        long = list(LONG[:70])  # written on, a token at a time, past where a kept pass has to look over more places
        engine.run(ref, "c", tokens=long[:29])
        for read in range(29, 70):
            out = engine.run(ref, "c", tokens=long[read:read + 1], with_scores=True)
            assert np.array_equal(scores(out), wanted(reference, long[:read + 1], [read])), read
    finally:
        engine.close()


@pytest.fixture(scope="module")
def several_heads(tmp_path_factory):
    """A model whose layers remember more than one head's keys and values, as a file."""
    directory = tmp_path_factory.mktemp("several_heads")
    random_weights(directory, heads=8, kv_heads=4)
    torch.manual_seed(0)
    arrays = integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 16)], run=16, mix=32)[0]
    np.savez(directory / "several.npz", **arrays)
    return directory / "several.npz", arrays


@pytest.mark.parametrize("here", list(CORES))
@pytest.mark.parametrize("there", list(CORES))
def test_what_several_heads_remember_crosses_in_one_order(several_heads, here, there):
    path, arrays = several_heads
    reference = integer_spec.Reference(arrays)
    one, two = (WholeEngine(lambda weights: path, CORES[core](), room=128) for core in (here, there))
    try:
        ref = ChunkRef("several")
        one.load(ref)
        two.load(ref)
        text = list(LONG[:21])
        feed = one.run(ref, "job", tokens=text).tokens
        state = one.export_state(ref, "job")
        assert state.layers[0].keys.shape == (1, 21, 4, 16)
        two.import_state(ref, "job", state)
        out = two.run(ref, "job", tokens=list(feed), with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, text + list(feed), [21]))
    finally:
        one.close()
        two.close()


def test_a_run_of_nothing_is_narrowed_as_the_reference_narrows_it(exported):  # noqa: F811
    """Rows of nothing, of the most there is, and of anything, through the card's narrowing, mixed or not."""
    generator = torch.Generator().manual_seed(5)
    for name in NAMES:
        arrays = exported[name]
        model = card.Card("cpu", kept=None).open(arrays)
        x = torch.randint(-integer_spec.TOP, integer_spec.TOP + 1, (12, WIDTH), generator=generator)
        x[0], x[1], x[2, : WIDTH // 2], x[3] = 0, integer_spec.TOP, 0, -integer_spec.TOP
        want = x
        if model.mix:
            want = integer_spec.mixed(x, model.mix, torch.from_numpy(np.asarray(arrays["mix.signs"]))).to(torch.int64)
        narrow, step = integer_spec.narrowed(want, model.run)
        got, by = model._narrowed(x)
        got = got.swapaxes(0, 1).reshape(12, -1)[:, :WIDTH].long()
        by = by.swapaxes(0, 1).expand(-1, -1, model.run).reshape(12, -1)[:, :WIDTH]
        assert torch.equal(got, narrow) and torch.equal(by, step), name


def test_a_large_product_on_weights_kept_as_bytes_is_taken_some_rows_at_a_time(files, exported, monkeypatch):  # noqa: F811
    monkeypatch.setattr(card, "FLOATS_AT_ONCE", 4 * 128 * 7)  # seven rows of the widest product at a time
    name = AS_USED
    reference = integer_spec.Reference(exported[name])
    engine = WholeEngine(locate_in(files), card.Card("cpu", kept=None, weights="bytes"), room=128)
    try:
        ref = ChunkRef(name)
        engine.load(ref)
        out = engine.run(ref, "a", tokens=LONG[:20], last=20, with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, LONG[:20], list(range(20))))
    finally:
        engine.close()


class OneOff:
    """PyTorch, but for whole parts that come out one off, up or down: as on a card whose division or square root
    does not round as a processor's does."""

    def __init__(self):
        self.calls = 0

    def __getattr__(self, name):
        return getattr(torch, name)

    def floor(self, x):
        self.calls += 1
        off = (torch.arange(x.numel(), device=x.device).reshape(x.shape) + self.calls) % 3 - 1  # one up, right, one down
        return torch.floor(x) + off.to(x.dtype)


@pytest.mark.parametrize("kept", [None, card.computed_again], ids=["step by step", "passes kept"])
def test_a_card_whose_division_and_roots_come_out_one_off_gives_the_same(files, exported, kept):  # noqa: F811
    """Where the model mixes its values the card takes nothing from floating point but sums that are exact: what it
    divides, and the root it takes, are set right in whole numbers."""
    name = AS_USED
    reference = integer_spec.Reference(exported[name])
    core = card.Card("cpu", kept=kept)
    core.t = OneOff()
    engine = WholeEngine(locate_in(files), core, room=128)
    try:
        ref = ChunkRef(name)
        engine.load(ref)
        out = engine.run(ref, "a", tokens=LONG[:40], last=40, with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, LONG[:40], list(range(40)))) and core.t.calls > 10  # (a run's step is divided in whole numbers: no whole part taken there)
    finally:
        engine.close()


@pytest.mark.parametrize("fails", [1, 2])
def test_a_card_out_of_memory_says_so_and_the_job_stands_where_it_stood(files, exported, monkeypatch, fails):  # noqa: F811
    """Keeping a pass can find the card full. It is tried once more with nothing else kept; if that fails too the
    request fails, nothing of it counts as read (what was taken back with it is gone, if a pass before the one
    that failed read on over it), and the next request is served."""
    monkeypatch.setattr(card, "AT_ONCE", 16)
    monkeypatch.setattr(card, "FILLED_TO", 16)
    monkeypatch.setattr(card, "LOOKS_OVER", (64,))
    name = AS_USED
    reference = integer_spec.Reference(exported[name])
    left = {"to fail": 0}

    def kept(compute):
        if left["to fail"]:
            left["to fail"] -= 1
            raise torch.OutOfMemoryError("full")
        return card.computed_again(compute)

    engine = WholeEngine(locate_in(files), card.Card("cpu", kept=kept), room=128)
    try:
        ref = ChunkRef(name)
        engine.load(ref)
        engine.run(ref, "a", tokens=LONG[:42])
        left["to fail"] = fails  # the first pass of the next read is of a kind kept already; the second looks over more places
        if fails == 1:
            out = engine.run(ref, "a", tokens=LONG[42:72], rewind=2, with_scores=True)
            assert np.array_equal(scores(out), wanted(reference, LONG[:40] + LONG[42:72], [69])) and left["to fail"] == 0
        else:
            with pytest.raises(NoRoom, match="memory"):
                engine.run(ref, "a", tokens=LONG[42:72], rewind=2)
            # The first pass had read on over the two taken back: the job stands where they began, and says so.
            assert engine.tokens_read(ref, "a") == 40 and left["to fail"] == 0
            out = engine.run(ref, "a", tokens=LONG[40:72], with_scores=True)
            assert np.array_equal(scores(out), wanted(reference, LONG[:72], [71]))
    finally:
        engine.close()


def exported_kv(engine, ref):
    whole = engine._chunks[ref].source.whole
    return whole.at[0].kept


def test_generating_writes_what_single_passes_write_and_stops(held):
    engine, name, reference = held
    ref = ChunkRef(name)
    engine.load(ref)
    written = list(engine.generate(ref, "gen", SHORT, 9))
    feed, single = list(SHORT), []
    for _ in range(9):
        single.append(engine.run(ref, "single", tokens=feed).tokens[0])
        feed = [single[-1]]
    assert written == single
    stopped = list(engine.generate(ref, "stop", SHORT, 9, stop={written[3]}))
    assert stopped == written[:written.index(written[3]) + 1]
    taken = []
    for token in engine.generate(ref, "cancel", SHORT, 9):
        taken.append(token)
        if len(taken) == 2:
            break
    assert engine.tokens_read(ref, "cancel") == len(SHORT) + 1  # the token written last has not been read back


class ToldTheAnswer:
    """Guesses for a test: it is told the answer, and guesses it right except for every ``wrong``-th guess."""

    def __init__(self, prompt, answer, wrong, many=5):
        self.prompt, self.answer, self.wrong, self.many, self.made = len(prompt), list(answer), wrong, many, 0

    def of(self, tokens, costs):
        self.text = list(tokens)
        return self

    def add(self, tokens):
        self.text.extend(tokens)

    def offer(self, room):
        at = len(self.text) - self.prompt
        guessed = self.answer[at:at + min(self.many, room)]
        for i in range(len(guessed)):
            self.made += 1
            if self.wrong and self.made % self.wrong == 0:
                guessed[i] = (guessed[i] + 1) % VOCAB
        return guessed, 1.0 + len(guessed)  # (and how many tokens it expects the pass to write for a pass of one's time: all of them)

    def held(self, guessed, held):
        pass


def until_refused(writing):
    """What a job writes until the engine refuses to go on for want of room."""
    written = []
    with pytest.raises(EngineError, match="no room"):
        for token in writing:
            written.append(token)
    return written


@pytest.mark.parametrize("core", CORES)
def test_a_job_whose_next_tokens_are_guessed_writes_what_it_writes_without(core, files):
    """Guesses read along with the last token: whatever is guessed (all right, all wrong, some of each), what is
    written is what single passes write; fewer passes are taken where guesses hold; and wherever the writing
    ends (a stop token, the most asked for, a caller that stops listening) the job has read all but the last
    token written, as if it had been written a token at a time."""
    name, prompt = AS_USED, LONG[:9]
    ref = ChunkRef(name)
    plain = WholeEngine(locate_in(files), CORES[core](), room=128, guesses=None)
    try:
        plain.load(ref)
        answer = list(plain.generate(ref, "a", prompt, 40))
        assert plain.guessed == {}
        to_the_end = until_refused(plain.generate(ref, "full", LONG[:100], 60))
        assert len(to_the_end) == 29  # the 128th place is the last there is room for
    finally:
        plain.close()
    for wrong in (0, 1, 3):
        engine = WholeEngine(locate_in(files), CORES[core](), room=128, guesses=ToldTheAnswer(prompt, answer, wrong))
        try:
            engine.load(ref)
            assert list(engine.generate(ref, "a", prompt, 40)) == answer, wrong
            assert engine.tokens_read(ref, "a") == len(prompt) + 39
            assert engine.guessed["tokens"] == 39 and engine.guessed["passes"] == (39 if wrong == 1 else engine.guessed["passes"])
            if wrong == 0:
                assert engine.guessed["passes"] <= 8 and engine.guessed["held"] == engine.guessed["guessed"] > 0
            if wrong == 3:
                assert 8 < engine.guessed["passes"] < 39 and 0 < engine.guessed["held"] < engine.guessed["guessed"]
            # a token it stops at, in the middle of what a pass would have written
            stop = answer[7]
            first = answer.index(stop)
            assert list(engine.generate(ref, "b", prompt, 40, stop={stop})) == answer[:first + 1]
            assert engine.tokens_read(ref, "b") == len(prompt) + first
            # no more than asked for
            assert list(engine.generate(ref, "c", prompt, 10)) == answer[:10]
            assert engine.tokens_read(ref, "c") == len(prompt) + 9
            # a caller that stops listening: the job stands where a token at a time would have left it, and goes on from there
            writing = engine.generate(ref, "d", prompt, 40)
            assert [next(writing) for _ in range(6)] == answer[:6]
            writing.close()
            assert engine.tokens_read(ref, "d") == len(prompt) + 5 and not engine._ahead  # taken back there and then, not when someone next looks
            assert engine.run(ref, "d", tokens=[answer[5]]).tokens[0] == answer[6]
            # someone else looks at the job in the middle of what a pass wrote: it stands where a token at a time
            # would have left it, what is handed over goes on from there, and the writing itself goes on to the same end
            writing = engine.generate(ref, "f", prompt, 40)
            assert [next(writing) for _ in range(4)] == answer[:4]
            assert engine.tokens_read(ref, "f") == len(prompt) + 3
            engine.import_state(ref, "g", engine.export_state(ref, "f"))
            assert engine.tokens_read(ref, "g") == len(prompt) + 3
            assert engine.run(ref, "g", tokens=[answer[3]]).tokens[0] == answer[4]
            assert list(writing) == answer[4:]
            assert engine.tokens_read(ref, "f") == len(prompt) + 39
            # a job forgotten in the middle of what a pass wrote: nothing is left of it, and ending the writing says nothing
            writing = engine.generate(ref, "h", prompt, 40)
            assert [next(writing) for _ in range(4)] == answer[:4]
            engine.drop(ref, "h")
            assert not engine._ahead
            writing.close()
            assert engine.tokens_read(ref, "h") == 0 and "h" not in engine._chunks[ref].jobs
            # tokens taken back by someone else in the middle: the job stands where they left it
            writing = engine.generate(ref, "i", prompt, 40)
            assert [next(writing) for _ in range(4)] == answer[:4]
            engine.rewind(ref, "i", 2)
            assert engine.tokens_read(ref, "i") == len(prompt) + 1
            writing.close()
            assert engine.tokens_read(ref, "i") == len(prompt) + 1
            assert engine.run(ref, "i", tokens=answer[1:4]).tokens[0] == answer[4]
            # room for only so many: it guesses no further than can be read, and is refused where a token at a time is
            engine._guesses = ToldTheAnswer(LONG[:100], to_the_end, wrong)
            assert until_refused(engine.generate(ref, "e", LONG[:100], 60)) == to_the_end
            assert engine.tokens_read(ref, "e") == 128
        finally:
            engine.close()


def test_weights_a_way_takes_however_few_the_positions_are_kept_once(exported):  # noqa: F811
    """Where the way a product is laid out for takes calls of one position too, nothing reads the weights as they
    come, a row after another, and they are not kept: a layer takes about half the room. Where the own sums are
    still asked (the way starts at more positions), both are kept. Both read what the reference reads."""
    from fjotur.engines.whole import forward

    arrays, reference = exported[AS_USED], integer_spec.Reference(exported[AS_USED])
    core = Processor((2, 3))
    try:
        once = core.open(arrays)
        if once.way is None:
            pytest.skip("this processor has no way of summing that takes these weights laid out")
        twice = forward.Whole(arrays, core.lib, core.threads, room=1, way=once.way, handle=once.handle, from_=4, pool=core.pool, pieces=[])
        for whole in (once, twice):
            for piece in ["table", "scores", *range(whole.layers)]:
                whole.hold(piece)
                assert whole.held(piece) == whole.room_for(piece)
        assert once.laid_only and not twice.laid_only
        for short in ("q", "k", "v", "o", "gate", "up", "down"):
            assert getattr(once.made[0], short).laid and not getattr(once.made[0], short).w, short
            assert getattr(twice.made[0], short).laid and getattr(twice.made[0], short).w, short
        assert not once.model.scores.w and twice.model.scores.w  # these models' scores have weights of their own
        weights = sum(int(np.prod(once.shapes[f"0.{short}.w"])) for short in ("q", "k", "v", "o", "gate", "up", "down"))
        assert twice.held(0) - once.held(0) == weights  # a byte a weight less: the copy as they come
        assert twice.held("scores") - once.held("scores") == int(np.prod(once.shapes["head.w"]))
        with torch.no_grad():
            want = reference.forward(LONG[:12], at=list(range(12))).numpy()
        for whole in (once, twice):
            job, rows = whole.job(16), []
            for size in (1, 1, 2, 3, 5):  # one position, and several
                rows += list(whole.part(job, tokens=list(LONG[len(rows):len(rows) + size]), wanted=size, scores=True)[1])
            assert np.array_equal(np.stack(rows), want)
    finally:
        core.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="a card's own kernels are made on a card")
def test_a_card_has_its_own_kernel_for_one_positions_sums(exported):  # noqa: F811
    """Where there is a card, one position's sums go by the kernel written by hand unless that is said not to be
    wanted: if it could not be made (it is compiled by a function PyTorch keeps private), this says so, and
    the sums do not quietly go the slower way. On NVIDIA's cards the kernels for several positions at once stand
    before it, and hand on to it what is not theirs."""
    from fjotur.engines.whole.card_own import OwnKernels
    from fjotur.engines.whole.card_several import SeveralAtOnce

    core = card.Card("cuda")
    model = core.open(exported[AS_USED])
    by_hand = model.own.own if isinstance(model.own, SeveralAtOnce) else model.own
    assert isinstance(by_hand, OwnKernels) and card.Card("cuda", own=None).open(exported[AS_USED]).own is None


@pytest.mark.parametrize("laid", [None, ...], ids=["models loaded", "models mapped"])
def test_a_processor_can_time_itself_for_its_threads(files, exported, laid):  # noqa: F811
    """A core told the most threads it may use, and not how many: with the first model it holds whole it times
    itself and takes what was fastest, for that model and every one after; what it computes is the same. A core
    given its threads keeps them, and a model held in part settles nothing."""
    name = AS_USED
    reference = integer_spec.Reference(exported[name])
    core = Processor(most=3, **({} if laid is ... else {"laid": laid}))
    engine = WholeEngine(locate_in(files), core, room=128, guesses=None)
    try:
        engine.load(ChunkRef(SHORT_RUNS, FRONT))
        assert core.timed is None and core.threads == (6, 8)  # a part of a model: nothing to time itself on
        ref = ChunkRef(name)
        engine.load(ref)
        one, several = core.threads
        assert core.timed is not None and {one, several} <= {2, 3} and set(core.timed[0]) == {2, 3}
        for model in engine._models.values():  # the model it timed itself on, and the one opened before
            assert (model.whole.model.threads_one, model.whole.model.threads) == (one, several)
        out = engine.run(ref, "a", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(scores(out), wanted(reference, SHORT, list(range(len(SHORT)))))
        timed = core.timed
        engine.load(ChunkRef(UNEVEN))
        assert core.timed is timed  # once
        assert engine._models[next(key for key in engine._models if "24" in str(key))].whole.model.threads == several
    finally:
        engine.close()
    given = Processor((2, 3))
    engine = WholeEngine(locate_in(files), given, room=128)
    try:
        engine.load(ChunkRef(name))
        assert given.timed is None and given.threads == (2, 3)
    finally:
        engine.close()


def test_a_device_can_be_started_to_write_one_token_a_pass(files):
    """The device's entry: where nothing is said its engine guesses, and --one-token-a-pass turns that off."""
    import argparse

    from fjotur import serve
    from fjotur.engines.guessing import FromTheText

    def started(**said):
        asked = {"engine": "whole", "dtype": None, "whole_models": str(files), "device": None, "card_weights": None, "card_separate_steps": False,
                 "threads": "2,3", "node": None, "one_token_a_pass": False, "context": 2048, **said}
        return serve._engine(argparse.Namespace(**asked))

    for said, guesses in (({}, True), ({"one_token_a_pass": True}, False)):
        engine = started(**said)
        try:
            assert isinstance(engine._guesses, FromTheText) if guesses else engine._guesses is None
            ref = ChunkRef(AS_USED.replace(" ", "_").replace(",", ""))  # the entry finds a model's file by its name alone
            engine.load(ref)
            list(engine.generate(ref, "a", LONG[:9], 12))
            assert bool(engine.guessed) == guesses
        finally:
            engine.close()


@pytest.mark.parametrize("core", CORES)
@pytest.mark.parametrize("name", [SHORT_RUNS, AS_USED])
def test_of_tokens_that_score_alike_the_first_is_the_best(core, name, exported, tmp_path):  # noqa: F811
    """Two tokens whose rows of the table are the same always score the same. Where they score best, the one
    with the lower number is the token chosen: with scores asked for and without, alone and in a shared pass."""
    arrays = dict(exported[name])
    table, shifts = ("head.w", "head.f") if "head.w" in arrays else ("embed.w", "embed.f")
    reference = integer_spec.Reference(exported[name])
    for length in range(6, 40):  # a text after which the best token is not the lowest one that the text leaves alone
        prompt = LONG[:length]
        with torch.no_grad():
            best = int(reference.forward(prompt).argmax())
        lower = next(token for token in range(VOCAB) if token not in prompt)
        if lower < best:
            break
    else:
        pytest.skip("no such text among these")
    for key in (table, shifts):
        arrays[key] = arrays[key].copy()
        arrays[key][lower] = arrays[key][best]
    np.savez(tmp_path / "alike.npz", **arrays)
    engine = WholeEngine(lambda weights: tmp_path / "alike.npz", CORES[core](), room=64, guesses=None)
    try:
        ref = ChunkRef("alike")
        engine.load(ref)
        out = engine.run(ref, "a", tokens=prompt, with_scores=True)
        row = scores(out)[0]
        assert row[lower] == row[best] == row.max()
        assert out.tokens[0] == lower
        assert engine.run(ref, "b", tokens=prompt).tokens[0] == lower
        whole = engine._chunks[ref].source.whole
        if hasattr(whole, "together"):  # and in a pass two jobs share
            jobs = [whole.job(64), whole.job(64)]
            for job in jobs:
                whole.part(job, tokens=list(prompt[:-1]))
            assert whole.together(jobs, [prompt[-1], prompt[-1]]) == [lower, lower]
    finally:
        engine.close()


def the_best(tokens):
    """What jobs ask a shared pass for when each takes its best-scoring token: by job, the token it read last and that."""
    return {job: (token, Sampling()) for job, token in tokens.items()}


def drawn_by_the_reference(reference, text, sampling):
    """The token the reference draws after ``text``: from its scores at the last position, by the number for it."""
    with torch.no_grad():
        row = reference.forward(text)
    return integer_spec.sampled([int(score) for score in row.reshape(-1).tolist()], integer_spec.temperature_of(sampling.temperature),
                                integer_spec.drawn(sampling.seed, len(text) - 1))


def test_a_token_drawn_by_chance_is_the_one_the_reference_draws_however_it_is_asked_for(held, files):
    """With a temperature and a seed, the token after a position is drawn: from that position's scores, by a number
    that depends on the seed and the position alone. Every core's engine draws the reference's token: a token at a
    time; when the text is read again in one pass (as a device checking an answer does); by passes that guess
    ahead; and in passes several jobs share, each with a seed and a temperature of its own, beside one that
    takes the best. Another seed draws another text; taking the best is as it was."""
    engine, name, reference = held
    ref = ChunkRef(name)
    engine.load(ref)
    sampling, prompt = Sampling(1.3, seed=987654321012), list(LONG[:9])
    text, wrote = list(prompt), []
    out = engine.run(ref, "a token at a time", tokens=prompt, sampling=sampling)
    for _ in range(10):
        assert out.tokens[0] == drawn_by_the_reference(reference, text, sampling), len(text)
        wrote.append(out.tokens[0])
        text.append(out.tokens[0])
        out = engine.run(ref, "a token at a time", tokens=[text[-1]], sampling=sampling)
    best = [engine.run(ref, "the best", tokens=prompt).tokens[0]]
    for _ in range(9):
        best.append(engine.run(ref, "the best", tokens=[best[-1]]).tokens[0])
    other = list(engine.generate(ref, "another seed", prompt, 10, Sampling(1.3, seed=5)))
    assert wrote != best and wrote != other  # (ten draws at a temperature above 1: the same ten by another way would be a wonder)
    # read again in one pass: the same token at every position, and at the last ones alone
    assert list(engine.run(ref, "read again", tokens=text[:-1], last=10, sampling=sampling).tokens) == wrote
    assert list(engine.run(ref, "the end of it", tokens=text[:-1], last=3, sampling=sampling).tokens) == wrote[-3:]
    # by passes that guess ahead (the engine's own guessing, where it has any), and gathered into shared passes
    assert list(engine.generate(ref, "guessing", prompt, 10, sampling)) == wrote
    assert list(engine.generate(ref, "gathered", prompt, 10, sampling, shared=True)) == wrote
    # several jobs in one pass, each choosing its own way: what each is given is what it is given alone
    ways = [sampling, Sampling(0.4, seed=1), None, Sampling(2.5, seed=2**53 - 1), None, Sampling(1.3, seed=987654321012)]
    prompts = [list(LONG[at:at + 4 + 3 * at]) for at in range(len(ways))]
    alone = []
    for at, (way, start) in enumerate(zip(ways, prompts)):
        tokens = [engine.run(ref, f"alone {at}", tokens=start, sampling=way or Sampling()).tokens[0]]
        for _ in range(5):
            tokens.append(engine.run(ref, f"alone {at}", tokens=[tokens[-1]], sampling=way or Sampling()).tokens[0])
        alone.append(tokens)
    together = [[engine.run(ref, f"together {at}", tokens=start, sampling=way or Sampling()).tokens[0]] for at, (way, start) in enumerate(zip(ways, prompts))]
    for _ in range(5):
        answers = engine._write_together(ref, {f"together {at}": (tokens[-1], way or Sampling()) for at, (way, tokens) in enumerate(zip(ways, together))})
        for at, tokens in enumerate(together):
            assert not isinstance(answers[f"together {at}"], Exception), answers[f"together {at}"]
            tokens.append(answers[f"together {at}"])
    assert together == alone
    # the scores given with a drawn token are the scores it was drawn from
    out = engine.run(ref, "with scores", tokens=prompt, sampling=sampling, with_scores=True)
    assert out.tokens[0] == wrote[0] and np.array_equal(scores(out), wanted(reference, prompt, [len(prompt) - 1]))


def test_the_engines_chooser_is_the_references_on_rows_of_every_kind():
    """``chance``: the number drawn, the table of weights, the temperature taken and the token chosen, each against
    the reference's own words: rows with equal best scores, rows spread far past what weighs anything, temperatures
    from next to nothing to hundreds, seeds and positions at their ends."""
    assert chance.weights().tolist() == integer_spec.weights()
    assert all(chance.drawn(seed, position) == integer_spec.drawn(seed, position)
               for seed in (0, 1, 2**53 - 1, 123456789012, 2**64 - 1) for position in (0, 1, 2047, 2**32 + 5, 2**64 - 1))
    for seed, position in ((-1, 0), (2**64, 0), (0, -1), (0, 2**64)):
        with pytest.raises(ValueError):
            chance.drawn(seed, position)
    made, differ = np.random.default_rng(4), 0
    for vocab, spread in ((50, 40000), (301, 3000), (2000, 200000), (301, 8), (64, 2**23 - 1)):
        for trial in range(12):
            row = made.integers(-spread, spread, vocab).astype(np.int32)
            if trial % 3 == 0:
                row[made.integers(0, vocab, 3)] = row.max()  # several best scores
            for given in (0.7, 1.0, 0.01, 5.0, 1e-9, 300.0, 1023.9, 1e30):
                temperature, seed, position = integer_spec.temperature_of(given), int(made.integers(0, 2**53)), int(made.integers(0, 4096))
                assert chance.temperature_of(given) == temperature
                differ += chance.chosen(row[None], temperature, seed, [position])[0] != integer_spec.sampled([int(score) for score in row], temperature,
                                                                                                               integer_spec.drawn(seed, position))
    assert differ == 0
    rows = made.integers(-3000, 3000, (5, 301)).astype(np.int32)  # several rows at once: each by its own position's number
    assert chance.chosen(rows, 1024, 7, [3, 4, 5, 6, 7]) == [chance.chosen(row[None], 1024, 7, [3 + at])[0] for at, row in enumerate(rows)]
    for bad in (0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            chance.temperature_of(bad)
    # a card draws on the card, by sums of its own: the same tokens, many rows at once, each row its own way
    for vocab, spread in ((301, 3000), (2000, 200000), (64, 2**23 - 1), (50, 2**31 - 1)):
        rows = made.integers(-spread, spread, (3 * card.DRAWN_AT_ONCE + 5, vocab)).astype(np.int32)
        rows[::4, made.integers(0, vocab, 3)] = rows.max()  # several best scores in some rows
        how = [(integer_spec.temperature_of((0.7, 1.0, 0.01, 5.0, 1e-9, 300.0, 1e30)[at % 7]), int(made.integers(0, 2**53))) for at in range(len(rows))]
        positions = [int(made.integers(0, 4096)) for _ in rows]
        want = [integer_spec.sampled([int(score) for score in row], temperature, integer_spec.drawn(seed, position))
                for row, (temperature, seed), position in zip(rows, how, positions)]
        for device in ("cpu", *(["cuda"] if torch.cuda.is_available() else [])):  # (a card's sums are the card's own program)
            on_card = card.Card(device)
            assert on_card.drawn(torch.from_numpy(rows).to(device), how, positions) == want, device
            assert on_card.drawn(torch.from_numpy(rows).to(device, torch.int64)[:1], how[:1], positions[:1]) == want[:1]
    hot = [1023.0, 1023.9995, 1023.9996, 1024.0, 1e30, 1.7e308]  # up to the most, and no further
    assert [chance.temperature_of(given) for given in hot] == [integer_spec.temperature_of(given) for given in hot] == [1047552, 1048575, 2**20, 2**20, 2**20, 2**20]


def test_what_it_does_not_do_it_refuses(held, files):
    engine, name, reference = held
    ref = ChunkRef(name)
    with pytest.raises(EngineError):
        engine.run(ref, "early", tokens=SHORT)  # not loaded
    engine.load(ref)
    with pytest.raises(EngineError):
        engine.load(ref)
    for bad in (dict(), dict(tokens=SHORT, last=len(SHORT) + 1), dict(tokens=[VOCAB]),
                dict(hidden=Array((1, 2, WIDTH), "int32", bytes(8 * WIDTH))), dict(tokens=LONG[:129])):
        with pytest.raises(EngineError):
            engine.run(ref, "refused", **bad)
    assert engine.tokens_read(ref, "refused") == 0
    back = ChunkRef(name, BACK)
    engine.load(back)
    for bad in (Array((1, 2, WIDTH), "float32", bytes(8 * WIDTH)), Array((1, 2, WIDTH + 1), "int32", bytes(8 * (WIDTH + 1))),
                Array((1, 1, WIDTH), "int32", np.full(WIDTH, 2**24, dtype=np.int32).tobytes())):
        with pytest.raises(EngineError):
            engine.run(back, "refused", hidden=bad)
    for other in (ChunkRef("no such model"), ChunkRef(name, quantization="4bit"), ChunkRef(name, compute_dtype="float32"), ChunkRef(name, version="trained")):
        with pytest.raises(EngineError):
            engine.load(other)
    engine.run(ref, "full", tokens=LONG[:128])
    with pytest.raises(EngineError):
        engine.run(ref, "full", tokens=[1])  # no room left
    assert engine.tokens_read(ref, "full") == 128


def test_memory_is_what_is_held_and_shared_pieces_count_once(held):
    engine, name, reference = held
    whole, front, back = ChunkRef(name, WHOLE), ChunkRef(name, FRONT), ChunkRef(name, BACK)
    assert engine.used_bytes() == 0
    alone = {ref: engine.bytes_together([ref]) for ref in (whole, front, back)}  # asked before anything is loaded
    assert engine.used_bytes() == 0 and alone[front] < alone[whole] and alone[back] < alone[whole]
    assert engine.load(front) == alone[front] == engine.used_bytes()
    added = engine.load(back)
    assert engine.used_bytes() == alone[front] + added == engine.bytes_together([front, back]) == alone[whole]
    assert engine.load(whole) == 0 and engine.used_bytes() == alone[whole]  # nothing it needs is new
    engine.run(whole, "job", tokens=SHORT)
    assert engine.job_bytes(whole, "job") > 0 and engine.job_bytes(whole, "nobody") == 0
    assert engine.take_back_bytes(whole, "job") == 0  # (layers that look back keep every position anyway)
    engine.drop(whole, "job")
    engine.drop(whole, "nobody")
    assert engine.job_bytes(whole, "job") == 0 and engine.tokens_read(whole, "job") == 0
    engine.unload(whole)
    assert engine.used_bytes() == alone[whole]  # the two parts still need every piece
    engine.unload(back)
    assert engine.used_bytes() == alone[front]
    engine.unload(front)
    assert engine.used_bytes() == 0
    with pytest.raises(EngineError):
        engine.unload(front)
    engine.load(whole)  # and it reads again after everything was let go
    assert list(engine.run(whole, "again", tokens=SHORT).tokens) == [int(wanted(reference, SHORT, [len(SHORT) - 1])[0].argmax())]


def test_what_it_says_it_computes_goes_by_what_the_file_holds(files, exported, tmp_path):  # noqa: F811
    one, two = (WholeEngine(locate, card.Card("cpu")) for locate in (locate_in(files), lambda weights: tmp_path / "again.npz"))  # whatever computes
    try:
        np.savez(tmp_path / "again.npz", **dict(reversed(list(exported[SHORT_RUNS].items()))))  # the same numbers, written another way
        said = one.numerics(ChunkRef(SHORT_RUNS))
        assert said == two.numerics(ChunkRef("whatever it is called there")) and said[0] == "whole numbers"
        assert said != one.numerics(ChunkRef(AS_USED)) and one.used_bytes() == 0  # and nothing was loaded to say so
        with pytest.raises(EngineError):
            one.numerics(ChunkRef("no such model"))
    finally:
        one.close()
        two.close()


@pytest.mark.parametrize("name", NAMES)
def test_a_model_laid_out_beside_its_file_is_mapped_and_not_loaded(files, exported, name):  # noqa: F811
    """A processor's core finds the model laid out next to the file of its numbers and maps it: what it computes,
    what it says the numbers hold and how the pieces are counted are as when it is loaded; nothing is laid out."""
    from fjotur.engines.whole import forward

    reference = integer_spec.Reference(exported[name])
    ref, front = ChunkRef(name), ChunkRef(name, FRONT)
    mapped, loaded = (WholeEngine(locate_in(files), core, room=128) for core in (Processor((2, 3)), Processor((2, 3), laid=None)))
    try:
        assert mapped.bytes_together([ref]) > mapped.bytes_together([front]) > 0 and mapped.used_bytes() == 0
        whole = mapped._models[(name, "", "", "base")].whole
        assert isinstance(whole, forward.Mapped) and not whole.kept
        assert mapped.numerics(ref) == loaded.numerics(ref)  # said by the file laid out, and the same as the numbers read through
        took = mapped.load(front)
        assert took == mapped.used_bytes() == mapped.bytes_together([front]) and whole.kept == {0, "table"}
        assert mapped.load(ref) == mapped.used_bytes() - took and mapped.used_bytes() == mapped.bytes_together([ref, front])
        assert mapped.used_bytes() <= forward.beside(locate_in(files)(name)).stat().st_size  # the pieces are parts of the file
        loaded.load(ref)
        assert isinstance(loaded._models[(name, "", "", "base")].whole, forward.Whole)
        for engine in (mapped, loaded):
            out = engine.run(ref, "a", tokens=SHORT, last=len(SHORT), with_scores=True)
            assert np.array_equal(scores(out), wanted(reference, SHORT, list(range(len(SHORT)))))
        assert whole.went() == loaded._models[(name, "", "", "base")].whole.went()
        mapped.unload(ref)
        assert mapped.used_bytes() == took and whole.kept == {0, "table"}
        mapped.unload(front)
        assert mapped.used_bytes() == 0 and not whole.kept
        mapped.load(ref)  # and it reads again after everything was let go
        assert list(mapped.run(ref, "b", tokens=SHORT).tokens) == [int(wanted(reference, SHORT, [len(SHORT) - 1])[0].argmax())]
    finally:
        mapped.close()
        loaded.close()


def older(path, than):
    import os

    os.utime(path, ns=(than.stat().st_mtime_ns - 10**9,) * 2)


def not_a_model(folder, core, numbers, exported):  # noqa: F811
    forward_beside(numbers).write_bytes(b"something else" * 1000)


def laid_out_before_the_numbers(folder, core, numbers, exported):  # noqa: F811
    older(forward_beside(numbers), numbers)


def laid_out_to_start_elsewhere(folder, core, numbers, exported):  # noqa: F811
    from fjotur.engines.whole import holds

    from fjotur.engines.whole import forward

    arrays = exported[AS_USED]
    usual = core.open(arrays)
    handle = dict((found.name, handle) for found, handle in forward.ways_here(core.lib, forward.run_of(arrays)))[usual.way.name]
    whole = forward.Whole(arrays, core.lib, core.threads, way=usual.way, handle=handle, from_=usual.way.from_ + 7, pool=core.pool,
                          below=forward.below_of(core.lib, arrays, usual.way))  # as a loader that starts the way at more positions would
    image.write(whole, forward_beside(numbers), holds.of(arrays))


def not_saying_what_it_holds(folder, core, numbers, exported):  # noqa: F811
    whole = core.open(exported[AS_USED])
    for piece in [*range(whole.layers), "table", "scores"]:
        whole.hold(piece)
    image.write(whole, forward_beside(numbers))


def forward_beside(numbers):
    from fjotur.engines.whole import forward

    return forward.beside(numbers)


@pytest.mark.parametrize("spoiled, said", [(not_a_model, "not a model laid out"), (laid_out_before_the_numbers, "older than"),
                                            (laid_out_to_start_elsewhere, "laid out here now it would say"), (not_saying_what_it_holds, "does not say what")],
                         ids=lambda value: value.__name__.replace("_", " ") if callable(value) else None)
def test_a_laid_out_file_that_is_not_what_would_be_laid_out_now_is_said_and_not_used(exported, tmp_path, spoiled, said):  # noqa: F811
    """What lies beside a model's numbers may be anything: a file of something else, one laid out before the
    numbers were written again, one a loader with other settings wrote, one that cannot say which numbers it
    is of. None is computed from: the reason is said and the model is loaded from its numbers, as if no such
    file were there."""
    from fjotur.engines.whole import forward

    name, numbers = AS_USED, tmp_path / "model.npz"
    np.savez(numbers, **exported[name])
    core = Processor((2, 3))
    if core.open(exported[name]).way is None:
        pytest.skip("this processor's products go no way that weights are laid out for")
    image.lay(core, numbers)
    engine, ref = WholeEngine(lambda weights: numbers, core, room=128), ChunkRef(name)
    try:
        engine.load(ref)
        assert isinstance(engine._models[(name, "", "", "base")].whole, forward.Mapped)  # as it was written, it is used
        engine.unload(ref)
        engine._forget((name, "", "", "base"))
        spoiled(tmp_path, core, numbers, exported)
        with pytest.warns(UserWarning, match=said):
            engine.load(ref)
        assert isinstance(engine._models[(name, "", "", "base")].whole, forward.Whole)
        out = engine.run(ref, "a", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(scores(out), wanted(integer_spec.Reference(exported[name]), SHORT, list(range(len(SHORT)))))
    finally:
        engine.close()


def test_a_file_laid_out_from_other_numbers_is_not_passed_off_as_the_models(exported, tmp_path):  # noqa: F811
    """A file laid out from other numbers of the same shape cannot be told from the right one by looking at it.
    What a device says it computes is therefore what the file it computes from says: with such a file beside
    the model, it says the other numbers, and whoever sets devices against each other sees it. And where the
    model's own numbers were read through before the file came to lie there, it is found out and not used."""
    from fjotur.engines.whole import forward

    name, numbers, other = AS_USED, tmp_path / "model.npz", tmp_path / "other.npz"
    changed = dict(exported[name])
    changed["0.q.w"] = changed["0.q.w"].copy()
    changed["0.q.w"][0, 0] += 1 if changed["0.q.w"][0, 0] < 127 else -1
    np.savez(other, **changed)
    np.savez(numbers, **exported[name])
    ref, key = ChunkRef(name), (name, "", "", "base")
    core = Processor((2, 3))
    plain = WholeEngine(lambda weights: numbers, Processor((2, 3), laid=None), room=128)
    theirs = WholeEngine(lambda weights: other, Processor((2, 3), laid=None), room=128)
    asked, first = (WholeEngine(lambda weights: numbers, core, room=128) for _ in range(2))
    try:
        assert asked.numerics(ref) == plain.numerics(ref) != theirs.numerics(ref)  # nothing laid out yet: the numbers are read through
        asked._forget(key)
        image.lay(core, other, to=forward.beside(numbers))  # the other numbers, laid out beside this model's
        with pytest.warns(UserWarning, match="other numbers"):
            asked.load(ref)
        assert isinstance(asked._models[key].whole, forward.Whole) and asked.numerics(ref) == plain.numerics(ref)
        out = asked.run(ref, "a", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(scores(out), wanted(integer_spec.Reference(exported[name]), SHORT, list(range(len(SHORT)))))
        assert first.numerics(ref) == theirs.numerics(ref)  # one that never read the numbers says what it computes from
        assert isinstance(first._models[key].whole, forward.Mapped)
    finally:
        for engine in (asked, first):  # the two share a core, which the others' closing does not touch
            engine._chunks.clear()
            for model in engine._models.values():
                model.close()
            engine._models.clear()
        plain.close()
        theirs.close()
        core.close()


def test_what_a_laid_out_model_holds_is_said_without_reading_its_numbers_through(files, monkeypatch):
    """A device is asked what it computes before it is asked to load anything. With the model laid out, the file
    says it: the numbers (as large as the model) are not read through to answer."""
    from fjotur.engines.whole import forward, holds

    ref = ChunkRef(AS_USED)
    plain = WholeEngine(locate_in(files), Processor((2, 3), laid=None), room=128)
    engine = WholeEngine(locate_in(files), Processor((2, 3)), room=128)
    try:
        read_through = plain.numerics(ref)

        def never(arrays):
            raise AssertionError("the model's numbers were read through")

        monkeypatch.setattr(holds, "of", never)
        assert engine.numerics(ref) == read_through and engine.used_bytes() == 0
        assert isinstance(engine._models[(AS_USED, "", "", "base")].whole, forward.Mapped)
        engine.load(ref)
        assert engine.numerics(ref) == read_through
    finally:
        plain.close()
        engine.close()


def test_a_model_is_laid_out_again_while_a_device_computes_from_the_old_file(exported, tmp_path):  # noqa: F811
    """Where the system lets a mapped file be replaced, the device goes on with the one it has and the next to
    open finds the new one; where it does not (Windows), the old file stays and laying out says what to do. The
    folder's name is not ASCII: a path is a path."""
    import sys

    from fjotur.engines.whole import forward

    folder = tmp_path / "模型"
    folder.mkdir()
    name, numbers = AS_USED, folder / "model.npz"
    np.savez(numbers, **exported[name])
    core, ref = Processor((2, 3)), ChunkRef(name)
    image.lay(core, numbers)
    engine = WholeEngine(lambda weights: numbers, core, room=128)
    try:
        engine.load(ref)
        assert isinstance(engine._models[(name, "", "", "base")].whole, forward.Mapped)
        if sys.platform == "win32":
            with pytest.raises(OSError, match="stop the device"):
                image.lay(core, numbers)
        else:
            image.lay(core, numbers)
        assert [path.name for path in sorted(folder.iterdir())] == ["model.img", "model.npz"]  # nothing half written is left
        out = engine.run(ref, "a", tokens=SHORT, last=len(SHORT), with_scores=True)
        assert np.array_equal(scores(out), wanted(integer_spec.Reference(exported[name]), SHORT, list(range(len(SHORT)))))
    finally:
        engine.close()


def test_a_mixture_as_a_device_opens_it_goes_the_ways_a_device_goes(exported_mixture):  # noqa: F811
    """Opened as a device opens a model (the way this processor is best at for many positions, another below it
    where it has one): an expert given one position and an expert given many go different ways, and the whole
    numbers are the reference's either way."""
    arrays = exported_mixture[MIXTURE]
    core = Processor((2, 3))
    whole = core.open(arrays)
    for piece in [*range(whole.layers), "table", "scores"]:
        whole.hold(piece)
    reference = integer_spec.Reference(arrays)
    with torch.no_grad():
        want = reference.forward(LONG[:140], at=list(range(140))).numpy()
    whole.tally()
    job = whole.job(160)
    one = np.concatenate([whole.part(job, tokens=[token], scores=True)[1] for token in LONG[:20]])
    _, many = whole.part(job, tokens=LONG[20:140], wanted=120, scores=True)
    assert np.array_equal(one, want[:20]) and np.array_equal(many, want[20:])
    done = {how for how, count in whole.tally().items() if count}
    assert done == {found.name for found in (whole.way, whole.below) if found} or (not whole.way and done == {"own"})
    core.close()


def written_together(engine, ref, prompts, rounds):
    """Each job's prompt read, then ``rounds`` tokens of each, every round asked for in one go: by job, what it wrote."""
    token = {f"job {at}": engine.run(ref, f"job {at}", tokens=list(prompt)).tokens[0] for at, prompt in enumerate(prompts)}
    written = {job: [first] for job, first in token.items()}
    for _ in range(rounds):
        answers = engine._write_together(ref, the_best(token))
        for job, answer in answers.items():
            assert not isinstance(answer, Exception), answer
            written[job].append(answer)
        token = answers
    return written


def written_alone(engine, ref, prompts, rounds):
    written = {}
    for at, prompt in enumerate(prompts):
        token = engine.run(ref, f"job {at}", tokens=list(prompt)).tokens[0]
        written[f"job {at}"] = [token]
        for _ in range(rounds):
            token = engine.run(ref, f"job {at}", tokens=[token]).tokens[0]
            written[f"job {at}"].append(token)
    return written


MANY = [LONG[start % 200:start % 200 + 1 + (7 * start) % 30] for start in range(0, 40 * 5, 5)]  # forty prompts of 1 to 30 tokens


@pytest.mark.parametrize("kept", [None, card.computed_again], ids=["step by step", "passes kept"])
def test_many_more_jobs_than_sixteen_share_a_pass_and_keep_their_places(files, kept):
    """Forty jobs of different lengths writing at once on a card's core: one pass for all of them, each job's
    tokens what it writes alone, and none put out of its place for another."""
    ref = ChunkRef(AS_USED)
    alone = WholeEngine(locate_in(files), card.Card("cpu", kept=kept), room=128, guesses=None)
    shared = WholeEngine(locate_in(files), card.Card("cpu", kept=kept), room=128, guesses=None)
    try:
        alone.load(ref)
        shared.load(ref)
        want = written_alone(alone, ref, MANY, 6)
        assert written_together(shared, ref, MANY, 6) == want
        assert shared.together_sizes == {40: 6} and shared.apart == 0 and shared.halved == 0 and shared.reseated == 0
    finally:
        alone.close()
        shared.close()


def test_jobs_with_fewer_places_than_there_are_jobs_take_turns_and_it_shows(files):
    """A card that keeps room for ten jobs side by side, and twenty-five writing: passes of ten, jobs put out of
    their places for others (counted), and each job's tokens still what it writes alone."""
    ref = ChunkRef(AS_USED)
    alone = WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again), room=128, guesses=None)
    try:
        alone.load(ref)
        each = alone._models[(AS_USED, "", "", "base")].whole.job(128, 0, LAYERS, True, True).nbytes  # as a job starts: memory for 64 positions
        want = written_alone(alone, ref, MANY[:25], 5)
        shared = WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again, together=10 * each), room=128, guesses=None)
        try:
            shared.load(ref)
            assert written_together(shared, ref, MANY[:25], 5) == want
            assert set(shared.together_sizes) == {10, 5} and shared.apart == 0 and shared.reseated > 0
        finally:
            shared.close()
    finally:
        alone.close()


def test_a_pass_the_core_has_no_memory_for_is_computed_as_smaller_ones(files):
    """Where a core says it has no memory for a pass of so many jobs, the jobs are computed in two passes of half
    as many, and those in halves again if need be: counted, never each alone, and the tokens are the same."""
    ref, key = ChunkRef(AS_USED), (AS_USED, "", "", "base")
    alone = WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again), room=128, guesses=None)
    shared = WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again), room=128, guesses=None)
    try:
        alone.load(ref)
        shared.load(ref)
        whole = shared._models[key].whole
        together = whole.together

        def short_of_memory(jobs, tokens, **more):
            if len(jobs) > 6:
                raise MemoryError("the card has no memory of its own left for a pass of so many")
            return together(jobs, tokens, **more)

        whole.together = short_of_memory
        assert written_together(shared, ref, MANY[:20], 4) == written_alone(alone, ref, MANY[:20], 4)
        assert shared.together_sizes == {5: 16} and shared.halved == 12 and shared.apart == 0
    finally:
        alone.close()
        shared.close()


def test_a_card_says_in_words_that_a_pass_is_too_large_for_what_it_has_free(files, exported):  # noqa: F811
    """A pass's own working memory (what every job looks back over, and every job's scores) is asked of the card
    before the pass is made: one that does not fit is refused, saying so, with nothing read; the engine then
    computes it as smaller passes. A pass that is kept works in memory it holds already, and plays."""
    ref, key = ChunkRef(AS_USED), (AS_USED, "", "", "base")
    core = Told("cpu", kept=card.computed_again)
    engine = WholeEngine(locate_in(files), core, room=128, guesses=None)
    alone = WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again), room=128, guesses=None)
    try:
        engine.load(ref)
        alone.load(ref)
        whole = engine._models[key].whole
        jobs = [whole.job(128, 0, LAYERS, True, True) for _ in range(24)]
        for job, prompt in zip(jobs, MANY):
            whole.part(job, tokens=list(prompt))
        assert whole.seated(jobs[0]) == card.SEATED and whole.fits_together(jobs[0]) == card.TOGETHER[-1]
        whole.together(jobs, [1] * 24)  # with memory to spare, one pass
        core.left = card.LEFT_FREE + working(whole, 8, 64)  # room for a pass of eight that looks back a little, no more
        assert whole._choosing(32) < working(whole, 8, 64) < working(whole, 32, 64)
        assert whole.together(jobs, [1] * 24) is not None  # the pass that is kept: all it needs is room to choose the tokens
        core.left = card.LEFT_FREE + whole._choosing(32) - 1
        with pytest.raises(MemoryError, match="no memory of its own left for a pass of 32 jobs"):
            whole.together(jobs, [1] * 24)
        core.left = card.LEFT_FREE + working(whole, 8, 64)
        whole.recorded.clear()  # with nothing kept of it, it is to be made
        read = [job.read for job in jobs]
        with pytest.raises(MemoryError, match="no memory of its own left for a pass of 32 jobs looking back over 64 places"):
            whole.together(jobs, [1] * 24)
        assert [job.read for job in jobs] == read
        core.left -= 1  # a pass to be made needs all of it: what it and its scores take to be made, and choosing the tokens
        with pytest.raises(MemoryError, match="no memory of its own left for a pass of 8 jobs"):
            whole.together(jobs[:8], [1] * 8)
        core.left += 1
        assert whole.together(jobs[:8], [1] * 8) is not None
        for job in jobs:
            job.forget()
        core.left = 1 << 40
        want = written_alone(alone, ref, MANY[:24], 3)
        # The jobs come while the card has memory (one that came to a card this full would be turned away); then
        # something else takes it, and what is left is room for a pass of eight.
        token = {f"job {at}": engine.run(ref, f"job {at}", tokens=list(prompt)).tokens[0] for at, prompt in enumerate(MANY[:24])}
        written = {job: [first] for job, first in token.items()}
        core.left = card.LEFT_FREE + working(whole, 8, 64)
        engine.halved = 0
        for _ in range(3):
            token = engine._write_together(ref, the_best(token))
            assert not any(isinstance(answer, Exception) for answer in token.values()), token
            for job, answer in token.items():
                written[job].append(answer)
        assert written == want
        assert engine.halved > 0 and engine.apart == 0 and set(engine.together_sizes) <= {6, 8, 12}
        with pytest.raises(NoRoom, match="no memory of its own left for another job"):  # and one that comes now is turned away
            engine.run(ref, "late", tokens=list(MANY[0]))
    finally:
        engine.close()
        alone.close()


def test_a_pass_the_card_had_no_memory_for_is_not_tried_again_until_it_has_more(files):
    """A pass of many jobs that the card ran out of memory making costs the pass several times over and everything
    that was kept. So it is refused from then on without being tried, while the card has no more free than it had
    then; the engine goes by smaller passes meanwhile, which stay kept, and every job writes what it writes alone."""
    ref, key = ChunkRef(AS_USED), (AS_USED, "", "", "base")
    core = Told("cpu", kept=card.computed_again)
    core.left = 1 << 30
    engine = WholeEngine(locate_in(files), core, room=128, guesses=None)
    alone = WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again), room=128, guesses=None)
    try:
        engine.load(ref)
        alone.load(ref)
        whole = engine._models[key].whole
        through, tried = whole.through, []

        def no_more_than_eight(first, last, reads_tokens, given, rows, *by_table):
            if isinstance(rows, card._OfSeveralJobs):  # a pass several jobs share
                tried.append(len(given))
                if len(given) > 8:
                    raise torch.OutOfMemoryError("no memory for a pass of so many")
            return through(first, last, reads_tokens, given, rows, *by_table)

        whole.through = no_more_than_eight
        want = written_alone(alone, ref, MANY[:24], 6)
        assert written_together(engine, ref, MANY[:24], 6) == want
        large = [n for n in tried if n > 8]
        assert len(large) == 2 and set(large) == {32, 16}  # each tried once: twenty-four jobs, then the halves of twelve
        assert set(engine.together_sizes) == {6} and engine.halved > 6 and engine.apart == 0
        dropped = whole.forgot
        assert dropped == 2  # what was kept went with each pass that could not be made
        assert written_together(engine, ref, MANY[:24], 3) == written_alone(alone, ref, MANY[:24], 3)
        assert [n for n in tried if n > 8] == large and whole.forgot == dropped  # not tried, and what is kept stays
        core.left = 2 << 30  # more free than when they failed: they are tried again
        assert written_together(engine, ref, MANY[:24], 2) == written_alone(alone, ref, MANY[:24], 2)
        assert len([n for n in tried if n > 8]) > len(large)
    finally:
        engine.close()
        alone.close()


def test_a_core_that_reads_memory_where_it_lies_takes_jobs_of_every_size_in_one_pass(files):
    """Which jobs share a pass is the core's to say. A card's core that gathers what its jobs remember takes those of
    one size of memory together. One that is told where each job's memory lies takes them all in one pass: no job
    is moved anywhere or given more memory for it, and each looks back as far as it has read. Either way every
    job writes what it writes alone."""
    ref, key = ChunkRef(AS_USED), (AS_USED, "", "", "base")
    engine = WholeEngine(locate_in(files), where_memory_lies(), room=128, guesses=None)
    by_size = WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again), room=128, guesses=None)
    alone = WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again), room=128, guesses=None)
    prompts = [LONG[at:at + length] for at, length in enumerate((3, 20, 50, 62, 70, 90, 100, 110))]  # some of 64 places, some of 128, some growing
    try:
        for each in (engine, by_size, alone):
            each.load(ref)
        whole = engine._models[key].whole
        want = written_alone(alone, ref, prompts, 6)
        assert written_together(by_size, ref, prompts, 6) == want
        assert max(by_size.together_sizes) < 8
        assert written_together(engine, ref, prompts, 6) == want
        assert set(engine.together_sizes) == {8} and engine.halved == 0 and engine.apart == 0
        assert not whole.seats.side_by_side and whole.moved == 0 and whole.aside == 0  # nobody sat anywhere
        sizes = sorted(memory.size for memory in engine._chunks[ref].jobs.values())
        assert sizes == [64, 64, 64, 128, 128, 128, 128, 128]  # each as much as it has read, none brought to the largest
        jobs = [whole.job(128) for _ in prompts] + [whole.job(100)]  # (one with room for less than the others have)
        for job, prompt in zip(jobs, [*prompts, prompts[0]]):
            whole.part(job, tokens=list(prompt))
        assert whole.in_passes(jobs) == [jobs] and whole.fits_together(jobs[0], len(jobs)) == card.TOGETHER[-1]
    finally:
        engine.close()
        by_size.close()
        alone.close()


def test_memory_read_where_it_lies_is_each_jobs_own_whatever_its_heads_and_wherever_it_has_moved(exported_other_heads):  # noqa: F811
    """A pass that is told where each job's memory lies: for a model whose heads remember in several rows (or in
    one), jobs of different lengths sharing passes and taking some alone, two of them growing past a size of
    memory on the way (their memory then lies somewhere else). Every job's scores at every position are what a
    core that gathers gives; and in the end each job's own memory holds, layer by layer, what that core's job
    remembers: nothing was written anywhere else."""
    arrays = exported_other_heads
    gathers, lies = card.Card("cpu", kept=card.computed_again).open(arrays), where_memory_lies().open(arrays)
    for model in (gathers, lies):
        for piece in ["table", "scores", *range(model.layers)]:
            model.hold(piece)
    prompts = [list(LONG[at:at + length]) for at, length in enumerate((3, 40, 58, 61))]
    theirs, mine = [gathers.job(200) for _ in prompts], [lies.job(200) for _ in prompts]
    feed = []
    for there, here, prompt in zip(theirs, mine, prompts):
        (token,), rows = gathers.part(there, tokens=prompt, scores=True)
        assert np.array_equal(lies.part(here, tokens=prompt, scores=True)[1], rows)
        feed.append(token)
    for round_ in range(9):
        want = [gathers.part(there, tokens=[token], scores=True) for there, token in zip(theirs, feed)]
        alone = round_ % 3  # one of them in a pass of its own this time, the others together
        chosen, rows = lies.together([here for at, here in enumerate(mine) if at != alone], [token for at, token in enumerate(feed) if at != alone], scores=True)
        got = dict(zip([at for at in range(len(mine)) if at != alone], zip(chosen, rows)))
        (token,), row = lies.part(mine[alone], tokens=[feed[alone]], scores=True)
        got[alone] = (token, row[0])
        for at, ((token,), row) in enumerate(want):
            assert got[at][0] == token and np.array_equal(got[at][1], row[0]), (round_, at)
        feed = [token for (token,), _ in want]
    assert [job.size for job in mine] == [64, 64, 128, 128] and not lies.seats.side_by_side
    # what a job leaves when it grows is given back at once, not held until its next pass (its addresses had been noted)
    import weakref

    job = lies.job(200)
    lies.part(job, tokens=prompts[2])
    left, where = weakref.ref(job.kept[0][0]), job.lies()[0].copy()
    job.hold(100)
    assert job.size == 128 and left() is None and not np.array_equal(job.lies()[0], where)
    for there, here in zip(theirs, mine):
        for layer in range(lies.layers):
            assert all(np.array_equal(one, other) for one, other in zip(here.layer(layer), there.layer(layer)))


def working(whole, size, looks_over, memory=64):
    """Bytes a pass of ``size`` jobs takes of a card while nothing of it is kept: to make it and its scores' pass,
    and to choose the tokens."""
    return whole._to_make(whole._of_several(memory, size, looks_over)) + whole._to_make(("scores", size)) + whole._choosing(size)


class Counted(card.Card):
    """A card for a test that has so many bytes of its own and counts what is taken of them: what the jobs of its
    model remember, and what every pass that is kept holds. Where there is no card a pass kept is only computed
    again and holds nothing, so this one tells what each holds: the model's own sum for it times ``holds``, and
    that making it took ``making`` times as much."""

    total = 1 << 40
    model = None
    holds = making = 1.0

    def free(self, settled=False):
        if self.model is None:
            return self.total
        return self.total - sum(job.nbytes for job in self.model.jobs) - sum(held["bytes"] for held in self.model.recorded.values())

    def open(self, arrays, beside=None):
        self.model = super().open(arrays, beside)
        usual = self.model._kept

        def kept(key, made, compute, **said):
            if key not in self.model.recorded:  # (said before it is kept: keeping it is what may take the card past its memory)
                told = int(self.model._said(key) * self.holds)
                plain = self.kept
                self.kept = lambda compute: (plain(compute)[0], told, int(told * self.making))
                try:
                    return usual(key, made, compute, **said)
                finally:
                    self.kept = plain
            return usual(key, made, compute, **said)

        self.model._kept = kept
        return self.model


def test_passes_that_are_kept_give_way_to_what_a_job_has_to_remember(exported):  # noqa: F811
    """After long prompts a card may be full of passes kept to be played again. A job that comes then, or one that
    reads on past the memory it has, is given its memory: the passes the jobs do not need next go, the ones used
    last first (``_to_go``), and are made again when they are wanted. Only where all of them together would not be
    enough is the job refused, and then none of them has gone. What is written is the same throughout."""
    core = Counted("cpu", kept=card.computed_again)
    whole = core.open(exported[AS_USED])
    plain = card.Card("cpu", kept=card.computed_again).open(exported[AS_USED])
    for model in (whole, plain):
        for piece in ["table", "scores", *range(model.layers)]:
            model.hold(piece)
    core.holds = 3.0
    taken = lambda: sum(held["bytes"] for held in whole.recorded.values())  # noqa: E731

    def a_long_prompt_read_and_gone():
        core.total = 1 << 40
        gone = whole.job(256)
        for at, upto in ((0, 40), (40, 100), (100, 200)):  # passes that look back over 64, 128 and 256 places are kept, and stay when the job is gone
            whole.part(gone, tokens=LONG[at:upto])
        gone.forget()

    # a job that comes
    a_long_prompt_read_and_gone()
    start = card.LOOKS_OVER[0]
    remembered, (wanted, choosing) = whole.remembers(0, whole.layers, start), whole._passes_wanted(0, whole.layers, start, coming=1)
    kept, to_make = taken(), sum(whole._to_make(name) for name in wanted if name not in whole.recorded)
    in_turn = [name for name in whole.recorded if name not in wanted]  # (the one used longest ago first)
    others = sum(whole.recorded[name]["bytes"] for name in in_turn)
    assert not whole.jobs and others > to_make > 0 and len(in_turn) > 1
    core.total = kept + card.LEFT_FREE + remembered + choosing - 1  # one byte short of a job's memory, with all that is kept
    forgot = whole.forgot
    job, other = whole.job(256), plain.job(256)  # (it was turned away: "no memory of its own left for another job")
    left = [name for name in whole.recorded if name not in wanted]
    assert whole.forgot > forgot and left and left == in_turn[:len(left)] != in_turn, "of what was kept, the ones used last went, and no more than had to"
    assert np.array_equal(whole.part(job, tokens=LONG[:40], scores=True)[1], plain.part(other, tokens=LONG[:40], scores=True)[1])

    # a job that reads on past the memory it has: twice the positions
    a_long_prompt_read_and_gone()
    assert job.size == start and job.read == 40
    each, (wanted, choosing) = job._bytes_for(2 * start), whole._passes_wanted(0, whole.layers, 2 * start)
    to_make = sum(whole._to_make(name) for name in wanted if name not in whole.recorded)
    in_turn = [name for name in whole.recorded if name not in wanted]
    names, others = set(whole.recorded), sum(whole.recorded[name]["bytes"] for name in in_turn)
    assert others > to_make > 0 and len(in_turn) > 1
    held_now = sum(mine.nbytes for mine in whole.jobs) + taken()
    # not with all of them gone, nor with what it has put aside while the larger is made (``Memory.hold``): the job
    # is as it was, and so is everything that was kept
    core.total = held_now + card.LEFT_FREE + each - job._bytes_for(start) + to_make + choosing - others - 1
    forgot = whole.forgot
    with pytest.raises(MemoryError, match=f"no memory of its own left for a job to remember {2 * start} positions: it would remember ") as grown:
        job.hold(start + 1)
    assert set(whole.recorded) == names and whole.forgot == forgot and job.size == start and job.read == 40
    # ... and says what was weighed, as a job that comes is told: what it would remember at that size, the room kept
    # for the passes it then needs, what is free, and what the model and its jobs hold here
    for figure in (f"would remember {card.megabytes(each)}", f"{card.megabytes(whole._room_to_work(0, whole.layers, 2 * start))} more is kept free for its passes",
                   f"{card.megabytes(core.free())} is free", f"its jobs remember {card.megabytes(sum(mine.nbytes for mine in whole.jobs))}", "passes that are kept hold "):
        assert figure in str(grown.value), (figure, str(grown.value))
    # one byte short with all that is kept, and room once some of it goes
    core.total = held_now + card.LEFT_FREE + each + choosing - 1
    job.hold(start + 1)
    left = [name for name in whole.recorded if name not in wanted]
    assert job.size == 2 * start and whole.forgot > forgot and left and left == in_turn[:len(left)] != in_turn
    core.total = 1 << 40
    assert np.array_equal(whole.part(job, tokens=LONG[40:100], scores=True)[1], plain.part(other, tokens=LONG[40:100], scores=True)[1])
    assert job.read == 100
    # a job that comes is counted among those that will share a pass: it is given memory only where there is room for that pass too
    whole._forget_recordings()
    remembered = whole.remembers(0, whole.layers, start)
    alone, shared = whole._room_to_work(0, whole.layers, start), whole._room_to_work(0, whole.layers, start, coming=1)
    assert shared > alone
    core.total = sum(mine.nbytes for mine in whole.jobs) + card.LEFT_FREE + remembered + shared - 1
    with pytest.raises(MemoryError, match="no memory of its own left for another job") as refused:
        whole.job(256)
    # ... and the refusal says what was weighed: what the job would remember, the room kept for passes and what each
    # of them is reckoned at, what is never taken, what is free, and what this model holds here
    megabytes, (of_one, _, together, _) = card.megabytes, whole._passes_wanted(0, whole.layers, start, coming=1)[0]
    assert megabytes(1 << 20) == "1.0 MiB" and megabytes(3 * (1 << 30) + (1 << 19)) == "3,072.5 MiB"
    for figure in (f"would remember {megabytes(remembered)}", f"{megabytes(shared)} more is kept free for its passes", f"{megabytes(card.LEFT_FREE)} never taken",
                   f"{megabytes(core.free())} is free", f"{of_one[4]} positions over {of_one[5]} places: {megabytes(whole._to_make(of_one))}, reckoned",
                   f"{together[2]} jobs' layers over {together[3]} places: {megabytes(whole._to_make(together))}, reckoned", f"the scores of {together[2]}: ", f"holds {megabytes(sum(whole.held(piece) for piece in whole.kept))} of weights here",
                   f"its jobs remember {megabytes(sum(mine.nbytes for mine in whole.jobs))}", "passes that are kept hold 0.0 MiB"):
        assert figure in str(refused.value), (figure, str(refused.value))
    assert "of the card's" not in str(refused.value)  # (this card has not told its memory)
    # a card that tells its memory: the whole of it, what this process holds of it in all, and what others use
    core.memory_bytes, core.others = 12 << 30, 1 << 30
    with pytest.raises(MemoryError, match="no memory of its own left for another job") as refused:
        whole.job(256)
    assert str(refused.value).endswith(f"; of the card's {megabytes(12 << 30)} this process holds {megabytes(core.maker.held(core.device))} in all and others use {megabytes(1 << 30)}")
    core.memory_bytes = core.others = None
    core.total += 1
    assert whole.job(256) in whole.jobs


@pytest.mark.parametrize("how", ["passes kept", "memory where it lies"])
@pytest.mark.parametrize("which", ["looks at every place", "chooses the places it looks at"])
def test_a_card_filled_by_what_it_says_it_can_hold_reads_a_text_of_the_length_it_said_that_for(exported, exported_choosing, how, which):  # noqa: F811
    """A pool puts on a card no more than the card says it can hold where jobs read texts of some length
    (``Card.room_bytes`` with what a read of that length takes): the model's weights, and what a job remembers of
    a text that long, counted once. On the smallest card that says so of this model, with all of it on the card
    and one job, the job reads a text of that length through, a pass's positions at a time, and writes after it,
    as it does on a card with memory to spare: at no length it grows through is it turned away for memory. (The
    card here counts what is taken of it: the weights, what jobs remember, what every pass it keeps holds, and
    what a card takes beside the passes it keeps, as one that has kept as many as it ever does: that is not
    given back when a pass goes.) So too where the passes read and write what a job remembers where it lies, as
    a card's own kernels do. (Steps made one kernel compute only on a card: that core is run there.) And of a
    model that chooses the places it looks at, whose passes there look over the chosen and no more however long
    the text: room is kept for the pass that is made, not for one that would look over every place."""
    from test_integer_forward import its_text, tokens

    class Filled(Counted):
        def free(self, settled=False):
            if self.model is None:
                return self.total
            return super().free(settled) - sum(self.model.held(piece) for piece in self.model.kept) - card.BESIDE_A_PASS * card.KEPT

    core = where_memory_lies(card=Filled) if how == "memory where it lies" else Filled("cpu", kept=card.computed_again)
    arrays = exported[AS_USED] if which == "looks at every place" else exported_choosing
    whole, plain = core.open(arrays), card.Card("cpu", kept=card.computed_again).open(arrays)
    assert (whole.lies is not None) == (how == "memory where it lies") and bool(whole.chooses) == (which != "looks at every place")
    for model in (whole, plain):
        for piece in ["table", "scores", *range(model.layers)]:
            model.hold(piece)
    length = whole.positions
    grown = plain.job(length)
    grown.hold(length)
    counted = sum(whole.held(piece) for piece in whole.kept) + grown.nbytes  # (what a job that has grown to that length holds)
    grown.forget()
    core.others = core.others_first = 0

    def says(total):
        core.memory_bytes = total
        return core.room_bytes(whole.reading_takes(length))

    low, high = 0, 1 << 40
    while high - low > 1:  # the smallest card that says it holds so much for texts of this length
        middle = (low + high) // 2
        low, high = (low, middle) if says(middle) >= counted else (middle, high)
    assert says(high - 1) < counted <= says(high)
    core.total = high

    text = tokens(length, 5) if which == "looks at every place" else its_text(length, 5)
    job, other = whole.job(length), plain.job(length)
    sizes = {job.size}
    for at in [*range(0, length - 4, card.AT_ONCE), *range(length - 4, length)]:  # a pass's positions at a time, then a token at a time
        upto = min(at + card.AT_ONCE, length - 4) if at < length - 4 else at + 1
        got, want = (model.part(mine, tokens=text[at:upto], scores=True)[1] for model, mine in ((whole, job), (plain, other)))
        assert np.array_equal(got, want), at
        sizes.add(job.size)
    assert job.read == length and max(sizes) == length and len(sizes) > 3  # it grew to all it may read, in steps


def test_a_job_whose_memory_fits_a_card_once_grows_there_without_lying_beside_what_it_had(exported):  # noqa: F811
    """A card that was laid out to hold what a job remembers at the length it may read has room for that memory
    once. Where the job grows to it, the card need not hold what the job had beside what it gets: that is put
    aside in the host's memory, and is off the card before the larger is made; the job reads on as one does on a
    card with room for both. Only where the larger does not fit even alone is the job refused, and then it is as
    it was. Where the larger cannot be made after all (the card's memory went to another meanwhile) the job has
    what it had again; where not even that, it stands at nothing read and can be read again from the first
    token; and where the card has no memory at all, it is gone from it and reads nothing more."""
    import weakref

    core = Counted("cpu", kept=None)
    whole, plain = core.open(exported[AS_USED]), card.Card("cpu", kept=None).open(exported[AS_USED])
    for model in (whole, plain):
        for piece in ["table", "scores", *range(model.layers)]:
            model.hold(piece)
    start = card.LOOKS_OVER[0]

    def having_read_forty():
        core.total = 1 << 40
        job, other = whole.job(256), plain.job(256)
        assert np.array_equal(whole.part(job, tokens=LONG[:40], scores=True)[1], plain.part(other, tokens=LONG[:40], scores=True)[1])
        assert job.size == start and job.kept is not None and not whole.recorded
        return job, other

    def room_for_the_larger_alone(job):
        had, each, room = job._bytes_for(start), job._bytes_for(2 * start), whole._room_to_work(0, whole.layers, 2 * start)
        assert each > had > 0
        return sum(mine.nbytes for mine in whole.jobs) + card.LEFT_FREE + each - had + room, had, each

    def remembered(job):
        return [[np.array(part) for part in job.layer(number)] for number in range(whole.layers)]

    def failing(job, times):
        making, failed = job._made, []

        def made(size):
            if len(failed) < times:
                failed.append(size)
                raise core.t.OutOfMemoryError("no memory, says the card")
            return making(size)

        job._made = made
        return failed

    job, other = having_read_forty()
    enough, had, each = room_for_the_larger_alone(job)
    # a byte short of the larger alone: refused with what was weighed, and as it was
    core.total = enough - 1
    with pytest.raises(MemoryError, match=f"no memory of its own left for a job to remember {2 * start} positions: it would remember ") as refused:
        whole.part(job, tokens=LONG[40:100], scores=True)
    assert f"would remember {card.megabytes(each)}" in str(refused.value)
    assert str(refused.value).endswith(f"; nor is there room with the {card.megabytes(had)} it has put aside in the host's memory while that is made")
    assert job.size == start and job.read == 40
    # room for the larger alone, and a byte short of both side by side: what it had is off the card when the larger is made
    core.total = enough + had - 1
    old = [weakref.ref(tensor) for pair in job.kept for tensor in pair] + [weakref.ref(job.kept[0][0]._base)]
    making, still_there = job._made, []

    def made_with_the_old_seen(size):
        still_there.append(sum(one() is not None for one in old))
        return making(size)

    job._made = made_with_the_old_seen
    assert np.array_equal(whole.part(job, tokens=LONG[40:100], scores=True)[1], plain.part(other, tokens=LONG[40:100], scores=True)[1])
    del job._made
    assert still_there == [0] and job.size == 2 * start and job.read == 100
    # ... and beside what it had where the card has room for both, as before
    job, other = having_read_forty()
    core.total = room_for_the_larger_alone(job)[0] + had
    old = [weakref.ref(tensor) for pair in job.kept for tensor in pair]
    still_there.clear()
    making, job._made = job._made, made_with_the_old_seen
    assert np.array_equal(whole.part(job, tokens=LONG[40:100], scores=True)[1], plain.part(other, tokens=LONG[40:100], scores=True)[1])
    del job._made
    assert still_there == [len(old)] and job.size == 2 * start

    # the larger cannot be made after all: the job has what it had again, to the byte, and reads on
    job, other = having_read_forty()
    before = remembered(job)
    core.total = room_for_the_larger_alone(job)[0]
    failed = failing(job, 1)
    with pytest.raises(MemoryError, match=f"^the card has no memory left for a job to remember {2 * start} positions$"):
        whole.part(job, tokens=LONG[40:100], scores=True)
    del job._made
    assert failed == [2 * start] and job.size == start and job.read == 40 and job in whole.jobs
    assert all(np.array_equal(was, now) for layer_was, layer_now in zip(before, remembered(job), strict=True) for was, now in zip(layer_was, layer_now, strict=True))
    core.total = 1 << 40
    assert np.array_equal(whole.part(job, tokens=LONG[40:100], scores=True)[1], plain.part(other, tokens=LONG[40:100], scores=True)[1])
    # nor what it had: it stands at nothing read, and is read again from the first token
    job, _ = having_read_forty()
    core.total = room_for_the_larger_alone(job)[0]
    failed = failing(job, 2)
    with pytest.raises(MemoryError, match="what it remembered could not be put back on the card either: it stands at nothing read$"):
        whole.part(job, tokens=LONG[40:100], scores=True)
    del job._made
    assert failed == [2 * start, start] and job.size == start and job.read == 0 and job in whole.jobs
    core.total = 1 << 40
    assert np.array_equal(whole.part(job, tokens=LONG[:100], scores=True)[1], plain.part(plain.job(256), tokens=LONG[:100], scores=True)[1])
    # nor the memory a job starts with: nothing of it is on the card, and it reads nothing more
    job, _ = having_read_forty()
    core.total = room_for_the_larger_alone(job)[0]
    failed = failing(job, 3)
    with pytest.raises(MemoryError, match="it is gone from it, and reads nothing more$"):
        whole.part(job, tokens=LONG[40:100], scores=True)
    del job._made
    assert failed == [2 * start, start, start] and job not in whole.jobs and job.read == 0
    core.total = 1 << 40
    with pytest.raises(ValueError, match="no room left for these positions"):
        whole.part(job, tokens=LONG[:1], scores=True)


class Stepping:
    """A clock that is ``step`` seconds further each time it is read: a part that makes no pass reads it at its
    beginning and at its end, and so does the making of a pass, so each takes ``step``."""

    def __init__(self) -> None:
        self.now, self.step = 0.0, 0.0

    def __call__(self) -> float:
        self.now += self.step
        return self.now


@pytest.mark.parametrize("core", [lambda **said: card.Card("cpu", kept=card.computed_again, **said), where_memory_lies],
                         ids=["memory in seats", "memory where it lies"])
def test_a_few_positions_get_a_pass_of_their_own_once_filling_them_out_has_cost_what_making_it_takes(exported, monkeypatch, core):  # noqa: F811
    """A few positions are filled out to a larger pass until the parts so read have together taken as much longer
    than a part of one position as a pass takes to make. From then on they have a pass of their own, and fewer
    positions that have none ride the smallest pass kept that holds them: which costs them little, so theirs is
    not made. What is written is the same whichever pass read it."""
    monkeypatch.setattr(card, "LOOKS_OVER", (64,))  # one length to look over, so that a size is one pass
    clock = Stepping()
    whole, plain = core(clock=clock).open(exported[AS_USED]), card.Card("cpu", kept=None).open(exported[AS_USED])
    for model in (whole, plain):
        for piece in ["table", "scores", *range(model.layers)]:
            model.hold(piece)
    job, other, read = whole.job(64), plain.job(64), [0]
    sizes = lambda: sorted(name[4] for name in whole.recorded if name[0] != "scores")  # noqa: E731
    lost = lambda: sorted((name[4], seconds) for name, seconds in whole.lost.items())  # noqa: E731

    def reads(count, took):
        clock.step = took
        tokens = list(LONG[read[0]:read[0] + count])
        read[0] += count
        assert np.array_equal(whole.part(job, tokens=tokens, scores=True)[1], plain.part(other, tokens=tokens, scores=True)[1])

    reads(1, 1 / 2)  # the pass of one is made: half a second
    reads(1, 1 / 16)  # and what a part of one position takes is known
    reads(3, 3 / 16)  # (the pass they are filled out to is made: a part that says nothing of what a pass takes)
    assert sizes() == [1, card.FILLED_TO] and lost() == []
    for _ in range(4):
        reads(3, 3 / 16)  # an eighth of a second longer than one position, each time
    assert sizes() == [1, card.FILLED_TO] and lost() == [(4, 1 / 2)], "filled out, until that has cost what making a pass takes"
    reads(3, 1 / 2)
    assert sizes() == [1, 4, card.FILLED_TO] and lost() == [], "then a pass of four is made"
    made = whole.made
    for _ in range(3):
        reads(2, 5 / 64)  # two have no pass of their own: the pass of four holds them, a sixty-fourth longer than one
    reads(4, 5 / 64)
    reads(5, 3 / 16)  # nor have five, and no pass kept holds them but the one filled out
    assert sizes() == [1, 4, card.FILLED_TO] and whole.made == made and lost() == [(2, 3 / 64), (8, 1 / 8)]
    reads(card.FILLED_TO - read[0], 3 / 16)  # more than the few have sizes for: filled out as before, whatever it takes
    assert sizes() == [1, 4, card.FILLED_TO] and whole.made == made and lost() == [(2, 3 / 64), (8, 1 / 8)]


def test_passes_of_a_few_positions_give_way_before_the_others(exported, monkeypatch):  # noqa: F811
    """Of the passes kept, as many as may be: one of a few positions goes before any other, since a larger pass
    reads what it read; a new one takes another kind's place only while fewer than ``KEPT_FEW`` of them are kept,
    and after that the place of one of its own kind."""
    monkeypatch.setattr(card, "LOOKS_OVER", (64,))
    monkeypatch.setattr(card, "KEPT", 4)
    monkeypatch.setattr(card, "KEPT_FEW", 1)
    clock = Stepping()
    whole = card.Card("cpu", kept=card.computed_again, clock=clock).open(exported[AS_USED])
    for piece in ["table", "scores", *range(whole.layers)]:
        whole.hold(piece)
    job, read = whole.job(64), [0]
    kept = lambda: sorted(name[1] if name[0] == "scores" else name[4] for name in whole.recorded)  # noqa: E731  (the scores' pass of one, then the layers' by size)
    few = lambda: sorted(name[4] for name, held in whole.recorded.items() if held["few"])  # noqa: E731

    def reads(count, took, wanted=1):
        clock.step = took
        whole.part(job, tokens=list(LONG[read[0]:read[0] + count]), wanted=wanted, scores=True)
        read[0] += count

    reads(1, 1 / 4)
    reads(1, 1 / 16)
    reads(3, 1)
    reads(3, 1)  # one part filled out has cost more than a pass takes to make
    assert kept() == [1, 1, card.FILLED_TO] and few() == []
    reads(3, 1 / 4)  # the pass of four: there is room for it
    assert kept() == [1, 1, 4, card.FILLED_TO] and few() == [4]
    reads(7, 1)
    reads(7, 1 / 4)  # the pass of eight: one of a few is kept already, so it takes that one's place
    assert kept() == [1, 1, 8, card.FILLED_TO] and few() == [8]
    reads(4, 1, wanted=4)  # the scores of four positions: a pass that nothing stands in for, so the pass of eight goes
    assert kept() == [1, 1, 4, card.FILLED_TO] and few() == [] and sorted(name[0] == "scores" for name in whole.recorded) == [False, False, True, True]
    reads(2, 1)
    reads(2, 1 / 4)  # none of a few is kept now: the pass of two takes the place of the pass used longest ago
    assert few() == [2] and len(whole.recorded) == 4


def test_what_a_pass_took_when_it_was_kept_is_what_room_is_kept_by(exported, monkeypatch):  # noqa: F811
    """The core's own sums of what a pass takes were set by one model on one card; on others they are off, both
    ways. So the card's word is taken where there is one. A pass that has been kept is reckoned at what it held
    and at what making it took, and still is when it has been let go. A pass not made yet is reckoned over its
    sum by as much as the worst of its kind made so far was over its own, and takes as much more to make as the
    worst did: never under its sum, whatever a pass held less than its own."""
    core = Counted("cpu", kept=card.computed_again)
    whole = core.open(exported[AS_USED])
    for piece in ["table", "scores", *range(whole.layers)]:
        whole.hold(piece)
    one, few, many = (whole._of_one(0, whole.layers, True, 64, positions, 64) for positions in (1, card.FILLED_TO, card.AT_ONCE))
    scores, said, several = ("scores", 1), whole._said, whole._of_several(64, 16, 64)
    # (the model of the test is small: what any pass holds at the least is set as low for it, so that only its
    # pass of one position is of the smallest, as on a model of a real size)
    monkeypatch.setattr(card, "HOLDS_AT_LEAST", said(one) - card.HOLDS_AT_LEAST + 1)
    assert said(one) < 2 * card.HOLDS_AT_LEAST <= said(few) < said(many) and 2 * card.HOLDS_AT_LEAST <= said(several)
    # before any pass is made: the sums, and to make one no more than it will hold
    assert not whole.took and all(whole._takes(name) == whole._to_make(name) == said(name) for name in (one, few, many, scores))
    assert whole._room_to_work(0, whole.layers, 64) == said(many) + said(scores) + whole._choosing(1)
    core.holds, core.making = 3.0, 2.0
    job = whole.job(64)
    whole.part(job, tokens=[LONG[0]])  # makes the pass of one position and the scores of one
    held = int(said(one) * 3.0)
    assert whole.took[one] == (held, held * 2) and (whole._takes(one), whole._to_make(one)) == whole.took[one]
    # the smallest passes hold what any pass does at the least: what they are over their sums raises nothing else
    assert not whole.over and all(whole._takes(name) == whole._to_make(name) == said(name) for name in (few, many, several))
    core.holds, core.making = 1.75, 1.25  # (as the widest model was over the sums on the card they were set on)
    whole.part(job, tokens=LONG[1:41])  # makes the pass of a few positions
    assert whole.took[few] == (int(said(few) * 1.75), int(int(said(few) * 1.75) * 1.25))
    # passes not made yet: over their sums by as much in what they hold, and by as much in what making them takes
    holding, to_make = whole.over["layers"]
    assert holding == pytest.approx(1.75, rel=1e-6) and to_make == pytest.approx(1.75 * 1.25, rel=1e-6) and "scores" not in whole.over
    for name in (many, several):
        assert said(name) * 1.74 < whole._takes(name) <= said(name) * 1.75 + 1 and said(name) * 2.18 < whole._to_make(name) <= said(name) * 2.1875 + 1
    assert whole._takes(("scores", 16)) == said(("scores", 16))  # (the scores' passes are a kind of their own)
    # the room kept for the job's passes: the scores' pass is kept, so nothing for it; the pass that reads a prompt
    # is still to be made, and what is kept of the others gives way to it
    assert whole._room_to_work(0, whole.layers, 64) == max(whole._to_make(many) - held - whole.took[few][0], 0) + whole._choosing(1)
    # one that holds less than its sum says is reckoned at that, and lowers nothing else
    core.holds, core.making = 0.5, 1.0
    job.forget()  # (a job alone: two would have room kept for the pass they share as well)
    other = whole.job(128)
    whole.part(other, tokens=LONG[:100])  # makes the pass of many positions, looking back over 128
    read = whole._of_one(0, whole.layers, True, 128, card.AT_ONCE, 128)
    assert whole.took[read] == (int(said(read) * 0.5),) * 2 and whole._takes(read) < said(read)
    assert whole.over["layers"] == (holding, to_make) and whole._takes(many) > said(many) * 1.74
    # and with the pass that reads a prompt kept, and the scores', there is nothing left to keep room for but choosing
    assert whole._room_to_work(0, whole.layers, 128) == whole._choosing(1)
    other.forget()
    # let go, they are still known: what is to be made again takes what it took
    told = dict(whole.took)
    whole._forget_recordings()
    assert not whole.recorded and whole.took == told and whole._to_make(one) == held * 2
    assert whole._room_to_work(0, whole.layers, 64) == whole._to_make(many) + whole._to_make(scores) + whole._choosing(1)
    # a pass that is only computed again tells nothing: nothing is taken for the card's word
    plain = card.Card("cpu", kept=card.computed_again).open(exported[AS_USED])
    for piece in ["table", "scores", *range(plain.layers)]:
        plain.hold(piece)
    plain.part(plain.job(64), tokens=[LONG[0]])
    assert plain.recorded and not plain.took and not plain.over


@pytest.mark.parametrize("lies", [False, True], ids=["jobs side by side", "memory where it lies"])
def test_what_jobs_remember_leaves_a_card_room_to_make_the_pass_they_share(files, lies):
    """Jobs read their prompts one after another until the card is nearly full, before any pass of several has been
    made. What they remember leaves room for that pass: the jobs past it are turned away as they come or read (no
    room: nothing wrong with them), and the others' first pass together is made, for all of them at once, and so
    are their later ones. One that comes while they write and has room joins them, reading its prompt by a pass
    that had not been kept; one that has none is turned away; neither costs the others their pass. They write
    what each writes alone. (Filled to the last, the card could make them no pass of that size: they would fall
    to passes of fewer, or of one.)"""
    ref, key = ChunkRef(AS_USED), (AS_USED, "", "", "base")
    core = where_memory_lies(card=Counted) if lies else Counted("cpu", kept=card.computed_again)
    engine = WholeEngine(locate_in(files), core, room=200, guesses=None)
    alone = WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again), room=200, guesses=None)
    prompts = [LONG[at:at + 100 + at % 3] for at in range(12)]  # each remembers 128 positions once it has read its prompt
    late = [LONG[30:33], LONG[40:140]]  # two that come later: one with a few tokens (read by a pass of another size), one like the rest
    try:
        engine.load(ref)
        alone.load(ref)
        whole = engine._models[key].whole
        probe = whole.job(200)
        small, large, starts_with = probe.nbytes, probe._bytes_for(128), probe._bytes_for(probe.size)
        probe.forget()
        del probe
        # room for nine of them to remember 128 positions and for two that remember what a job starts with, for the passes
        # they need to be made and played, and a little over: less than one of the two would need to grow to 128 (what it
        # has is put aside meanwhile, so that is the difference between the two sizes)
        core.total = card.LEFT_FREE + 9 * large + 2 * small + whole._room_to_work(0, whole.layers, 128, coming=10) + (large - starts_with) // 2
        assert working(whole, 16, 128) > 2 * large  # (so that without the room kept, more of them would get in)
        token, turned_away = {}, []
        for at, prompt in enumerate(prompts[:9]):
            token[f"job {at}"] = engine.run(ref, f"job {at}", tokens=list(prompt)).tokens[0]
        want = written_alone(alone, ref, [*prompts[:9], *late], 8)
        written = {job: [first] for job, first in token.items()}

        def a_round(sharing):
            nonlocal token
            engine.together_sizes.clear()
            token = engine._write_together(ref, the_best(token))
            assert not any(isinstance(answer, Exception) for answer in token.values()), token
            assert dict(engine.together_sizes) == {sharing: 1}, dict(engine.together_sizes)  # one pass, all of them
            for job, answer in token.items():
                written.setdefault(job, []).append(answer)

        for _ in range(2):
            a_round(9)
        # one more comes, with a prompt of a few tokens: there is room for it, and for the pass that reads it
        token["job 9"] = engine.run(ref, "job 9", tokens=list(late[0])).tokens[0]
        written["job 9"] = [token["job 9"]]
        all_ten = 10 if lies else 9  # (side by side, a job whose memory is of another size has passes of its own)
        a_round(all_ten)
        made = whole.made
        # and the rest come: the card has no room for another. The first of them is given what a job starts with and is
        # turned away when it reads past that (the larger would not fit even with what it has put aside meanwhile); the
        # others as they come
        for at, prompt in enumerate([late[1], *prompts[9:]], 10):
            with pytest.raises(NoRoom, match="no memory of its own left") as turned:
                engine.run(ref, f"job {at}", tokens=list(prompt))
            if at == 10:
                assert f"for a job to remember 128 positions: it would remember {card.megabytes(large)}" in str(turned.value), str(turned.value)
                assert str(turned.value).endswith(f"; nor is there room with the {card.megabytes(starts_with)} it has put aside in the host's memory while that is made (it stands at 0 tokens read)")
            else:
                assert "no memory of its own left for another job: " in str(turned.value), str(turned.value)
        for _ in range(5):
            a_round(all_ten)
        assert engine.halved == 0 and engine.apart == 0 and core.free() >= card.LEFT_FREE
        assert whole.made == made  # no pass had to be made again: none was put out for another
        assert sorted(engine._chunks[ref].jobs) == sorted(f"job {at}" for at in range(11))  # of the four turned away, three were given nothing at all (the other what a job starts with, and no more)
        # once every pass they need is kept, what is still left free is room to choose their tokens each time
        kept, whole.recorded = whole.recorded, {"all of them": {"bytes": 1 << 40}}
        assert whole._room_to_work(0, whole.layers, 128) == whole._choosing(16) > 0 and whole._room_to_work(1, whole.layers - 1, 128) == 0
        whole.recorded = kept
        assert all(tokens_ == want[job][:len(tokens_)] for job, tokens_ in written.items()) and len(written["job 0"]) == 9 and len(written["job 9"]) == 7
        # a job of a part of the model shares no pass and gives no scores: room is kept for its own passes, no more
        assert whole._room_to_work(1, whole.layers - 1, 128, coming=5) == max(
            whole._to_make(whole._of_one(1, whole.layers - 1, False, 128, card.AT_ONCE, 128)) - sum(held["bytes"] for held in whole.recorded.values()), 0)
    finally:
        engine.close()
        alone.close()


class NoMorePlacesThan:
    """PyTorch, but for places side by side for more than so many jobs: the card has no memory for those."""

    def __init__(self, most):
        self.most = most

    def __getattr__(self, name):
        return getattr(torch, name)

    def zeros(self, shape, *more, **said):
        if isinstance(shape, tuple) and len(shape) == 4 and shape[0] > self.most + 1:
            raise torch.OutOfMemoryError("no memory for these places")
        return torch.zeros(shape, *more, **said)


def test_a_job_sitting_beside_others_has_what_it_remembers_in_its_place_and_nowhere_else(exported):  # noqa: F811
    """Jobs that sit side by side take the card's memory once: what each remembers moves into its place, and out
    again into tensors of its own when it leaves (looked at from outside, computing alone, growing). Where the
    card does not hold more places beside what is to go into them, that waits in the machine's memory meanwhile;
    where the places cannot be made at all, every job is as it was and those there are places for go on."""
    arrays = exported[AS_USED]
    core = Told("cpu", kept=card.computed_again)
    model, alone = core.open(arrays), card.Card("cpu", kept=card.computed_again).open(arrays)
    for each in (model, alone):
        for piece in ["table", "scores", *range(each.layers)]:
            each.hold(piece)
    prompts = [list(prompt) for prompt in MANY[:40]]
    jobs, apart = [model.job(128) for _ in prompts], [alone.job(128) for _ in prompts]
    feed = [model.part(job, tokens=prompt)[0] for job, prompt in zip(jobs, prompts)]
    assert feed == [alone.part(job, tokens=prompt)[0] for job, prompt in zip(apart, prompts)]
    each = jobs[0].nbytes

    def held():  # bytes of what the jobs remember, wherever it lies
        return model.seats.taken() + sum(k.numel() * 2 + v.numel() * 2 for job in jobs if job.kept is not None for k, v in job.kept)

    def written(some):
        nonlocal feed
        want = [alone.part(apart[at], tokens=[feed[at]])[0] for at in some]
        assert model.together([jobs[at] for at in some], [feed[at] for at in some]) == want
        for at, token in zip(some, want):
            feed[at] = token

    assert held() == 40 * each and all(job.kept is not None for job in jobs)
    first = list(range(20))
    written(first)
    assert all(jobs[at].kept is None for at in first) and model.seats.taken() == 33 * each and held() == (33 + 20) * each
    assert jobs[0].nbytes == each  # what it takes is said the same wherever it lies
    # looked at from outside, a job moves out; at its next pass with the others it moves in again
    remembered = jobs[3].layer(0)
    assert jobs[3].kept is not None and held() == (33 + 21) * each
    assert [np.array_equal(mine, theirs) for mine, theirs in zip(remembered, apart[3].layer(0))] == [True, True]
    written(first)
    assert jobs[3].kept is None and held() == (33 + 20) * each
    # more jobs than the places there are, and the card with nothing to spare: the places are made anew with
    # what goes into them waiting in the machine's memory
    core.left = card.LEFT_FREE
    model._without_recordings_of(64)  # (as a pass does before its places are made anew: what is kept is of the old ones)
    model.seats.together(jobs, 64)
    core.left = 1 << 40
    assert model.aside == 1 and all(job.kept is None for job in jobs) and held() == model.seats.taken() == 65 * each
    everyone = list(range(40))
    for at in range(20, 40):  # those that had not written yet catch up with the first twenty, each alone
        for _ in range(2):
            want = alone.part(apart[at], tokens=[feed[at]])[0]
            assert model.part(jobs[at], tokens=[feed[at]])[0] == want
            feed[at] = want
    assert all(jobs[at].kept is not None for at in range(20, 40)) and all(jobs[at].kept is None for at in first)
    written(everyone)
    assert all(job.kept is None for job in jobs) and held() == 65 * each and model.moved == 0
    # places that cannot be made: every job as it was, and it is said; no more than there are places for go on
    core.t = NoMorePlacesThan(64)
    late = [model.job(128) for _ in range(30)]
    for job, prompt in zip(late, prompts):
        model.part(job, tokens=prompt)
    with pytest.raises(MemoryError, match="no memory left for 128 jobs to sit side by side"):
        model.seats.together(jobs + late, 128)
    assert all(job.kept is None for job in jobs) and all(job.kept is not None for job in late) and len(model.seats.side_by_side[(0, model.layers, 64)][1]) == 64
    written(everyone)
    core.t = torch


def test_a_card_with_no_memory_to_draw_in_leaves_the_jobs_where_they_stood(exported):  # noqa: F811
    """Drawing a token takes memory of the card too. Where there is none, the pass is refused as any pass the card
    has no memory for is: its jobs stand where they stood, and read the same positions again to the same tokens."""
    core = card.Card("cpu")
    model = core.open(exported[AS_USED])
    for piece in ["table", "scores", *range(model.layers)]:
        model.hold(piece)
    how, job, other = (integer_spec.temperature_of(1.3), 77), model.job(64), model.job(64)
    for each in (job, other):
        model.part(each, tokens=LONG[:5])
    drawn = core.drawn

    def none_left(*given):
        raise MemoryError("nothing left to add the weights up in")

    core.drawn = none_left
    try:
        with pytest.raises(MemoryError):
            model.part(job, tokens=LONG[5:8], wanted=3, chance=how)
        with pytest.raises(MemoryError):
            model.together([job, other], [LONG[5], LONG[5]], chance=[how, None])
        assert (job.read, other.read) == (5, 5)
        best = model.together([job, other], [LONG[5], LONG[5]], chance=[None, None])  # (nothing to draw: nothing asked of it)
        assert best[0] == best[1] and (job.read, other.read) == (6, 6)
    finally:
        core.drawn = drawn
    job.take_back(1), other.take_back(1)
    mine, theirs = model.part(job, tokens=LONG[5:8], wanted=3, chance=how), model.part(other, tokens=LONG[5:8], wanted=3, chance=how)
    assert mine == theirs and len(mine) == 3


@pytest.mark.parametrize("kept", [None, card.computed_again], ids=["step by step", "passes kept"])
def test_what_a_job_remembers_on_a_card_grows_as_it_reads_and_changes_nothing(exported, kept):  # noqa: F811
    """A job on a card starts with memory for 64 positions and has twice as much each time it reads past what it
    has, up to the room it was given. What it computes at every position (just under each size, at it, and past
    it) is what a job given all its memory at the start computes, and what the reference does."""
    arrays = exported[AS_USED]
    model = card.Card("cpu", kept=kept).open(arrays)
    for piece in ["table", "scores", *range(model.layers)]:
        model.hold(piece)
    grows, whole = model.job(200), model.job(200)
    whole.hold(200)
    assert (grows.size, whole.size) == (64, 200) and grows.nbytes * 201 == whole.nbytes * 65
    sizes = []
    for at, token in enumerate(LONG[:150]):
        mine, theirs = model.part(grows, tokens=[token], scores=True), model.part(whole, tokens=[token], scores=True)
        assert mine[0] == theirs[0] and np.array_equal(mine[1], theirs[1]), at
        sizes.append(grows.size)
    assert sizes[62:66] == [64, 64, 128, 128] and sizes[126:130] == [128, 128, 200, 200] and grows.nbytes == whole.nbytes
    with torch.no_grad():
        want = integer_spec.Reference(arrays).forward(LONG[:150], at=[63, 64, 127, 128, 149]).numpy()
    again = model.job(200)
    got = model.part(again, tokens=LONG[:150], wanted=150, scores=True)[1]  # and read in one call, which grows it at once
    assert again.size == 200 and np.array_equal(got[[63, 64, 127, 128, 149]], want)
    for one, other in zip(grows.layer(1), whole.layer(1)):
        assert np.array_equal(one, other)


@pytest.mark.parametrize("core", CORES)
def test_a_job_may_fill_as_many_positions_as_the_lanes_it_starts_on_say(files, core):
    """How many positions a job may fill comes with the lanes an engine is placed with, so that every device of a
    pool goes by the pool's one number: the most that the lanes its chunk lies in say; the engine's own number
    where none says; what it started with, once a job has started; and where a lane says more than the model's
    file has positions for, no job starts, and why is said."""
    ref = ChunkRef(AS_USED)
    engine = WholeEngine(locate_in(files), CORES[core](), room=64, guesses=None)
    try:
        engine.load(ref)
        positions = engine._chunks[ref].source.whole.positions
        assert positions >= 128
        engine.run(ref, "own", tokens=LONG[:60])
        with pytest.raises(EngineError, match="it has read 60 of the 64 it has room for"):
            engine.run(ref, "own", tokens=LONG[60:70])
        engine.place({"main": [ref], "helper": [ref], "another": [ChunkRef("another model")]}, rooms={"main": 96, "helper": 128, "another": 16})
        engine.run(ref, "placed", tokens=LONG[:120])
        assert engine.tokens_read(ref, "placed") == 120
        with pytest.raises(EngineError, match="it has read 120 of the 128 it has room for"):
            engine.run(ref, "placed", tokens=LONG[120:130])
        with pytest.raises(EngineError, match="it has read 60 of the 64 it has room for"):  # a job that had started keeps its own
            engine.run(ref, "own", tokens=LONG[60:70])
        engine.place({"main": [ref], "another": [ChunkRef("another model")]}, rooms={"another": 16})  # its lanes say nothing now
        engine.run(ref, "later", tokens=LONG[:60])
        with pytest.raises(EngineError, match="it has read 60 of the 64 it has room for"):
            engine.run(ref, "later", tokens=LONG[60:70])
        engine.place({"main": [ref]}, rooms={"main": positions + 1})
        with pytest.raises(EngineError, match=f"may fill {positions + 1} positions, and this model's file has {positions}"):
            engine.run(ref, "too far", tokens=LONG[:4])
        assert engine.tokens_read(ref, "too far") == 0
        engine.place({"main": [ref]}, rooms={"main": positions})
        engine.run(ref, "as far as the file", tokens=LONG[:4])
        assert engine.tokens_read(ref, "as far as the file") == 4
    finally:
        engine.close()


def test_a_job_gone_from_a_card_that_had_no_memory_even_to_begin_it_again_is_read_again_under_its_name(files):
    """A card that could neither make a job's larger memory, nor put back what it had, nor the memory a job starts
    with, has let the job go. The pass is refused in words that say so; what the engine kept under the job's name
    is not left there with room for nothing: the name read again is a new job, read from its first token."""
    ref = ChunkRef(AS_USED)
    core = Counted("cpu", kept=None)
    engine = WholeEngine(locate_in(files), core, room=128, guesses=None)
    alone = WholeEngine(locate_in(files), card.Card("cpu", kept=None), room=128, guesses=None)
    try:
        engine.load(ref)
        alone.load(ref)
        want = alone.run(ref, "a", tokens=LONG[:100]).tokens[0]
        engine.run(ref, "a", tokens=LONG[:40])
        chunk = engine._chunk(ref)
        memory, whole = chunk.jobs["a"], chunk.source.whole
        start = card.LOOKS_OVER[0]
        assert memory.size == start and memory.kept is not None and memory in whole.jobs
        # room for the larger memory once, not beside what the job has: that is put aside, and then the card has nothing
        core.total = (sum(mine.nbytes for mine in whole.jobs) + card.LEFT_FREE + memory._bytes_for(2 * start) - memory._bytes_for(start)
                      + whole._room_to_work(0, whole.layers, 2 * start))

        def no_memory(size):
            raise core.t.OutOfMemoryError("no memory, says the card")

        memory._made = no_memory
        with pytest.raises(NoRoom, match=r"it is gone from it, and reads nothing more \(it stands at 0 tokens read\)$"):
            engine.run(ref, "a", tokens=LONG[40:100])
        assert memory not in chunk.source.whole.jobs and memory.room == 0
        assert engine.tokens_read(ref, "a") == 0
        # (what the engine keeps beside a job's memory, as left by a pass that had counted tokens and read ahead)
        chunk.written["a"], engine._ahead[(ref, "a")] = object(), 3
        core.total = 1 << 40
        # the name is read again from the first token, as a job that had never been: nothing of the one gone is in the way
        assert engine.run(ref, "a", tokens=LONG[:100]).tokens[0] == want
        assert chunk.jobs["a"] is not memory and chunk.jobs["a"].read == 100 and "a" in chunk.jobs
        assert "a" not in chunk.written and (ref, "a") not in engine._ahead and engine.tokens_read(ref, "a") == 100
    finally:
        engine.close()
        alone.close()


def test_a_job_that_cannot_grow_on_a_card_stays_as_it_was_and_says_so(files):
    """The card has no memory for a job to remember more: the pass that needed it fails in words, the job has read
    what it had read, and goes on when there is memory again."""
    ref, key = ChunkRef(AS_USED), (AS_USED, "", "", "base")
    core = Told("cpu", kept=card.computed_again)
    engine = WholeEngine(locate_in(files), core, room=128, guesses=None)
    alone = WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again), room=128, guesses=None)
    try:
        engine.load(ref)
        alone.load(ref)
        want = [alone.run(ref, "a", tokens=LONG[:64]).tokens[0]]
        want.append(alone.run(ref, "a", tokens=[want[0]]).tokens[0])
        assert list(engine.run(ref, "a", tokens=LONG[:64]).tokens) == [want[0]]
        before = engine.job_bytes(ref, "a")
        core.left = card.LEFT_FREE  # nothing to spare
        # no room on this device now is its own kind of refusal: nothing is wrong with the job, which can go on elsewhere or later
        with pytest.raises(NoRoom, match="no memory of its own left for a job to remember 128 positions"):
            engine.run(ref, "a", tokens=[want[0]])
        refused = engine._write_together(ref, the_best({"a": want[0]}))["a"]
        assert isinstance(refused, NoRoom) and "no memory of its own left" in str(refused)
        from fjotur import transport

        assert transport._ERRORS[type(refused).__name__] is NoRoom  # and it is that on the far side of a connection, not a connection that failed
        assert engine.tokens_read(ref, "a") == 64 and engine.job_bytes(ref, "a") == before
        # a job that has read all it may is refused as ever: that is the job's own limit, and more room would not help
        # A job's state brought to a card with room to make the job but not for what it remembers: no room, as its own
        # kind of refusal (that is how a job comes that was turned away elsewhere), and nothing of it is kept here.
        whole = engine._models[key].whole
        moved = alone.export_state(ref, "a")
        small, large = (engine._chunks[ref].jobs["a"]._bytes_for(size) for size in (64, 128))  # what a job starts with, and what it grows to
        # (what it starts with is put aside while the larger is made: it is the difference between the two that there is no room for)
        core.left = card.LEFT_FREE + whole._room_to_work(0, whole.layers, 128, coming=1) + large - small - 1
        assert core.left >= card.LEFT_FREE + whole._room_to_work(0, whole.layers, 64, coming=1) + small  # (the job itself can be made)
        with pytest.raises(NoRoom, match="state for moved: the card has no memory of its own left for a job to remember 128 positions") as turned:
            engine.import_state(ref, "moved", moved)
        assert str(turned.value).endswith(f"; nor is there room with the {card.megabytes(small)} it has put aside in the host's memory while that is made")
        assert "moved" not in engine._chunks[ref].jobs and len(whole.jobs) == 1
        core.left = 1 << 40
        engine.import_state(ref, "moved", moved)
        assert engine.tokens_read(ref, "moved") == 65 and list(engine.run(ref, "moved", tokens=[want[1]]).tokens) == list(alone.run(ref, "a", tokens=[want[1]]).tokens)
        engine.run(ref, "full", tokens=LONG[:128])
        for refused in (engine._write_together(ref, the_best({"full": 1}))["full"], pytest.raises(EngineError, engine.run, ref, "full", tokens=[1]).value):
            assert isinstance(refused, EngineError) and not isinstance(refused, NoRoom)
        core.left = card.LEFT_FREE
        core.left = 1 << 40
        assert list(engine.run(ref, "a", tokens=[want[0]]).tokens) == [want[1]] and engine.job_bytes(ref, "a") > before
    finally:
        engine.close()
        alone.close()


@pytest.mark.parametrize("fails", [1, 2, 3])
def test_a_job_whose_memory_a_card_could_not_make_larger_as_jobs_are_written_together_is_told_where_it_stands(files, fails):
    """Jobs written together are each given room for their next token first. One whose larger memory the card
    could not make after putting aside what it had: is as it was (the card made what it had again), or stands at
    nothing read (it could not), or is gone from the card (nor the memory a job starts with). It is told so, as a
    refusal for want of room; the job beside it is written as it would have been alone; and the one refused is
    read again under its name, from where it stands."""
    ref = ChunkRef(AS_USED)
    core = Counted("cpu", kept=None)
    engine = WholeEngine(locate_in(files), core, room=128, guesses=None)
    alone = WholeEngine(locate_in(files), card.Card("cpu", kept=None), room=128, guesses=None)
    try:
        engine.load(ref)
        alone.load(ref)
        first = alone.run(ref, "r", tokens=LONG[:64]).tokens[0]
        second = alone.run(ref, "r", tokens=[first]).tokens[0]
        for job in ("a", "b"):
            assert list(engine.run(ref, job, tokens=LONG[:64]).tokens) == [first]
        chunk = engine._chunk(ref)
        memory, whole, start = chunk.jobs["a"], chunk.source.whole, card.LOOKS_OVER[0]
        assert memory.size == start and memory.read == 64
        # room for one job's larger memory once, not beside what it has
        core.total = (sum(mine.nbytes for mine in whole.jobs) + card.LEFT_FREE + memory._bytes_for(2 * start) - memory._bytes_for(start)
                      + whole._room_to_work(0, whole.layers, 2 * start))
        failed, making = [], memory._made

        def made(size):
            if len(failed) < fails:
                failed.append(size)
                raise core.t.OutOfMemoryError("no memory, says the card")
            return making(size)

        memory._made = made
        answers = engine._write_together(ref, the_best({"a": first, "b": first}))
        del memory._made
        core.total = 1 << 40
        said = ("for a job to remember 128 positions", "it stands at nothing read", "it is gone from it, and reads nothing more")[fails - 1]
        assert isinstance(answers["a"], NoRoom) and str(answers["a"]).endswith(said), answers["a"]
        assert failed == [2 * start, start, start][:fails]
        assert engine.tokens_read(ref, "a") == (64 if fails == 1 else 0)
        assert answers["b"] == second and engine.tokens_read(ref, "b") == 65
        again = [first] if fails == 1 else [*LONG[:64], first]
        assert list(engine.run(ref, "a", tokens=again).tokens) == [second]
    finally:
        engine.close()
        alone.close()


@pytest.mark.parametrize("fails", [1, 2, 3])
def test_a_state_brought_to_a_card_that_could_not_make_its_memory_larger_leaves_nothing_of_the_job_there(files, fails, monkeypatch):
    """A job's state comes to a card whose job for it must grow to hold it, and the card cannot make the larger
    memory after putting the smaller aside (once; nor what it had; nor what a job starts with). However far that
    went, the state is refused for want of room, nothing of the job is kept here, and it comes again once the
    card has memory."""
    ref = ChunkRef(AS_USED)
    core = Counted("cpu", kept=None)
    engine = WholeEngine(locate_in(files), core, room=128, guesses=None)
    alone = WholeEngine(locate_in(files), card.Card("cpu", kept=None), room=128, guesses=None)
    try:
        engine.load(ref)
        alone.load(ref)
        token = alone.run(ref, "a", tokens=LONG[:90]).tokens[0]
        moved = alone.export_state(ref, "a")
        chunk = engine._chunk(ref)
        whole, start = chunk.source.whole, card.LOOKS_OVER[0]
        asked, making = [], card.Memory._made

        def made(self, size):
            asked.append(size)
            if len(asked) == 1:  # the memory the new job starts with: made, and from then on the card has room for
                first = making(self, size)  # its larger memory once, not beside what it has
                core.total = card.LEFT_FREE + self._bytes_for(2 * start) + whole._room_to_work(0, whole.layers, 2 * start)
                return first
            if len(asked) <= 1 + fails:
                raise core.t.OutOfMemoryError("no memory, says the card")
            return making(self, size)

        monkeypatch.setattr(card.Memory, "_made", made)
        with pytest.raises(NoRoom, match="state for moved: the card has no memory left for a job to remember 128 positions"):
            engine.import_state(ref, "moved", moved)
        monkeypatch.undo()
        assert asked == [start, 2 * start, start, start][:min(2 + fails, 4)]  # (the last of them made, where one was)
        assert "moved" not in chunk.jobs and not whole.jobs and engine.tokens_read(ref, "moved") == 0
        core.total = 1 << 40
        engine.import_state(ref, "moved", moved)
        assert engine.tokens_read(ref, "moved") == 90
        assert list(engine.run(ref, "moved", tokens=[token]).tokens) == list(alone.run(ref, "a", tokens=[token]).tokens)
    finally:
        engine.close()
        alone.close()


def test_a_grown_jobs_state_crosses_to_a_job_that_has_not_grown(files):
    """What a job remembers after it has grown, handed to another engine: the job there is given the memory it
    needs as the state arrives, and goes on with the same tokens."""
    ref = ChunkRef(AS_USED)
    here, there = (WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again), room=128, guesses=None) for _ in range(2))
    try:
        here.load(ref)
        there.load(ref)
        token = here.run(ref, "a", tokens=LONG[:90]).tokens[0]
        there.import_state(ref, "b", here.export_state(ref, "a"))
        assert there.tokens_read(ref, "b") == 90 and there.job_bytes(ref, "b") == here.job_bytes(ref, "a")
        for _ in range(5):
            mine, theirs = here.run(ref, "a", tokens=[token]).tokens[0], there.run(ref, "b", tokens=[token]).tokens[0]
            assert mine == theirs
            token = mine
        here.rewind(ref, "a", 60)  # and taken back to under its first size, it keeps the memory it has
        assert here.tokens_read(ref, "a") == 35 and here.job_bytes(ref, "a") == there.job_bytes(ref, "b")
    finally:
        here.close()
        there.close()


def test_jobs_of_different_sizes_of_memory_are_shared_passes_with_their_like(files):
    """Twelve jobs that have read some forty tokens and twelve that have read past the first size of memory, all asking
    at once: two passes, one for each size, none computed alone; and when the short ones have all grown, the
    places they sat in are given back for the larger ones."""
    ref, key = ChunkRef(AS_USED), (AS_USED, "", "", "base")
    prompts = [LONG[at:at + 40 + at % 4] for at in range(12)] + [LONG[at:at + 70 + at % 9] for at in range(12)]
    alone = WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again), room=128, guesses=None)
    try:
        alone.load(ref)
        probe = alone._models[key].whole.job(128, 0, LAYERS, True, True)
        probe.hold(128)
        shared = WholeEngine(locate_in(files), card.Card("cpu", kept=card.computed_again, together=26 * probe.nbytes), room=128, guesses=None)
        try:
            shared.load(ref)
            assert written_together(shared, ref, prompts, 4) == written_alone(alone, ref, prompts, 4)
            assert shared.together_sizes == {12: 8} and shared.apart == 0 and shared.halved == 0 and shared.reseated == 0
            whole = shared._models[key].whole
            assert sorted(size for _, _, size in whole.seats.side_by_side) == [64, 128]
            token = {f"job {at}": 1 for at in range(24)}
            for _ in range(25):  # the short ones read past 64 as well
                token = shared._write_together(ref, the_best(token))
                assert not any(isinstance(answer, Exception) for answer in token.values())
            assert shared.apart == 0 and shared.together_sizes[24] > 0  # all of one size now, and one pass
            assert [size for _, _, size in whole.seats.side_by_side] == [128] or whole.seats.taken() <= whole.share + 2 * probe.nbytes
        finally:
            shared.close()
    finally:
        alone.close()


@pytest.fixture(scope="module")
def own_on_a_processor():
    """The card's own kernels, their text compiled for this processor and run there (``kernels_on_a_processor``)."""
    import kernels_on_a_processor

    return kernels_on_a_processor.here(torch)


def test_the_cards_kernel_that_ends_several_positions_sums_gives_what_the_separate_steps_give(own_on_a_processor):
    """``card_own``'s ``ended``: each run's 32-bit sums times that run's step, the runs added, the bias joined, the
    shift and the limit. Set against the same in the reference's words, for sums and shifts at their limits, with
    a bias and without, and for counts that do not fill a block of threads."""
    made = torch.Generator().manual_seed(5)
    for runs, positions, rows, biased, limit in ((1, 1, 7, True, 2**15 - 1), (3, 5, 37, False, 2**23 - 1), (9, 17, 300, True, 2**62), (2, 64, 256, True, 2**15 - 1)):
        sums = torch.randint(-2**24, 2**24, (runs, positions, rows), generator=made, dtype=torch.int32)
        sums[:, 0, :], sums[:, -1, 0] = 2**24, -2**24  # as large as a run of 1024 columns of bytes comes, each way
        steps = torch.randint(1, 259, (runs, positions), generator=made)
        held = {"by": torch.randint(-3, 21, (rows,), generator=made)}
        held["by"][:3] = torch.tensor([0, 1, 20])
        if biased:
            held["b"] = torch.randint(-2**30, 2**30, (rows,), generator=made)
        total = (sums.long() * steps[:, :, None]).sum(0) + held.get("b", 0)
        want = integer_spec.shift(total, held["by"][None, :].expand(positions, rows)).clamp(-limit, limit)
        assert torch.equal(own_on_a_processor.ended(held, sums, steps, limit), want), (runs, positions, rows)


def test_the_cards_kernel_for_one_positions_sums_gives_what_the_separate_steps_give(own_on_a_processor):
    """``card_own``'s ``product_of_one``: 32 threads to a row, each taking every 32nd four bytes of it, their sums
    handed along and ended by the first. Set against the sums of products taken plainly, for rows that do not
    fill a block and widths that leave some threads nothing."""
    made = torch.Generator().manual_seed(6)
    for runs, rows, wide, biased, limit in ((1, 5, 64, True, 2**15 - 1), (3, 37, 1024, False, 2**23 - 1), (2, 300, 160, True, 2**62)):
        weights = torch.randint(-127, 128, (runs, rows, wide), generator=made, dtype=torch.int8)
        values = torch.randint(-127, 128, (runs, 1, wide), generator=made, dtype=torch.int8)
        weights[:, 0], values[0] = 127, 127  # a row's sum as large as it comes
        steps = torch.randint(1, 259, (runs,), generator=made)
        held = {"bytes": weights, "by": torch.randint(-3, 21, (rows,), generator=made)}
        if biased:
            held["b"] = torch.randint(-2**30, 2**30, (rows,), generator=made)
        total = ((weights.long() * values.long()).sum(-1) * steps[:, None]).sum(0) + held.get("b", 0)
        want = integer_spec.shift(total, held["by"]).clamp(-limit, limit)[None, :]
        assert torch.equal(own_on_a_processor.product_of_one(held, values, steps, limit), want), (runs, rows, wide)


def test_the_cards_kernel_for_looking_back_gives_what_it_is_written_out_as(own_on_a_processor, exported):  # noqa: F811
    """``card_own``'s ``looked_back``, its own text run a block of threads at a time, against the same written out
    line for line below (which another test sets against the card's other way of looking back): heads that
    share what one remembers, positions that look as far as they have read, rows read in another order than they
    lie, and what is remembered at its limits; heads that are whole eights, which are read eight numbers at a time, and
    others, which are read a number at a time."""
    from fjotur.engines.whole import card_own

    ways = set()
    made = torch.Generator().manual_seed(7)
    exps = torch.from_numpy(np.asarray(exported[AS_USED]["exp"])).to(torch.int32)
    for heads, share, positions, head, row in ((2, 3, 5, 16, 41), (4, 1, 1, 32, 9), (3, 2, 2, 48, 130), (2, 18, 3, 16, 70),  # (the last: more heads sharing than are taken at once)
                                              (2, 2, 2, 20, 37), (1, 2, 2, 12, 9), (1, 1, 2, 256, 700),
                                              (1, 1, 2, 8, 300), (1, 1, 2, 24, 90), (1, 1, 1, 120, 1100), (1, 1, 1, 264, 70)):
        ways.add(card_own.by_eights(head))
        q = torch.randint(-integer_spec.TOP, integer_spec.TOP + 1, (heads, share, positions, head), generator=made)
        keys, values = (torch.randint(-integer_spec.TOP, integer_spec.TOP + 1, (heads + 2, row, head), generator=made, dtype=torch.int16) for _ in range(2))
        keys[0, :2], values[0, :2] = integer_spec.TOP, -integer_spec.TOP
        rows = torch.randperm(heads + 2, generator=made)[:heads]
        last = torch.randint(0, row, (heads * positions,), generator=made)
        last[0], last[-1] = 0, row - 1
        for by_scores, fine, by_mixed in ((14, 10, 16), (9, 7, 18)):
            want = looked_back_as_the_cards_kernel_does(q, keys, values, rows, last, exps.long(), row, by_scores, fine, by_mixed)
            at = own_on_a_processor.at
            got = own_on_a_processor.looked_back(q, at(keys, rows, row), at(values, rows, row), last, exps, row, by_scores, fine, by_mixed)
            assert torch.equal(got, want), (heads, share, positions, head, row, by_scores)
            # ... and told which places each looks at, in an order of their own: the first so many of each list
            looks = torch.stack([torch.randperm(row, generator=made) for _ in range(heads * positions)]).to(torch.int32)
            want = looked_back_as_the_cards_kernel_does(q, keys, values, rows, last, exps.long(), row, by_scores, fine, by_mixed, looks)
            got = own_on_a_processor.looked_back(q, at(keys, rows, row), at(values, rows, row), last, exps, row, by_scores, fine, by_mixed, looks)
            assert torch.equal(got, want), (heads, share, positions, head, row, by_scores, "listed")
            in_order = torch.arange(row, dtype=torch.int32).repeat(heads * positions, 1)  # (the places as they lie, listed: what no list gives)
            assert torch.equal(own_on_a_processor.looked_back(q, at(keys, rows, row), at(values, rows, row), last, exps, row, by_scores, fine, by_mixed, in_order),
                               own_on_a_processor.looked_back(q, at(keys, rows, row), at(values, rows, row), last, exps, row, by_scores, fine, by_mixed))
    assert ways == {True, False}


@pytest.mark.parametrize("head", [16, 20], ids=["eight numbers at a time", "a number at a time"])
def test_the_cards_kernel_looks_back_at_places_that_score_alike_at_the_most_there_is(own_on_a_processor, exported, head):  # noqa: F811
    """Every place the best one (all count alike), or every other at the most a score comes to and the rest at the
    least; the values all at one limit, or half at each so that what is added up goes far one way and comes back."""
    exps = torch.from_numpy(np.asarray(exported[AS_USED]["exp"])).to(torch.int32)
    row, top = 3000, integer_spec.TOP
    q = torch.full((1, 1, 2, head), top)
    last, rows, at = torch.tensor([row - 1, 1]), torch.tensor([0]), own_on_a_processor.at
    alike = torch.full((1, row, head), top, dtype=torch.int16)
    by_turns, there_and_back = alike.clone(), alike.clone()
    by_turns[:, 1::2] = -top
    there_and_back[:, row // 2:] = -top
    for keys in (alike, by_turns):
        for values in (alike, -alike, there_and_back):
            want = looked_back_as_the_cards_kernel_does(q, keys, values, rows, last, exps.long(), row, 14, 10, 0)
            assert torch.equal(own_on_a_processor.looked_back(q, at(keys, rows, row), at(values, rows, row), last, exps, row, 14, 10, 0), want)


def test_the_cards_kernel_looks_back_at_what_does_not_begin_at_a_whole_sixteen_of_bytes(own_on_a_processor, exported):  # noqa: F811
    """Eight numbers are read at once only from where a card may: keys, or values, that begin two bytes on give the same."""
    made, row, head = np.random.default_rng(5), 90, 16
    exps = torch.from_numpy(np.asarray(exported[AS_USED]["exp"])).to(torch.int32)
    some = lambda *shape: torch.from_numpy(made.integers(-20000, 20001, shape))  # noqa: E731
    q, last, rows, at = some(1, 1, 2, head), torch.tensor([row - 1, 40]), torch.tensor([0]), own_on_a_processor.at
    beside = lambda kept: torch.cat([kept.new_zeros(1), kept.reshape(-1)])[1:].view(kept.shape)  # noqa: E731
    keys, values = some(1, row, head).to(torch.int16), some(1, row, head).to(torch.int16)
    want = looked_back_as_the_cards_kernel_does(q, keys, values, rows, last, exps.long(), row, 14, 10, 0)
    for k, v in ((beside(keys), values), (keys, beside(values)), (keys, values)):
        assert torch.equal(own_on_a_processor.looked_back(q, at(k, rows, row), at(v, rows, row), last, exps, row, 14, 10, 0), want)


def test_what_places_count_for_fits_the_bits_the_cards_kernel_gives_it_however_many_there_are():
    """``looked_back`` takes what a place counts for as 18 bits, 9 and 9, adds 64 products of each half with a value
    in 32 bits, and all of them in 64. What places count for comes to no more than a little over 2^16 together,
    however many there are: up to the longest text a model on the list reads (2^20)."""
    top, most, together = integer_spec.TOP, 0, 0
    for many in (*range(1, 70), 1000, 4095, 4096, 4097, 2**15, 2**18, 2**20):
        for each in (1, 2, 3, 31, 2047, 2048, 4095, 4096):  # (4096: what the best place's part is)
            for total in {many * each, 4096 + (many - 1) * each}:
                past = sum(total >= 2 ** (12 + i) for i in range(30))
                counts = [(part * (2**23 // (total >> past))) >> (past + 7) for part in (each, 4096)[:1 + (total != many * each)]]
                most, together = max(most, *counts), max(together, counts[0] * many)
    assert most < 2**18 and together < 2**16 * 1.01
    assert 64 * 511 * top < 2**31 and 64 * (2**18 >> 9) * top < 2**31  # a half's 64 products
    assert 2 * top * top < 2**31  # two of a score's products
    assert 2**20 * 2**18 * top < 2**63  # and all of them, were every one the most there is


def test_which_heads_are_read_eight_numbers_at_a_time():
    from fjotur.engines.whole import card_own

    assert card_own.by_eights(16) and not card_own.by_eights(20) and card_own.by_eights(1024) and not card_own.by_eights(1032)
    assert card_own.threads_to_look(20) == 32 and card_own.threads_to_look(16) == 256 and card_own.threads_to_look(1024) == 1024


def test_the_cards_kernel_that_writes_what_is_remembered_writes_each_place_it_is_told_and_no_other(own_on_a_processor):
    """``card_own``'s ``remembered``: each unit's keys and values, 16-bit, at the address given for that unit: in
    memory of different jobs, of different sizes, lying apart. Nothing else in any of them changes."""
    made = torch.Generator().manual_seed(8)
    head, units = 24, 37
    memories = [torch.full((2, size + 1, head), -5, dtype=torch.int16) for size in (4, 9, 64)]  # three jobs': keys (0) and values (1) of each
    where = [(int(torch.randint(0, 3, (1,), generator=made)), int(torch.randint(0, 5, (1,), generator=made))) for _ in range(units)]
    where = list(dict.fromkeys(where))  # (two units writing one place: only where neither is real)
    k, v = (torch.randint(-integer_spec.TOP, integer_spec.TOP + 1, (len(where), head), generator=made) for _ in range(2))
    k[0], v[0] = integer_spec.TOP, -integer_spec.TOP
    to = lambda which: torch.tensor([memories[job][which].data_ptr() + place * head * 2 for job, place in where])  # noqa: E731
    own_on_a_processor.remembered(k, v, to(0), to(1))
    want = [torch.full_like(memory, -5) for memory in memories]
    for unit, (job, place) in enumerate(where):
        want[job][0, place], want[job][1, place] = k[unit].to(torch.int16), v[unit].to(torch.int16)
    assert all(torch.equal(memory, wanted) for memory, wanted in zip(memories, want))


def looked_back_as_the_cards_kernel_does(q, keys, values, rows, last, exps, row, by_scores, fine, by_mixed, looks=None):
    """``card_own``'s ``looked_back`` kernel, written out again here line for line (a unit at a time, with no
    threads): what it reads where, and the steps it takes. So that where the kernel reads, how far it looks and
    how it rounds can be set against the card's other way of looking back on a machine without a card."""
    heads, share, positions, head = q.shape
    k, v = (kept.reshape(-1, row, head).to(torch.int64) for kept in (keys, values))
    mixed = torch.zeros_like(q)
    shift = integer_spec.shift
    for r in range(heads):
        for s in range(share):
            for p in range(positions):
                asks, count = q[r, s, p], int(last[r * positions + p]) + 1
                places = torch.arange(count) if looks is None else looks[r * positions + p, :count].long()  # (the places it looks at: as they lie, or the ones it is told)
                mine = (k[int(rows[r])][places] * asks).sum(-1)
                mine = shift(mine, by_scores).clamp(-integer_spec.STREAM, integer_spec.STREAM)
                mine = exps[shift(mine.max() - mine, fine - 7).clamp(max=2560)].to(torch.int64)
                total = int(mine.sum())
                past = sum(total >= 2 ** (12 + i) for i in range(30))
                mine = (mine * (2**23 // (total >> past))) >> (past + 7)
                mixed[r, s, p] = shift((mine[:, None] * v[int(rows[r])][places]).sum(0), by_mixed).clamp(-integer_spec.TOP, integer_spec.TOP)
    return mixed


@pytest.fixture(scope="module")
def two_kinds(exported_two_kinds, tmp_path_factory):  # noqa: F811
    """The model of three layers that keep a matrix to one of attention, saved as a file."""
    directory = tmp_path_factory.mktemp("two_kinds_whole")
    np.savez(directory / "two_kinds.npz", **exported_two_kinds)
    return directory


def parts_hold_what_their_layers_come_to(whole, room):
    """Every part of the model a job can be made of: the job, made by the core and with memory for all it may read,
    holds what the model says its layers come to together (on the processor's core less by the few bytes a job has
    whatever its layers, at the most 12 a layer). How many parts were looked at."""
    each, seen = whole.a_job_holds(room), 0
    assert len(each) == whole.layers and all(isinstance(held, int) and held > 0 for held in each)
    for first in range(whole.layers):
        for last in range(first + 1, whole.layers + 1):
            try:
                job = whole.job(room, first, last, first == 0, last == whole.layers)
            except ValueError as refused:  # (the layer a table is read before is only in a part that starts the model)
                assert "the rows are found by the tokens" in str(refused), refused
                continue
            if isinstance(job, card.Memory):
                job.hold(room)  # it starts small, and grows to this as it reads
                held, spare = job.nbytes, 0
            else:
                held, spare = job.nbytes + (job.most_to_take_back() if whole.gives_back else 0), 12 * (last - first)
            said = sum(each[first:last])
            assert held <= said <= held + spare, (first, last, room, held, said)
            seen += 1
    return seen


@pytest.mark.parametrize("core", ["processor", "card, passes kept", "card, memory where it lies"])
@pytest.mark.parametrize("which", ["plain", "keeps matrices", "chooses", "reads a table"])
def test_what_a_job_holds_of_each_layer_adds_up_to_what_a_job_of_any_part_holds(which, core, files, two_kinds, exported_choosing, exported_with_a_table, tmp_path):  # noqa: F811
    """A model says what a job comes to hold of each of its layers, for a text of some length; a pool counts a
    part of the model by adding its layers up. Layers differ (one remembers every position, another a matrix and
    nothing by the position, one has a table's last positions besides), so it is checked against the jobs the core
    itself makes, of every part of the model, at several lengths: of layers that look back, layers that keep a
    matrix, a model that chooses positions, and one that reads a table. And the engine says it for the lengths it
    says its room for, by the same word, without loading anything; a device passes it on."""
    from fjotur.agent import DeviceAgent
    from fjotur.engines.whole.engine import lengths_read

    for name, arrays in (("chooses", exported_choosing), ("with_a_table", exported_with_a_table)):
        np.savez(tmp_path / f"{name}.npz", **arrays)
    locate, name = {"plain": (locate_in(files), AS_USED), "keeps matrices": (locate_in(two_kinds), "two_kinds"),
                    "chooses": (locate_in(tmp_path), "chooses"), "reads a table": (locate_in(tmp_path), "with a table")}[which]
    cores = {"processor": CORES["processor"], "card, passes kept": lambda: Told("cpu", kept=card.computed_again), "card, memory where it lies": lambda: where_memory_lies(card=Told)}
    engine, ref = WholeEngine(locate, cores[core](), room=128), ChunkRef(name)
    try:
        said = engine.job_holds_by_layer(ref)
        assert not engine.used_bytes()  # nothing was loaded to say it
        whole = engine._source(ref).whole
        assert list(said) == lengths_read(whole.positions)
        assert all(by_layer == tuple(whole.a_job_holds(length)) for length, by_layer in said.items())
        assert DeviceAgent("d", engine, 1 << 30).job_holds_by_layer(ref) == said
        # A pool that counts a text of a length between two of those by the longer counts no layer short: what a
        # job holds of a layer never falls as the text it may read grows.
        rooms = sorted({1, 2, 47, 48, 64, 100, 1000, whole.positions - 1, whole.positions})
        held = [whole.a_job_holds(room) for room in rooms]
        assert all(less <= more for shorter, longer in zip(held, held[1:]) for less, more in zip(shorter, longer))
        assert held[0] != held[-1]
        rooms = sorted({room for room in (48, 64, 100, 128, whole.positions) if room <= whole.positions})
        seen = [parts_hold_what_their_layers_come_to(whole, room) for room in rooms]
        assert min(seen) >= whole.layers  # (at the least every part that starts the model)
        longer, shorter = whole.a_job_holds(rooms[-1]), whole.a_job_holds(rooms[0])
        assert all(more >= less for more, less in zip(longer, shorter)) and sum(longer) > sum(shorter)
    finally:
        engine.close()


@pytest.mark.parametrize("core", ["processor", "card, passes kept"])
def test_what_a_pool_counts_a_part_to_remember_for_a_job_is_no_less_than_the_job_it_makes_holds(core, two_kinds):
    """The pool counts a part by what the device said of each layer (``ModelFacts.layers_hold``); the core makes the
    job. For every part of a model whose layers differ much (three keep a matrix to each one that looks back), at
    lengths it says and shorter, the count is never less than the job, and on the card's core at a length it says it
    is the job exactly. Spread evenly over the layers instead (as the averages do), some parts are counted
    short: the table is what counts."""
    from fjotur.agent import DeviceAgent
    from fjotur.measure import LayerTiming, model_facts

    told = Told("cpu", kept=card.computed_again) if core.startswith("card") else CORES[core]()
    engine = WholeEngine(locate_in(two_kinds), told, room=128)
    try:
        agent = DeviceAgent("d", engine, 1 << 30)
        whole = engine._source(ChunkRef("two_kinds")).whole
        facts = model_facts(agent, "two_kinds", whole.layers, LayerTiming(1.0, 1.0, 1.0, state_bytes=0, hidden_bytes=1))
        assert facts.holds_by_layer, "the device says what a job holds of each layer"
        short = []

        def spread(first, last, room):  # the same whole, spread evenly over the layers
            each = next(each for length, each in facts.holds_by_layer if length >= room)
            return sum(each) * (last - first) // whole.layers
        for room in sorted({48, 64, 100, whole.positions}):
            for first in range(whole.layers):
                for last in range(first + 1, whole.layers + 1):
                    try:
                        job = whole.job(room, first, last, first == 0, last == whole.layers)
                    except ValueError as refused:  # (the layer a table is read before is only in a part that starts the model)
                        assert "the rows are found by the tokens" in str(refused), refused
                        continue
                    if isinstance(job, card.Memory):
                        job.hold(room)  # it starts small, and grows to this as it reads
                        held = job.nbytes
                    else:
                        held = job.nbytes + (job.most_to_take_back() if whole.gives_back else 0)
                    counted = facts.layers_hold(first, last, room)
                    assert counted >= held, (first, last, room, counted, held)
                    if isinstance(job, card.Memory) and room in dict(facts.holds_by_layer):
                        assert counted == held, (first, last, room)  # at a length it says: the job exactly
                    if spread(first, last, room) < held:
                        short.append((first, last, room))
        assert short, "by the averages some parts are counted short"
    finally:
        engine.close()


def test_a_job_on_layers_that_keep_a_matrix_is_handed_over_and_goes_on_exactly_where_it_stood(two_kinds):
    here, there = (WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128) for _ in range(2))
    try:
        ref = ChunkRef("two_kinds")
        here.load(ref)
        there.load(ref)
        first = here.run(ref, "here", tokens=SHORT).tokens
        state = here.export_state(ref, "here")
        sorts = [type(state.layers[n]).__name__ for n in sorted(state.layers)]
        assert sorts == ["MatrixState"] * 3 + ["LayerState"] + ["MatrixState"] * 3 + ["LayerState"]
        matrix = state.layers[0]
        assert (matrix.matrix.dtype, matrix.share.dtype, matrix.coarseness.dtype, matrix.last.dtype) == ("int32", "int64", "int64", "int16")
        there.import_state(ref, "moved", state)
        feed = list(first)
        for _ in range(5):
            mine, theirs = here.run(ref, "here", tokens=feed, with_scores=True), there.run(ref, "moved", tokens=feed, with_scores=True)
            assert np.array_equal(scores(mine), scores(theirs)) and mine.read == theirs.read
            feed = list(mine.tokens)
        grown = here.export_state(ref, "here")
        assert grown.layers[0].nbytes == matrix.nbytes and grown.layers[3].nbytes > state.layers[3].nbytes  # the same size however long

        # A layer of the wrong sort, or a matrix of the wrong shape, is refused, and says which layer.
        swapped = JobState(state.tokens_read, {**state.layers, 0: state.layers[3]}, state.weights)
        with pytest.raises(EngineError, match="layer 0: keys and values, where this layer keeps a matrix"):
            there.import_state(ref, "swapped", swapped)
        narrow = Array((1, *matrix.matrix.shape[1:]), "int32", bytes(4 * int(np.prod(matrix.matrix.shape[1:]))))
        with pytest.raises(EngineError, match="layer 0"):
            there.import_state(ref, "narrow", JobState(state.tokens_read, {**state.layers, 0: replace(matrix, matrix=narrow)}, state.weights))
        # Laid out otherwise (a core before or after this one): refused even where the shape is the same.
        assert matrix.layout == "heads, values, keys"
        with pytest.raises(EngineError, match="laid out as heads, keys, values"):
            there.import_state(ref, "other", JobState(state.tokens_read, {**state.layers, 0: replace(matrix, layout="heads, keys, values")}, state.weights))
    finally:
        here.close()
        there.close()


@pytest.mark.parametrize("core", sorted(CORES))
def test_every_state_a_job_with_matrices_can_be_handed_over_in_is_taken_in(two_kinds, core):
    """Of nothing read, a position, a long text, one token over and over, a fork, and one read on: whatever a core leaves is
    within what is asked of a state that comes."""
    engine = WholeEngine(locate_in(two_kinds), CORES[core](), room=700)
    try:
        ref = ChunkRef("two_kinds")
        engine.load(ref)
        some, reached = np.random.default_rng(3), []

        def taken_in(job):
            state = engine.export_state(ref, job)
            for layer in state.layers.values():
                if type(layer).__name__ == "MatrixState":
                    share, halved = (np.frombuffer(array.data, "int64") for array in (layer.share, layer.coarseness))
                    assert (share > 1 << 30).all() and (share <= 1 << 31).all() and (halved >= 0).all() and (halved <= 12).all()
                    reached.extend(halved.tolist())
            engine.import_state(ref, "back", state)
            assert engine.export_state(ref, "back") == state

        engine.run(ref, "a", tokens=[5])
        taken_in("a")
        for _ in range(12):
            engine.run(ref, "a", tokens=[int(token) for token in some.integers(1, 60, 45)])
            taken_in("a")
        engine.fork(ref, "a", "b")
        taken_in("b")
        engine.run(ref, "b", tokens=[7])
        taken_in("b")
        engine.run(ref, "same", tokens=[3] * 400)
        taken_in("same")
        ref = ChunkRef("two_kinds", Part(0, 3, reads_tokens=True, gives_scores=False))  # its first layers, that keep a matrix each
        engine.load(ref)
        engine.run(ref, "a", tokens=[5])
        engine.rewind(ref, "a", 1)  # nothing read any more
        assert engine.export_state(ref, "a").tokens_read == 0
        taken_in("a")
        engine._job(engine._chunk(ref), "new")  # and one that never read any
        new = engine.export_state(ref, "new")
        assert new.tokens_read == 0
        engine.import_state(ref, "back", new)
        assert engine.export_state(ref, "back") == new
        want = engine.run(ref, "never handed over", tokens=[5, 6, 7]).hidden
        assert engine.run(ref, "back", tokens=[5, 6, 7]).hidden == want  # it reads on as one that was not handed over
    finally:
        engine.close()


def test_a_matrix_is_taken_in_only_with_a_share_and_a_count_of_halvings_the_core_itself_leaves(two_kinds):
    engine = WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128)
    try:
        ref = ChunkRef("two_kinds")
        engine.load(ref)
        feed = SHORT
        for _ in range(40):  # what a text leaves, however long: always within
            feed = list(engine.run(ref, "stands", tokens=feed).tokens)
            for layer in engine.export_state(ref, "stands").layers.values():
                if type(layer).__name__ == "MatrixState":
                    share, halved = (np.frombuffer(array.data, "int64") for array in (layer.share, layer.coarseness))
                    assert (share > 1 << 30).all() and (share <= 1 << 31).all() and (halved >= 0).all() and (halved <= 12).all()
        state = engine.export_state(ref, "stands")
        assert state.tokens_read > 0  # (a share of 0 is a new job's only)
        matrix, many = state.layers[0], int(np.prod(state.layers[0].share.shape))

        def with_one(what, number):  # the last head's, where every other is as it was
            array = getattr(matrix, what)
            numbers = np.frombuffer(array.data, "int64").copy()
            numbers[many - 1] = number
            return JobState(state.tokens_read, {**state.layers, 0: replace(matrix, **{what: Array(array.shape, "int64", numbers.tobytes())})}, state.weights)

        for what, numbers, said in (("share", (0, -1, 1, 1 << 30, (1 << 31) + 1, 1 << 62, -(1 << 63)), "how much of a matrix counts"),
                                    ("coarseness", (-1, 13, 70, 1 << 40, 1 << 62, -(1 << 63)), "halved between 0 and 12 times")):
            for number in numbers:
                with pytest.raises(EngineError, match="layer 0: .*" + said):
                    engine.import_state(ref, "stands", with_one(what, number))
                assert engine.export_state(ref, "stands") == state, (what, number)  # refused: the job of that name as it stood
        for what, numbers in (("share", ((1 << 30) + 1, 1 << 31)), ("coarseness", (0, 12))):  # the ends of each are taken, and read on
            for number in numbers:
                engine.import_state(ref, "at the end", with_one(what, number))
                assert engine.run(ref, "at the end", tokens=[9]).tokens
    finally:
        engine.close()


def test_a_matrix_is_taken_in_only_with_numbers_a_core_itself_leaves(two_kinds):
    """What a position writes into a matrix is cut off at the same number either way, and so is what enters the
    layer: the least number their types hold is in no state a core left, and a state with it is refused, the job
    of that name left as it stood. The numbers at either end are taken, and a card's core and the processor's
    read on from them alike."""
    engines = {"the processor's": WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128),
               "a card's": WholeEngine(locate_in(two_kinds), card.Card("cpu", kept=None), room=128)}
    try:
        ref = ChunkRef("two_kinds")
        for engine in engines.values():
            engine.load(ref)
        engine = engines["the processor's"]
        ends = {"matrix": ("int32", (1 << 31) - 1, "a number of a matrix"), "last": ("int16", (1 << 15) - 1, "a number that entered the layer")}
        feed = SHORT
        for _ in range(40):  # what a text leaves, however long: always within
            feed = list(engine.run(ref, "stands", tokens=feed).tokens)
            for layer in engine.export_state(ref, "stands").layers.values():
                if type(layer).__name__ == "MatrixState":
                    for what, (kind, most, _) in ends.items():
                        assert getattr(layer, what).dtype == kind and np.abs(np.frombuffer(getattr(layer, what).data, kind).astype(np.int64)).max() <= most
        state = engine.export_state(ref, "stands")
        matrix = state.layers[0]

        def with_one(what, number):  # the last number of it, where every other is as it was
            array = getattr(matrix, what)
            numbers = np.frombuffer(array.data, array.dtype).copy()
            assert numbers.size
            numbers[-1] = number
            return JobState(state.tokens_read, {**state.layers, 0: replace(matrix, **{what: Array(array.shape, array.dtype, numbers.tobytes())})}, state.weights)

        for what, (_, most, said) in ends.items():
            for name, each in engines.items():
                each.import_state(ref, "stands", state)
                with pytest.raises(EngineError, match="layer 0: " + said + f" is between -{most} and {most}"):
                    each.import_state(ref, "stands", with_one(what, -most - 1))
                assert each.export_state(ref, "stands") == state, (what, name)  # refused: the job of that name as it stood
            for number in (most, -most):  # the ends are taken, and every core reads on from them alike
                read = {}
                for name, each in engines.items():
                    each.import_state(ref, "at the end", with_one(what, number))
                    ran = each.run(ref, "at the end", tokens=[9, 8, 7])
                    read[name] = (ran.hidden, list(ran.tokens), each.export_state(ref, "at the end"))
                assert read["a card's"] == read["the processor's"], (what, number)
    finally:
        for engine in engines.values():
            engine.close()


def test_a_job_on_layers_that_keep_a_matrix_is_taken_back_whole_or_within_a_pass_asked_about_several_positions(two_kinds):
    """A matrix is not kept as it stood at each token: a job on such layers is taken back whole, or not at all. But
    a pass asked about more than its last position may have read guesses, so the processor's core keeps what gives
    all but the first of those positions back, until the job reads on: taken back so, the job is the one that
    never read them."""
    engine = WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128)
    try:
        ref = ChunkRef("two_kinds")
        engine.load(ref)
        first = engine.run(ref, "a", tokens=SHORT).tokens
        read = engine.tokens_read(ref, "a")
        with pytest.raises(CannotTakeBack, match="all of them or none"):
            engine.rewind(ref, "a", 2)
        with pytest.raises(CannotTakeBack):
            engine.run(ref, "a", tokens=list(first), rewind=1)
        assert engine.tokens_read(ref, "a") == read  # nothing was taken back by either
        again = engine.run(ref, "a", tokens=SHORT, rewind=read).tokens  # all of it: read again from the start
        assert again == first and engine.tokens_read(ref, "a") == read
        # five more positions, the pass asked about the last four: three of them may go, the job then as one that read the other two only
        more = [9, 10, 11, 12, 13]
        engine.run(ref, "never", tokens=SHORT)
        engine.run(ref, "never", tokens=more[:2], last=2)
        for job in ("a", "by rewind"):
            engine.run(ref, job, tokens=SHORT) if job != "a" else None
            engine.run(ref, job, tokens=more, last=4)
            with pytest.raises(CannotTakeBack, match="or the last positions of a pass read to be taken back"):
                engine.rewind(ref, job, 4)  # (the first of the four is not a guess)
        engine.rewind(ref, "by rewind", 3)
        assert engine.export_state(ref, "by rewind") == engine.export_state(ref, "never")
        with pytest.raises(EngineError):  # a pass that cannot be read (not a token) leaves what it would have taken back
            engine.run(ref, "a", tokens=[10**9], rewind=3)
        assert engine.tokens_read(ref, "a") == read + 5
        want = engine.run(ref, "never", tokens=[14, 15], last=2, with_scores=True)
        got = engine.run(ref, "a", tokens=[14, 15], rewind=3, last=2, with_scores=True)
        assert got.tokens == want.tokens and np.array_equal(scores(got), scores(want)) and engine.export_state(ref, "a") == engine.export_state(ref, "never")
        engine.run(ref, "a", tokens=[16])  # read on: what was kept is of the pass before
        with pytest.raises(CannotTakeBack, match="all of them or none"):
            engine.rewind(ref, "a", 2)
        # what keeping that costs a job at most is said beforehand, for whoever counts how many jobs fit: a job that
        # has given back as many positions as are ever kept holds that much more than one that read the same plainly
        many = list(range(20, 20 + 65))
        engine.run(ref, "plainly", tokens=SHORT + many)
        most, plainly = engine.take_back_bytes(ref, "plainly"), engine.job_bytes(ref, "plainly")
        assert most > 0 and engine.take_back_bytes(ref, "nobody") == 0
        engine.run(ref, "kept", tokens=SHORT)
        engine.run(ref, "kept", tokens=many, last=65)
        assert engine.take_back_bytes(ref, "kept") == most and engine.job_bytes(ref, "kept") == plainly + most
        assert engine.job_bytes(ref, "a") < engine.job_bytes(ref, "kept")  # (three positions kept: room for fewer)
    finally:
        engine.close()


def test_a_line_of_two_chunks_on_layers_that_keep_a_matrix_gives_back_what_a_pass_was_asked_about(two_kinds):
    """A model cut in two, each half on an engine of its own, as on two devices: a pass asked about its last four
    positions goes through both with the same ``last``, and the next pass takes three of them back from both
    (``rewind``), as whoever checks guesses does. Each half then stands, to the byte, where the same half stands in
    a line that never read them; and each says beforehand how many it gives back."""
    from fjotur.engines.whole.forward import MOST_TAKEN_BACK

    front, back = ChunkRef("two_kinds", Part(0, 5, reads_tokens=True, gives_scores=False)), ChunkRef("two_kinds", Part(5, None, reads_tokens=False, gives_scores=True))
    here, there = (WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128) for _ in range(2))
    try:
        here.load(front), there.load(back)
        assert here.given_back(front) == there.given_back(back) == MOST_TAKEN_BACK
        assert here.goes_back(front) == there.goes_back(back) == 0  # (of the pass just read only: at rest, all of it or none)

        def through(job, tokens, **how):
            return there.run(back, job, hidden=here.run(front, job, tokens=tokens, **how).hidden, **how, with_scores=True)

        more = [9, 10, 11, 12, 13]
        through("never", SHORT), through("never", more[:2], last=2)
        through("line", SHORT), through("line", more, last=4)
        want, got = through("never", [14, 15], last=2), through("line", [14, 15], rewind=3, last=2)
        assert got.tokens == want.tokens and np.array_equal(scores(got), scores(want))
        assert here.export_state(front, "line") == here.export_state(front, "never") and there.export_state(back, "line") == there.export_state(back, "never")
        with pytest.raises(CannotTakeBack):  # (two positions were asked about: one may go, not both)
            here.run(front, "line", tokens=[16], rewind=2)
    finally:
        here.close(), there.close()


def test_guesses_checked_on_a_line_of_two_devices_whose_layers_keep_a_matrix_write_what_the_line_writes_alone(two_kinds):
    """The way a line is driven, over two devices that each hold half of a model whose layers keep a matrix: guesses
    checked a pass at a time and the misses taken back by the next pass (``guess_ahead``, guessing from the text)
    write what the line writes token by token; and measuring what its passes cost with guesses goes through."""
    from fjotur.agent import DeviceAgent
    from fjotur.contract import Slot
    from fjotur.coordinate import generate, guess_ahead, stop_and_forget
    from fjotur.lookup import repeats
    from fjotur.measure import time_checking

    front, back = ChunkRef("two_kinds", Part(0, 5, reads_tokens=True, gives_scores=False)), ChunkRef("two_kinds", Part(5, None, reads_tokens=False, gives_scores=True))
    engines = [WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128, guesses=None) for _ in range(2)]
    try:
        line = []
        for name, engine, ref in zip("ab", engines, (front, back)):
            agent = DeviceAgent(name, engine, 2**30)
            agent.assign([Slot("0", 2, None, frozenset({ref}))])
            line.append((agent, ref))
        prompt = [5, 6, 7, 8] * 6
        alone = list(generate(line, "alone", prompt, 20))
        stop_and_forget(line, "alone")

        def told(wrong):
            """Guesses that know the answer, the ``wrong``-th of every pass's made wrong (None: none is)."""
            def guess(text, many):
                right = alone[len(text) - len(prompt):][:many]
                return [t if i != wrong else (t + 1) % VOCAB for i, t in enumerate(right)]
            return guess

        # All right, the first wrong (none ever holds), the third wrong (two hold, the rest are taken back), and from
        # the text itself (a small model's may give nothing to guess by).
        for n, (source, holds) in enumerate([(told(None), True), (told(0), False), (told(2), True), (repeats, None)]):
            kept_from = {}
            guessed = [token for token, _ in guess_ahead(line, None, f"guessed-{n}", prompt, 20, most=4, otherwise=source, kept_from=kept_from)]
            assert guessed == alone, n
            assert holds is None or (kept_from.get("otherwise", 0) > 0) == holds, (n, kept_from)
            stop_and_forget(line, f"guessed-{n}")
        costs = time_checking(line, prompt, counts=(0, 1, 4), repeats=2)
        assert set(costs) == {0, 1, 4}
    finally:
        for engine in engines:
            engine.close()


def test_on_layers_that_keep_a_matrix_what_is_guessed_writes_the_same_and_leaves_the_job_the_same(two_kinds):
    """The processor's core gives back the guesses that did not hold where layers keep a matrix too: whatever is
    guessed (all right, all wrong, some of each; or from the text itself), what is written is what single passes
    write, and what the job remembers at the end is what they leave, to the byte."""
    ref, prompt = ChunkRef("two_kinds"), [5, 6, 7, 8] * 6  # a text that repeats: one that is guessed from itself guesses here
    plain = WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128, guesses=None)
    try:
        plain.load(ref)
        by_one = [plain.run(ref, "b", tokens=prompt).tokens[0]]
        for _ in range(19):
            by_one.append(plain.run(ref, "b", tokens=[by_one[-1]]).tokens[0])
        left = plain.export_state(ref, "b")
        assert list(plain.generate(ref, "a", prompt, 20)) == by_one and plain.guessed == {}
    finally:
        plain.close()
    for wrong in (0, 1, 3, None):
        said = {} if wrong is None else {"guesses": ToldTheAnswer(prompt, by_one, wrong)}  # (None: guessed from the text, as an engine does when nothing is said)
        engine = WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128, **said)
        try:
            engine.load(ref)
            assert list(engine.generate(ref, "a", prompt, 20)) == by_one, wrong
            assert engine.export_state(ref, "a") == left, wrong
            guessed = engine.guessed
            assert guessed["tokens"] == 19 and (guessed["guessed"] > 0 or wrong is None), wrong  # (what a small model writes may give the text nothing to guess by)
            if wrong == 0:
                assert guessed["held"] == guessed["guessed"] and guessed["passes"] <= 5
            if wrong == 1:
                assert guessed["held"] == 0 and guessed["passes"] == 19
            if wrong == 3:
                assert 0 < guessed["held"] < guessed["guessed"] and 5 < guessed["passes"] < 19
            # a caller that stops listening in the middle of what a pass wrote: the job stands where a token at a time leaves it
            writing = engine.generate(ref, "stops", prompt, 20)
            heard = [next(writing) for _ in range(4)]
            writing.close()
            assert heard == by_one[:4] and engine.tokens_read(ref, "stops") == len(prompt) + 3
            assert engine.run(ref, "stops", tokens=[heard[-1]]).tokens[0] == by_one[4], wrong
        finally:
            engine.close()
    # more guessed at once than the core gives back: no more than that are read ahead, so every one that did not hold can go
    plain = WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128, guesses=None)
    try:
        plain.load(ref)
        long = list(plain.generate(ref, "a", prompt, 100))
    finally:
        plain.close()
    engine = WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128, guesses=ToldTheAnswer(prompt, long, 70, many=120))
    try:
        engine.load(ref)
        assert list(engine.generate(ref, "a", prompt, 100)) == long
        assert engine.guessed["passes"] > 2 and 0 < engine.guessed["held"] < engine.guessed["guessed"]  # (99 guessed at once would have been one pass, or two)
    finally:
        engine.close()


def test_on_a_cards_core_asked_to_give_guesses_back_what_is_guessed_writes_the_same_and_leaves_the_job_the_same(two_kinds):
    """A card's core gives back the guesses that did not hold where layers keep a matrix. It does not say so of
    itself yet (that waits for a run on a card), so an engine asks nothing of it: no pass is read to be taken
    back, and a job comes to spend nothing on it. Told here that it gives positions back, the engine guesses on
    it as on the processor's core: whatever is guessed (all right, all wrong, some of each; or from the text
    itself), what is written is what single passes write, and what the job remembers at the end is what they
    leave, to the byte."""
    ref, prompt = ChunkRef("two_kinds"), [5, 6, 7, 8] * 6
    plain = WholeEngine(locate_in(two_kinds), with_its_own_kernels(kept=None), room=128)
    try:
        plain.load(ref)
        by_one = [plain.run(ref, "b", tokens=prompt).tokens[0]]
        for _ in range(19):
            by_one.append(plain.run(ref, "b", tokens=[by_one[-1]]).tokens[0])
        left = plain.export_state(ref, "b")
        assert plain.given_back(ref) == 0 and plain.take_back_bytes(ref, "b") == 0
        assert list(plain.generate(ref, "a", prompt, 20)) == by_one and plain.guessed == {}  # (guessed from the text where it may: here it may not)
        plainly = plain.job_bytes(ref, "b")
        assert plain.job_bytes(ref, "a") == plainly
        after = plain.run(ref, "b", tokens=[by_one[-1]]).tokens[0]  # (what is written after all of it)
        to_the_end = until_refused(plain.generate(ref, "full", prompt * 4, 60))
        assert len(to_the_end) == 33  # the 128th place is the last there is room for
    finally:
        plain.close()
    for wrong in (0, 1, 3, None):
        said = {} if wrong is None else {"guesses": ToldTheAnswer(prompt, by_one, wrong)}
        engine = WholeEngine(locate_in(two_kinds), with_its_own_kernels(kept=None), room=128, **said)
        try:
            engine.load(ref)
            engine._chunks[ref].source.whole.gives_back = 15  # (as it is to say once it has been run on a card)
            assert engine.given_back(ref) == 15
            assert list(engine.generate(ref, "a", prompt, 20)) == by_one, wrong
            assert engine.export_state(ref, "a") == left, wrong
            guessed = engine.guessed
            assert guessed["tokens"] == 19 and (guessed["guessed"] > 0 or wrong is None), wrong
            if wrong == 0:
                assert guessed["held"] == guessed["guessed"] and guessed["passes"] <= 5
            if wrong == 1:
                assert guessed["held"] == 0 and guessed["passes"] == 19
            if wrong == 3:
                assert 0 < guessed["held"] < guessed["guessed"] and 5 < guessed["passes"] < 19
            if guessed["guessed"]:  # the copy of what stands only as it is, once a pass was read to be taken back
                assert engine.job_bytes(ref, "a") == plainly + engine.take_back_bytes(ref, "a") > plainly
            # a caller that stops listening in the middle of what a pass wrote: the job stands where a token at a time leaves it
            writing = engine.generate(ref, "stops", prompt, 20)
            heard = [next(writing) for _ in range(4)]
            writing.close()
            assert heard == by_one[:4] and engine.tokens_read(ref, "stops") == len(prompt) + 3
            assert engine.run(ref, "stops", tokens=[heard[-1]]).tokens[0] == by_one[4], wrong
            # someone else looks at the job in the middle of what a pass wrote: it stands where a token at a time
            # would have left it, what is handed over goes on from there, and the writing itself goes on to the same end
            writing = engine.generate(ref, "looked at", prompt, 20)
            assert [next(writing) for _ in range(4)] == by_one[:4]
            assert engine.tokens_read(ref, "looked at") == len(prompt) + 3
            engine.import_state(ref, "handed on", engine.export_state(ref, "looked at"))
            assert engine.run(ref, "handed on", tokens=[by_one[3]]).tokens[0] == by_one[4], wrong
            assert list(writing) == by_one[4:] and engine.tokens_read(ref, "looked at") == len(prompt) + 19
            engine.fork(ref, "looked at", "forked")  # and forked at the end, both write the same next
            assert engine.run(ref, "forked", tokens=[by_one[-1]]).tokens[0] == engine.run(ref, "looked at", tokens=[by_one[-1]]).tokens[0] == after, wrong
            # tokens someone else takes back in the middle: given back where they are among those the last pass
            # was read to give back (they are, where every guess held: one pass read all of them), else refused
            # and the job stands where a token at a time would have left it; either way it goes on from there
            writing = engine.generate(ref, "taken back", prompt, 20)
            assert [next(writing) for _ in range(4)] == by_one[:4]
            try:
                engine.rewind(ref, "taken back", 2)
                stands = 1
            except CannotTakeBack:
                stands = 3
            writing.close()
            assert engine.tokens_read(ref, "taken back") == len(prompt) + stands and (stands == 1 or wrong != 0), wrong
            assert engine.run(ref, "taken back", tokens=by_one[stands:4]).tokens[0] == by_one[4], wrong
            # a job forgotten in the middle of what a pass wrote: nothing is left of it, and ending the writing says nothing
            writing = engine.generate(ref, "dropped", prompt, 20)
            assert [next(writing) for _ in range(4)] == by_one[:4]
            engine.drop(ref, "dropped")
            assert not engine._ahead
            writing.close()
            assert engine.tokens_read(ref, "dropped") == 0 and "dropped" not in engine._chunks[ref].jobs
            # room for only so many: it guesses no further than can be read, and is refused where a token at a time is
            if wrong is not None:
                engine._guesses = ToldTheAnswer(prompt * 4, to_the_end, wrong)
            assert until_refused(engine.generate(ref, "full", prompt * 4, 60)) == to_the_end, wrong
            assert engine.tokens_read(ref, "full") == 128
        finally:
            engine.close()


def test_jobs_a_shared_pass_left_at_nothing_read_are_refused_and_not_read_on(two_kinds):
    """A pass several jobs share that finds no memory half way has changed their matrices in some layers and not in
    others: a card's core leaves such jobs at nothing read, and says so. The engine does not then give each a pass
    of its own, as it does where the pass was only too large (they would read their next token as their first):
    each is refused, and told where it stands."""
    ref, prompts = ChunkRef("two_kinds"), ([5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4])
    engine = WholeEngine(locate_in(two_kinds), with_its_own_kernels(kept=None), room=64, guesses=None)
    try:
        engine.load(ref)
        last = {f"job {at}": engine.run(ref, f"job {at}", tokens=prompt).tokens[0] for at, prompt in enumerate(prompts)}
        answers = engine._write_together(ref, {job: (token, Sampling()) for job, token in last.items()})
        assert not any(isinstance(answer, Exception) for answer in answers.values()) and engine.together_sizes == {2: 1}
        whole, failed = engine._chunks[ref].source.whole, []
        scores_of = whole.scores_of

        def once_without_memory(h):
            if not failed:
                failed.append(True)
                raise MemoryError
            return scores_of(h)

        whole.scores_of = once_without_memory
        try:
            refused = engine._write_together(ref, {job: (answers[job], Sampling()) for job in last})
        finally:
            whole.scores_of = scores_of
        assert failed and all(isinstance(answer, NoRoom) and "it stands at 0 tokens read" in str(answer) for answer in refused.values()), refused
        assert all(engine.tokens_read(ref, job) == 0 for job in last) and engine.apart == 0
        # read again from the start, each writes what it wrote
        for at, prompt in enumerate(prompts):
            assert engine.run(ref, f"job {at}", tokens=prompt).tokens[0] == last[f"job {at}"]
    finally:
        engine.close()


def test_jobs_a_shared_pass_that_met_what_is_not_16_bits_left_at_nothing_read_are_refused_and_not_read_on(two_kinds):
    """The same of a pass several jobs share that is refused for a value that was not a 16-bit number where it
    entered a product: the core leaves the jobs whose matrices it may have changed at nothing read, and the engine
    does not give each a pass of its own as if the pass had only not been one to share. Each is refused, and told
    where it stands."""
    from fjotur.engines.whole import card

    ref, prompts = ChunkRef("two_kinds"), ([5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4])
    engine = WholeEngine(locate_in(two_kinds), with_its_own_kernels(kept=None), room=64, guesses=None)
    try:
        engine.load(ref)
        last = {f"job {at}": engine.run(ref, f"job {at}", tokens=prompt).tokens[0] for at, prompt in enumerate(prompts)}
        answers = engine._write_together(ref, {job: (token, Sampling()) for job, token in last.items()})
        assert not any(isinstance(answer, Exception) for answer in answers.values()) and engine.together_sizes == {2: 1}
        whole, failed = engine._chunks[ref].source.whole, []
        scores_of = whole.scores_of

        def once_not_16_bits(h):
            if not failed:
                failed.append(True)
                raise card.NotSixteenBits
            return scores_of(h)

        whole.scores_of = once_not_16_bits
        try:
            refused = engine._write_together(ref, {job: (answers[job], Sampling()) for job in last})
        finally:
            whole.scores_of = scores_of
        assert failed and all(isinstance(answer, EngineError) and "it stands at 0 tokens read" in str(answer) for answer in refused.values()), refused
        assert all(engine.tokens_read(ref, job) == 0 for job in last) and engine.apart == 0
        for at, prompt in enumerate(prompts):
            assert engine.run(ref, f"job {at}", tokens=prompt).tokens[0] == last[f"job {at}"]
    finally:
        engine.close()


def test_the_layer_probe_counts_what_a_matrix_holds_once_a_job_with_its_room_to_give_back_and_says_a_job_cannot_be_taken_back_partly(two_kinds):
    from fjotur.agent import DeviceAgent
    from fjotur.measure import time_layers

    class Small:
        """The device, with the probe's token numbers brought within this small model's words."""

        def __init__(self, agent):
            self.agent = agent

        def __getattr__(self, name):
            return getattr(self.agent, name)

        def run(self, *args, tokens=None, **kwargs):
            return self.agent.run(*args, tokens=None if tokens is None else [t % VOCAB for t in tokens], **kwargs)

    engine = WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128)
    agent = Small(DeviceAgent("d", engine, 2**30))
    try:
        timing = time_layers(agent, "two_kinds", 8, layers=4, repeats=2, warmup=1)  # three that keep a matrix and one that looks back
        probe = WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128)
        try:
            ref = ChunkRef("two_kinds", Part(0, 4, reads_tokens=True, gives_scores=False))
            probe.load(ref)
            probe.run(ref, "j", tokens=[t % VOCAB for t in range(1000, 1016)])
            state = probe.export_state(ref, "j")
            room = probe.take_back_bytes(ref, "j")
        finally:
            probe.close()
        assert not timing.takes_back and timing.goes_back == 0
        # The matrices, and the room a job comes to keep to give positions back (which the exported state leaves out):
        # a line that guesses ahead holds both for every job it remembers.
        assert room > 0
        assert timing.job_bytes == -(-(sum(state.layers[n].nbytes for n in range(3)) + room) // 4)
        assert timing.state_bytes == state.layers[3].nbytes // (16 * 4)  # what the one that looks back keeps of a token, over the four
    finally:
        engine.close()


def test_a_job_taken_back_whole_and_handed_over_reads_as_a_fresh_one(two_kinds):
    """Taking a job back whole leaves its matrices as they stood until it reads from the start again: handed over in
    between, it must still read as a job that never read anything."""
    here, there = (WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128) for _ in range(2))
    try:
        ref = ChunkRef("two_kinds")
        here.load(ref)
        there.load(ref)
        here.run(ref, "a", tokens=LONG[:40])
        here.rewind(ref, "a", here.tokens_read(ref, "a"))
        there.import_state(ref, "moved", here.export_state(ref, "a"))
        moved, fresh = there.run(ref, "moved", tokens=SHORT, with_scores=True), there.run(ref, "fresh", tokens=SHORT, with_scores=True)
        assert np.array_equal(scores(moved), scores(fresh)) and moved.read == fresh.read == len(SHORT)
    finally:
        here.close()
        there.close()


@pytest.mark.parametrize("kept", ["passes kept", "step by step"])
def test_a_job_on_layers_that_keep_a_matrix_goes_between_a_processor_and_a_card(two_kinds, kept):
    """Through the engine, on a card's core whose passes read what jobs remember where it lies: a job handed from
    the processor's core to the card's and back goes on exactly where it stood each time; taking back part of
    what was read is refused there too; and the card writes what the processor writes, guessing nothing."""
    here = WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128)
    there = WholeEngine(locate_in(two_kinds), where_memory_lies(**({} if kept == "passes kept" else {"kept": None})), room=128)
    try:
        ref = ChunkRef("two_kinds")
        here.load(ref)
        there.load(ref)
        first = here.run(ref, "a", tokens=SHORT).tokens
        there.import_state(ref, "a", here.export_state(ref, "a"))
        feed = list(first)
        for _ in range(3):
            mine, theirs = here.run(ref, "a", tokens=feed, with_scores=True), there.run(ref, "a", tokens=feed, with_scores=True)
            assert np.array_equal(scores(mine), scores(theirs)) and mine.read == theirs.read
            feed = list(mine.tokens)
        state = there.export_state(ref, "a")
        assert [type(state.layers[n]).__name__ for n in sorted(state.layers)] == ["MatrixState"] * 3 + ["LayerState"] + ["MatrixState"] * 3 + ["LayerState"]
        here.import_state(ref, "back", state)
        for _ in range(3):
            mine, theirs = here.run(ref, "back", tokens=feed, with_scores=True), there.run(ref, "a", tokens=feed, with_scores=True)
            assert np.array_equal(scores(mine), scores(theirs)) and mine.read == theirs.read
            feed = list(mine.tokens)
        with pytest.raises(CannotTakeBack, match="all of them or none"):
            there.rewind(ref, "a", 2)
        prompt = [5, 6, 7, 8] * 6
        assert list(there.generate(ref, "w", prompt, 12)) == list(here.generate(ref, "w", prompt, 12)) and not there.guessed.get("passes")
    finally:
        here.close()
        there.close()


@pytest.fixture(scope="module")
def in_runs(exported_in_runs, tmp_path_factory):  # noqa: F811
    """The model whose every matrix is kept in runs of small whole numbers, saved as a file."""
    directory = tmp_path_factory.mktemp("in_runs_whole")
    np.savez(directory / "in_runs.npz", **exported_in_runs)
    return directory


@pytest.mark.parametrize("there", ["card, step by step", "card, passes kept", "card, memory where it lies"])
def test_a_model_kept_in_runs_goes_through_the_engine_on_a_processor_and_on_a_card(in_runs, there):
    """Through the engine: a model whose weights are kept in runs is loaded from its numbers by the processor's
    core and by a card's (neither has a file laid out for it), a job handed from one to the other goes on exactly
    where it stood, both give the same scores, and both write the same tokens."""
    cores = {**CORES, "card, memory where it lies": where_memory_lies}
    here = WholeEngine(locate_in(in_runs), Processor((2, 3)), room=128)  # (told to map a file laid out beside the numbers: there is none, and none is written)
    other = WholeEngine(locate_in(in_runs), cores[there](), room=128)
    try:
        ref = ChunkRef("in_runs")
        here.load(ref)
        other.load(ref)
        assert not list(in_runs.glob("*.img"))
        first = here.run(ref, "a", tokens=SHORT).tokens
        other.import_state(ref, "a", here.export_state(ref, "a"))
        feed = list(first)
        for _ in range(3):
            mine, theirs = here.run(ref, "a", tokens=feed, with_scores=True), other.run(ref, "a", tokens=feed, with_scores=True)
            assert np.array_equal(scores(mine), scores(theirs)) and mine.read == theirs.read
            feed = list(mine.tokens)
        here.import_state(ref, "back", other.export_state(ref, "a"))
        mine, theirs = here.run(ref, "back", tokens=feed, with_scores=True), other.run(ref, "a", tokens=feed, with_scores=True)
        assert np.array_equal(scores(mine), scores(theirs)) and mine.read == theirs.read
        prompt = [5, 6, 7, 8] * 6
        assert list(other.generate(ref, "w", prompt, 12)) == list(here.generate(ref, "w", prompt, 12))
    finally:
        here.close()
        other.close()


def test_where_all_but_one_of_a_reads_passes_fit_only_what_does_not_fit_is_made_again(exported):  # noqa: F811
    """A read goes through its passes in the same order each time. Were the one used longest ago to go, it would be the very
    one wanted next, and with room for all but one of them every one was made again at every read (a 9060 XT, Qwen4: 31 layers
    read at 170 to 185 tokens a second where 30 read at 240)."""
    core = Counted("cpu", kept=card.computed_again)
    whole = core.open(exported[AS_USED])
    for piece in ["table", "scores", *range(whole.layers)]:
        whole.hold(piece)
    core.total = 1 << 40

    def read():
        before, job = whole.made, whole.job(256)
        for at, upto in ((0, 60), (60, 120), (120, 250)):  # looking back over 64, 128 and 256 places
            whole.part(job, tokens=LONG[at:upto])
        job.forget()
        return whole.made - before

    first = read()
    assert first >= 3 and read() == 0 and not whole.forgot  # with room for them all, none is made twice
    core.recordings = sum(held["bytes"] for held in whole.recorded.values()) - 1  # one byte short of them all
    whole._forget_recordings()
    read()
    again = [read() for _ in range(6)]
    assert 0 < max(again) < first and whole.forgot > 1, again  # and that some had to go is counted

    # What no read has used while sixteen more were made goes before any of these: it is of texts or layers no longer here.
    stale = whole._of_one(0, whole.layers, True, 512, card.AT_ONCE, 512)
    whole.recorded = {stale: {"few": False, "bytes": 1, "used_at": whole.made - card.KEPT}, **whole.recorded}
    assert whole._to_go()[0] == stale
    whole.recorded[stale]["used_at"] += 1
    last = whole._to_go()
    assert last[0] != stale and last.index(stale) == len([name for name in last if name[0] != "scores" and name[4] > 1]) - 1  # (the one used longest ago of those that read)
    # What writes goes last: it is wanted again at the next token.
    one, scores = whole._of_one(0, whole.layers, True, 256, 1, 256), ("scores", 1)
    whole.recorded |= {scores: {"few": False, "bytes": 1, "used_at": whole.made}, one: {"few": False, "bytes": 1, "used_at": whole.made}}
    assert whole._to_go()[-2:] == [scores, one]


@pytest.mark.parametrize("how", ["played back where memory lies", "played back in a seat", "computed as it comes"])
def test_a_part_hands_its_stream_to_the_next_without_leaving_the_card(exported, how):  # noqa: F811
    """What layers that are lent one after another hand on need not go to the machine's memory and back (0.05 s a layer of a read of 4,096
    positions, a 9060 XT). It is the same numbers, of the 32 bits a stream is of between machines."""
    kept = None if how == "computed as it comes" else card.computed_again
    core = where_memory_lies(kept=kept) if how == "played back where memory lies" else card.Card("cpu", kept=kept)
    for name, arrays in exported.items():
        try:
            whole = core.open(arrays)
        except ValueError:
            continue  # (a file for the processor's core alone)
        for piece in ["table", "scores", *range(whole.layers)]:
            whole.hold(piece)
        cut, through, stayed = whole.layers // 2 or 1, [], []
        for out, stays in ((through, False), (stayed, True)):
            first, last = whole.job(256, 0, cut, True, False), whole.job(256, cut, whole.layers, False, True)
            for at, upto in ((0, 70), (70, 71), (71, 200)):
                stream = whole.part(first, tokens=LONG[at:upto], **({"stays": True} if stays else {}))
                assert isinstance(stream, torch.Tensor if stays else np.ndarray) and str(stream.dtype).endswith("int32") and len(stream) == upto - at
                out.append((stream.cpu().numpy() if stays else stream, whole.part(last, hidden=stream, scores=True)[1]))
        assert all(np.array_equal(a, b) for one, other in zip(through, stayed, strict=True) for a, b in zip(one, other, strict=True)), name
        # the most and the least a stream may hold, at every other place: a step that worked in 32 bits would run over
        full = np.where(np.arange(2 * whole.stream_width).reshape(2, -1) % 2, whole.most, -whole.most).astype(np.int32)
        one, other = (whole.part(whole.job(64, cut, whole.layers, False, True), hidden=given, scores=True)[1] for given in (full, torch.from_numpy(full)))
        assert np.array_equal(one, other), name
        with pytest.raises(ValueError, match="32-bit whole numbers"):
            whole.part(last, hidden=stream.long())
        with pytest.raises(ValueError, match="positions x"):
            whole.part(last, hidden=stream[:, :-1])
        with pytest.raises(ValueError, match="no layer comes after it"):
            whole.part(last, hidden=stream[:1], stays=True)


def for_passes(total):
    """Of a card's memory, what is said to be for its passes before any has been made."""
    return total * card.FOR_PASSES[0] // card.FOR_PASSES[1]


def test_what_a_card_can_hold_is_its_own_memory_less_what_others_use_what_is_never_taken_and_what_its_passes_take():
    gib = 1 << 30
    told = card.Card("cpu", kept=card.computed_again)
    assert told.room_bytes() is None  # not a card: nothing to tell
    told.memory_bytes, told.others = 12 * gib, gib  # a 12 GiB card, the desktop and this process's runtime using 1
    assert told.room_bytes() == 11 * gib - card.LEFT_FREE - for_passes(12 * gib) > 6 * gib
    told.others = 13 * gib
    assert told.room_bytes() == 0
    assert Processor((2, 3), laid=None).room_bytes() is None


def test_a_card_says_its_room_for_texts_of_a_length_by_the_largest_pass_a_read_of_them_makes(exported, tmp_path):
    """What a card says for its passes is a share of it, or what the passes its model keeps come to where that is
    less. A read of a long text cannot do without the one largest pass it makes, whatever is kept: told what
    a read takes, the card says no less for its passes than that. So a small card says less room for long
    texts than for short ones, and none where the pass alone is more than it has; a large one says the same
    for every length. What a read takes is the model's own word: its sum for the pass of as many positions as
    are computed at once looking back over all the job then remembers (or the pass of one, where that is
    more), raised as passes of its kind have been found to take more to make, with what the card takes beside
    its recordings; of a text longer than the model reads, as of its longest.

    The engine says it for each model it has open, by lengths from 2,048 positions, each twice the last, to
    the most the model reads, and still when the model's chunks are unloaded; a model says nothing of
    another's (one whose passes are large does not leave a card without room for the long texts of one whose
    passes are small). An engine on a processor says none."""
    gib = 1 << 30
    core = card.Card("cpu", kept=card.computed_again)
    core.memory_bytes, core.others, core.others_first = 12 * gib, gib, gib
    share = for_passes(12 * gib)
    assert core.room_bytes(1) == core.room_bytes() == 11 * gib - card.LEFT_FREE - share  # no model has said anything: the share
    assert core.room_bytes(share + 5) == core.room_bytes() - 5 and core.room_bytes(20 * gib) == 0
    # Told what all the passes of a read of some length come to, no more than that is kept back, and no less than one of them
    # takes; on cards on which that was found to be enough alone.
    assert core.room_bytes(gib, 2 * gib) == core.room_bytes()
    core.maker = types.SimpleNamespace(**{**vars(type(core.maker)), "room_by_length": True})
    assert core.room_bytes(gib, 2 * gib) == 11 * gib - card.LEFT_FREE - 2 * gib > core.room_bytes()
    assert core.room_bytes(3 * gib, 2 * gib) == 11 * gib - card.LEFT_FREE - 3 * gib and core.room_bytes(gib, 9 * gib) == core.room_bytes()
    core.maker = card.makers.for_device(core.device, core.t)
    model = core.open(exported[AS_USED])
    size, beside = model.positions, card.BESIDE_A_PASS * card.KEPT

    def read_of(positions):
        memory = card.LOOKS_OVER[0]
        while memory < min(positions, size):
            memory = min(2 * memory, size)
        largest = max(model._said(model._of_one(0, model.layers, True, memory, count, memory)) for count in (min(card.AT_ONCE, memory), 1))
        return largest + model._said(("scores", 1)) + model._choosing(1) + beside  # (with what the model ends in: a job is not given its memory without room for that)

    assert [model.reading_takes(n) for n in (1, 64, 65, size, size + 1, 1 << 17)] == [read_of(n) for n in (1, 64, 65, size, size, size)]
    assert model.reading_takes(size) > model.reading_takes(64) > beside and model.reading_takes(size) < model.passes_to_come()
    for_all = core.room_bytes()
    assert for_all == 11 * gib - card.LEFT_FREE - model.passes_to_come()
    assert all(core.room_bytes(model.reading_takes(length)) == for_all for length in (1, 2048, size))  # the passes kept are said for already, and hold the largest
    # A model found to take far more to make a pass than its sum says: a read is past the share.
    model.over["layers"] = (1.0, 1.5 * share / model._said(model._of_one(0, model.layers, True, size, min(card.AT_ONCE, size), size)))
    takes = model.reading_takes(size)
    assert takes > share > model.passes_to_come() and core.room_bytes() == for_all  # (what is kept gives way: the figure for no length does not fall)
    assert core.room_bytes(takes) == 11 * gib - card.LEFT_FREE - takes < for_all
    core.memory_bytes = 4 * gib  # a card the pass alone is too much for: nothing can be put on it for such texts, though the share leaves some
    assert takes > 3 * gib and core.room_bytes(takes) == 0 < core.room_bytes()

    # the engine: for each model it has had open, by length
    assert lengths_read(131072) == [2048, 4096, 8192, 16384, 32768, 65536, 131072] and lengths_read(40960) == [2048, 4096, 8192, 16384, 32768, 40960]
    assert lengths_read(2048) == [2048] and lengths_read(96) == [96] and lengths_read(2049) == [2048, 2049]
    np.savez(tmp_path / "a.npz", **exported[AS_USED])
    np.savez(tmp_path / "b.npz", **exported[AS_USED])
    core = card.Card("cpu", kept=card.computed_again)
    engine = WholeEngine(lambda weights: tmp_path / f"{weights}.npz", core)
    assert engine.room_by_length() is None  # the card has told nothing yet
    core.memory_bytes, core.others, core.others_first = 12 * gib, gib, gib
    assert engine.room_by_length() == {}
    a, b = ChunkRef("a"), ChunkRef("b")
    engine.load(a)
    whole = engine._models[same_weights(a)].whole
    lengths = lengths_read(whole.positions)
    said = engine.room_by_length()
    assert said == {"a": {length: core.room_bytes(whole.reading_takes(length)) for length in lengths}} and said["a"][lengths[-1]] == core.room_bytes()
    whole.over["layers"] = (1.0, 1.5 * share / whole._said(whole._of_one(0, whole.layers, True, lengths[-1], min(card.AT_ONCE, lengths[-1]), lengths[-1])))
    less = engine.room_by_length()["a"]  # (asked while the model is open, it says anew)
    assert less[lengths[-1]] == 11 * gib - card.LEFT_FREE - whole.reading_takes(lengths[-1]) < core.room_bytes()
    engine.load(b)
    engine.unload(a)
    both = engine.room_by_length()
    assert both["a"] == less and both["b"][lengths[-1]] == core.room_bytes() > less[lengths[-1]]  # a's is still said, and is not b's
    engine.close()
    on_a_processor = WholeEngine(lambda weights: tmp_path / f"{weights}.npz", Processor())
    on_a_processor.load(a)
    assert on_a_processor.room_bytes() is None and on_a_processor.room_by_length() is None
    on_a_processor.close()


def test_a_pass_of_a_model_in_later_forms_is_said_to_hold_what_such_passes_held_on_a_card(exported):
    """The core's sum for what a pass of the layers holds was set by models in the first form of each step. The
    passes of the one model in later forms that has been on a card (Gemma 4 31B on a 12 GB card, 2026-12-16)
    held two to three and a half times that, so a read the card had room for was turned away and a layout was
    made by too little. For such a file the sum goes by numbers of its own: no less than each of those passes
    held, and not a third more than the largest of them; a file in the first forms is said to hold what it
    was."""
    import types

    mib = 1 << 20
    fed, _, looked_at, remembered, at_least = card.HELD[False]
    inner, heads, kept, positions = 21504, 32, 4096, 256  # that model's sizes: a pass of 256 positions, what a job remembers gathered for it
    of = lambda count, places: at_least + fed * inner * count + looked_at * count * heads * (places + 1) + remembered * kept * places  # noqa: E731
    said = lambda places: of(positions, places)  # noqa: E731
    # MiB, by the places looked back over. (Every layer then had all of them before it; since, a layer that looks at
    # its last 1,024 has no more than 1,279 for such a pass, so of the passes over more places these are what the
    # numbers were set by, and no longer what such a pass holds.)
    held = {256: 1184, 512: 1184, 1024: 1226, 2048: 1676, 4096: 2196, 8192: 4246}
    assert all(said(places) >= took * mib for places, took in held.items())
    assert said(256) < 1.1 * held[256] * mib and said(8192) < 1.04 * held[8192] * mib and max(said(places) / (took * mib) for places, took in held.items()) < 1.3
    # Its narrower passes, the same day: the smallest held some 150 MiB whatever they looked over. Reckoned at what a
    # pass of a model in the first forms holds at the least, they were over three times their sums, and every pass
    # not made yet was taken to be so too: none of them is over its sum now, so none raises another.
    narrower = {1: {64: 156, 128: 154, 256: 152, 512: 154, 4096: 1118}, 64: {64: 320, 128: 280, 256: 316, 512: 316, 1024: 316, 2048: 592}}
    assert all(of(count, places) >= took * mib for count, by_places in narrower.items() for places, took in by_places.items())
    assert max(of(count, places) / (took * mib) for count, by_places in narrower.items() for places, took in by_places.items()) < 2.5
    assert all(of(1, places) >= 2 * card.HOLDS_AT_LEAST for places in narrower[1])  # (large enough to be heard if they were over: ``_keep``)
    model = card.Card("cpu", kept=card.computed_again).open(exported[AS_USED])
    assert model.first_forms and model.lies is None
    name = model._of_one(0, model.layers, True, model.positions, 16, model.positions)
    asks, most_kept = max(at.heads for at in model.at), max(at.kept for at in model.at)

    def by(numbers):
        of_fed, _, of_looked, of_remembered, least = numbers
        return (card.HOLDS_AT_LEAST if least is None else least) + of_fed * model.fed * 16 + of_looked * 16 * asks * (model.positions + 1) + of_remembered * most_kept * model.positions

    assert model._said(name) == by(card.HELD[True]) == by((52, 128, 4, 40, 22 << 20)) and card.HELD[True][-1] is None
    model.first_forms = False
    assert model._said(name) == by(card.HELD[False]) > by(card.HELD[True])
    # Layers that look at their last positions only are said to have before them what their positions can see, and
    # the sum goes by the layer that has the most: that model's passes, with its ten layers that look at every place
    # (a quarter as many heads to remember, twice as wide) among fifty that look at their last 1,024.
    assert [card.looked_over(1024, 256, places) for places in (256, 1024, 2048, 131072)] == [256, 1024, 1279, 1279] and card.looked_over(1024, 1, 4096) == 1024
    layers = [types.SimpleNamespace(window=0, kept=2048, heads=32)] + [types.SimpleNamespace(window=1024, kept=4096, heads=32)] * 5
    gemma = types.SimpleNamespace(at=layers, first_forms=False, lies=None, matrix_alone=False, chooses_alone=False, fed=inner, experts=(), matrices=(0, 0, 0, 0, 0), streams=1, stream_width=5376, vocab=262144,
                                  in_stretches=True)
    now = lambda places: card.OnCard._said(gemma, (30, 40, False, places, positions, places)) // mib  # noqa: E731
    assert [now(places) for places in (256, 512, 1024)] == [said(places) // mib for places in (256, 512, 1024)]  # (as measured: nothing is beyond what they see)
    # A layer that looks at every place takes more than two stretches of them a stretch at a time: past 2,048 places
    # the pass is said to hold the same whatever the text's length (the layers of last positions then have the most).
    assert card.STRETCH == 1024 and [card.at_a_time(places) for places in (1024, 2048, 2049, 131072)] == [1024, 2048, 1024, 1024]
    assert [now(places) for places in (2048, 4096, 8192, 32768, 131072)] == [1736, 1688, 1688, 1688, 1688] and now(2048) < said(2048) // mib
    gemma.in_stretches = False  # (a core that takes them all at once: as much more as there are places)
    assert [now(places) for places in (2048, 4096, 8192, 32768)] == [1736, 2117, 3045, 8613]
    gemma.in_stretches = True
    # ... and of several jobs' positions, each of a text of its own, the layers of last positions have their 1,024 at
    # most, and what the layers that look at every place remember is brought together as it lies, 16 bits a number
    together = lambda places, jobs: card.OnCard._said(gemma, ("together", places, jobs, places))  # noqa: E731
    assert together(8192, 4) - together(4096, 4) == 4 * 4 * 2048 * 4096 and together(2048, 4) - together(1024, 4) == looked_at * 4 * 32 * 1024


class ToldBeside(card.Card):
    """A card that is told what the driver counts beside PyTorch's (where there is none to ask)."""

    said = None

    def beside_now(self):
        return self.said


def test_what_a_card_says_it_can_hold_does_not_fall_as_its_passes_are_kept():
    """A layout is made by what a card says it can hold, before anything is on it. Passes that are kept go again
    when their room is wanted, whatever they hold: they lower nothing. What the card takes beside each recording
    does not go, and so much was said for beforehand for as many as are kept: the figure falls only where that
    has come to more, or where others take more of the card, and does not rise again."""
    gib, mib = 1 << 30, 1 << 20
    core = ToldBeside("cpu", kept=card.computed_again)
    core.memory_bytes, core.others, core.others_first, core.said = 12 * gib, gib, gib, gib
    share, for_each = for_passes(12 * gib), card.BESIDE_A_PASS * card.KEPT
    start = core.room_bytes()
    assert start == 11 * gib - card.LEFT_FREE - share

    def a_pass_kept(beside):
        """As a model does: the driver's count beside PyTorch's is taken before, the pass is kept, and it says so."""
        before = core.beside_now()
        core.said += beside
        core.others = core.said  # (as ``free`` finds it afterwards: the driver shows this process's with the others')
        core.pass_kept(before)

    a_pass_kept(47 * mib)
    assert core.beside == core.beside_most == 47 * mib and core.room_bytes() == start
    a_pass_kept(for_each - 47 * mib)  # as much as was said for, for all that are kept
    assert core.beside == for_each and core.room_bytes() == start
    a_pass_kept(20 * mib)  # and more than that
    assert core.room_bytes() == start - 20 * mib
    core.said -= 30 * mib  # some of it is seen to go (``free`` finds less beside PyTorch's count): no more room is said for that
    core.others, core.beside = core.said, core.beside - 30 * mib
    assert core.beside_most == for_each + 20 * mib and core.room_bytes() == start - 20 * mib
    core.others += gib  # the desktop takes a gigabyte
    assert core.room_bytes() == start - 20 * mib - gib
    core.others -= gib
    assert core.room_bytes() == start - 20 * mib


def test_a_card_says_for_its_passes_what_the_model_on_it_says_its_passes_come_to(exported):
    """Before a model has been on a card, three tenths of the card are said to be for its passes. A model opened
    on it says what its own come to: the passes of a job that reads the longest text the model can, by the core's
    sums (of as many positions as a pass computes at once, over every length the job comes to look back over;
    and the pass of one), and what the card takes beside each recording, for as many as are kept. The card then
    says that, where it is less (three tenths of a card kept for a mixture's passes was layers it could have
    held). It goes on saying so when the model is gone: a layout is made after the device has tried the model
    and let it go. Of several models the most any said; what a pass has really come to hold, where it has been
    made; never more than the share; and no less for passes of other kinds being kept, which go when their room
    is wanted."""
    import gc

    gib, mib = 1 << 30, 1 << 20
    core = card.Card("cpu", kept=card.computed_again)
    core.memory_bytes, core.others, core.others_first = 12 * gib, gib, gib
    share = for_passes(12 * gib)
    before = core.room_bytes()
    assert before == 11 * gib - card.LEFT_FREE - share
    model = core.open(exported[AS_USED])
    size = model.positions
    grown = [card.LOOKS_OVER[0]]
    while grown[-1] < size:
        grown.append(min(2 * grown[-1], size))
    over = sorted({min(places, size) for places in (*card.LOOKS_OVER, *grown) if places >= min(card.AT_ONCE, size)})
    names = [model._of_one(0, model.layers, True, size, min(card.AT_ONCE, size), places) for places in over] + [model._of_one(0, model.layers, True, size, 1, size)]
    held = sum(model._said(name) for name in names)
    said = held + card.BESIDE_A_PASS * card.KEPT
    assert len(names) >= 2 and model.passes_to_come() == said and 0 < said < share
    assert core.room_bytes() == 11 * gib - card.LEFT_FREE - said > before
    part = core.open(exported[AS_USED])  # the same model again: no more is said for two than for the larger
    assert core.room_bytes() == 11 * gib - card.LEFT_FREE - said
    few = model._of_one(0, model.layers, True, size, card.FILLED_TO, size)
    model.took[few] = (2 * gib, 0)  # a pass of another kind is kept, and holds much: it goes when its room is wanted
    assert model.passes_to_come() == said and core.room_bytes() == 11 * gib - card.LEFT_FREE - said
    # What the passes of a read of some length come to: fewer lengths looked back over than the model reads, each taken to be an
    # eighth over its sum until it is made; then what it held, also where it was made over other layers of the model.
    reads = [model.passes_to_come(length) for length in (64, model.positions)]
    of_one = lambda name: model._said(name) * card.NOT_MADE_YET // 100  # noqa: E731
    assert reads[0] < reads[1] == sum(max(model._takes(name), of_one(name)) for name in names) + card.BESIDE_A_PASS * card.KEPT > said
    elsewhere = (1, 1 + card.SAME_FROM_LAYERS, False, *names[0][3:])
    model.took[elsewhere] = (model._said(names[0]) + 7 * mib, 0)
    assert model.passes_to_come(model.positions) == reads[1] - max(model._takes(names[0]), of_one(names[0])) + model._said(names[0]) + 7 * mib
    del model.took[elsewhere]
    # ... and what the recordings may hold together is no less than was said for them.
    assert core.recordings_most() == card.KEPT_AT_LEAST
    core.passes_said, before_said = 6 * gib, core.passes_said
    assert core.recordings_most() == 6 * gib
    core.passes_said = before_said
    model.took[names[0]] = (model._said(names[0]) + 300 * mib, 0)  # a pass that was made holds more than was summed for it
    more = said + 300 * mib
    assert model.passes_to_come() == more and core.room_bytes() == 11 * gib - card.LEFT_FREE - more
    del model, part
    gc.collect()
    assert core.room_bytes() == 11 * gib - card.LEFT_FREE - more  # the model is gone, and what it said is what a layout for it goes by
    wide = core.open(exported[AS_USED])
    wide.took[names[0]] = (8 * gib, 0)  # a model whose passes come to more than the share: the share is the most that is said
    assert core.room_bytes() == before
    del wide
    gc.collect()
    assert core.room_bytes() == before
    fresh = card.Card("cpu", kept=card.computed_again)  # (and another card knows nothing of it)
    fresh.memory_bytes, fresh.others = 12 * gib, gib
    assert fresh.room_bytes() == before


def test_what_a_card_takes_beside_pytorchs_count_is_told_from_what_others_use():
    """The driver shows what this process takes beside PyTorch's count together with what others use. What comes
    while a pass is being kept is this process's; what goes is taken to be its own too, so that others are never
    said to use less than they do; what comes at any other time is others'."""
    gib, mib = 1 << 30, 1 << 20
    core = card.Card.__new__(card.Card)
    core.device, core.others, core.unshown = torch.device("cuda"), None, 0
    core.t = driver = Driver(total=12 * gib, others=gib, held=6 * gib, used=6 * gib)
    core.maker = makers.Nvidia(driver)  # (the driver stands for NVIDIA's runtime, as the card asks it)
    assert core.free() == 5 * gib and core.others == gib
    core.others_first = core.others
    start = core.room_bytes()
    assert start == 11 * gib - card.LEFT_FREE - for_passes(12 * gib)
    before = core.beside_now()
    assert before == gib
    driver.others += 100 * mib  # (a recording's memory beside PyTorch's count: the driver has it with the others')
    core.pass_kept(before)
    assert core.free() == 5 * gib - 100 * mib and core.others == gib + 100 * mib  # what is free is counted as ever
    assert core.beside == 100 * mib and core.room_bytes() == start
    driver.others -= 60 * mib  # some of it is given back
    core.free()
    assert core.beside == 40 * mib and core.room_bytes() == start
    driver.others += 2 * gib  # the desktop, at some other time
    core.free()
    assert core.beside == 40 * mib and core.room_bytes() == start - 2 * gib
    driver.others -= 2 * gib  # and it goes again: taken to be this process's own, so that no more room is said than there is
    core.free()
    assert core.beside == 0 and core.room_bytes() == start - 40 * mib
    driver.others -= 500 * mib  # others give memory back that they had when this process came: no more room is said for that
    core.free()
    assert core.others == gib - 460 * mib and core.room_bytes() == start


def test_the_engine_says_what_its_core_can_hold_without_waiting_for_what_it_computes(tmp_path):
    import threading

    core = card.Card("cpu", kept=card.computed_again)
    core.memory_bytes, core.others = 12 << 30, 1 << 30
    engine = WholeEngine(lambda weights: tmp_path / "none.npz", core, room=128)
    answer = []
    with engine._one:  # as while a pass computes
        asking = threading.Thread(target=lambda: answer.append(engine.room_bytes()))
        asking.start()
        asking.join(timeout=5)
    assert answer == [(11 << 30) - card.LEFT_FREE - for_passes(12 << 30)]


def test_an_engine_says_by_which_arithmetic_it_computes(files):
    """What an engine says of a model ends with the arithmetic's number, the same the C side has: the same file on a
    build of another arithmetic is another thing to a front, which then neither counts what it recorded of the old
    nor lets the two take each other's place."""
    from fjotur.engines.whole import forward, shifts

    engine = WholeEngine(locate_in(files), CORES["processor"](), room=8)
    try:
        kind, holds = engine.numerics(ChunkRef(SHORT_RUNS))
        assert kind == "whole numbers" and holds.endswith(f"; arithmetic {shifts.ARITHMETIC}") and len(holds.split(";")[0]) == 16
        assert forward.build().arithmetic() == shifts.ARITHMETIC >= 2
        mapped = WholeEngine(locate_in(files), CORES["processor, model mapped"](), room=8)
        try:
            assert mapped.numerics(ChunkRef(SHORT_RUNS)) == (kind, holds)  # (a model mapped from a file laid out beforehand says the same)
        finally:
            mapped.close()
    finally:
        engine.close()


def a_set(tokens, of=VOCAB):
    """A set of allowed tokens as it is given to an engine: one bit to a token, the lowest of a byte first."""
    bits = np.zeros(of, dtype=bool)
    bits[list(tokens)] = True
    return Array((-(-of // 8),), "uint8", np.packbits(bits, bitorder="little").tobytes())


def test_keeping_to_the_best_few_and_to_a_share_of_the_chance_is_the_references_on_rows_of_every_kind():
    """``chance`` asked for the best few tokens, for those that carry a share of the chance, for scores made lower
    by what was written, alone and together and under a set of allowed tokens: the token the reference draws, on
    rows with many equal scores, with scores far apart, at the ends of what a score and a penalty can be. Asked for
    what leaves nothing out, it is the draw it was."""
    made, differ, drew = np.random.default_rng(23), 0, 0
    for vocab, spread in ((50, 40000), (301, 3000), (2000, 200000), (64, 2**23 - 1), (400, 3)):  # (the last: nearly all equal)
        for trial in range(8):
            row = made.integers(-spread, spread + 1, vocab).astype(np.int32)
            if trial % 3 == 0:
                row[made.integers(0, vocab, 5)] = row.max()
            tokens = None if trial % 2 else sorted(int(n) for n in made.choice(vocab, int(made.integers(1, vocab)), replace=False))
            some = None if tokens is None else chance.allowed_tokens(a_set(tokens, vocab).data, vocab)
            theirs = None if tokens is None else integer_spec.allowed_by(a_set(tokens, vocab).data, vocab)
            wrote = [int(n) for n in made.integers(0, vocab, int(made.integers(0, 40)))] + [int(row.argmax())] * int(made.integers(0, 4))
            different, times = np.unique(np.array(wrote, dtype=np.int64), return_counts=True)
            for presence, frequency in ((0, 0), (6144, 0), (0, 410), (6144, 4096), (-8192, 123), (2**15, -(2**15))):
                lower, theirs_lower = chance.penalized(row, different, times, presence, frequency), integer_spec.penalized([int(s) for s in row], wrote, presence, frequency)
                assert lower.dtype == np.int64 and lower.tolist() == theirs_lower
                assert chance.best(lower, some) == integer_spec.best_of(theirs_lower, theirs)
                for few, share in ((None, 0.95), (20, None), (20, 0.95), (20, 0.8), (1, None), (3, 0.5), (None, 1e-9), (vocab + 5, 1.0), (None, 0.999995), (2, 1.0)):
                    part = None if share is None else chance.top_p_of(share)
                    assert part is None or part == integer_spec.top_p_of(share)
                    for given in (0.7, 1.0, 0.01, 300.0):
                        temperature, seed, position = chance.temperature_of(given), int(made.integers(0, 2**53)), int(made.integers(0, 4096))
                        token = chance.chosen(lower[None], temperature, seed, [position], None if some is None else [some], top_k=few, top_p=part)[0]
                        differ += token != integer_spec.sampled(theirs_lower, temperature, integer_spec.drawn(seed, position), theirs, few, part)
                        drew += 1
                        if (few, share) == (vocab + 5, 1.0):  # nothing left out: the draw as it was
                            assert token == chance.chosen(lower[None], temperature, seed, [position], None if some is None else [some])[0]
                        if few == 1:
                            assert token == chance.best(lower, some)
    assert differ == 0 and drew > 9000
    assert [chance.penalty_of(given) for given in (1.5, 1.0, -2.0, 0.1, -0.5 / 4096, 8, -8)] == [integer_spec.penalty_of(given) for given in (1.5, 1.0, -2.0, 0.1, -0.5 / 4096, 8, -8)] == [6144, 4096, -8192, 410, 0, 32768, -32768]
    # the widest the sums come: a score at either end, a token written as often as a text is long, the greatest penalties
    row = np.array([2**31 - 1, -(2**31), 0, 5], dtype=np.int32)
    lower = chance.penalized(row, [1, 0], [2**18, 1], 2**15, 2**15)
    assert lower.tolist() == [2**31 - 1 - 2**16, -(2**31) - 2**15 - 2**33, 0, 5] == integer_spec.penalized([int(s) for s in row], [1] * 2**18 + [0], 2**15, 2**15)
    assert chance.chosen(lower[None], chance.HOTTEST, 1, [0], top_k=4, top_p=65535)[0] == integer_spec.sampled(lower.tolist(), chance.HOTTEST, integer_spec.drawn(1, 0), None, 4, 65535)
    many = np.zeros(200000, dtype=np.int32)  # a row as long as a vocabulary, all equal: the share is of some 2^57
    for part in (1, 52429, 65535):
        assert chance.chosen(many[None], 1024, 9, [77], top_p=part)[0] == integer_spec.sampled([0] * 200000, 1024, integer_spec.drawn(9, 77), None, None, part)
    # what a share comes to, where rounding it down and up differ (a draw meets such a total once in millions)
    for total in [1, 65535, 65536, 65537, 2**40, 2**40 + 1, 2**58, 2**58 - 1, 250000 * 2**40] + [int(n) for n in made.integers(1, 2**58, 300)]:
        for part in (1, 2, 52429, 62259, 65535, 65536, int(made.integers(1, 65537))):
            assert chance.share_of(total, part) == -(-part * total // 65536) and 1 <= chance.share_of(total, part) <= total
    for wrong in (dict(top_k=0), dict(top_p=0), dict(top_p=65537)):
        with pytest.raises(ValueError):
            chance.chosen(row[None], 1024, 1, [0], **wrong)
    for wrong in (0, 1.5, -0.1, float("nan")):
        with pytest.raises(ValueError):
            chance.top_p_of(wrong)
    for wrong in (8.5, -9, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            chance.penalty_of(wrong)


def test_choosing_among_allowed_tokens_is_the_references_on_rows_of_every_kind():
    """``chance`` with a set of allowed tokens against the reference's own words: the set read from its bytes, the
    best of the allowed (the first of equals), the token drawn among them. A set that allows every token chooses
    what no set chooses; one that allows a single token gives it whatever is drawn; a best token that is not
    allowed leaves the rest weighing as if it were not there. Sets that do not fit are refused."""
    made, differ = np.random.default_rng(11), 0
    for vocab, spread in ((50, 40000), (301, 3000), (2000, 200000), (64, 2**23 - 1)):
        for trial in range(10):
            row = made.integers(-spread, spread, vocab).astype(np.int32)
            if trial % 3 == 0:
                row[made.integers(0, vocab, 3)] = row.max()  # several best scores
            kept = {0: 1, 1: vocab, 2: 2}.get(trial, int(made.integers(1, vocab)))  # one token, all of them, two, some
            tokens = sorted(int(n) for n in made.choice(vocab, kept, replace=False))
            if trial == 4:
                tokens = sorted(set(range(vocab)) - {int(row.argmax())})  # every token but the best
            if trial == 5:
                tokens = [0, vocab - 1]
            mask = a_set(tokens, vocab).data
            some, theirs = chance.allowed_tokens(mask, vocab), integer_spec.allowed_by(mask, vocab)
            assert some.tolist() == tokens == [token for token, allowed in enumerate(theirs) if allowed]
            scores = [int(score) for score in row]
            assert chance.best(row, some) == integer_spec.best_of(scores, theirs) and chance.best(row) == integer_spec.best_of(scores) == int(row.argmax())
            for given in (0.7, 1.0, 0.01, 300.0, 1e30):
                temperature, seed, position = integer_spec.temperature_of(given), int(made.integers(0, 2**53)), int(made.integers(0, 4096))
                token = chance.chosen(row[None], temperature, seed, [position], [some])[0]
                differ += token != integer_spec.sampled(scores, temperature, integer_spec.drawn(seed, position), theirs)
                assert token in tokens
                if kept == vocab and trial != 4:
                    assert token == chance.chosen(row[None], temperature, seed, [position])[0] == chance.chosen(row[None], temperature, seed, [position], [None])[0]
                if len(tokens) == 1:
                    assert token == tokens[0] == chance.best(row, some)
    assert differ == 0
    # a best token far above the rest: without a set nothing else is ever drawn; not allowed, the rest are drawn as if it were not there
    row = np.array([5, 9, 400000, 7, 9, -3], dtype=np.int32)
    others = chance.allowed_tokens(a_set([0, 1, 3, 4, 5], 6).data, 6)
    drawn = {chance.chosen(row[None], 1024, 3, [position], [others])[0] for position in range(200)}
    assert {chance.chosen(row[None], 1024, 3, [position])[0] for position in range(200)} == {2} and drawn == {0, 1, 3, 4, 5} and chance.best(row, others) == 1
    rows = made.integers(-3000, 3000, (4, 301)).astype(np.int32)  # several rows at once: each under its own set, or none
    sets = [chance.allowed_tokens(a_set(range(at, 301, at + 2), 301).data, 301) if at != 2 else None for at in range(4)]
    assert chance.chosen(rows, 1024, 7, [3, 4, 5, 6], sets) == [chance.chosen(row[None], 1024, 7, [3 + at], [sets[at]])[0] for at, row in enumerate(rows)]
    for wrong, why in ((bytes(6), "one bit to a token is 7 bytes"), (bytes(8), "one bit to a token is 7 bytes"), (bytes(7), "allows none"), (bytes(6) + b"\x08", "allows token 51")):
        with pytest.raises(ValueError, match=why):
            chance.allowed_tokens(wrong, 50)
    assert chance.allowed_tokens(bytes(6) + b"\x02", 50).tolist() == [49]  # (the last token: the second bit of the seventh byte)
    with pytest.raises(ValueError, match="where 2 are given"):
        Allowed((a_set([1]), a_set([2])), (0, 2))


def chosen_by_the_reference(reference, text, sampling, tokens):
    """The token the reference chooses after ``text`` among ``tokens`` (None: any), and its three numbers where it
    was chosen among some: the best of all, its score, the score of the one chosen."""
    with torch.no_grad():
        row = [int(score) for score in reference.forward(text).reshape(-1).tolist()]
    among = None if tokens is None else integer_spec.allowed_by(a_set(tokens).data, VOCAB)
    if sampling.temperature:
        token = integer_spec.sampled(row, integer_spec.temperature_of(sampling.temperature), integer_spec.drawn(sampling.seed, len(text) - 1), among)
    else:
        token = integer_spec.best_of(row, among)
    of_all = integer_spec.best_of(row)
    return token, None if tokens is None else (of_all, row[of_all], row[token])


@pytest.mark.parametrize("sampling", [Sampling(), Sampling(1.3, seed=987654321012)], ids=["the best", "by chance"])
def test_a_token_chosen_among_allowed_ones_is_the_references_however_it_is_asked_for(held, sampling):
    """A pass may be told, for each of its last positions, which tokens may be chosen. Every core's engine then
    chooses the reference's token among them and says what the model would have chosen: a token at a time, read
    again in one pass with the sets that occur given once, and with positions of any token among them. A token
    that alone was allowed is the token read without asking; a job forked goes on the same; a pass whose sets do
    not fit is refused with the job as it stood. The engine says how many tokens it scores."""
    engine, name, reference = held
    ref = ChunkRef(name)
    engine.load(ref)
    assert engine.scored_tokens(ref) == VOCAB
    made = np.random.default_rng(5)
    prompt = list(LONG[:9])
    kinds = ["some", "one", None, "all but the best", "all", "some", "two", None, "some", "one"]  # what each written token is chosen among
    text, wrote, sets, numbers = list(prompt), [], [], []
    feed = prompt
    for kind in kinds:
        with torch.no_grad():
            best = int(reference.forward(text).argmax())
        tokens = {"some": sorted(int(n) for n in made.choice(VOCAB, 40, replace=False)), "one": [int(made.integers(0, VOCAB))], "all": list(range(VOCAB)),
                  "two": [0, VOCAB - 1], "all but the best": sorted(set(range(VOCAB)) - {best}), None: None}[kind]
        out = engine.run(ref, "a token at a time", tokens=feed, sampling=sampling, allowed=None if tokens is None else Allowed((a_set(tokens),), (0,)))
        token, three = chosen_by_the_reference(reference, text, sampling, tokens)
        assert out.tokens[0] == token and (out.unmasked is None if tokens is None else out.unmasked == (three,)), (kind, len(text))
        assert tokens is None or token in tokens
        wrote.append(token)
        sets.append(tokens)
        numbers.append(three)
        text.append(token)
        feed = [token]
    assert out.read == len(text) - 1
    # read again in one pass: each set that occurs given once, positions of any token among them
    table = [a_set(tokens) for tokens in sets if tokens is not None]
    at, given = [], 0
    for tokens in sets:
        at.append(None if tokens is None else given)
        given += tokens is not None
    again = engine.run(ref, "read again", tokens=text[:-1], last=len(kinds), sampling=sampling, allowed=Allowed(tuple(table), tuple(at)), with_scores=True)
    assert list(again.tokens) == wrote and again.unmasked == tuple(numbers)
    assert np.array_equal(scores(again), wanted(reference, text[:-1], list(range(len(prompt) - 1, len(text) - 1))))  # (the scores given are the model's, whatever was allowed)
    shared = engine.run(ref, "the end of it", tokens=text[:-1], last=2, sampling=sampling, allowed=Allowed((a_set(sets[-2]), a_set(sets[-1])), (0, 1)))
    assert list(shared.tokens) == wrote[-2:]
    # a token that alone was allowed, read without asking: what comes after is the same
    told = engine.run(ref, "read, not asked", tokens=[*prompt, wrote[0], wrote[1]], sampling=sampling)  # (the second written token was the one allowed)
    assert told.tokens[0] == wrote[2]
    # sets that do not fit: refused, and the job as it stood
    engine.run(ref, "refused", tokens=prompt, sampling=sampling, allowed=Allowed((a_set(sets[0]),), (0,)))
    stood = engine.tokens_read(ref, "refused")
    for wrong, why in ((Allowed((a_set(sets[1]),), (0, 0)), "for 2 positions"), (Allowed((Array((7,), "uint8", bytes(7)),), (0,)), "where"),
                       (Allowed((Array((VOCAB // 8 + 1,), "uint8", bytes(VOCAB // 8 + 1)),), (0,)), "allows none"),
                       (Allowed((Array((2, 4), "uint8", bytes(8)),), (0,)), "one row of bytes"), (Allowed((), ()), "for 0 positions")):
        if VOCAB % 8 == 0 and why == "allows none":
            wrong = Allowed((Array((VOCAB // 8,), "uint8", bytes(VOCAB // 8)),), (0,))
        with pytest.raises(EngineError, match=why):
            engine.run(ref, "refused", tokens=[wrote[0]], sampling=sampling, allowed=wrong)
        assert engine.tokens_read(ref, "refused") == stood
    out = engine.run(ref, "refused", tokens=[wrote[0]], sampling=sampling, allowed=Allowed((a_set(sets[1]),), (0,)))
    assert out.tokens[0] == wrote[1] and out.unmasked == (numbers[1],)
    # a job forked goes on under the same sets as the one it was forked from would
    engine.fork(ref, "refused", "forked")
    for job in ("refused", "forked"):
        assert engine.run(ref, job, tokens=[wrote[1]], sampling=sampling).tokens[0] == wrote[2]
        assert engine.run(ref, job, tokens=[wrote[2]], sampling=sampling, allowed=Allowed((a_set(sets[3]),), (0,))).tokens[0] == wrote[3]


def narrowed_by_the_reference(reference, text, sampling, tokens=None):
    """The token the reference chooses after ``text`` (among ``tokens``, None: any) as ``sampling`` asks: by scores
    lowered by what was written from where it counts, among the best few, among those that carry the share."""
    with torch.no_grad():
        row = [int(score) for score in reference.forward(text).reshape(-1).tolist()]
    wrote = [] if sampling.counted_from is None else text[sampling.counted_from:]
    row = integer_spec.penalized(row, wrote, sampling.presence, sampling.frequency)
    among = None if tokens is None else integer_spec.allowed_by(a_set(tokens).data, VOCAB)
    if not sampling.temperature:
        return integer_spec.best_of(row, among)
    return integer_spec.sampled(row, integer_spec.temperature_of(sampling.temperature), integer_spec.drawn(sampling.seed, len(text) - 1), among, sampling.top_k, sampling.top_p)


BEGINS = 9  # the prompt of the test below: what is written counts from its end
NARROWED = {
    "the best few and a share": (Sampling(1.5, seed=31337, top_k=5, top_p=58982), True),
    "a share alone": (Sampling(2.0, seed=4, top_p=32768), True),
    "the best, less what was written": (Sampling(presence=6144, frequency=2048, counted_from=BEGINS), True),
    "all of it": (Sampling(1.5, seed=77, top_k=3, top_p=52429, presence=6144, frequency=4096, counted_from=BEGINS), True),
    "what was written made likelier": (Sampling(0.8, seed=5, top_k=4, presence=-8192, counted_from=BEGINS), True),
    "oftener written, likelier still": (Sampling(frequency=-32768, counted_from=BEGINS), True),
    "oftener written, less likely": (Sampling(1.2, seed=12, top_k=2, frequency=32768, counted_from=BEGINS), True),
    "nothing left out": (Sampling(1.5, seed=31337, top_k=VOCAB + 3, top_p=65536, counted_from=BEGINS), False),
    "the best, of however few": (Sampling(top_k=3, top_p=100), False),
}


@pytest.mark.parametrize("asked", list(NARROWED), ids=list(NARROWED))
def test_a_token_chosen_among_the_best_few_or_by_penalties_is_the_references_however_it_is_asked_for(held, asked):
    """A choice may keep to the best few tokens and to a share of the chance, and go by scores that what the job
    has written made lower. Every core's engine then chooses the reference's token: a token at a time, with sets
    of allowed tokens at some positions, read again in one pass, written by ``generate`` alone and sharing passes,
    after being taken back, moved to another job by its state, and forked. Asked for what leaves nothing out, it
    writes what it wrote unasked. A penalty that would begin in the middle of what a job wrote is refused."""
    engine, name, reference = held
    sampling, changes = NARROWED[asked]
    ref, prompt, made = ChunkRef(name), list(LONG[:BEGINS]), np.random.default_rng(8)
    engine.load(ref)
    assert engine.draws_narrowed
    plain = Sampling(sampling.temperature, sampling.seed)
    sets = [None, None, sorted(int(n) for n in made.choice(VOCAB, 40, replace=False)), None, None, sorted(int(n) for n in made.choice(VOCAB, 12, replace=False)), None, None, None, None]
    text, wrote, unasked, feed = list(prompt), [], list(prompt), prompt
    for tokens in sets:
        out = engine.run(ref, "a token at a time", tokens=feed, sampling=sampling, allowed=None if tokens is None else Allowed((a_set(tokens),), (0,)))
        assert out.tokens[0] == narrowed_by_the_reference(reference, text, sampling, tokens), len(text)
        unasked.append(narrowed_by_the_reference(reference, unasked, plain, tokens))
        wrote.append(out.tokens[0])
        text.append(out.tokens[0])
        feed = [out.tokens[0]]
    assert (text != unasked) == changes  # (what was asked for changed what was written: or the test would show nothing)
    table = tuple(a_set(tokens) for tokens in sets if tokens is not None)
    again = engine.run(ref, "read again", tokens=text[:-1], last=len(sets), sampling=sampling, allowed=Allowed(table, (None, None, 0, None, None, 1, None, None, None, None)), with_scores=True)
    assert list(again.tokens) == wrote
    assert np.array_equal(scores(again), wanted(reference, text[:-1], list(range(len(prompt) - 1, len(text) - 1))))  # (the scores given are the model's own)
    # with no sets: what the reference writes, by passes of one's own, by ``generate``, and sharing passes
    free = list(prompt)
    for _ in range(10):
        free.append(narrowed_by_the_reference(reference, free, sampling))
    alone = free[len(prompt):]
    assert list(engine.generate(ref, "written", prompt, 10, sampling)) == alone
    assert list(engine.generate(ref, "written beside others", prompt, 10, sampling, shared=True)) == alone
    assert list(engine.run(ref, "in one pass", tokens=free[:-1], last=10, sampling=sampling).tokens) == alone
    assert list(engine.run(ref, "the end of it", tokens=free[:-1], last=3, sampling=sampling).tokens) == alone[-3:]
    # taken back four tokens, it goes on as it did from there
    engine.rewind(ref, "written", 4)
    assert engine.tokens_read(ref, "written") == len(prompt) + 5
    assert engine.run(ref, "written", tokens=[alone[5]], sampling=sampling).tokens[0] == alone[6]
    assert engine.run(ref, "written", tokens=[alone[5], alone[6]], rewind=1, sampling=sampling).tokens[0] == alone[7]  # (taken back with the pass that reads again)
    # its state taken to another job: what it wrote goes with it
    state = engine.export_state(ref, "written")
    counts = bool(sampling.presence or sampling.frequency) and changes
    assert state.written == ((len(prompt), tuple(alone[:7])) if counts else None)
    engine.import_state(ref, "moved", state)
    for job in ("written", "moved"):
        assert engine.run(ref, job, tokens=[alone[7]], sampling=sampling).tokens[0] == alone[8]
    engine.fork(ref, "moved", "forked", upto=len(prompt) + 2)
    assert engine.run(ref, "forked", tokens=[alone[2]], sampling=sampling).tokens[0] == alone[3]
    engine.fork(ref, "moved", "forked in the prompt", upto=len(prompt) - 2)
    assert engine.run(ref, "forked in the prompt", tokens=prompt[-2:], sampling=sampling).tokens[0] == alone[0]
    # forked to answer another prompt, which begins as this text did: what the first job wrote lies before where the
    # new answer's tokens count from, and is not counted
    kept = len(prompt) + 4
    engine.fork(ref, "moved", "another turn", upto=kept)
    longer = [*prompt, *alone[:4], *LONG[20:25]]
    later = replace(sampling, counted_from=len(longer)) if sampling.counted_from is not None else sampling
    feed = longer[kept:]
    for _ in range(4):
        token = engine.run(ref, "another turn", tokens=feed, sampling=later).tokens[0]
        assert token == narrowed_by_the_reference(reference, longer, later)
        longer.append(token)
        feed = [token]
    assert engine.export_state(ref, "another turn").written == ((later.counted_from, tuple(longer[later.counted_from:-1])) if counts else None)
    engine.drop(ref, "moved")
    assert engine.run(ref, "moved", tokens=prompt, sampling=sampling).tokens[0] == alone[0]  # (a job of that name anew: nothing counted of the one before)
    if counts:  # a job that wrote without being counted cannot be asked for a penalty in the middle of it
        engine.run(ref, "late", tokens=[*prompt, *alone[:3]], sampling=plain)
        with pytest.raises(EngineError, match="were not counted here"):
            engine.run(ref, "late", tokens=[alone[3]], sampling=sampling)
        assert engine.tokens_read(ref, "late") == len(prompt) + 3
        assert engine.run(ref, "late", tokens=alone[:4], rewind=3, sampling=sampling).tokens[0] == alone[4]  # (read again from where it counts: counted)


@pytest.mark.parametrize("wrong", [0, 1, 3])
def test_a_job_that_guesses_its_next_tokens_writes_by_penalties_what_it_writes_without_guessing(files, wrong):
    """A job that reads guessed tokens ahead and takes back the ones that did not hold counts, for its penalties,
    only what it has really written: all guesses right, all wrong, or every third wrong, it writes what a token at
    a time writes, and what it wrote stands counted as far as it has read."""
    sampling = Sampling(1.5, seed=77, top_k=3, top_p=52429, presence=6144, frequency=4096, counted_from=BEGINS)
    prompt, ref = list(LONG[:BEGINS]), ChunkRef(AS_USED)
    plain = WholeEngine(locate_in(files), Processor((1, 1), laid=None), room=128, guesses=None)
    try:
        plain.load(ref)
        answer = list(plain.generate(ref, "a", prompt, 30, sampling))
        assert plain.guessed == {} and answer != list(plain.generate(ref, "b", prompt, 30, Sampling(1.5, seed=77)))
    finally:
        plain.close()
    engine = WholeEngine(locate_in(files), Processor((1, 1), laid=None), room=128, guesses=ToldTheAnswer(prompt, answer, wrong))
    try:
        engine.load(ref)
        assert list(engine.generate(ref, "a", prompt, 30, sampling)) == answer
        assert engine.guessed["guessed"] > 0 and (engine.guessed["held"] > 0) == (wrong != 1) and (engine.guessed["held"] < engine.guessed["guessed"]) == (wrong != 0)
        assert engine.tokens_read(ref, "a") == len(prompt) + 29 and engine.export_state(ref, "a").written == (BEGINS, tuple(answer[:29]))
        partly = engine.generate(ref, "c", prompt, 30, sampling)  # a caller that stops listening in the middle of what a pass wrote
        heard = [next(partly) for _ in range(7)]
        partly.close()
        assert heard == answer[:7] and engine.tokens_read(ref, "c") == len(prompt) + 6
        assert engine.run(ref, "c", tokens=[answer[6]], sampling=sampling).tokens[0] == answer[7]
    finally:
        engine.close()


def test_jobs_asked_for_more_of_their_choice_share_passes_and_write_the_references_tokens(held):
    """Jobs that share passes may each be asked for something else of their choice: the best, a draw, the best few,
    a share of the chance, penalties, any of them together. Each writes what the reference writes for it alone,
    and they do share the passes (a job asked for more is not sent off to passes of its own)."""
    engine, name, reference = held
    ref = ChunkRef(name)
    engine.load(ref)
    ways = [Sampling(), Sampling(0.9, seed=3), *(sampling for sampling, _ in NARROWED.values()), Sampling(1.0, seed=6, top_k=20, top_p=62259, presence=6144, counted_from=BEGINS)]
    jobs = {f"job {at}": ([*LONG[at:at + BEGINS - 1], LONG[40 + at]], way) for at, way in enumerate(ways)}  # every prompt as long as where the tokens count from
    texts = {job: list(prompt) for job, (prompt, _) in jobs.items()}
    last = {}
    for job, (prompt, way) in jobs.items():
        last[job] = engine.run(ref, job, tokens=prompt, sampling=way).tokens[0]
        assert last[job] == narrowed_by_the_reference(reference, texts[job], way), job
        texts[job].append(last[job])
    engine.together_sizes.clear()
    apart = engine.apart
    for _ in range(7):
        answers = engine._write_together(ref, {job: (token, jobs[job][1]) for job, token in last.items()})
        for job, token in answers.items():
            assert token == narrowed_by_the_reference(reference, texts[job], jobs[job][1]), (job, len(texts[job]))
            texts[job].append(token)
        last = answers
    shares = getattr(next(iter(engine._models.values())).whole, "fits_together", None) is not None
    if shares and engine.apart == apart:  # (a core that computes several jobs in a pass, and found room to)
        assert set(engine.together_sizes) == {len(jobs)} and engine.together_sizes[len(jobs)] == 7
    for job, (_, way) in jobs.items():  # and what each wrote stands counted, where it is counted
        assert engine.export_state(ref, job).written == ((BEGINS, tuple(texts[job][BEGINS:-1])) if way.counts else None)


def test_a_card_chooses_what_the_reference_chooses_when_asked_for_more(monkeypatch):
    """``Card.drawn`` told more than a temperature and a seed: what was written taken off, the best few found on
    the card (which of equals stays is the reference's), a share of them, the best token where there is no
    temperature; rows asked for a share of the whole row, or for very many best few, by the processor's chooser.
    Rows of every kind in one call, with plain draws among them: each the reference's token."""
    on = card.Card("cuda" if torch.cuda.is_available() else "cpu")
    made, vocab, differ, drew = np.random.default_rng(31), 700, 0, 0
    for most in (card.FEW_ON_CARD, 3):  # (the second: more than three best few are too many for the card)
        monkeypatch.setattr(card, "FEW_ON_CARD", most)
        for spread in (30000, 5, 2**22):
            rows = made.integers(-spread, spread + 1, (37, vocab)).astype(np.int32)
            rows[::4, made.integers(0, vocab, 9)] = spread  # several best scores in some rows
            how, positions, theirs = [], [], []
            for at in range(len(rows)):
                kind = at % 9
                heat = chance.temperature_of((0.7, 1.0, 0.05, 40.0)[at % 4])
                seed, position = int(made.integers(0, 2**53)), int(made.integers(0, 4096))
                wrote = [int(n) for n in made.integers(0, vocab, int(made.integers(0, 30)))] + [int(rows[at].argmax())] * (at % 3)
                different, times = np.unique(np.array(wrote, dtype=np.int64), return_counts=True)
                presence, frequency = [(6144, 0), (0, 4096), (6144, 410), (-8192, 77), (2**15, -(2**15))][at % 5]
                off = chance.costs(different, times, presence, frequency) if kind in (2, 4, 5, 6, 8) else None
                few, share = {0: (20, None), 1: (20, 62259), 2: (5, 52429), 3: (1, None), 4: (None, None), 5: (None, None), 6: (None, 32768), 7: (None, 62259), 8: (vocab - 1, 65535)}[kind]
                if kind == 5:
                    heat = 0  # the best of what the penalties leave
                positions.append(position)
                if kind == 3 and at % 2:
                    how.append((heat, seed))  # a plain draw among them
                    theirs.append(integer_spec.sampled([int(s) for s in rows[at]], heat, integer_spec.drawn(seed, position)))
                    continue
                how.append(chance.narrowed(heat, seed, few, share, off))
                scores = integer_spec.penalized([int(s) for s in rows[at]], wrote, presence, frequency) if off is not None else [int(s) for s in rows[at]]
                theirs.append(integer_spec.best_of(scores) if not heat else integer_spec.sampled(scores, heat, integer_spec.drawn(seed, position), None, few, share))
            ours = on.drawn(torch.from_numpy(rows).to(on.device), how, positions)
            differ += sum(a != b for a, b in zip(ours, theirs))
            drew += len(ours)
            assert ours == [chance.one(rows[at], how[at], positions[at]) for at in range(len(rows))]  # (and the processor's chooser, told the same)
    assert differ == 0 and drew == 222


def test_what_is_asked_of_a_choice_is_checked_and_what_changes_nothing_is_as_not_asked():
    """The engine's reading of what a choice is asked: what leaves nothing out is as nothing; what is no such
    number is refused in words, as is a penalty that does not say from where it counts."""
    import types

    asks = lambda **given: types.SimpleNamespace(**{"temperature": 1.0, "top_k": None, "top_p": None, "presence": 0, "frequency": 0, "counted_from": None, **given})
    for nothing in (asks(), asks(top_k=300), asks(top_k=10**9, top_p=65536), asks(counted_from=5), asks(top_p=65536, presence=0, frequency=0, counted_from=0),
                    asks(temperature=0, top_k=20, top_p=62259)):  # (the last: the best token is among the best few, and carries any share)
        assert WholeEngine._narrowed(nothing, 300) is None
    assert WholeEngine._narrowed(asks(temperature=0, top_k=20, top_p=62259, presence=6144, counted_from=4), 300) == (None, None, 6144, 0, 4)
    assert WholeEngine._narrowed(asks(top_k=299, top_p=65535), 300) == (299, 65535, 0, 0, None)
    assert WholeEngine._narrowed(asks(top_k=500, presence=-32768, frequency=32768, counted_from=0), 300) == (None, None, -32768, 32768, 0)
    for wrong, why in ((asks(top_k=0), "top_k is a whole number from 1"), (asks(top_k=2.0), "top_k"), (asks(top_k=True), "top_k"), (asks(top_p=0), "top_p is a whole number from 1 to 65536"),
                       (asks(top_p=65537), "top_p"), (asks(top_p=0.95), "top_p"), (asks(presence=32769, counted_from=0), "presence"), (asks(frequency=-32769, counted_from=0), "frequency"),
                       (asks(presence=1.5, counted_from=0), "presence"), (asks(presence=6144), "needs the position"), (asks(frequency=1), "needs the position"),
                       (asks(presence=1, counted_from=-1), "counted_from")):
        with pytest.raises(EngineError, match=why):
            WholeEngine._narrowed(wrong, 300)


def test_the_part_that_chooses_counts_the_tokens_that_come_with_its_stream(files):
    """Where a model is on two devices, the one that chooses reads a stream, not tokens: with a penalty the tokens
    of the pass's positions come along, to be counted. It then writes what one device with the whole model writes;
    without them it refuses, and a part that only hands its stream on asks for nothing."""
    sampling = Sampling(1.5, seed=77, top_k=3, top_p=52429, presence=6144, frequency=4096, counted_from=BEGINS)
    prompt = list(LONG[:BEGINS])
    engine = WholeEngine(locate_in(files), Processor((1, 1), laid=None), room=64)
    try:
        whole, front, back = ChunkRef(NAMES[1]), ChunkRef(NAMES[1], FRONT), ChunkRef(NAMES[1], BACK)
        for ref in (whole, front, back):
            engine.load(ref)
        wrote = list(engine.generate(whole, "on one", prompt, 8, sampling))
        feed, written = prompt, []
        for _ in range(8):
            stream = engine.run(front, "on two", tokens=feed, sampling=sampling).hidden
            with pytest.raises(EngineError, match="needs the tokens"):
                engine.run(back, "on two", hidden=stream, sampling=sampling)
            assert engine.tokens_read(back, "on two") == len(prompt) + len(written) - len(feed)
            written.append(engine.run(back, "on two", hidden=stream, tokens=feed, sampling=sampling).tokens[0])
            feed = [written[-1]]
        assert written == wrote
        assert engine.export_state(back, "on two").written == (BEGINS, tuple(wrote[:-1])) and engine.export_state(front, "on two").written is None
        with pytest.raises(EngineError, match="pass either tokens or a hidden state"):  # (tokens beside a stream only where they are counted)
            engine.run(back, "plain", hidden=engine.run(front, "plain", tokens=prompt).hidden, tokens=prompt)
    finally:
        engine.close()


def test_a_set_of_allowed_tokens_said_again_is_not_read_again_and_only_the_last_few_are_kept(files):
    """A front that keeps what is written to a form says the same set at step after step (inside a string, nearly
    every token, every time). The engine reads a set's bytes once and knows it again by them; it keeps only the
    last few, the ones not said for longest going first; and what is chosen is what it was."""
    from fjotur.engines.whole import engine as whole_engine

    engine = WholeEngine(locate_in(files), Processor((1, 1), laid=None), room=64)
    try:
        ref = ChunkRef(NAMES[1])
        engine.load(ref)
        chunk = engine._chunk(ref)
        wide, narrow = a_set(range(1, VOCAB)), a_set([3, 4, 5])
        first = engine._allowed(chunk, Allowed((wide, narrow), (0, 1, 0)), 3)
        assert first[0] is first[2] and first[0].tolist() == list(range(1, VOCAB)) and first[1].tolist() == [3, 4, 5]
        again = engine._allowed(chunk, Allowed((a_set(range(1, VOCAB)),), (0,)), 1)  # (other bytes objects, the same bytes)
        assert again[0] is first[0] and len(engine._sets) == 2
        for token in range(whole_engine.SETS_KEPT - 1):  # as many others as push the one not said for longest out, and no more
            engine._allowed(chunk, Allowed((a_set([token, token + 1]),), (0,)), 1)
            engine._allowed(chunk, Allowed((wide,), (0,)), 1)
        assert len(engine._sets) == whole_engine.SETS_KEPT and engine._allowed(chunk, Allowed((wide,), (0,)), 1)[0] is first[0]
        assert engine._allowed(chunk, Allowed((narrow,), (0,)), 1)[0] is not first[1]  # (read anew: it had gone)
        # the same tokens are chosen whether a set is known already or not, the best of all allowed or not
        row = np.array([5, 90, 7, 90, -3, 60] + [0] * (VOCAB - 6), dtype=np.int32)
        for tokens, wanted_token in ((range(VOCAB), 1), (range(2, VOCAB), 3), ([0, 2, 4, 5], 5), ([4], 4), (list(range(6, VOCAB)), 6), ([0, 4, VOCAB - 1], 0)):
            some = chance.allowed_tokens(a_set(tokens).data, VOCAB)
            assert chance.best(row, some) == wanted_token == integer_spec.best_of([int(s) for s in row], integer_spec.allowed_by(a_set(tokens).data, VOCAB))
        text = list(LONG[:9])
        once = engine.run(ref, "a", tokens=text, allowed=Allowed((wide,), (0,)))
        twice = engine.run(ref, "b", tokens=text, allowed=Allowed((a_set(range(1, VOCAB)),), (0,)))
        assert once.tokens == twice.tokens and once.unmasked == twice.unmasked
    finally:
        engine.close()


def test_only_the_part_that_gives_scores_chooses_among_allowed_tokens_and_other_engines_say_they_do_not(files):
    """A part of a model that hands its stream on chooses nothing: given allowed tokens it refuses, in words. So
    does an engine that chooses among none, which also says it scores no tokens anyone could make a set for."""
    from fake_engine import FakeEngine

    engine = WholeEngine(locate_in(files), Processor((1, 1), laid=None), room=64)
    try:
        front = ChunkRef(NAMES[0], Part(0, 1, reads_tokens=True, gives_scores=False))
        engine.load(front)
        with pytest.raises(EngineError, match="by the part of a model that gives scores"):
            engine.run(front, "a", tokens=SHORT, allowed=Allowed((a_set([1]),), (0,)))
        assert engine.tokens_read(front, "a") == 0
    finally:
        engine.close()
    fake = FakeEngine()
    assert fake.scored_tokens(ChunkRef("any")) is None
    with pytest.raises(EngineError, match="does not choose among allowed tokens"):
        fake.run(ChunkRef("any"), "a", tokens=[1], allowed=Allowed((a_set([1]),), (0,)))
    # nor do engines that draw by a temperature alone keep to the best few or go by penalties: asked, they say so
    from fjotur.engine import NotOffered
    from fjotur.engines.torch import TorchEngine

    assert not getattr(FakeEngine, "draws_narrowed", False) and not getattr(TorchEngine, "draws_narrowed", False) and WholeEngine.draws_narrowed
    floating = TorchEngine("cpu", "float32")
    for sampling in (Sampling(1.0, seed=1, top_k=20), Sampling(1.0, seed=1, top_p=62259), Sampling(presence=6144, counted_from=0), Sampling(frequency=-1, counted_from=0)):
        for other in (fake, floating):
            with pytest.raises(NotOffered, match="by a temperature and a seed alone"):
                other.run(ChunkRef("any"), "a", tokens=[1], sampling=sampling)
    with pytest.raises(EngineError, match="not loaded"):  # (asked for nothing of the kind: as before)
        fake.run(ChunkRef("any"), "a", tokens=[1], sampling=Sampling(1.0, seed=1, counted_from=3))
    with pytest.raises(EngineError, match="not loaded"):  # (a part that only hands its stream on chooses nothing: it is not its to refuse)
        fake.run(ChunkRef("any", FRONT), "a", tokens=[1], sampling=Sampling(1.0, seed=1, top_k=20))


def test_a_job_of_a_model_that_chooses_is_handed_on_with_what_it_chooses_by(exported_choosing, tmp_path):  # noqa: F811
    """Through the engine, a model whose attention looks only at chosen positions: on the processor's core a job
    reads past what such a model always looks at; forked or handed on in the middle of a group it goes on to the
    reference's scores, the groups' keys going with it; a state without them is refused, in words, and so is
    taking back part of a job further than the last positions of the pass it read last. A card's core does not
    choose: it says the text ends where choosing would begin, and what it hands on lacks the keys."""
    import dataclasses

    arrays = exported_choosing
    np.savez(tmp_path / "chooses.npz", **arrays)
    reference, text = integer_spec.Reference(arrays), its_text(90, 5, ends=(8, 61))
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy().astype(np.float32) / 4096.0
    engine, ref = WholeEngine(lambda weights: tmp_path / "chooses.npz", Processor((2, 2), laid=None), room=128), ChunkRef("chooses")
    try:
        engine.load(ref)
        assert engine.positions(ref) == 2048
        assert np.array_equal(scores(engine.run(ref, "a", tokens=text[:50], last=50, with_scores=True)), want[:50])  # (50: two positions into a group)
        engine.fork(ref, "a", "forked")
        state = engine.export_state(ref, "a")
        assert sorted(state.chosen) == [3] and state.chosen[3].keys.shape == (12, 32) and state.chosen[3].filling.shape == (32,) and state.nbytes > sum(layer.nbytes for layer in state.layers.values())
        engine.import_state(ref, "handed on", state)

        def summed_to(number, of=state):
            """The state, with one number of the sum of the group not yet whole made ``number``."""
            sums = np.frombuffer(of.chosen[3].filling.data, "int64").copy()
            sums[5] = number
            return dataclasses.replace(of, chosen={3: dataclasses.replace(of.chosen[3], filling=Array((32,), "int64", sums.tobytes()))})

        # the group it stands in has had two of its four keys read: its sum is twice what a key can be at most, either
        # way, and a state that says more is refused, the job of that name left as it stood (it goes on below)
        for number in (2 * 32767 + 1, -2 * 32767 - 1, 4 * 32767, 1 << 31, 1 << 40, (1 << 63) - 1, -(1 << 63)):
            with pytest.raises(EngineError, match="layer 3, the group not yet whole: the sum of 2 of its keys is between -65534 and 65534"):
                engine.import_state(ref, "handed on", summed_to(number))
            assert engine.tokens_read(ref, "handed on") == 50 and engine.export_state(ref, "handed on").chosen == state.chosen
        for number in (2 * 32767, -2 * 32767):
            engine.import_state(ref, "as much as it can be", summed_to(number))
        # where the tokens read end a group, the sum is that whole group's
        engine.run(ref, "a group whole", tokens=text[:48])
        whole = engine.export_state(ref, "a group whole")
        for number in (4 * 32767 + 1, -4 * 32767 - 1):
            with pytest.raises(EngineError, match="layer 3, the group not yet whole: the sum of 4 of its keys is between -131068 and 131068"):
                engine.import_state(ref, "a group whole", summed_to(number, whole))
        engine.import_state(ref, "a whole group's", summed_to(-4 * 32767, whole))
        assert np.array_equal(scores(engine.run(ref, "a group whole", tokens=text[48:], last=42, with_scores=True)), want[48:])
        for job in ("forked", "handed on", "a"):
            assert np.array_equal(scores(engine.run(ref, job, tokens=text[50:], last=40, with_scores=True)), want[50:]), job
        with pytest.raises(EngineError, match="lacks what layer 3 chooses the positions it looks at by, and has read 50 tokens, past the 19"):
            engine.import_state(ref, "without", dataclasses.replace(state, chosen={}))
        short = dataclasses.replace(state.chosen[3], keys=Array((11, 32), "int16", state.chosen[3].keys.data[:11 * 32 * 2]))
        with pytest.raises(EngineError, match="the groups' keys"):
            engine.import_state(ref, "short", dataclasses.replace(state, chosen={3: short}))
        with pytest.raises(CannotTakeBack):
            engine.run(ref, "a", tokens=[text[0]], rewind=45)  # (further than the pass it read last)
        assert engine.tokens_read(ref, "a") == 90
        # ... but within the pass it read last, which was asked about every position: the last of them go, and are read again the same
        assert np.array_equal(scores(engine.run(ref, "a", tokens=text[75:], rewind=15, last=15, with_scores=True)), want[75:])
        # the layer that chooses alone, as a part of its own: what it remembers is handed on the same, and it too is taken back whole or not at all
        front, last = ChunkRef("chooses", Part(0, 3, reads_tokens=True, gives_scores=False)), ChunkRef("chooses", Part(3, None, reads_tokens=False, gives_scores=True))
        engine.load(front)
        engine.load(last)
        hidden = engine.run(front, "p", tokens=text[:50]).hidden
        assert np.array_equal(scores(engine.run(last, "p", hidden=hidden, last=50, with_scores=True)), want[:50])
        engine.import_state(last, "q", engine.export_state(last, "p"))
        engine.fork(last, "p", "r")
        more = engine.run(front, "p", tokens=text[50:]).hidden
        for job in ("p", "q", "r"):
            assert np.array_equal(scores(engine.run(last, job, hidden=more, last=40, with_scores=True)), want[50:]), job
        with pytest.raises(CannotTakeBack, match="choose the positions they look at by keys kept as they stand only"):
            engine.run(last, "p", hidden=more, rewind=45)
        with pytest.raises(CannotTakeBack):
            engine.fork(last, "p", "part of it", upto=60)
        # written with what comes next guessed from the text (the core gives back what did not hold): what single
        # passes choose, past where choosing begins, and the job left as they leave it
        wrote = list(engine.generate(ref, "writes", text[:30], 12))
        again = [engine.run(ref, "again", tokens=text[:30]).tokens[0]]
        for _ in range(11):
            again.append(engine.run(ref, "again", tokens=[again[-1]]).tokens[0])
        assert wrote == again and engine.tokens_read(ref, "writes") == 41 and engine.guessed["passes"]
        assert engine.export_state(ref, "writes") == engine.export_state(ref, "again")
    finally:
        engine.close()
    # a job that comes without the keys (from a program that does not hand them on): it goes on as far as nothing is
    # chosen and no further, hands on none of its own either, and begun again reads as far as any
    processor = WholeEngine(lambda weights: tmp_path / "chooses.npz", Processor((1, 1), laid=None), room=64)
    try:
        processor.load(ref)
        processor.run(ref, "p", tokens=text[:14])
        processor.import_state(ref, "without", dataclasses.replace(processor.export_state(ref, "p"), chosen={}))
        assert np.array_equal(scores(processor.run(ref, "without", tokens=text[14:19], last=5, with_scores=True)), want[14:19])
        with pytest.raises(EngineError, match="brought here without the keys its positions are chosen by, so it reads 19 at most"):
            processor.run(ref, "without", tokens=[text[19]])
        assert processor.tokens_read(ref, "without") == 19 and not processor.export_state(ref, "without").chosen
        processor.fork(ref, "without", "its fork")
        with pytest.raises(EngineError, match="so it reads 19 at most"):
            processor.run(ref, "its fork", tokens=[text[19]])
        assert np.array_equal(scores(processor.run(ref, "without", tokens=text[:20], rewind=19, last=20, with_scores=True)), want[:20])
        assert sorted(processor.export_state(ref, "without").chosen) == [3]
    finally:
        processor.close()


def choosing(kept: str, monkeypatch, **said):
    """A card's core that chooses the places its attention looks at: by its own kernels; or without them, by the
    library's operations, which is said for the test, whatever the switches are set to."""
    if kept.startswith("no kernels"):
        monkeypatch.setattr(card.Card, "choosing_without_kernels", True)
        monkeypatch.setattr(card.Card, "matrix_without_kernels", True)
        if kept.endswith("a stretch at a time"):  # (as a long text's places are gone through: here, any more than 32)
            monkeypatch.setattr(card, "STRETCH", 16)
        return card.Card("cpu", kept=card.computed_again if kept.endswith("passes kept") else None, own=None, **said)  # (said, for a card whose maker has kernels)
    return with_its_own_kernels(**said, **({} if kept == "passes kept" else {"kept": None}))


@pytest.mark.parametrize("kept", ["passes kept", "step by step", "no kernels, passes kept", "no kernels, step by step", "no kernels, a stretch at a time"])
def test_a_cards_core_chooses_the_positions_the_reference_does_and_hands_them_on(exported_choosing, tmp_path, kept, monkeypatch):  # noqa: F811
    """A card's core with its own kernels (on a card where there is one; else their text run on this processor) and one without them, holding the layers after the one a
    table is read before: a text several times as long as such a model always looks at gives the reference's
    scores at every position, read whole, in pieces cut in the middle of a group, and a position at a time. What
    its job remembers is what the processor's core remembers, to the byte: handed from either to the other in
    the middle of a group, and forked, the job goes on to the same scores. Part of such a job is not taken back."""
    arrays = exported_choosing
    np.savez(tmp_path / "chooses.npz", **arrays)
    reference, text = integer_spec.Reference(arrays), its_text(90, 5, ends=(8, 61))
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy().astype(np.float32) / 4096.0
    locate = lambda weights: tmp_path / "chooses.npz"  # noqa: E731
    on_card = WholeEngine(locate, choosing(kept, monkeypatch), room=128)
    listed, as_it_is = [], card._hidden_but  # how long a list of the places a position looks at is, where there are no kernels to take it
    monkeypatch.setattr(card, "_hidden_but", lambda t, looks, *more: listed.append(looks.shape[1]) or as_it_is(t, looks, *more))
    processor = WholeEngine(locate, Processor((2, 2), laid=None), room=128)
    try:
        front, last = ChunkRef("chooses", Part(0, 2, reads_tokens=True, gives_scores=False)), ChunkRef("chooses", Part(2, None, reads_tokens=False, gives_scores=True))
        processor.load(front)
        processor.load(last)
        on_card.load(last)
        assert on_card.positions(last) == processor.positions(last) == 2048
        hidden = processor.run(front, "a", tokens=text).hidden
        cut = lambda start, stop: Array((1, stop - start, hidden.shape[2]), "int32", hidden.data[start * hidden.shape[2] * 4:stop * hidden.shape[2] * 4])  # noqa: E731
        assert np.array_equal(scores(on_card.run(last, "whole", hidden=hidden, last=90, with_scores=True)), want)
        pieces = [scores(on_card.run(last, "pieces", hidden=cut(start, stop), last=stop - start, with_scores=True)) for start, stop in ((0, 5), (5, 6), (6, 30), (30, 67), (67, 90))]
        assert np.array_equal(np.concatenate(pieces), want)
        assert np.array_equal(np.concatenate([scores(on_card.run(last, "a position at a time", hidden=cut(at, at + 1), with_scores=True)) for at in range(90)]), want)
        # what each core remembers of the same 50 positions is the same, to the byte; handed on either way, and forked, it goes on the same
        for engine in (on_card, processor):
            engine.run(last, "half", hidden=cut(0, 50))
        theirs, mine = on_card.export_state(last, "half"), processor.export_state(last, "half")
        assert sorted(theirs.chosen) == sorted(mine.chosen) == [3] and theirs.chosen[3] == mine.chosen[3] and theirs.layers.keys() == mine.layers.keys()
        assert all(theirs.layers[n] == mine.layers[n] for n in mine.layers)
        processor.import_state(last, "from the card", theirs)
        on_card.import_state(last, "from the processor", mine)
        on_card.fork(last, "half", "forked")
        for engine, job in ((processor, "from the card"), (on_card, "from the processor"), (on_card, "forked"), (on_card, "half")):
            assert np.array_equal(scores(engine.run(last, job, hidden=cut(50, 90), last=40, with_scores=True)), want[50:]), job
        # a job that has read less than one group (no group's key yet, and the sum of the first) is handed on the same
        processor.run(last, "three", hidden=cut(0, 3))
        on_card.import_state(last, "three, from the processor", processor.export_state(last, "three"))
        assert np.array_equal(scores(on_card.run(last, "three, from the processor", hidden=cut(3, 90), last=87, with_scores=True)), want[3:])
        with pytest.raises(CannotTakeBack):
            on_card.run(last, "half", hidden=cut(0, 1), rewind=2)
        assert on_card.tokens_read(last, "half") == 90
        # a list is of the places chosen and the group not yet whole, however long the text
        assert (max(listed) == 16 + 4 and len(listed) > 50) if kept.startswith("no kernels") else not listed, (max(listed, default=0), len(listed))
    finally:
        on_card.close()
        processor.close()


@pytest.mark.parametrize("kept", ["passes kept", "no kernels, step by step"])
def test_the_sum_of_a_group_not_yet_whole_is_no_more_than_the_keys_read_of_it_come_to(exported_choosing, tmp_path, kept, monkeypatch):  # noqa: F811
    """What either core leaves of the group a job stands in, wherever the job stops: the sum of as many small keys
    as the group has had read, all of them where the tokens read end a group, each within 16 bits. So what one
    core hands on the other takes, and hands on the same, at every place a job can stop: read on to, or come
    back to by giving up the last positions of a pass, some of them read again or none."""
    # (the small keys made as large as they come, their rows' sums shifted down by fewer places: most are cut off at 16 bits)
    arrays = {**exported_choosing, "3.choose.k.f": exported_choosing["3.choose.k.f"] - 6}
    np.savez(tmp_path / "chooses.npz", **arrays)
    text, group = its_text(90, 5, ends=(8, 61)), 4
    locate = lambda weights: tmp_path / "chooses.npz"  # noqa: E731
    on_card, processor = WholeEngine(locate, choosing(kept, monkeypatch), room=128), WholeEngine(locate, Processor((2, 2), laid=None), room=128)
    try:
        front, last = ChunkRef("chooses", Part(0, 2, reads_tokens=True, gives_scores=False)), ChunkRef("chooses", Part(2, None, reads_tokens=False, gives_scores=True))
        processor.load(front)
        processor.load(last)
        on_card.load(last)
        hidden = processor.run(front, "a", tokens=text).hidden
        cut = lambda start, stop: Array((1, stop - start, hidden.shape[2]), "int32", hidden.data[start * hidden.shape[2] * 4:stop * hidden.shape[2] * 4])  # noqa: E731
        stops, largest, came_back, began_again, lengths = 0, 0, set(), {}, np.random.default_rng(7)
        for engine, other, whose in ((on_card, processor, "the card's"), (processor, on_card, "the processor's")):
            for job in (f"{whose} first", f"{whose} second"):
                read = 0
                while read < len(text):
                    more = min(int(lengths.integers(1, 8)), len(text) - read)
                    engine.run(last, job, hidden=cut(read, read + more), last=more, with_scores=True)  # (asked about every position: any of them can be given up)
                    read += more
                    if engine is on_card and not began_again.get(job) and read > 8:  # (a card's core gives back all a job has read, or none: all, once)
                        engine.run(last, job, hidden=cut(0, 3), rewind=read, last=3, with_scores=True)
                        read, began_again[job] = 3, True
                    elif engine is processor and more > 1 and lengths.integers(0, 4):  # most times, some of the pass's last positions are given up (all but its first can be),
                        back = int(lengths.integers(1, more))  # and fewer read again, or as many: it stops short of where it was, or there
                        again = int(lengths.integers(1, back + 1))
                        engine.run(last, job, hidden=cut(read - back, read - back + again), rewind=back, last=again, with_scores=True)
                        read += again - back
                        if again < back:
                            came_back.add(read % group)
                    state = engine.export_state(last, job)
                    sums = np.frombuffer(state.chosen[3].filling.data, "int64")
                    assert state.chosen[3].keys.shape[0] == read // group
                    assert int(np.abs(sums).max()) <= (read % group or group) * 32767, (job, read)
                    other.import_state(last, "taken", state)
                    taken = other.export_state(last, "taken")
                    assert taken.tokens_read == read and taken.chosen == state.chosen and taken.layers == state.layers, (job, read)
                    stops, largest = stops + 1, max(largest, int(np.abs(sums).max()))
        assert stops >= 40 and largest > 3 * 32767  # (and the sums seen came near the most four keys can be: the limit is one they reach)
        assert came_back >= {0, 1, 2, 3} and len(began_again) == 2  # (it came back to the end of a group, and to every place within one)
    finally:
        on_card.close()
        processor.close()


def test_a_cards_core_without_its_own_kernels_does_not_choose_where_that_is_switched_off(exported_choosing, monkeypatch):  # noqa: F811
    """Where the card's own kernels are not there and the library's operations for choosing are switched off, a
    text ends where choosing would begin, as it did before they had run on a real card."""
    budget, group = (int(n) for n in exported_choosing["chosen"][:2])
    assert card.Card.choosing_without_kernels is True  # (since it ran on a real card)
    monkeypatch.setattr(card.Card, "choosing_without_kernels", False)
    monkeypatch.setattr(card.Card, "matrix_without_kernels", True)  # (whatever else the model has: this is of choosing alone)
    model = card.Card("cpu", kept=None).open(exported_choosing)
    assert model.chooses is None and model.positions == budget + group - 1 == 19 and not model.job(64).chosen
    monkeypatch.setattr(card.Card, "choosing_without_kernels", True)
    model = card.Card("cpu", kept=None).open(exported_choosing)
    assert model.chooses == (budget, group, 4, 32) and model.positions == 2048 and len(model.job(64).chosen) == 2
    # what scoring the groups holds is in what the core says a pass takes: of one job's positions, and of several jobs'
    for name, positions, jobs in ((model._of_one(0, model.layers, True, 512, 64, 512), 64, 0), (model._of_several(512, 16, 512), 16, 16)):
        model.chooses_alone = False
        with_kernels = model._said(name)
        model.chooses_alone = True
        assert model._said(name) - with_kernels == (card.CHOOSING_BY_LIBRARY * positions * 4 + card.KEYS_BY_LIBRARY * max(jobs, 1) * 32) * (512 // group) > 0
    # (of a position alone, nearly all of it is the groups' keys, however few its queries)
    assert card.KEYS_BY_LIBRARY * 32 > card.CHOOSING_BY_LIBRARY * 4


@pytest.mark.parametrize("kept", ["passes kept", "no kernels, passes kept", "no kernels, step by step", "no kernels, a stretch at a time"])
def test_a_cards_core_chooses_for_jobs_that_share_passes(tmp_path, kept, monkeypatch):
    """The model of several streams without its table, its attention looking at 16 chosen positions, whole on a
    card's core (its own kernels, on a card where there is one; and without them): jobs of different lengths written a token at a
    time in passes they share, each past what is always looked at, write what each writes alone and what the
    reference chooses."""
    from test_integer_forward import with_several_streams_and_no_table

    (tmp_path / "model").mkdir()
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(with_several_streams_and_no_table(tmp_path / "model", indexer_budget=16)),
                                            [its_tokens(40, seed) for seed in range(10, 16)], run=16)[0]
    assert "choose.f" in arrays and "table" not in arrays and arrays["chosen"].tolist()[:2] == [16, 4]
    np.savez(tmp_path / "chooses.npz", **arrays)
    reference = integer_spec.Reference(arrays)
    engine, ref = WholeEngine(lambda weights: tmp_path / "chooses.npz", choosing(kept, monkeypatch), room=96, guesses=None), ChunkRef("chooses")
    try:
        engine.load(ref)
        assert engine.positions(ref) == 2048
        prompts = [its_tokens(length, seed) for seed, length in ((31, 30), (32, 17), (33, 22))]
        alone = [list(engine.generate(ref, f"alone {at}", prompt, 14)) for at, prompt in enumerate(prompts)]
        for prompt, wrote in zip(prompts, alone):
            text = [*prompt, *wrote]
            with torch.no_grad():
                best = reference.forward(text[:-1], at=list(range(len(prompt) - 1, len(text) - 1))).argmax(-1).tolist()
            assert wrote == best
        together = [[engine.run(ref, f"together {at}", tokens=prompt).tokens[0]] for at, prompt in enumerate(prompts)]
        for _ in range(13):
            answers = engine._write_together(ref, {f"together {at}": (wrote[-1], Sampling()) for at, wrote in enumerate(together)})
            for at, wrote in enumerate(together):
                assert not isinstance(answers[f"together {at}"], Exception), answers[f"together {at}"]
                wrote.append(answers[f"together {at}"])
        assert together == alone
    finally:
        engine.close()


def test_the_cards_kernels_for_choosing_keep_each_groups_key_and_score_the_groups_as_the_reference_does(own_on_a_processor, exported_choosing):  # noqa: F811
    """``card_own``'s ``group_keys``, its own text run a block of threads at a time, where the jobs' memory lies
    apart; and its ``groups_scored``."""
    own = own_on_a_processor
    choosing_keeps_each_groups_key_and_scores_the_groups_as_the_reference_does(
        exported_choosing,
        lambda small, sums, keys, begins, reads, began, group, gain, cos, sin, turned, by: own.group_keys(
            small, torch.tensor([each.data_ptr() for each in sums]), torch.tensor([kept.data_ptr() for kept in keys]), begins, torch.tensor(reads), torch.tensor(began),
            gain, cos, sin, group, turned, by),
        lambda q, kept, whose, full, groups, by, bits: own.groups_scored(q, torch.tensor([kept[job].data_ptr() for job in whose]), full, groups, by, bits))


def test_the_librarys_operations_keep_each_groups_key_and_score_the_groups_as_the_reference_does(exported_choosing):  # noqa: F811
    """``card_chosen``'s two steps, of the jobs' memories side by side: the same cases as the kernels'. (The key a
    whole group's sum is made into is handed to it; here that is the reference's own.)"""
    from fjotur.engines.whole import card_chosen

    arrays = exported_choosing
    reference = integer_spec.Reference(arrays)
    wide = int(arrays["chosen"][3])

    def group_keys(small, sums, keys, begins, reads, began, group, gain, cos, sin, turned, by):
        def key_of(summed, firsts):
            one = integer_spec.shift(reference.bare(summed, integer_spec.UNIT, lifted=True, wide=True) * gain, by).clamp(-integer_spec.TOP, integer_spec.TOP)
            return reference.turn(one, len(summed), firsts.clamp(max=len(cos) - 1))

        # each job's keys from the group it stands in on, as many as a pass's positions can lie in; a job whose
        # memory ends before that has fewer, filled out here so that the jobs' lie side by side
        lie_in = card_chosen.slots(max(reads), group)
        mine = [kept[start // group:start // group + lie_in] for kept, start in zip(keys, began)]
        assert sorted({len(each) for each in mine}) == [lie_in - 1, lie_in]
        side_by_side = torch.stack([torch.cat([each, torch.full((lie_in - len(each), wide), -7, dtype=each.dtype)]) for each in mine])
        now, kept = card_chosen.group_keys(torch, small, torch.stack([each[:wide] for each in sums]), side_by_side, begins, torch.tensor(reads), torch.tensor(began), group, key_of)
        last = len(sums) - 1  # (and that job alone, with what it has: the same)
        alone = card_chosen.group_keys(torch, small, sums[last][None, :wide], mine[last][None], begins[last:], torch.tensor(reads[last:]), torch.tensor(began[last:]), group, key_of)
        assert len(mine[last]) < lie_in and torch.equal(alone[0][0], now[last]) and torch.equal(alone[1][0], kept[last][:len(mine[last])])
        for each, own, summed, made in zip(sums, mine, now, kept):
            assert bool((made[len(own):] == -7).all())
            each[:wide] = summed
            own.copy_(made[:len(own)])

    choosing_keeps_each_groups_key_and_scores_the_groups_as_the_reference_does(
        arrays, group_keys, lambda q, kept, whose, full, groups, by, bits: card_chosen.groups_scored(
            torch, q, torch.stack([kept[job] for job in whose]), full, by, bits, integer_spec.STREAM, integer_spec.shift,
            lambda q, keys: (q[:, :, None, :].long() * keys[:, None, :, :].long()).sum(-1)))  # (in whole numbers; a card's core says how it sums them exactly)


def choosing_keeps_each_groups_key_and_scores_the_groups_as_the_reference_does(arrays, group_keys, groups_scored):
    """Jobs whose positions begin in the middle of a group, at its start and not at all: every group made whole
    gets the key the reference makes of the same small keys (their sum brought to length one, with gains, turned
    as the group's first position is), the sum of the group not yet whole is left for the next pass, and nothing
    else is written. And the whole number each position orders its job's groups by, for positions with no group
    whole, some, and all."""
    reference = integer_spec.Reference(arrays)
    budget, group, queries, wide = (int(n) for n in arrays["chosen"])
    turned, made = int(arrays["head"][1]), torch.Generator().manual_seed(21)
    gain, gain_f = torch.from_numpy(arrays["3.choose.k.gain"]).long(), int(arrays["3.choose.k.gain.f"][0])
    by = integer_spec.UNIT + gain_f - int(arrays["choose_k.f"][3])
    cos, sin = (torch.from_numpy(arrays[name]).long() for name in ("cos", "sin"))

    def keys_of(small, first_group):
        """The reference's key of each whole group of these small keys (groups x group x wide), the first of them the group numbered ``first_group``."""
        f = {"choose_k": int(arrays["choose_k.f"][3])}
        sums = small.sum(1)
        unit = reference.bare(sums, integer_spec.UNIT, lifted=True, wide=True)
        one = integer_spec.shift(unit * gain, integer_spec.UNIT + gain_f - f["choose_k"]).clamp(-integer_spec.TOP, integer_spec.TOP)
        return reference.turn(one, len(sums), (first_group + torch.arange(len(sums))) * group)

    texts = [torch.randint(-integer_spec.TOP, integer_spec.TOP + 1, (count, wide), generator=made) for count in (17, 7, 9, 20)]
    texts[0][8:12] = integer_spec.TOP  # (a group at its limits)
    texts[1][:4] = torch.randint(-3, 4, (4, wide), generator=made)  # (and one of numbers next to nothing)
    # How many tokens each job had read: the first two positions of a group, none, one (that job has no position in
    # the pass), and three groups whole. They read to a group's first position, to one short of its last, and to the
    # last position the job has memory for.
    assert group == 4
    began = (6, 0, 9, 12)
    reads = (11, 7, 0, 8)
    sums = [torch.full((wide + 2,), -5, dtype=torch.int64) for _ in texts]
    keys = [torch.full((6, wide), -5, dtype=torch.int16) for _ in texts]
    for own, text, start in zip(sums, texts, began):  # what the pass before left: the sum of the group it stands in, or of the one it made whole last
        own[:wide] = text[start - start % group:start].sum(0) if start % group else text[max(start - group, 0):start].sum(0)
    want_sums, want_keys = [own.clone() for own in sums], [kept.clone() for kept in keys]
    for job, (text, start, count) in enumerate(zip(texts, began, reads)):
        end = start + count
        for g in range(start // group, end // group):
            if count and (g + 1) * group > start:
                want_keys[job][g] = keys_of(text[g * group:(g + 1) * group][None], g)[0].to(torch.int16)
        if count:
            want_sums[job][:wide] = text[end - end % group:end].sum(0) if end % group else text[end - group:end].sum(0)
    small = torch.cat([text[start:start + count] for text, start, count in zip(texts, began, reads)] + [torch.full((3, wide), 9999)])  # (and positions that only fill the pass out)
    begins = torch.tensor([0, reads[0], reads[0] + reads[1], reads[0] + reads[1]])
    group_keys(small, sums, keys, begins, reads, began, group, gain, cos, sin, turned, by)
    assert all(torch.equal(got, want) for got, want in zip(keys, want_keys)) and all(torch.equal(got, want) for got, want in zip(sums, want_sums))
    assert [int((kept != -5).any(1).sum()) for kept in want_keys] == [3, 1, 0, 2] and bool(sums[3][:wide].any())
    # the groups scored
    groups, by_choose, bits = 7, 9, 18
    q = torch.randint(-integer_spec.TOP, integer_spec.TOP + 1, (6, queries, wide), generator=made)
    kept = [torch.randint(-integer_spec.TOP, integer_spec.TOP + 1, (groups, wide), generator=made, dtype=torch.int16) for _ in range(2)]
    kept[0][2] = kept[0][4]  # (two groups alike: scored alike, the earlier first)
    q[3] = 0  # (a position whose every group scores nothing)
    q[5], kept[1][1] = integer_spec.TOP, integer_spec.TOP  # (and one whose queries each score a group as high as a score goes)
    whose, full = [0, 1, 0, 1, 0, 1], torch.tensor([0, 1, 5, 7, 7, 3])
    order = groups_scored(q, kept, whose, full, groups, by_choose, bits)
    for p, job in enumerate(whose):
        each = integer_spec.shift(q[p] @ kept[job].long().T, by_choose).clamp(-integer_spec.STREAM, integer_spec.STREAM).clamp(min=0).sum(0)
        want = torch.where(torch.arange(groups) < full[p], each * 2**bits + (2**bits - 1 - torch.arange(groups)), torch.full((groups,), -1))
        assert torch.equal(order[p], want), p
    assert order[2, 2] > order[2, 4] and (order[2, 2] >> bits) == (order[2, 4] >> bits) and order[3].tolist() == [2**bits - 1 - g for g in range(groups)]
    assert int(order[5, 1] >> bits) == queries * integer_spec.STREAM


@pytest.mark.parametrize("piece", [1, 3, 7, 16])
def test_layers_that_keep_a_matrix_read_in_pieces_of_any_size_stand_where_one_pass_leaves_them(two_kinds, piece):
    """What a prompt is read in pieces of is the front's to choose as it goes (smaller while others are writing):
    whatever the size, each layer stands to the byte where one pass over the whole prompt leaves it, and the next
    token's scores are the same."""
    engine = WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128)
    try:
        ref = ChunkRef("two_kinds")
        engine.load(ref)
        text = [(7 * n + 3) % 50 + 1 for n in range(40)]
        whole = engine.run(ref, "whole", tokens=text, with_scores=True)
        for at in range(0, len(text), piece):
            out = engine.run(ref, "pieces", tokens=text[at:at + piece], with_scores=True)
        assert out.tokens == whole.tokens and np.array_equal(scores(out), scores(whole))
        assert engine.export_state(ref, "pieces") == engine.export_state(ref, "whole")
    finally:
        engine.close()


def test_tokens_counts_and_where_a_state_says_its_job_stands_are_held_to_be_numbers_of_tokens(two_kinds, within_memory):
    """What another machine hands a device: asked of whatever layers the chunk has, also where every one keeps a
    state as it stands and none holds a count against what it remembers."""
    engine = WholeEngine(locate_in(two_kinds), Processor((2, 3), laid=None), room=128)
    try:
        whole, stands = ChunkRef("two_kinds"), ChunkRef("two_kinds", Part(0, 3, reads_tokens=True, gives_scores=False))
        for ref in (whole, stands):
            engine.load(ref)
        has = engine.scored_tokens(whole)
        for ref in (whole, stands):
            engine.run(ref, "asked", tokens=SHORT)
            for token in (has, has + 1, 10**9, 2**40, -1, -has - 1, True, 1.0, "3", None):
                with pytest.raises(EngineError, match="not a token of this model"):
                    engine.run(ref, "asked", tokens=[SHORT[0], token])
            for count in (-1, -len(SHORT), -(2**40), True, 1.0, "1", None):
                with pytest.raises(EngineError, match="that is not a number of tokens"):
                    engine.rewind(ref, "asked", count)
                with pytest.raises(EngineError, match="that is not a number of tokens"):
                    engine.run(ref, "asked", tokens=[SHORT[0]], rewind=count)
            assert engine.tokens_read(ref, "asked") == len(SHORT)
            state = engine.export_state(ref, "asked")
            for read in (-1, -len(SHORT), -(2**40), True, 1.0, None):
                with pytest.raises(EngineError, match="that is not a number of tokens"):
                    engine.import_state(ref, "wrong", replace(state, tokens_read=read))
                with pytest.raises(EngineError):
                    engine.export_state(ref, "wrong")  # (none of it was taken)
            with pytest.raises(EngineError):
                engine.import_state(ref, "wrong", replace(state, tokens_read=129))  # (more than a job here has room for)
            engine.import_state(ref, "came", state)
            assert engine.export_state(ref, "came") == state
    finally:
        engine.close()


def test_where_every_layer_looks_back_too_a_count_below_none_is_not_taken_back_nor_taken_with_a_state(held, within_memory):
    engine, name, _ = held
    ref = ChunkRef(name)
    engine.load(ref)
    for job in ("counted", "never counted"):
        engine.run(ref, job, tokens=SHORT)
    for count in (-1, -len(SHORT), -(2**40), True, 1.0, "1", None):
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            engine.rewind(ref, "counted", count)
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            engine.run(ref, "counted", tokens=[SHORT[0]], rewind=count)
    for token in (True, 1.0, "3", None, -1, 2**40):
        with pytest.raises(EngineError, match="not a token of this model"):
            engine.run(ref, "counted", tokens=[SHORT[0], token])
    for last in (0, len(SHORT) + 1, -1, True, False, 1.5, "1", None, 2**40):  # (every core alike: one took true for 1)
        with pytest.raises(EngineError, match="asked for the last"):
            engine.run(ref, "counted", tokens=SHORT, rewind=len(SHORT), last=last, with_scores=True)
    state = engine.export_state(ref, "counted")
    for read in (-1, -len(SHORT), True, 1.0, None):
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            engine.import_state(ref, "wrong", replace(state, tokens_read=read))
    # What a state says was written, for a penalty to count by: the model's tokens, none past what the job has read.
    has = engine._chunk(ref).source.whole.vocab
    for token in (has, has + 1, 2**40, -1, True, 1.0, "3", None):
        with pytest.raises(EngineError, match="not a token of this model"):
            engine.import_state(ref, "counted", replace(state, written=(2, (SHORT[2], token))))
    room = engine._chunk(ref).jobs["counted"].room
    for read in (room + 1, 2**40):  # (more than there is room for: said before the job of that name is let go)
        with pytest.raises(EngineError, match=f"there is room for {room}"):
            engine.import_state(ref, "counted", replace(state, tokens_read=read))
    for begins, tokens in ((len(SHORT), SHORT[:1]), (len(SHORT) - 1, SHORT[:2]), (2**40, SHORT[:1]), (0, [*SHORT, SHORT[0]]), (-1, SHORT[:1]), (True, SHORT[:1]),
                           (1.0, SHORT[:1]), ("1", SHORT[:1]), (None, SHORT[:1]), (room + 1, ()), (2**40, ()), (-1, ())):
        with pytest.raises(EngineError, match="tokens written from position"):
            engine.import_state(ref, "counted", replace(state, written=(begins, tuple(tokens))))
    for written in ((2, tuple(SHORT[2:])), (0, tuple(SHORT)), (len(SHORT), ()), (len(SHORT) + 5, ()), (room, ())):  # (the last two: a job taken back to before its answer began)
        engine.import_state(ref, "taken", replace(state, written=written))
        assert engine.export_state(ref, "taken").written == written
    engine.drop(ref, "taken")
    assert engine.tokens_read(ref, "counted") == len(SHORT) and engine.export_state(ref, "counted") == engine.export_state(ref, "never counted")
    # And a second time, where it is handed out: a job whose count stands past its room, however it came to (here
    # by the core's own way of remembering again what was just taken back, which nothing from outside reaches),
    # hands out no state. Put back, it is the job it was.
    memory = engine._chunk(ref).jobs["counted"]
    for past in (memory.room + 1 - len(SHORT), 200, 10**6):
        memory.take_back(-past)
        with pytest.raises(EngineError, match="its state is not handed out"):
            engine.export_state(ref, "counted")
        with pytest.raises(EngineError, match="its state is not handed out"):
            engine.fork(ref, "counted", "copied")
        memory.take_back(past)
    assert engine.export_state(ref, "counted") == engine.export_state(ref, "never counted")
    for job in ("counted", "never counted"):
        engine.drop(ref, job)
