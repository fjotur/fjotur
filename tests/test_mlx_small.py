"""The MLX engine on small models made here, of made-up weights: what it does with a family whose text model
sits inside what the library loads, with layers that keep a state as it stands (Qwen3.5's linear attention), and
with tokens chosen among allowed ones.

Skipped unless MLX is installed; nothing is downloaded. What every engine must do is in
``test_engine_contract.py``, on a real model.
"""

import json

import pytest

pytest.importorskip("mlx_lm")

from dataclasses import replace  # noqa: E402

import numpy as np  # noqa: E402

from fjotur.contract import Allowed, Array, ChunkRef, LayerState, MatrixState, Part, Sampling  # noqa: E402
from fjotur.engine import CannotTakeBack, EngineError  # noqa: E402
from fjotur.engines.mlx import MlxEngine  # noqa: E402

TOKENS = 320
SAME = (7, 11)  # two tokens made to score the same everywhere
PROMPT = [5, 17, 200, 3, 3, 96, 41, 250, 8, 130, 64, 77]
QWEN35 = dict(
    model_type="qwen3_5", tie_word_embeddings=True,
    text_config=dict(
        model_type="qwen3_5_text", hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, vocab_size=TOKENS, linear_num_value_heads=4, linear_num_key_heads=2,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4, tie_word_embeddings=True,
        full_attention_interval=4, max_position_embeddings=512))
QWEN2 = dict(
    model_type="qwen2", hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
    num_key_value_heads=2, vocab_size=TOKENS, rms_norm_eps=1e-6, tie_word_embeddings=False, max_position_embeddings=512)


def made(folder, config, family) -> str:
    """A model of this family with made-up weights, as files the library loads. The two tokens of ``SAME`` are
    given the same row of whatever turns the stream into scores, so they score the same at every position."""
    import importlib

    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    from tokenizers import Tokenizer, models

    kind = importlib.import_module(f"mlx_lm.models.{family}")
    model = kind.Model(kind.ModelArgs.from_dict(config))
    mx.random.seed(3)
    weights = {}
    for name, w in tree_flatten(model.parameters()):
        weights[name] = mx.random.normal(w.shape) * (0.5 if w.ndim > 1 else 0.1) + (1.0 if "norm" in name and w.ndim == 1 else 0.0)
    text = getattr(model, "language_model", model)
    tied = getattr(text.args, "tie_word_embeddings", not hasattr(text, "lm_head"))
    scoring = next(name for name in weights if name.endswith("embed_tokens.weight" if tied else "lm_head.weight"))
    rows = np.array(weights[scoring])
    rows[SAME[1]] = rows[SAME[0]]
    weights[scoring] = mx.array(rows)
    model.update(tree_unflatten(list(weights.items())))
    folder.mkdir()
    model.save_weights(str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps(config))
    Tokenizer(models.WordLevel({f"t{n}": n for n in range(TOKENS)}, unk_token="t0")).save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "t0"}))
    return str(folder)


@pytest.fixture(scope="module")
def stands(tmp_path_factory):
    """A small Qwen3.5 (three layers that keep a state as it stands to each that looks back), whole and cut in two."""
    whole = ChunkRef(made(tmp_path_factory.mktemp("models") / "qwen35", QWEN35, "qwen3_5"))
    front = replace(whole, part=Part(0, 3, reads_tokens=True, gives_scores=False))
    back = replace(whole, part=Part(3, None, reads_tokens=False, gives_scores=True))
    engine = MlxEngine()
    for ref in (whole, front, back):
        engine.load(ref)
    yield engine, whole, front, back
    engine.close()


@pytest.fixture(scope="module")
def looks_back(tmp_path_factory):
    """A small Qwen2: every layer looks back, and the output layer is its own."""
    whole = ChunkRef(made(tmp_path_factory.mktemp("models") / "qwen2", QWEN2, "qwen2"))
    engine = MlxEngine()
    engine.load(whole)
    yield engine, whole
    engine.close()


SMALL = {**QWEN2, "head_dim": 16, "rope_theta": 10000.0}
GRANITE = {"model_type": "granite", "logits_scaling": 1.0, "attention_multiplier": 1.0, "embedding_multiplier": 1.0, "residual_multiplier": 1.0,
           "attention_bias": False, "mlp_bias": False}
MORE = {
    "a window": ({"model_type": "gemma3_text", "sliding_window": 8}, "RotatingKVCache"),
    "a token's numbers made larger": ({**GRANITE, "embedding_multiplier": 3.0}, "it does more with"),
    "the scores made smaller": ({**GRANITE, "logits_scaling": 8.0}, "it does more with"),
}


@pytest.mark.parametrize("what", MORE)
def test_a_family_that_does_more_than_its_layers_is_refused_and_not_computed_wrongly(what, tmp_path):
    more, why = MORE[what]
    engine = MlxEngine()
    try:
        with pytest.raises(EngineError, match=why):
            engine.load(ChunkRef(made(tmp_path / "model", {**SMALL, **more}, more["model_type"])))
    finally:
        engine.close()


def test_the_same_family_doing_no_more_is_computed_as_the_library_does(tmp_path):
    whole, engine = ChunkRef(made(tmp_path / "model", {**SMALL, **GRANITE}, "granite")), MlxEngine()
    try:
        engine.load(whole)
        assert np.array_equal(scores(engine.run(whole, "a", tokens=PROMPT, last=len(PROMPT), with_scores=True)), library(whole, [PROMPT]))
    finally:
        engine.close()


def scores(out) -> np.ndarray:
    return np.frombuffer(out.scores.data, dtype=np.float32).reshape(out.scores.shape)


def library(ref, pieces) -> np.ndarray:
    """The scores the library's own model gives, fed these pieces one after another."""
    import mlx.core as mx
    from mlx_lm import load

    model, _ = load(ref.weights)
    text = getattr(model, "language_model", model)
    cache = text.make_cache() if hasattr(text, "make_cache") else None
    if cache is None:
        from mlx_lm.models.cache import make_prompt_cache

        cache = make_prompt_cache(model)
    return np.concatenate([np.array(model(mx.array([piece]), cache=cache)[0].astype(mx.float32)) for piece in pieces])


def a_set(*tokens) -> Array:
    bits = np.zeros(-(-TOKENS // 8), dtype=np.uint8)
    for token in tokens:
        bits[token // 8] |= 1 << (token % 8)
    return Array(bits.shape, "uint8", bits.tobytes())


# -- a family whose text model sits inside what the library loads, with layers that keep a state as it stands


def test_the_scores_are_the_library_s_own_however_the_text_is_fed(stands):
    engine, whole, _, _ = stands
    for pieces in ([PROMPT], [PROMPT[:5], PROMPT[5:9], *([t] for t in PROMPT[9:])]):
        ours = []
        for piece in pieces:
            ours.append(scores(engine.run(whole, "fed", tokens=piece, last=len(piece), with_scores=True)))
        engine.drop(whole, "fed")
        assert np.array_equal(np.concatenate(ours), library(whole, pieces))


def test_cut_between_layers_it_gives_what_the_whole_gives(stands):
    engine, whole, front, back = stands
    alone = engine.run(whole, "a", tokens=PROMPT, last=4, with_scores=True)
    handed = engine.run(front, "a", tokens=PROMPT)
    cut = engine.run(back, "a", hidden=handed.hidden, last=4, with_scores=True)
    assert cut.tokens == alone.tokens and np.array_equal(scores(cut), scores(alone))
    more = [alone.tokens[-1], 9]
    alone = engine.run(whole, "a", tokens=more, last=2, with_scores=True)
    cut = engine.run(back, "a", hidden=engine.run(front, "a", tokens=more).hidden, last=2, with_scores=True)
    assert np.array_equal(scores(cut), scores(alone)) and cut.read == alone.read == len(PROMPT) + 2
    for ref in (whole, front, back):
        engine.drop(ref, "a")


def test_a_job_with_a_state_that_stands_is_taken_back_whole_or_not_at_all(stands):
    engine, whole, front, back = stands
    assert engine.given_back(whole) == engine.goes_back(whole) == engine.given_back(front) == engine.goes_back(back) == 0
    first = engine.run(whole, "b", tokens=PROMPT, last=2, with_scores=True)
    with pytest.raises(CannotTakeBack):
        engine.run(whole, "b", tokens=[1], rewind=3)
    with pytest.raises(CannotTakeBack):
        engine.rewind(whole, "b", 1)
    # Refused, it stands as it stood: what it reads next is what a job that was never asked reads.
    engine.run(whole, "never asked", tokens=PROMPT)
    assert np.array_equal(scores(engine.run(whole, "b", tokens=[9], with_scores=True)), scores(engine.run(whole, "never asked", tokens=[9], with_scores=True)))
    again = engine.run(whole, "b", tokens=PROMPT, rewind=len(PROMPT) + 1, last=2, with_scores=True)  # all of it: read anew
    assert again.read == len(PROMPT) and np.array_equal(scores(again), scores(first))
    engine.rewind(whole, "b", len(PROMPT))
    assert engine.run(whole, "b", tokens=PROMPT[:4]).read == 4
    for job in ("b", "never asked"):
        engine.drop(whole, job)


def test_a_state_that_stands_is_handed_over_and_forked_as_it_stands_and_not_as_it_stood(stands):
    engine, whole, front, _ = stands
    engine.run(whole, "c", tokens=PROMPT)
    state = engine.export_state(whole, "c")
    kinds = [type(state.layers[n]) for n in sorted(state.layers)]
    assert kinds == [MatrixState, MatrixState, MatrixState, LayerState] * 2 and state.tokens_read == len(PROMPT)
    # The state of a layer that stands is the same size however long the text; of one that looks back, it grows.
    engine.run(whole, "c", tokens=[9, 9, 9])
    longer = engine.export_state(whole, "c")
    assert longer.layers[0].nbytes == state.layers[0].nbytes and longer.layers[3].nbytes > state.layers[3].nbytes
    engine.import_state(whole, "came", state)
    engine.fork(whole, "c", "forked")
    there = scores(engine.run(whole, "c", tokens=[4], with_scores=True))
    assert np.array_equal(scores(engine.run(whole, "forked", tokens=[4], with_scores=True)), there)
    engine.run(whole, "came", tokens=[9, 9, 9])  # (fed as the first was: the same passes, the same numbers to the last digit)
    assert np.array_equal(scores(engine.run(whole, "came", tokens=[4], with_scores=True)), there)
    with pytest.raises(CannotTakeBack):
        engine.fork(whole, "c", "as it stood", upto=5)
    with pytest.raises(EngineError, match="nothing remembered"):
        engine.export_state(whole, "as it stood")  # (no job is left behind by the fork that could not be made)
    # What came for a layer must be of that layer's kind, laid out as this engine lays it.
    with pytest.raises(EngineError, match="is not one laid out"):
        engine.import_state(whole, "wrong", replace(state, layers={**state.layers, 0: replace(state.layers[0], layout="heads, values, keys")}))
    with pytest.raises(EngineError, match="is not one laid out"):
        engine.import_state(whole, "wrong", replace(state, layers={**state.layers, 0: state.layers[3]}))
    with pytest.raises(EngineError, match="in every layer that looks back"):
        engine.import_state(whole, "wrong", replace(state, layers={**state.layers, 3: state.layers[0]}))
    engine.rewind(whole, "c", len(PROMPT) + 4)
    with pytest.raises(EngineError, match="has read nothing"):
        engine.export_state(whole, "c")
    for job in ("c", "came", "forked"):
        engine.drop(whole, job)


def test_a_device_times_itself_holding_such_a_model_and_says_how_its_jobs_stand(stands):
    from fjotur.agent import DeviceAgent
    from fjotur.measure import time_layers

    _, whole, _, _ = stands
    lone = MlxEngine()
    try:
        timing = time_layers(DeviceAgent("d", lone, 2**30), whole.weights, 8, layers=4, repeats=2)
        assert not timing.takes_back and timing.given_back == 0 and timing.scored == TOKENS and timing.job_bytes > 0
    finally:
        lone.close()


def test_jobs_that_ask_to_share_passes_write_what_each_writes_alone(stands):
    from concurrent.futures import ThreadPoolExecutor

    engine, whole, _, _ = stands
    prompts = {"e": PROMPT, "f": PROMPT[::-1], "g": PROMPT[3:]}
    alone = {job: list(engine.generate(whole, job + " alone", tokens, 6)) for job, tokens in prompts.items()}
    with ThreadPoolExecutor(3) as pool:
        together = dict(zip(prompts, pool.map(lambda job: list(engine.generate(whole, job, prompts[job], 6, shared=True)), prompts)))
    assert together == alone
    for job in prompts:
        engine.drop(whole, job)
        engine.drop(whole, job + " alone")


def test_computed_in_another_kind_of_number_when_the_chunk_says_so(stands):
    engine, whole, _, _ = stands
    halves = replace(whole, compute_dtype="float16")
    engine.load(halves)
    try:
        assert engine.numerics(whole)[1] == "float32" and engine.numerics(halves)[1] == "float16"
        ours, theirs = (scores(engine.run(ref, "h", tokens=PROMPT, last=3, with_scores=True)) for ref in (halves, whole))
        assert not np.array_equal(ours, theirs) and np.abs(ours - theirs).max() < 0.5  # other arithmetic, the same model
    finally:
        engine.drop(whole, "h")
        engine.unload(halves)
    with pytest.raises(EngineError, match="no kind of floating-point number"):
        engine.load(replace(whole, compute_dtype="int8"))


# -- tokens chosen among allowed ones


@pytest.fixture(params=["stands", "looks_back"])
def chooser(request):
    engine, whole, *_ = request.getfixturevalue(request.param)
    return engine, whole


def test_a_token_is_chosen_among_the_allowed_and_the_output_says_what_it_would_have_been(chooser):
    engine, whole = chooser
    assert engine.chooses_within and engine.scored_tokens(whole) == TOKENS
    free = engine.run(whole, "i", tokens=PROMPT, last=3, with_scores=True)
    rows = scores(free)
    few = [40, 41, 42, 300]
    out = engine.run(whole, "i", tokens=PROMPT, rewind=len(PROMPT), last=3, with_scores=True,
                     allowed=Allowed((a_set(*few), a_set(free.tokens[1])), (0, 1, None)))
    assert np.array_equal(scores(out), rows)  # the scores handed back are the model's: the sets change the choice alone
    assert out.tokens[0] == few[int(np.argmax(rows[0, few]))] and out.tokens[1:] == free.tokens[1:]
    best, of_best, of_chosen = out.unmasked[0]
    assert best == free.tokens[0] and of_best == round(float(rows[0, best]) * 4096) and of_chosen == round(float(rows[0, out.tokens[0]]) * 4096)
    assert out.unmasked[1] == (free.tokens[1], of := round(float(rows[1, free.tokens[1]]) * 4096), of) and out.unmasked[2] is None
    assert engine.run(whole, "i", tokens=[1]).unmasked is None  # (no sets given: nothing said of them)
    engine.drop(whole, "i")


def test_of_allowed_tokens_that_score_the_same_the_first_is_chosen(chooser):
    engine, whole = chooser
    rows = scores(engine.run(whole, "j", tokens=PROMPT, last=2, with_scores=True))
    assert np.array_equal(rows[:, SAME[0]], rows[:, SAME[1]])
    worse = [int(t) for t in np.flatnonzero((rows < rows[:, [SAME[0]]]).all(axis=0))[:3]]  # tokens that score below both, at both positions
    assert len(worse) == 3
    for sets in ((a_set(*SAME),), (a_set(*SAME, *worse),)):
        out = engine.run(whole, "j", tokens=PROMPT, rewind=len(PROMPT), last=2, allowed=Allowed(sets, (0, 0)))
        assert out.tokens == (SAME[0], SAME[0])
    engine.drop(whole, "j")


def test_drawn_by_chance_a_token_is_still_one_of_the_allowed_and_the_same_for_the_same_seed(chooser):
    engine, whole = chooser
    few, heat = [12, 90, 91, 310], Sampling(temperature=5.0, seed=4)
    engine.run(whole, "k", tokens=PROMPT)
    drawn = []
    for seed in range(12):
        out = engine.run(whole, "k", tokens=PROMPT, rewind=len(PROMPT), sampling=replace(heat, seed=seed), allowed=Allowed((a_set(*few),), (0,)))
        drawn.append(out.tokens[0])
    assert set(drawn) <= set(few) and len(set(drawn)) > 1
    again = engine.run(whole, "k", tokens=PROMPT, rewind=len(PROMPT), sampling=replace(heat, seed=3), allowed=Allowed((a_set(*few),), (0,)))
    assert again.tokens[0] == drawn[3]
    engine.drop(whole, "k")


def test_sets_that_do_not_fit_are_refused_before_the_job_is_touched(chooser, stands):
    engine, whole = chooser
    before = engine.run(whole, "l", tokens=PROMPT, with_scores=True)
    short = Array((8,), "uint8", bytes(8))
    past = np.zeros(-(-TOKENS // 8) + 1, dtype=np.uint8)
    for wrong, said in (
        (Allowed((a_set(1),), (0, 0)), "positions"),
        (Allowed((short,), (0,)), "bytes"),
        (Allowed((a_set(),), (0,)), "allows none"),
        (Allowed((Array(past.shape, "uint8", past.tobytes()),), (0,)), "bytes"),
        (Allowed((Array((TOKENS // 8,), "int8", bytes(TOKENS // 8)),), (0,)), "uint8"),
    ):
        with pytest.raises(EngineError, match=said):
            engine.run(whole, "l", tokens=PROMPT, rewind=len(PROMPT), allowed=wrong)
    after = engine.run(whole, "l", tokens=[9], with_scores=True)
    assert after.read == len(PROMPT) + 1  # (nothing of it was taken back by the passes that were refused)
    fresh = engine.run(whole, "m", tokens=PROMPT + [9], with_scores=True)
    assert np.abs(scores(after) - scores(fresh)).max() < 1e-3 and before.read == len(PROMPT)
    front = stands[2]
    with pytest.raises(EngineError, match="gives scores"):
        stands[0].run(front, "l", tokens=PROMPT, allowed=Allowed((a_set(1),), (0,)))
    for job in ("l", "m"):
        engine.drop(whole, job)
    stands[0].drop(front, "l")


@pytest.mark.parametrize("kind", ["bfloat16", "float32"])
def test_the_best_of_a_row_as_wide_as_a_real_model_s_is_the_first_of_equals(kind):
    """What the choice rests on, with no model: of the highest scores of a row of some 250,000, the one with the
    lowest number, alone and several rows at once, and again once a set has left the first of them out. Scores
    kept in 16 bits stand on a coarse grid near the top, so equal best scores are everyday there."""
    import mlx.core as mx

    wide, kind = 248320, getattr(mx, kind)
    random = np.random.default_rng(5)
    for places in ((7, 5000, 200000), (200000, 248319), (131072, 131073), (0, 248319), (4095, 4096)):
        row = np.clip(random.normal(0, 3, wide), None, 16).astype(np.float32)
        row[list(places)] = 17.125
        other = np.clip(random.normal(0, 3, wide), None, 5).astype(np.float32)
        other[[9, 100000]] = 6.0
        rows = mx.stack([mx.array(other), mx.array(row), mx.array(row)]).astype(kind)
        assert int(mx.argmax(rows[1], axis=-1)) == places[0] and mx.argmax(rows, axis=-1).tolist() == [9, places[0], places[0]]
        left = np.ones(wide, dtype=bool)
        left[places[0]] = False
        among = mx.where(mx.array(left), rows, mx.array(-float("inf"), dtype=kind))
        assert int(mx.argmax(among[1], axis=-1)) == places[1] and mx.argmax(among, axis=-1).tolist() == [9, places[1], places[1]]



def test_the_memory_mlx_keeps_to_hand_out_again_stays_within_what_the_engine_is_given(tmp_path):
    """Conversations of different lengths, one after another, each forgotten when it ends: what MLX keeps of the
    memory they used is none where the engine is given none to keep, and some where it is left as it is; and the
    process has its own limit back when the engine is closed."""
    import mlx.core as mx

    ref = ChunkRef(made(tmp_path / "qwen2", QWEN2, "qwen2"))
    before = mx.set_cache_limit(123 << 20)
    try:
        kept = {}
        for given in (None, 0):
            engine = MlxEngine(cache_bytes=given)
            engine.load(ref)
            for at in range(3):
                assert len(list(engine.generate(ref, f"job{at}", PROMPT * (at + 1), 24))) == 24
                engine.drop(ref, f"job{at}")
            kept[given] = engine._on_worker(mx.get_cache_memory)
            engine.unload(ref)
            engine.close()
            assert mx.set_cache_limit(123 << 20) == 123 << 20, given  # (as it was before the engine)
        assert kept[0] == 0 < kept[None]
        assert MlxEngine.__init__.__defaults__[-1] == 1 << 30
    finally:
        mx.set_cache_limit(before)


def test_a_closed_engine_leaves_nothing_that_changes_the_stream_of_a_later_thread(tmp_path):
    """Each of the engine's threads computes on a stream of its own. What a closed engine's threads leave behind is
    freed whenever the collector comes to it, on whatever thread that is; and the system gives a thread that has
    ended its id to a later one. A later thread with that id on which a closed engine is freed keeps its stream
    and goes on computing. (It did not: MLX took it for the thread whose stream it was putting back, and every
    engine made after another in one process could find a thread of its own computing on a stream it has not.)"""
    import gc
    import threading

    import mlx.core as mx

    ref = ChunkRef(made(tmp_path / "qwen2", QWEN2, "qwen2"))
    device, same = mx.default_device(), []

    def frees(held, seen, mine, chosen, started):
        seen[mine] = threading.get_ident()
        started.release()
        chosen.wait()
        if chosen.which != mine:
            return
        seen["stream"] = mx.default_stream(device)
        held.clear()
        gc.collect()
        seen["then"] = mx.default_stream(device)
        try:
            seen["computed"] = (mx.ones((4, 4)) @ mx.ones((4, 4))).sum().item()
        except RuntimeError as error:
            seen["computed"] = str(error)

    gc.collect()
    gc.disable()  # (so that the engine is freed where this test frees it)
    try:
        for _ in range(10):  # (a later thread is mostly given the id of one that ended just before: until one has)
            engine, seen = MlxEngine(), {}
            engine.load(ref)
            engine.run(ref, "one", tokens=PROMPT, last=1, with_scores=True)
            lane = engine._lane("").submit(threading.get_ident).result()
            engine.close()
            held = [engine]
            del engine
            chosen, started = threading.Event(), threading.Semaphore(0)
            chosen.which = None
            threads = [threading.Thread(target=frees, args=(held, seen, mine, chosen, started)) for mine in range(8)]
            for thread in threads:  # (all alive at once: each has another id)
                thread.start()
            for _ in threads:
                started.acquire()
            chosen.which = next((mine for mine in range(8) if seen[mine] == lane), None)
            chosen.set()
            for thread in threads:
                thread.join()
            held.clear()
            if chosen.which is not None:
                same.append(seen)
                assert seen["then"] == seen["stream"] and seen["computed"] == 64.0, seen
    finally:
        gc.enable()
    if not same:
        pytest.skip("no later thread was given the id of the closed engine's thread")


# -- what the engine is handed by whoever asks: tokens, how many to take back, a job's state ----------------------

NOT_TOKENS = (TOKENS, TOKENS + 1, 10**6, 2**31, 2**40, -1, -TOKENS, -TOKENS - 1, True, 1.0, "3", None)


@pytest.mark.parametrize("which", ["stands", "looks_back"])
def test_a_token_the_model_has_not_is_refused_before_anything_of_the_job_is_touched(which, request):
    engine, whole, *_ = request.getfixturevalue(which)
    for job in ("asked", "never asked"):
        engine.run(whole, job, tokens=PROMPT)
    for token in NOT_TOKENS:
        with pytest.raises(EngineError, match="not a token of this model"):
            engine.run(whole, "asked", tokens=[9, token])
        with pytest.raises(EngineError, match="not a token of this model"):
            engine.run(whole, "asked", tokens=[token], rewind=len(PROMPT))  # (nothing is taken back for a pass that is refused)
        with pytest.raises(EngineError, match="not a token of this model"):
            list(engine.generate(whole, "writes", [3, token], 2))
    # It stands as it stood: what it reads next is what a job that was never asked reads.
    assert engine.tokens_read(whole, "asked") == len(PROMPT)
    assert np.array_equal(scores(engine.run(whole, "asked", tokens=[9], with_scores=True)), scores(engine.run(whole, "never asked", tokens=[9], with_scores=True)))
    for job in ("asked", "never asked", "writes"):
        engine.drop(whole, job)


def test_in_a_pass_several_jobs_share_a_token_that_is_none_is_its_own_jobs_error(looks_back):
    engine, whole = looks_back
    for job in ("a", "b", "b alone"):
        engine.run(whole, job, tokens=PROMPT)
    alone = engine.run(whole, "b alone", tokens=[9]).tokens[0]
    for token in (TOKENS, 10**6, -1, True):
        answers = engine._in_lane(whole, None, engine._written_together, whole, {"a": (token, Sampling()), "b": (9, Sampling())})
        assert isinstance(answers["a"], EngineError) and "not a token of this model" in str(answers["a"])
        assert answers["b"] == alone
        engine.rewind(whole, "b", 1)
    assert engine.tokens_read(whole, "a") == len(PROMPT)
    for job in ("a", "b", "b alone"):
        engine.drop(whole, job)


@pytest.mark.parametrize("which", ["stands", "looks_back"])
def test_what_is_taken_back_is_a_number_of_tokens_the_job_has_read(which, request):
    engine, whole, *_ = request.getfixturevalue(which)
    for job in ("asked", "never asked"):
        engine.run(whole, job, tokens=PROMPT)
    for count in (-1, -len(PROMPT), -(2**40), True, 1.0, "1", None):
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            engine.rewind(whole, "asked", count)
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            engine.run(whole, "asked", tokens=[9], rewind=count)
    with pytest.raises(EngineError, match="only 12 were read"):
        engine.rewind(whole, "asked", len(PROMPT) + 1)
    assert engine.tokens_read(whole, "asked") == len(PROMPT)
    assert np.array_equal(scores(engine.run(whole, "asked", tokens=[9], with_scores=True)), scores(engine.run(whole, "never asked", tokens=[9], with_scores=True)))
    for job in ("asked", "never asked"):
        engine.drop(whole, job)


def other_than(array: Array, shape=None, dtype=None) -> Array:
    """An array of another shape or kind of number, its bytes as many as that takes."""
    shape, dtype = tuple(array.shape if shape is None else shape), dtype or array.dtype
    return Array(shape, dtype, bytes(int(np.prod(shape)) * (2 if "16" in dtype else 4)))


def test_a_state_handed_over_is_held_against_what_the_engine_itself_remembers_before_any_of_it_is_taken(stands):
    engine, whole, _, _ = stands
    engine.run(whole, "s", tokens=PROMPT)
    state = engine.export_state(whole, "s")
    stood, looked = state.layers[0], state.layers[3]
    one, heads, read, wide = looked.keys.shape
    assert (one, read) == (1, len(PROMPT)) and looked.keys.dtype == looked.values.dtype
    another = "float16" if looked.keys.dtype != "float16" else "float32"
    wrong = {
        "its keys in other heads": {3: replace(looked, keys=other_than(looked.keys, (1, heads * 2, read, wide // 2)))},
        "its values wider": {3: replace(looked, values=other_than(looked.values, (1, heads, read, wide * 2)))},
        "its keys not one job's": {3: replace(looked, keys=other_than(looked.keys, (2, heads, read, wide)))},
        "its keys of fewer positions": {3: replace(looked, keys=other_than(looked.keys, (1, heads, read - 1, wide)))},
        "its values of more positions": {3: replace(looked, values=other_than(looked.values, (1, heads, read + 1, wide)))},
        "its keys flat": {3: replace(looked, keys=other_than(looked.keys, (heads * read * wide,)))},
        "its values in another kind of number": {3: replace(looked, values=other_than(looked.values, dtype=another))},
        "its keys as whole numbers": {3: replace(looked, keys=other_than(looked.keys, dtype="int32"))},
        "a state of another shape": {0: replace(stood, matrix=other_than(stood.matrix, stood.matrix.shape[:-1] + (stood.matrix.shape[-1] * 2,)))},
        "a state of more jobs": {0: replace(stood, matrix=other_than(stood.matrix, (2,) + tuple(stood.matrix.shape[1:])))},
        "a state in another kind of number": {0: replace(stood, matrix=other_than(stood.matrix, dtype=another))},
        "what the convolution read of more positions": {0: replace(stood, last=other_than(stood.last, (stood.last.shape[0], stood.last.shape[1] + 1) + tuple(stood.last.shape[2:])))},
        "what the convolution read in another kind of number": {0: replace(stood, last=other_than(stood.last, dtype=another))},
        "a later layer's, where the first are right": {7: replace(state.layers[7], keys=other_than(state.layers[7].keys, (1, heads, read, wide + 1)))},
    }
    for what, layers in wrong.items():  # (a layer's own memory of another count of positions is said as it always was)
        with pytest.raises(EngineError, match="does not hold 12 tokens in every layer" if "positions" in what and 3 in layers else "where this engine remembers"):
            engine.import_state(whole, "wrong", replace(state, layers={**state.layers, **layers}))
        with pytest.raises(EngineError, match="nothing remembered"):  # (none of it was taken: no job is left of what was refused)
            engine.export_state(whole, "wrong")
    for read in (-1, -len(PROMPT), True, 1.0, None):
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            engine.import_state(whole, "wrong", replace(state, tokens_read=read))
    with pytest.raises(EngineError, match="does not hold 13 tokens in every layer"):  # (more tokens read than its layers hold)
        engine.import_state(whole, "wrong", replace(state, tokens_read=len(PROMPT) + 1))
    # ... and the state as it came is taken, after all that was refused: the job reads on as the one it came from.
    engine.import_state(whole, "came", state)
    assert np.array_equal(scores(engine.run(whole, "came", tokens=[4], with_scores=True)), scores(engine.run(whole, "s", tokens=[4], with_scores=True)))
    for job in ("s", "came"):
        engine.drop(whole, job)


def test_on_the_processor_too_a_token_the_model_has_not_is_refused_and_nothing_stops(tmp_path):
    """In a process of its own: the library, asked on the processor for a row past a table's end, ends the process."""
    import os
    import pathlib
    import subprocess
    import sys

    import fjotur

    ours = {**os.environ, "PYTHONPATH": str(pathlib.Path(fjotur.__file__).parents[1])}  # (the program this test is of, not another copy of it)
    asks = (
        "import sys\n"
        "import mlx.core as mx\n"
        "mx.set_default_device(mx.cpu)\n"
        "from fjotur.contract import ChunkRef\n"
        "from fjotur.engine import EngineError\n"
        "from fjotur.engines.mlx import MlxEngine\n"
        "engine, ref = MlxEngine(), ChunkRef(sys.argv[1])\n"
        "engine.load(ref)\n"
        "engine.run(ref, 'j', tokens=[5, 17, 200])\n"
        "for token in (int(n) for n in sys.argv[2:]):\n"
        "    try:\n"
        "        engine.run(ref, 'j', tokens=[token])\n"
        "        print('READ', token, flush=True)\n"
        "    except EngineError as error:\n"
        "        print('REFUSED', token, flush=True)\n"
        "print('read', engine.tokens_read(ref, 'j'), flush=True)\n"
        "engine.close()\n")
    folder = made(tmp_path / "qwen2", QWEN2, "qwen2")
    ran = subprocess.run([sys.executable, "-c", asks, folder, str(TOKENS), str(10**6), str(2**40), str(-TOKENS - 1)], capture_output=True, text=True, timeout=300, env=ours)
    assert ran.returncode == 0, (ran.returncode, ran.stdout, ran.stderr[-400:])
    assert ran.stdout.split("\n")[:5] == [f"REFUSED {TOKENS}", f"REFUSED {10**6}", f"REFUSED {2**40}", f"REFUSED {-TOKENS - 1}", "read 3"]


def test_a_state_that_is_refused_leaves_a_job_in_the_pass_it_shares_with_others(looks_back):
    engine, whole = looks_back
    for job in ("a", "b", "alone"):
        engine.run(whole, job, tokens=PROMPT)
    state = engine.export_state(whole, "alone")

    def together(token_a, token_b):
        return engine._in_lane(whole, None, engine._written_together, whole, {"a": (token_a, Sampling()), "b": (token_b, Sampling())})

    first = together(9, 9)
    assert "a" in engine._chunks[whole].together  # (what this is about: the job is in the pass the two share)
    for wrong, said in ((replace(state, tokens_read=-1), "not a number of tokens"), (replace(state, weights="another model"), "different model chunk"),
                        (replace(state, layers={}), "lacks layers"), (replace(state, tokens_read=len(PROMPT) + 3), "does not hold")):
        with pytest.raises(EngineError, match=said):
            engine.import_state(whole, "a", wrong)
    assert "a" in engine._chunks[whole].together and engine.tokens_read(whole, "a") == len(PROMPT) + 1
    second = together(first["a"], first["b"])
    one = engine.run(whole, "alone", tokens=[9]).tokens[0]
    two = engine.run(whole, "alone", tokens=[one]).tokens[0]
    assert (first["a"], first["b"], second["a"], second["b"]) == (one, one, two, two)
    engine.import_state(whole, "a", state)  # ... and one that is taken does take it out of that pass, as it always did
    assert "a" not in engine._chunks[whole].together and engine.tokens_read(whole, "a") == len(PROMPT)
    assert engine.run(whole, "a", tokens=[9]).tokens[0] == one
    for job in ("a", "b", "alone"):
        engine.drop(whole, job)


@pytest.mark.parametrize("which", ["stands", "looks_back"])
def test_a_pass_asked_about_more_positions_than_it_has_or_fed_a_stream_not_the_chunks_leaves_the_job_as_it_stood(which, request):
    engine, whole, *cut = request.getfixturevalue(which)
    for job in ("asked", "never asked"):
        engine.run(whole, job, tokens=PROMPT)
    for last in (0, -1, 3, 2**40, -(2**40), 1.5, True, "1", None, [1]):
        with pytest.raises(EngineError, match="asked for the last"):
            engine.run(whole, "asked", tokens=[9, 9], rewind=2, last=last, with_scores=True)
    assert engine.tokens_read(whole, "asked") == len(PROMPT)
    assert np.array_equal(scores(engine.run(whole, "asked", tokens=[9], with_scores=True)), scores(engine.run(whole, "never asked", tokens=[9], with_scores=True)))
    for job in ("asked", "never asked"):
        engine.drop(whole, job)
    if not cut:
        return
    front, back = cut
    stream = engine.run(front, "fed", tokens=PROMPT).hidden
    one, positions, wide = stream.shape
    for job in ("fed", "never fed"):
        engine.run(back, job, hidden=stream)
    another = "float32" if stream.dtype != "float32" else "float16"
    for what, other in {"two jobs'": (2, positions, wide), "wider": (1, positions, wide * 2), "narrower": (1, positions, wide // 2), "one number wider": (1, positions, wide + 1),
                        "flat": (positions * wide,), "of a dimension more": (1, 1, positions, wide), "of none": (0,)}.items():
        with pytest.raises(EngineError, match="where this chunk reads"):
            engine.run(back, "fed", hidden=other_than(stream, other))
    for dtype in (another, "int16", "int32", "int64", "uint8", "bool"):
        with pytest.raises(EngineError, match="where this chunk reads"):
            engine.run(back, "fed", hidden=Array(stream.shape, dtype, bytes(positions * wide * {"int64": 8, "float32": 4, "int32": 4, "float16": 2, "int16": 2}.get(dtype, 1))))
    for last in (0, positions + 1):
        with pytest.raises(EngineError, match="asked for the last"):
            engine.run(back, "fed", hidden=stream, last=last, with_scores=True)
    for chunk, nothing in ((front, {"tokens": []}), (back, {"hidden": Array((1, 0, wide), stream.dtype, b"")}), (whole, {"tokens": []})):
        with pytest.raises(EngineError, match="a pass needs at least one position"):  # (and nothing is taken back for it)
            engine.run(chunk, "fed", rewind=1, **nothing)
    assert (engine.tokens_read(front, "fed"), engine.tokens_read(back, "fed")) == (len(PROMPT), len(PROMPT))
    assert np.array_equal(scores(engine.run(back, "fed", hidden=stream, with_scores=True)), scores(engine.run(back, "never fed", hidden=stream, with_scores=True)))
    for job in ("fed", "never fed"):
        engine.drop(back, job)
    engine.drop(front, "fed")
