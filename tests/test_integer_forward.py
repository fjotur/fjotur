"""The whole-number engine in C (``fjotur/engines/whole/forward.c``) against the plain reference, on a model small enough to
make here.

The engine's own check (``integer_forward.py --check``) needs a model exported from downloaded weights. Here the
same check runs on random weights of the same layout, put through the same export, in each format the sums can
take and by each way of doing products this machine has. The shapes are chosen to be awkward: rows that do not
fill the matrix unit's blocks, an odd number of tokens, runs of columns that leave a shorter last run.

Skipped only where torch or numpy is missing; a C side that does not build is a failure.
"""

import collections
import contextlib
import ctypes
import hashlib
import io
import json
import math
import os
import pathlib
import platform
import sys
import warnings
import zipfile

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "reference"))
import integer_engine_typed as typed  # noqa: E402
import integer_forward as engine  # noqa: E402
from fjotur.engines.whole import forward as core  # noqa: E402
from fjotur.engines.whole import card_matrix  # noqa: E402
import integer_model  # noqa: E402
import integer_spec  # noqa: E402

# a head of 64 numbers, as the models that are used have: the engine has ways of its own for that size
LAYERS, WIDTH, HEADS, KV_HEADS, INNER, VOCAB = 2, 128, 2, 1, 160, 301
# (run, mix): short runs that divide the columns (two rows against two positions); runs that leave a shorter last
# one; mixed, where a 32-bit lane holds exactly one run multiplied back; mixed, where it holds none (each run is
# added up first), with a shorter last run; and a run longer than any product is wide, as in the models that are
# used.
FORMATS = {"runs of 16": (16, 0), "runs of 24": (24, 0), "runs of 16, mixed by 32": (16, 32), "runs of 48, mixed by 32": (48, 32),
           "one run, mixed by 32": (1024, 32)}
THREADS = (1, 3)


def tokens(count, seed):
    return [int(n) for n in np.random.default_rng(seed).integers(0, VOCAB, size=count)]


SHORT, LONG = tokens(24, 1), tokens(300, 2)


def random_weights(directory, inner=INNER, heads=HEADS, kv_heads=KV_HEADS, own_scores=False, width=WIDTH):
    """Weights laid out as the real model's are, drawn at random. ``own_scores``: with a table of its own for the
    scores, as the larger models have, instead of taking them against the token table."""
    from safetensors.torch import save_file

    made = torch.Generator().manual_seed(0)

    def drawn(*shape, scale=1.0):
        return torch.randn(*shape, generator=made) * scale

    kv = kv_heads * (width // heads)
    raw = {"model.embed_tokens.weight": drawn(VOCAB, width, scale=0.05), "model.norm.weight": 1 + drawn(width, scale=0.1)}
    for layer in range(LAYERS):
        name = f"model.layers.{layer}."
        for short, outs, cols in (("self_attn.q_proj", width, width), ("self_attn.k_proj", kv, width), ("self_attn.v_proj", kv, width),
                                  ("self_attn.o_proj", width, width), ("mlp.gate_proj", inner, width), ("mlp.up_proj", inner, width), ("mlp.down_proj", width, inner)):
            raw[name + short + ".weight"] = drawn(outs, cols, scale=cols**-0.5)
            if short[-6] in "qkv":
                raw[name + short + ".bias"] = drawn(outs, scale=0.1)
        raw[name + "input_layernorm.weight"] = 1 + drawn(width, scale=0.1)
        raw[name + "post_attention_layernorm.weight"] = 1 + drawn(width, scale=0.1)
    if own_scores:
        raw["lm_head.weight"] = drawn(VOCAB, width, scale=0.05)
    save_file(raw, str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps({
        "model_type": "qwen2", "num_hidden_layers": LAYERS, "hidden_size": width, "num_attention_heads": heads, "num_key_value_heads": kv_heads,
        "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": not own_scores}))


EXPERTS, CHOSEN, EXPERT_INNER = 6, 2, 64  # an expert's inner size divides into the blocks values are mixed in
SHARED_INNER = 96  # of an expert every position goes through, in the models that have one


def random_mixture(directory, constants=True, inner=EXPERT_INNER, named=False):
    """Weights laid out as a model's whose feed-forward step is a mixture of experts (every expert of a layer in
    one array, no bias in attention), drawn at random. ``constants``: with the constants such a model multiplies
    by (a token's row as it enters, attention's scores, what a step adds, the final scores). ``named``: laid out
    as the other family's files are instead: every expert's weights named on their own, an expert every
    position goes through, the chosen experts weighted by the softmax over all of them as it is, a bias in
    attention, a table of its own for the scores, and no constants."""
    from safetensors.torch import save_file

    made = torch.Generator().manual_seed(1)

    def drawn(*shape, scale=1.0):
        return torch.randn(*shape, generator=made) * scale

    kv = KV_HEADS * (WIDTH // HEADS)
    raw = {"model.embed_tokens.weight": drawn(VOCAB, WIDTH, scale=0.05), "model.norm.weight": 1 + drawn(WIDTH, scale=0.1)}
    for layer in range(LAYERS):
        name = f"model.layers.{layer}."
        for short, outs, cols in (("self_attn.q_proj", WIDTH, WIDTH), ("self_attn.k_proj", kv, WIDTH), ("self_attn.v_proj", kv, WIDTH), ("self_attn.o_proj", WIDTH, WIDTH)):
            raw[name + short + ".weight"] = drawn(outs, cols, scale=cols**-0.5)
        if named:
            for short, outs in (("q_proj", WIDTH), ("k_proj", kv), ("v_proj", kv)):
                raw[name + f"self_attn.{short}.bias"] = drawn(outs, scale=0.1)
            raw[name + "mlp.gate.weight"] = drawn(EXPERTS, WIDTH, scale=3 * WIDTH**-0.5)
            for expert in range(EXPERTS):
                raw[name + f"mlp.experts.{expert}.gate_proj.weight"] = drawn(inner, WIDTH, scale=WIDTH**-0.5)
                raw[name + f"mlp.experts.{expert}.up_proj.weight"] = drawn(inner, WIDTH, scale=WIDTH**-0.5)
                raw[name + f"mlp.experts.{expert}.down_proj.weight"] = drawn(WIDTH, inner, scale=inner**-0.5)
            raw[name + "mlp.shared_expert.gate_proj.weight"] = drawn(SHARED_INNER, WIDTH, scale=WIDTH**-0.5)
            raw[name + "mlp.shared_expert.up_proj.weight"] = drawn(SHARED_INNER, WIDTH, scale=WIDTH**-0.5)
            raw[name + "mlp.shared_expert.down_proj.weight"] = drawn(WIDTH, SHARED_INNER, scale=SHARED_INNER**-0.5)
            raw[name + "mlp.shared_expert_gate.weight"] = drawn(1, WIDTH, scale=3 * WIDTH**-0.5)
        else:
            raw[name + "block_sparse_moe.input_linear.weight"] = drawn(EXPERTS, 2 * inner, WIDTH, scale=WIDTH**-0.5)
            raw[name + "block_sparse_moe.output_linear.weight"] = drawn(EXPERTS, WIDTH, inner, scale=inner**-0.5)
            raw[name + "block_sparse_moe.router.layer.weight"] = drawn(EXPERTS, WIDTH, scale=WIDTH**-0.5)
        raw[name + "input_layernorm.weight"] = 1 + drawn(WIDTH, scale=0.1)
        raw[name + "post_attention_layernorm.weight"] = 1 + drawn(WIDTH, scale=0.1)
    save_file(raw, str(directory / "model.safetensors"))
    config = {"model_type": "granitemoe", "num_hidden_layers": LAYERS, "hidden_size": WIDTH, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
              "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": True, "num_local_experts": EXPERTS, "num_experts_per_tok": CHOSEN}
    if named:
        raw["lm_head.weight"] = drawn(VOCAB, WIDTH, scale=0.05)
        config = {"model_type": "qwen2_moe", "num_hidden_layers": LAYERS, "hidden_size": WIDTH, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
                  "rope_theta": 10000.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": False, "num_experts": EXPERTS, "num_experts_per_tok": CHOSEN, "norm_topk_prob": False}
        save_file(raw, str(directory / "model.safetensors"))
    elif constants:
        config.update({"embedding_multiplier": 12.0, "attention_multiplier": 0.015625, "residual_multiplier": 0.22, "logits_scaling": 6.0})
    (directory / "config.json").write_text(json.dumps(config))


# On x86 the engine is also built as for a processor without the instruction that adds four byte products at once:
# the two instructions that stand in for it are otherwise never run on a machine that has it.
BUILDS = {"as built for this processor": ()}
if platform.machine().lower() in ("amd64", "x86_64"):
    BUILDS["without the four-products instruction"] = core.WITHOUT_FOUR_PRODUCTS
# On 64-bit Arm, as for a processor that has the vector instructions but none summing 8-bit products (the older ones):
# the lines that use the one without the other.
if platform.machine().lower() in ("arm64", "aarch64"):
    BUILDS["without the sums of 8-bit products"] = core.WITHOUT_BYTE_SUMS

# Processors this machine is not: the C side has to compile for them as it is, by the compiler the ziglang package
# brings (which compiles for any of them from any machine). Compiling is all that is checked here: none of them runs it.
OTHER_PROCESSORS = {
    "64-bit RISC-V": ["-target", "riscv64-linux-gnu"],
    "64-bit RISC-V with its vector instructions": ["-target", "riscv64-linux-gnu", "-mcpu=generic_rv64+v"],
    "32-bit RISC-V": ["-target", "riscv32-linux-gnu"],
    "x86-64 with none of its later instructions": ["-target", "x86_64-linux-gnu", "-mcpu=x86_64"],
    "x86-64 with 256-bit vectors": ["-target", "x86_64-linux-gnu", "-mcpu=haswell"],
    "x86-64 with 256-bit vectors and the four-products instruction": ["-target", "x86_64-linux-gnu", "-mcpu=alderlake"],
    "64-bit Arm without the sums of 8-bit products": ["-target", "aarch64-linux-gnu", "-mcpu=cortex_a72"],
    "64-bit Arm with them": ["-target", "aarch64-linux-gnu", "-mcpu=cortex_a76"],
    "32-bit Arm": ["-target", "arm-linux-gnueabihf", "-mcpu=cortex_a7"],
}


@pytest.mark.parametrize("processor", list(OTHER_PROCESSORS))
def test_the_c_side_compiles_for_a_processor_this_machine_is_not(tmp_path, processor):
    import importlib.util
    import subprocess

    if importlib.util.find_spec("ziglang") is None:
        pytest.skip("the ziglang package (a compiler for other processors) is not installed")
    source = pathlib.Path(core.__file__).with_suffix(".c")
    done = subprocess.run([sys.executable, "-m", "ziglang", "cc", *OTHER_PROCESSORS[processor], "-O2", "-c", str(source), "-o", str(tmp_path / "forward.o")],
                          capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.fixture(scope="module", params=list(BUILDS))
def lib(request):
    return core.build(less=BUILDS[request.param])


@pytest.fixture(scope="module", params=["as built for this processor", "without vector instructions"])
def either(request):
    """The engine as it is built here, and built as a processor without vector instructions would have it: the lines
    that are otherwise never run on this machine."""
    return engine.build(plain=request.param == "without vector instructions")


@pytest.fixture(scope="module")
def pool(lib):
    made = lib.pool_new(max(THREADS), 50)
    yield made
    lib.pool_free(made)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """The whole-number model in each format, from the same random weights."""
    directory = tmp_path_factory.mktemp("weights")
    random_weights(directory)
    made = {}
    for name, (run, mix) in FORMATS.items():
        torch.manual_seed(0)  # the grids are chosen on a sample of what the calibration text brings
        arrays, _, _ = integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 16)], run=run, mix=mix)
        made[name] = arrays
    return made


# (run, mix, named): the two families of such models that there are files of, each in two formats
MIXTURES = {"a mixture, runs of 16": (16, 0, False), "a mixture, one run, mixed by 32": (1024, 32, False),
            "a mixture named apart with a shared expert, runs of 16": (16, 0, True), "a mixture named apart with a shared expert, one run, mixed by 32": (1024, 32, True)}


@pytest.fixture(scope="module")
def exported_mixture(tmp_path_factory):
    """Models whose feed-forward step is a mixture of experts, as whole numbers: of both families, in two formats."""
    made = {}
    for named in (False, True):
        directory = tmp_path_factory.mktemp("mixture")
        random_mixture(directory, named=named)
        for name, (run, mix, of) in MIXTURES.items():
            if of == named:
                torch.manual_seed(0)
                with torch.no_grad():
                    made[name] = integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 16)], run=run, mix=mix)[0]
    return made


def test_a_model_gone_through_a_piece_at_a_time_exports_the_same(tmp_path, monkeypatch):
    """The original weights read as they are asked for and dropped again, and the reference keeping only a few of
    its weights: the same whole numbers as with everything held."""
    random_weights(tmp_path)
    texts = [tokens(40, seed) for seed in range(10, 14)]
    made = []
    for room in (None, 1 << 18):  # with room for a matrix or two
        monkeypatch.setattr(integer_spec, "WEIGHTS_KEPT", 8 << 30 if room is None else 1 << 18)
        torch.manual_seed(0)
        made.append(integer_spec.whole_numbers(integer_model.Model(tmp_path, room=room), texts, run=16, mix=32)[0])
    assert sorted(made[0]) == sorted(made[1]) and all(np.array_equal(made[0][key], made[1][key]) for key in made[0])


@pytest.mark.parametrize("name", ["runs of 16", "one run, mixed by 32"])
def test_a_model_with_a_table_of_its_own_for_the_scores(tmp_path, lib, pool, name):
    """The larger models do not take their scores against the token table: the original computed here, the whole
    numbers made of it and the engine all use the scores' own table, and the engine is the reference's to the bit."""
    random_weights(tmp_path, own_scores=True)
    model = integer_model.Model(tmp_path)
    assert model.head_name == "lm_head.weight" and not torch.equal(model.raw["lm_head.weight"], model.raw["embed_tokens.weight"])
    torch.manual_seed(0)
    arrays = integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 16)], run=FORMATS[name][0], mix=FORMATS[name][1])[0]
    assert "head.w" in arrays and not np.array_equal(arrays["head.w"], arrays["embed.w"])
    results = engine.checked(loaded(arrays, lib, pool), arrays, integer_spec.Reference(arrays), SHORT, LONG, threads=THREADS)
    assert not [what for what, same in results if not same]
    with torch.no_grad():  # and the whole numbers still choose as the original does
        original = model.forward(SHORT, integer_model.How("as the library computes it"))[0]
        whole = integer_spec.Reference(arrays).forward(SHORT)[0]
    assert int(original.argmax()) in whole.topk(3).indices.tolist()


@pytest.mark.parametrize("own_scores", [False, True], ids=["scores against the token table", "scores against a table of their own"])
def test_the_original_a_layer_at_a_time_is_the_original(tmp_path, own_scores):
    """What a large model's quality is measured against (``integer_quality_large.Original``: one layer held at a
    time, 32-bit floating point) is the original as it is computed whole, to what 32 bits keep."""
    import integer_quality_large as large

    random_weights(tmp_path, own_scores=own_scores)
    whole, plain = integer_model.Model(tmp_path), integer_model.How("as the library computes it")
    texts = [tokens(40, 3), tokens(17, 4), tokens(1, 5)]
    with torch.no_grad():
        got = large.Original(tmp_path, "cpu").scores(texts, 1)
        for text, scores in zip(texts, got):
            want = whole.forward(text, plain)
            assert scores.shape == want.shape and float((scores - want).abs().max()) < 1e-4 and int(scores.argmax()) == int(want.argmax())


WIDE = 992  # columns enough for a 32-bit lane to run over if it is not emptied in time; still not a multiple of 64


@pytest.fixture(scope="module")
def exported_wide(tmp_path_factory):
    """One mixed format of a model whose last product of a layer is wide."""
    directory = tmp_path_factory.mktemp("wide")
    random_weights(directory, inner=WIDE)
    torch.manual_seed(0)
    return integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 16)], run=16, mix=32)[0]


ODD = 172  # columns in 43 groups of 4: not a whole number of the four groups a way may take at a time


@pytest.fixture(scope="module")
def exported_odd(tmp_path_factory):
    """A model whose last product of a layer has columns that come in fours and not in sixteens."""
    directory = tmp_path_factory.mktemp("odd")
    random_weights(directory, inner=ODD)
    torch.manual_seed(0)
    return integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 16)], run=16)[0]


@pytest.fixture(scope="module", params=[(8, 4), (1, 1)], ids=["heads of 16", "one head of 128"])
def exported_other_heads(request, tmp_path_factory):
    """The same in heads of other sizes: 16 numbers, which go the plain way through attention, and 128."""
    directory = tmp_path_factory.mktemp("other_heads")
    random_weights(directory, heads=request.param[0], kv_heads=request.param[1])
    torch.manual_seed(0)
    return integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 16)], run=16)[0]


def loaded(arrays, lib, pool, way=None, handle=None, from_=None):
    model = engine.Whole(arrays, lib, 1, way=way, handle=handle, from_=from_, pool=pool)
    model.model.least = 0  # these products are small: hand every one of them out, or the threads are never used
    return model


def ways_for(lib, arrays):
    """Every way this machine has for the format, whether or not it is worth it for runs this short; and the own sums."""
    return [(None, None)] + engine.ways_here(lib, engine.run_of(arrays))


@pytest.mark.parametrize("name", FORMATS)
def test_the_model_made_here_is_not_an_empty_one(exported, name):
    """Numbers that are all nothing, or all at their limit, would agree whatever the engine did."""
    reference = integer_spec.Reference(exported[name])
    reference.seen = []
    with torch.no_grad():
        scores = reference.forward(SHORT, at=list(range(len(SHORT))))
    assert len({int(row.argmax()) for row in scores}) > 4
    for what, value in reference.seen:
        limit = integer_spec.STREAM if "stream" in what or what == "scores" else integer_spec.TOP
        assert (value != 0).float().mean() > 0.5, what
        assert (value.abs() >= limit).float().mean() < 0.2, what


@pytest.mark.parametrize("name", FORMATS)
def test_every_step_is_the_references_by_every_way(exported, lib, pool, name):
    arrays = exported[name]
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        model = loaded(arrays, lib, pool, way, handle, from_=1)  # from one position on: squares not filled, calls of every size
        model.tally()
        results = engine.checked(model, arrays, reference, SHORT, LONG, threads=THREADS)
        different = [what for what, same in results if not same]
        assert not different, f"{way.name if way else 'own'}: {different}"
        done = {how for how, count in model.tally().items() if count}
        assert done == set(model.goes.values()), "the products did not go the ways the model was loaded with"


def test_every_step_by_every_way_where_columns_do_not_come_in_sixteens(exported_odd, lib, pool):
    """A way that lays values or weights out several groups of 4 columns at a time has some left over at the end."""
    reference = integer_spec.Reference(exported_odd)
    for way, handle in ways_for(lib, exported_odd):
        model = loaded(exported_odd, lib, pool, way, handle, from_=1)
        results = engine.checked(model, exported_odd, reference, SHORT, LONG, threads=THREADS)
        different = [what for what, same in results if not same]
        assert not different, f"{way.name if way else 'own'}: {different}"


def test_every_step_with_heads_of_another_size(exported_other_heads, lib, pool):
    model = loaded(exported_other_heads, lib, pool)
    results = engine.checked(model, exported_other_heads, integer_spec.Reference(exported_other_heads), SHORT, LONG, threads=THREADS)
    assert not [what for what, same in results if not same]


@pytest.mark.parametrize("name", ["runs of 16", "runs of 24", "one run, mixed by 32"])
def test_every_step_without_vector_instructions(exported, name):
    """What a processor with none of them would run: every step, by the plain lines of each."""
    plain = engine.build(plain=True)
    arrays = exported[name]
    model = loaded(arrays, plain, None)
    results = engine.checked(model, arrays, integer_spec.Reference(arrays), SHORT, LONG, threads=(1, 2))
    assert not [what for what, same in results if not same]


@pytest.mark.parametrize("name", FORMATS)
def test_calls_on_both_sides_of_where_a_way_takes_over(exported, lib, pool, name):
    arrays = exported[name]
    with torch.no_grad():
        want = integer_spec.Reference(arrays).forward(LONG, at=list(range(len(LONG)))).numpy()
    for way, handle in ways_for(lib, arrays)[1:]:
        model = loaded(arrays, lib, pool, way, handle, from_=max(way.from_, 4))  # a way that takes one position too has no other side: here from 4
        for threads in THREADS:
            model.use(threads)
            model.rewind()
            model.tally()
            rows, at = [], 0
            for size in (1, 2, 3, 5, 7, 30, 70, len(LONG)):
                rows += list(model.read(LONG[at:at + size], wanted=len(LONG[at:at + size]), scores=True)[1])
                at += size
            assert np.array_equal(np.stack(rows), want), way.name
            done = model.tally()
            assert done["own"] and done[way.name], "the calls were meant to go both ways"


def rows_that_add_up(arrays, lib, pool, run, mix):
    """Two rows of a product set against one position's values, every weight the largest there is and of the value's
    sign (and of the other sign), so that nothing cancels: the sums by every way, against the reference's."""
    arrays = dict(arrays)
    generator = np.random.default_rng(7)
    given = {}
    for short in ("q", "down"):
        w = arrays[f"0.{short}.w"].copy()
        x = generator.choice([-32767, 32767], size=(17, w.shape[1]))
        reaches = torch.from_numpy(x[0])
        if mix:
            reaches = integer_spec.mixed(reaches, mix, torch.from_numpy(arrays["mix.signs"])).to(torch.int64)
        reaches = integer_spec.narrowed(reaches, run)[0]
        w[0] = np.where(reaches.numpy() < 0, -127, 127)
        w[1] = -w[0]
        arrays[f"0.{short}.w"], given[short] = w, x
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        model = loaded(arrays, lib, pool, way, handle, from_=1)
        for short, f_in, after in (("q", "g_attn.f", int(arrays["q.f"][0])), ("down", "down_in.f", int(arrays["resid.f"][2]))):
            for positions in (1, 9, 17):
                x = given[short][:positions]
                with torch.no_grad():
                    want = reference.product(torch.from_numpy(x), 0, short, int(arrays[f_in][0]), after, None).numpy()
                for threads in THREADS:
                    model.use(threads)
                    assert np.array_equal(model.sums_alone(0, short, x), want), (way.name if way else "own", short, positions, threads)


@pytest.mark.parametrize("name", FORMATS)
def test_rows_made_to_add_up_as_far_as_they_can(exported, lib, pool, name):
    """Weights drawn at random never bring a sum near what the engine's narrower numbers hold."""
    rows_that_add_up(exported[name], lib, pool, *FORMATS[name])


def test_rows_that_add_up_past_what_a_32_bit_lane_holds(exported_wide, lib, pool):
    """Mixed values can be many times a 16-bit one, so a lane that gathers runs already multiplied back has to be
    emptied before it runs over; across this many columns, rows that do not cancel run over if it is not."""
    rows_that_add_up(exported_wide, lib, pool, 16, 32)


def test_what_passes_work_in_is_kept_between_them_and_given_back_when_told(lib):
    """Large pieces a pass works in come from the system and are kept for the next pass; told to, every one goes
    back at once. Small ones are the allocator's and are not counted. Sizes are powers of two, so passes of about
    one length share pieces; and with more sizes than can be kept, those asked for longest ago give way."""
    lib.scratch_release()
    assert lib.scratch_kept() == 0
    large = 3 << 20
    taken = lib.scratch_taken()
    kept = lib.scratch_alone(large)
    assert kept == 4 << 20 and lib.scratch_taken() == taken + 1  # handed back: kept, at the power of two that holds it
    assert lib.scratch_alone(large) == kept and lib.scratch_alone(large - (1 << 20)) == kept  # the same piece, taken again
    assert lib.scratch_taken() == taken + 1  # nothing more was asked of the system
    assert lib.scratch_alone(100) == kept  # a small one goes elsewhere
    more = lib.scratch_alone(8 * large)  # one much larger does not fit it: another is taken and kept beside it
    assert more == kept + (32 << 20) and lib.scratch_taken() == taken + 2
    assert lib.scratch_release() == more and lib.scratch_kept() == 0
    # passes of a few lengths in turn, as a queue of prompts of every length gives them: after the first round of
    # them nothing more is asked of the system
    sizes = [(1 << 20) * n for n in (1, 2, 3, 6, 12, 24, 48, 96)]
    for size in sizes:
        lib.scratch_alone(size)
    taken = lib.scratch_taken()
    for _ in range(5):
        for size in sizes:
            lib.scratch_alone(size)
    assert lib.scratch_taken() == taken
    lib.scratch_release()
    # more sizes than are kept: the one not asked for longest gives way, and what is kept stays bounded
    for power in range(18, 18 + 12):
        lib.scratch_alone((1 << power) + 1)
    assert 0 < lib.scratch_kept() <= sum(1 << (power + 1) for power in range(18, 30))
    assert lib.scratch_release() > 0 and lib.scratch_kept() == 0


def test_one_row_against_one_position_in_runs_a_lane_holds_one_of(lib):
    """A row's sum for one position where a 32-bit lane holds no more than one run's products: every length around
    the sixteens and sixty-fours it is taken in, runs shorter and longer than the row, numbers at their limits."""
    generator = np.random.default_rng(23)
    for cols in (1, 15, 16, 17, 47, 63, 64, 65, 80, 127, 128, 129, 200, 896, 1041):
        for run in (16, 64, 1024):
            groups = (cols + run - 1) // run
            for kind in ("any", "largest", "least against largest"):
                row = generator.integers(-128, 128, size=cols).astype(np.int8)
                values = generator.integers(-128, 128, size=cols).astype(np.int8)
                if kind == "largest":
                    row[:], values[:] = 127, 127
                elif kind == "least against largest":
                    row[:], values[:] = -128, 127
                steps = generator.integers(1, 259 * 128 + 1, size=groups).astype(np.int32)
                want = sum(int((row[at:at + run].astype(np.int64) * values[at:at + run]).sum()) * int(steps[group]) for group, at in enumerate(range(0, cols, run)))
                assert lib.row8_alone(row.ctypes.data, values.ctypes.data, cols, steps.ctypes.data, run) == want, (cols, run, kind)


def test_sums_of_16_bit_numbers_at_their_limits(either):
    lib = either
    """Attention's scores: products of two 16-bit numbers reach 2^30, and the engine lets two of them share 32 bits,
    which holds exactly as far as the values go (32767 either way)."""
    generator = np.random.default_rng(11)
    for count in (64, 16, 40, 7, 129):
        for kind, (first, second) in {"any": (None, None), "largest": (32767, 32767), "least": (-32767, -32767), "largest against least": (32767, -32767)}.items():
            a = generator.integers(-32767, 32768, size=count)
            b = generator.integers(-32767, 32768, size=count)
            if first is not None:
                a[:], b[:] = first, second
                if kind == "largest" and count > 20:
                    a[count // 2], b[count // 3] = 5, -9  # not every number the same
            a16, b16 = a.astype(np.int16), b.astype(np.int16)
            assert lib.sum16_alone(a16.ctypes.data, b16.ctypes.data, count) == int((a * b).sum()), (count, kind)


@pytest.mark.parametrize("name", ["runs of 16", "one run, mixed by 32"])
def test_the_curve_step_past_every_limit(exported, either, name):
    """Between a layer's products: sums far past 16 bits either way, and at the limits exactly, in every pairing;
    with the shift as the model has it, to the left, and too far either way for a 32-bit lane: to the left by the
    32 places a curve's value times an up's (30 bits) has room for in 64. One place more is no model's."""
    for moved in (0, 3, 32, -40, 33):
        arrays = dict(exported[name])
        arrays["down_in.f"] = arrays["down_in.f"].copy()
        if moved:
            arrays["down_in.f"][0] = int(arrays["curve.f"][0]) + int(arrays["up.f"][0]) + moved
        if moved == 33:
            with pytest.raises(ValueError, match="layer 0: its curve's value times its up.*shifted by -33 places"):
                loaded(arrays, either, None)
            continue
        curve_past_every_limit(arrays, loaded(arrays, either, None))


def curve_past_every_limit(arrays, model):
    curve = torch.from_numpy(arrays["0.curve"]).to(torch.int64)
    by = int(arrays["curve.f"][0]) + int(arrays["up.f"][0]) - int(arrays["down_in.f"][0])
    generator = np.random.default_rng(13)
    edges = np.array([0, 1, -1, 32766, 32767, 32768, -32766, -32767, -32768, 2**31 - 1, -(2**31), 2**40, -(2**40)])
    gate = np.concatenate([np.repeat(edges, len(edges)), generator.integers(-40000, 40000, size=INNER)])
    up = np.concatenate([np.tile(edges, len(edges)), generator.integers(-40000, 40000, size=INNER)])
    for count in (len(gate), 8, 13, 1):
        g, u = torch.from_numpy(gate[:count]), torch.from_numpy(up[:count])
        want = integer_spec.shift(curve[g.clamp(-integer_spec.TOP, integer_spec.TOP) + integer_spec.TOP] * u.clamp(-integer_spec.TOP, integer_spec.TOP), by)
        want = want.clamp(-integer_spec.TOP, integer_spec.TOP).numpy()
        assert np.array_equal(model.curve_alone(0, gate[:count], up[:count]), want), count


@pytest.mark.parametrize("name", ["runs of 16", "one run, mixed by 32"])
def test_normalising_rows_of_every_size(exported, either, name):
    """Rows of nothing, of one number, of the largest there are, and at every size where the step changes its shifts;
    on the grids the model has, and on grids that make both of the step's shifts go to the left, or too far for a lane."""
    for moved in (0, 8, 22):
        arrays = dict(exported[name])
        if moved:
            arrays["x_attn.f"], arrays["g_attn.f"] = arrays["x_attn.f"] + moved, arrays["g_attn.f"] + 2 * moved + 6
        normalised_rows_of_every_size(arrays, loaded(arrays, either, None))


def normalised_rows_of_every_size(arrays, model):
    reference = integer_spec.Reference(arrays)
    generator = np.random.default_rng(17)
    rows = [np.zeros(WIDTH, dtype=np.int64), np.full(WIDTH, integer_spec.STREAM), np.full(WIDTH, -integer_spec.STREAM),
            np.full(WIDTH, 2**31 - 1), np.full(WIDTH, -(2**31)), generator.integers(-3, 4, size=WIDTH)]
    for size in [2**n for n in range(1, 31)]:
        rows += [generator.integers(-size, size + 1, size=WIDTH), np.where(np.arange(WIDTH) == 5, size, 0), np.where(np.arange(WIDTH) == 9, -size, 0),
                 np.where(np.arange(WIDTH) % 2, size - 1, -size)]
    for which, layer in (("attn", 0), ("mlp", 1), ("last", 0)):
        for row in rows:
            with torch.no_grad():
                want = reference.norm(torch.from_numpy(row.astype(np.int64)), which, layer).numpy()
            assert np.array_equal(model.norm_alone(which, layer, row), want), (which, int(np.abs(row).max()))


def test_turning_values_at_their_limits(exported, either):
    arrays = exported["runs of 16"]
    model, reference = loaded(arrays, either, None), integer_spec.Reference(arrays)
    head, top = WIDTH // HEADS, integer_spec.TOP
    generator = np.random.default_rng(19)
    for x in (np.full((HEADS, head), top), np.full((HEADS, head), -top), np.where(np.arange(HEADS * head).reshape(HEADS, head) % 3, top, -top),
              generator.integers(-top, top + 1, size=(HEADS, head)), generator.integers(-top, top + 1, size=(KV_HEADS, head))):
        for position in (0, 1, 37, 300):
            with torch.no_grad():
                want = reference.turn(torch.from_numpy(x)[:, None, :].expand(-1, position + 1, -1), position + 1)[:, position].numpy()
            assert np.array_equal(model.turn_alone(x, position), want), position


@pytest.mark.parametrize("name", ["runs of 16", "one run, mixed by 32"])
def test_attention_with_values_no_text_brings(exported, either, name):
    """Every key counting the same, one key counting for nearly everything, and values at their limits: weights of
    every size, more keys than a 32-bit lane holds before it is emptied, and sums as large as they get."""
    arrays = exported[name]
    reference = integer_spec.Reference(arrays)
    head, kv, top, count = WIDTH // HEADS, KV_HEADS * (WIDTH // HEADS), integer_spec.TOP, 300
    generator = np.random.default_rng(23)
    anything = lambda *shape: generator.integers(-top, top + 1, size=shape)
    one_key = anything(count, kv) // 64
    one_key[7] = top
    cases = {"anything": (anything(count, WIDTH), anything(count, kv), anything(count, kv)),
             "every key the same, values the largest": (np.full((count, WIDTH), top), np.full((count, kv), top), np.full((count, kv), top)),
             "every key the same, values the least": (np.full((count, WIDTH), top), np.full((count, kv), top), np.full((count, kv), -top)),
             "nothing to choose between keys": (np.zeros((count, WIDTH), dtype=np.int64), anything(count, kv), anything(count, kv)),
             "one key far above the rest": (np.full((count, WIDTH), top), one_key, anything(count, kv)),
             "small numbers": (anything(count, WIDTH) // 256, anything(count, kv) // 256, anything(count, kv))}
    model = loaded(arrays, either, None)
    for what, (q, keys, values) in cases.items():
        for layer in range(LAYERS):
            share = HEADS // KV_HEADS
            by_head = lambda value, heads: torch.from_numpy(value).reshape(count, heads, head).transpose(0, 1)
            with torch.no_grad():
                want = reference.attend(by_head(q, HEADS), by_head(keys, KV_HEADS).repeat_interleave(share, 0), by_head(values, KV_HEADS).repeat_interleave(share, 0), layer, int(arrays["o_in.f"][layer]))
            assert np.array_equal(model.attend_alone(layer, q, keys, values), want.transpose(0, 1).reshape(count, WIDTH).numpy()), (what, layer)


def test_a_name_that_is_not_a_field_is_refused(exported, lib, pool):
    model = loaded(exported["runs of 16"], lib, pool)
    with pytest.raises(AttributeError):
        model.model.unit_from = 1


def test_threads_are_timed_without_leaving_anything_read(exported, lib, pool):
    model = loaded(exported["runs of 16"], lib, pool)
    one, several, timed_one, timed_several = engine.threads_measured(model, [1, 2, 3], tokens=4, guesses=4, prompt=24, rounds=1)
    assert one in (1, 2, 3) and several in (1, 2, 3)
    assert set(timed_one) == set(timed_several) == {1, 2, 3}
    assert model.state.read == 0


@pytest.mark.parametrize("name", FORMATS)
def test_a_model_cut_between_layers_computes_what_the_whole_one_does(exported, lib, pool, name):
    """A part of the model reads the stream the part before it left: every way of cutting, read many at once and
    one at a time, and the two ends on their own (only the token table; only the scores)."""
    model = loaded(exported[name], lib, pool)
    with torch.no_grad():
        want = integer_spec.Reference(exported[name]).forward(LONG[:40], at=list(range(40))).numpy()
    for threads in THREADS:
        model.use(threads)
        for cuts in ([0, 0, 1, LAYERS, LAYERS], [0, LAYERS], [0, 1, 1, LAYERS]):
            parts = [core.Job(model, 64, first, last, reads_tokens=number == 0, gives_scores=number == len(cuts) - 2) for number, (first, last) in enumerate(zip(cuts, cuts[1:]))]
            rows = []
            for size in (7, 1, 1, 20, 1, 10):
                stream, tokens = None, LONG[len(rows):len(rows) + size]
                for part in parts[:-1]:
                    stream = model.part(part, tokens=tokens if stream is None else None, hidden=stream)
                rows += list(model.part(parts[-1], tokens=tokens if stream is None else None, hidden=stream, wanted=size, scores=True)[1])
            assert np.array_equal(np.stack(rows), want), (cuts, threads)
            assert all(part.read == 40 for part in parts)


def test_a_part_is_given_only_what_it_reads(exported, lib, pool):
    model = loaded(exported["runs of 16"], lib, pool)
    front, back = core.Job(model, 64, 0, 1), core.Job(model, 64, 1, LAYERS)
    stream = model.part(front, tokens=LONG[:5])
    for bad in (dict(part=back, tokens=LONG[:5]), dict(part=front, hidden=stream), dict(part=back, hidden=stream * 0 + 2**24), dict(part=front, tokens=[VOCAB])):
        with pytest.raises(ValueError):
            model.part(bad.pop("part"), **bad)
    assert front.read == 5 and back.read == 0


@pytest.mark.parametrize("name", FORMATS)
def test_a_piece_is_held_alone_and_takes_the_room_worked_out_beforehand(exported, lib, pool, name, tmp_path):
    """From a file that is opened and not read: only the pieces asked for come into memory, each takes what
    was worked out from the sizes alone, and a part of the model reads with only its own pieces held."""
    np.savez(tmp_path / "model.npz", **exported[name])
    with torch.no_grad():
        want = integer_spec.Reference(exported[name]).forward(LONG[:20], at=list(range(20))).numpy()
    for way, handle in ways_for(lib, exported[name]):
        opened = np.load(tmp_path / "model.npz")
        model = core.Whole(opened, lib, 1, way=way, handle=handle, pool=pool, pieces=[])
        model.model.least = 0
        front, back = core.Job(model, 64, 0, 1, gives_scores=False), core.Job(model, 64, 1, LAYERS, reads_tokens=False)
        for piece in (0, "table"):
            assert model.held(piece) == 0
            model.hold(piece)
            assert model.held(piece) == model.room_for(piece) > 0, (piece, way and way.name)
        stream = model.part(front, tokens=LONG[:20])  # the front of the model, with the back not in memory
        model.let_go(0)
        assert model.held(0) == 0
        for piece in (1, "scores"):
            model.hold(piece)
            assert model.held(piece) == model.room_for(piece) > 0, (piece, way and way.name)
        assert np.array_equal(model.part(back, hidden=stream, wanted=20, scores=True)[1], want)
        opened.close()


# -- the same model on a graphics chip, in whole-number types (reference/integer_engine_typed.py) --------------

TYPED = list(FORMATS)


def typed_against_the_reference(arrays, x):
    model, reference = typed.Typed(arrays, x), integer_spec.Reference(arrays)
    # texts of several lengths, some of which a card that plays back fills out to the same size; the last is read twice
    for tokens, at in ((SHORT, list(range(len(SHORT)))), (LONG[:70], [0, 33, 69]), (LONG[:40], [39]), (LONG[:64], [63]), (LONG[:65], [64]), (LONG[:65], [64])):
        with torch.no_grad():
            want = reference.forward(tokens, at=at).numpy()
        assert np.array_equal(x.numpy(model.forward(tokens, at=at)), want), (x.name, len(tokens))


@pytest.mark.parametrize("name", TYPED)
def test_the_typed_engine_gives_the_references_scores_on_the_processor(exported, name):
    typed_against_the_reference(exported[name], typed.Torch("cpu"))


@pytest.mark.parametrize("name", TYPED)
def test_the_typed_engine_gives_the_references_scores_played_back_on_a_card(exported, name):
    if not torch.cuda.is_available():
        pytest.skip("no card here that records its steps and plays them back")
    typed_against_the_reference(exported[name], typed.Torch("cuda"))


@pytest.mark.parametrize("name", TYPED)
def test_the_typed_engine_gives_the_references_scores_through_mlx(exported, name):
    pytest.importorskip("mlx.core")
    typed_against_the_reference(exported[name], typed.Mlx())


@pytest.mark.parametrize("name", ["runs of 16", "one run, mixed by 32"])
@pytest.mark.parametrize("constants", [True, False], ids=["with a model's constants", "without"])
def test_a_mixture_of_experts_as_whole_numbers(tmp_path, name, constants):
    """A model whose feed-forward step is a mixture of experts, made whole numbers: every sum is exact, a position's
    result does not depend on what is read with it (so an engine may take an expert over all its positions at
    once), and it sends positions through the experts the original does and chooses as the original does."""
    random_mixture(tmp_path, constants)
    model, plain = integer_model.Model(tmp_path), integer_model.How("as the library computes it")
    assert isinstance(model.feed, integer_model.Mixture) and (model.embed_by is not None) == constants
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 16)], run=FORMATS[name][0], mix=FORMATS[name][1])[0]
        assert list(arrays["moe"]) == [EXPERTS, CHOSEN, 0, 0] and arrays["0.route.w"].shape == (EXPERTS, WIDTH) and arrays[f"1.e{EXPERTS - 1}.down.w"].dtype == np.int8
        assert "head.w" in arrays or not (constants or FORMATS[name][1])  # the scores' own weights wherever the token table is not what they are taken against
        reference = integer_spec.Reference(arrays)
        assert isinstance(reference.feed, integer_spec.Mixture)
        reference.checking = True
        whole = reference.forward(SHORT, at=list(range(len(SHORT))))
        assert reference.checked > 0
        reference.checking = False
        for count in (1, 7, len(SHORT) - 1, len(SHORT)):
            assert torch.equal(reference.forward(SHORT[:count])[0], whole[count - 1])
        reference.feed.picked, model.feed.picked = [], []
        reference.forward(LONG[:120])
        original = model.forward(LONG[:120], plain)
        alike = [float(((mine[:, :, None] == theirs[:, None, :]).any(-1).sum(-1) == CHOSEN).float().mean()) for mine, theirs in zip(reference.feed.picked, model.feed.picked)]
        assert len(alike) == LAYERS and min(alike) > 0.9, alike
        assert int(original[0].argmax()) in reference.forward(LONG[:120])[0].topk(3).indices.tolist()


def test_experts_wider_inside_than_the_model_is_wide_are_mixed_too(tmp_path):
    """Models with few, large experts: an expert's inner size is the widest thing a product is given, and the fixed
    signs of the mixing have to reach that far. And the original is computed here only as the library does."""
    random_mixture(tmp_path, inner=3 * WIDTH // 2)
    model = integer_model.Model(tmp_path)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 14)], run=1024, mix=32)[0]
        assert len(arrays["mix.signs"]) == 3 * WIDTH // 2 and arrays["0.e0.down.w"].shape == (WIDTH, 3 * WIDTH // 2)
        reference = integer_spec.Reference(arrays)
        whole = reference.forward(SHORT, at=list(range(len(SHORT))))
        assert torch.equal(reference.forward(SHORT[:9])[0], whole[8])
        with pytest.raises(NotImplementedError):
            model.forward(SHORT, integer_model.How("the gain folded in", fold=True))


@pytest.mark.parametrize("named", [False, True], ids=["experts in one array", "experts named apart"])
def test_a_model_with_a_part_that_is_not_read_is_refused_by_name(tmp_path, named):
    """A model of a family whose files look alike but hold something more (a normalisation of q and k, say), or whose
    configuration turns on something that is not computed: not read as if the rest were the whole of it."""
    from safetensors.torch import load_file, save_file

    random_mixture(tmp_path, named=named)
    integer_model.Model(tmp_path)  # as it is, it is read
    raw = load_file(str(tmp_path / "model.safetensors"))
    save_file({**raw, "model.layers.1.self_attn.q_norm.weight": torch.ones(WIDTH // HEADS)}, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="not read here.*layers.1.self_attn.q_norm.weight"):
        integer_model.Model(tmp_path)
    save_file({key: value for key, value in raw.items() if "layers.0.self_attn.o_proj" not in key}, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="lack.*layers.0.self_attn.o_proj.weight"):
        integer_model.Model(tmp_path)
    save_file(raw, str(tmp_path / "model.safetensors"))
    config = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**config, "mlp_only_layers": [0]}))
    with pytest.raises(ValueError, match="mlp_only_layers"):
        integer_model.Model(tmp_path)


def test_of_experts_scored_alike_the_lower_numbered_is_chosen():
    """Nothing else says which of two experts with the same score a position goes through; two engines have to
    choose alike, so the spec says it, and the original computed here chooses the same way."""
    scores = torch.tensor([[3, 7, 7, 7, 1], [0, 0, 0, 0, 0], [5, 4, 5, 4, 5]])
    assert integer_spec.Mixture(5, 2, None).choose(scores).tolist() == [[1, 2], [0, 1], [0, 2]]
    assert integer_model.Mixture(type("Where", (), {"experts": 5})(), 2, None).choose(scores.double()).tolist() == [[1, 2], [0, 1], [0, 2]]


def test_the_chosen_experts_weights_are_their_softmax():
    """The weights of a position's chosen experts, to 16 bits, against the softmax of their scores."""
    reference = type("Ref", (), {"a": {"exp": torch.floor(torch.exp(-torch.arange(2561, dtype=torch.float64) / 128) * 2.0**16 + 0.5).to(torch.int64)}})()
    fine = 10
    real = torch.tensor([[1.5, 1.25, -0.5, 0.0], [3.0, 3.0, 3.0, 3.0], [9.0, -9.0, 0.0, 1.0]], dtype=torch.float64)
    whole, every = torch.round(real * 2**fine).to(torch.int64), torch.arange(4).repeat(3, 1)
    weights = integer_spec.softmax_of_chosen(reference, whole, every, fine)
    assert float((weights.double() / 2**16 - torch.softmax(real, -1)).abs().max()) < 2e-3
    assert bool(((weights.sum(-1) - 2**16).abs() < 2**16 // 256).all())
    # of two of the four: their own softmax, or what they have of the softmax over all four
    two = torch.tensor([[0, 2], [1, 3], [3, 0]])
    assert float((integer_spec.softmax_of_chosen(reference, whole, two, fine).double() / 2**16 - torch.softmax(torch.gather(real, 1, two), -1)).abs().max()) < 2e-3
    assert float((integer_spec.softmax_of_all(reference, whole, two, fine).double() / 2**16 - torch.gather(torch.softmax(real, -1), 1, two)).abs().max()) < 2e-3


def checked_by_every_way(arrays, lib, pool):
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        model = loaded(arrays, lib, pool, way, handle, from_=1)
        model.tally()
        results = engine.checked(model, arrays, reference, SHORT, LONG, threads=THREADS)
        different = [what for what, same in results if not same]
        assert not different, f"{way.name if way else 'own'}: {different}"
        done = {how for how, count in model.tally().items() if count}
        assert done == set(model.goes.values()), "the products did not go the ways the model was loaded with"


@pytest.mark.parametrize("name", MIXTURES)
def test_every_step_of_a_mixture_is_the_references_by_every_way(exported_mixture, lib, pool, name):
    """The router's scores, what the chosen experts made, and everything around them, at every position: read a
    token at a time (each expert given one position), in one call (each given all that chose it, a few or many)
    and in calls of every size; the router and an expert's last product on their own of the largest values."""
    checked_by_every_way(exported_mixture[name], lib, pool)


@pytest.mark.parametrize("name", MIXTURES)
def test_every_step_of_a_mixture_without_vector_instructions(exported_mixture, name):
    plain = engine.build(plain=True)
    arrays = exported_mixture[name]
    results = engine.checked(loaded(arrays, plain, None), arrays, integer_spec.Reference(arrays), SHORT, LONG, threads=(1, 2))
    assert not [what for what, same in results if not same]


@pytest.mark.parametrize("name", [name for name, (run, _, _) in MIXTURES.items() if run == 16])
def test_experts_scored_alike_are_chosen_alike_by_the_engine(exported_mixture, lib, pool, name):
    """Three experts given the same router row score the same at every position, so which of them a position goes
    through is the rule's to say (the lower-numbered), wherever they are the best or tie for the last place."""
    arrays = dict(exported_mixture[name])
    for layer in range(LAYERS):
        w, f = arrays[f"{layer}.route.w"].copy(), arrays[f"{layer}.route.f"].copy()
        w[[1, 4]], f[[1, 4]] = w[3], f[3]
        arrays[f"{layer}.route.w"], arrays[f"{layer}.route.f"] = w, f
    reference = integer_spec.Reference(arrays)
    reference.feed.picked = []
    with torch.no_grad():
        reference.forward(LONG[:120])
    picked = torch.cat(reference.feed.picked)
    assert bool(((picked == 1).any(-1) & ~(picked == 3).any(-1)).any()) and not bool((picked == 4).any())  # the lower two of the three, never the third
    checked_by_every_way(arrays, lib, pool)


@pytest.mark.parametrize("name", [name for name, (run, _, _) in MIXTURES.items() if run != 16])
def test_scores_past_their_limit_are_cut_off_before_the_experts_are_chosen(exported_mixture, lib, pool, name):
    """A router whose scores run past 16 bits: they are cut off at the limit first, and experts cut off alike are
    then scored alike (those left out too, where every expert's score goes into the chosen ones' weights). The
    engine's products do not cut off; whoever reads them does."""
    arrays = dict(exported_mixture[name])
    arrays["route.f"] = arrays["route.f"] + 7
    reference = integer_spec.Reference(arrays)
    reference.seen = []
    with torch.no_grad():
        reference.forward(SHORT, at=list(range(len(SHORT))))
    routed = torch.stack([value for what, value in reference.seen if what.endswith("routed")])
    assert float((routed.abs() == integer_spec.TOP).float().mean()) > 0.2
    assert bool(((routed == integer_spec.TOP).sum(-1) > CHOSEN).any())  # more of them at the limit than a position goes through
    checked_by_every_way(arrays, lib, pool)


@pytest.mark.parametrize("name", MIXTURES)
def test_what_a_mixtures_layer_takes_is_known_before_it_is_held(exported_mixture, lib, pool, name):
    """A device is given a model by what its pieces will take: for a layer of experts too, that is worked out from
    the sizes alone and is what the layer then takes."""
    arrays = exported_mixture[name]
    for way, handle in ways_for(lib, arrays):
        model = engine.Whole(arrays, lib, 1, way=way, handle=handle, from_=1, pool=pool, pieces=[])
        for piece in (0, LAYERS - 1):
            before = model.room_for(piece)
            model.hold(piece)
            assert before == model.held(piece) > 3 * EXPERTS * EXPERT_INNER * WIDTH


def test_what_an_expert_makes_past_the_limit_is_cut_off_before_it_is_weighted(exported_mixture, lib, pool):
    """An expert whose last product runs past the limit its sums are cut off at, which is some bits past what the
    stream holds (here: its rows' scales moved): its sums are cut off there, finer than the stream as they are,
    and only then counted for what the expert counts. Sums past the stream's own limit and within that one are
    not cut off: an expert counts for a share of what it makes."""
    arrays = dict(exported_mixture["a mixture, runs of 16"])
    within = dict(arrays)
    for layer in range(LAYERS):
        for expert in range(EXPERTS):
            arrays[f"{layer}.e{expert}.down.f"] = arrays[f"{layer}.e{expert}.down.f"] - 5 - integer_spec.REACH
            within[f"{layer}.e{expert}.down.f"] = within[f"{layer}.e{expert}.down.f"] - 5
    reference = integer_spec.Reference(within)
    reference.cut, reference.seen = {}, []
    with torch.no_grad():
        reference.forward(SHORT)
    made = torch.cat([value.flatten() for what, value in reference.seen if what.endswith("mixture")])
    assert reference.cut.get("an expert's sums", [0])[0] == 0 and float((made.abs() > integer_spec.STREAM).double().mean()) > 0.01  # (past the stream's limit, and whole)
    checked_by_every_way(within, lib, pool)
    reference = integer_spec.Reference(arrays)
    reference.cut = {}
    with torch.no_grad():
        reference.forward(SHORT)
    cut, of = reference.cut["an expert's sums"]
    assert 0.05 < cut / of < 0.95
    checked_by_every_way(arrays, lib, pool)


@pytest.mark.parametrize("name", [name for name, (_, _, named) in MIXTURES.items() if named])
def test_the_other_family_of_mixtures_as_whole_numbers(exported_mixture, tmp_path, name):
    """Experts named apart, the chosen ones counted for what each has of the softmax over all (so they add up to
    less than 1), and an expert every position goes through, counted for the sigmoid of its own score: every sum
    exact, a position's result its own, and the experts and tokens the original chooses."""
    arrays = exported_mixture[name]
    assert list(arrays["moe"]) == [EXPERTS, CHOSEN, 1, 1] and arrays["0.shared.gate.w"].shape == (SHARED_INNER, WIDTH) and arrays["0.share.w"].shape == (1, WIDTH)
    assert arrays["sigmoid"][integer_spec.TOP] == 2**15 and arrays["sigmoid"][0] == 0 and arrays["sigmoid"][-1] == 2**16
    random_mixture(tmp_path, named=True)
    model, plain = integer_model.Model(tmp_path), integer_model.How("as the library computes it")
    with torch.no_grad():
        reference = integer_spec.Reference(arrays)
        reference.checking, reference.seen = True, []
        whole = reference.forward(SHORT, at=list(range(len(SHORT))))
        assert reference.checked > 0
        reference.checking = False
        weights = integer_spec.softmax_of_all(reference, next(value for what, value in reference.seen if what == "0 routed"), torch.arange(CHOSEN).repeat(len(SHORT), 1),
                                              int(arrays["route.f"][0]))
        assert bool((weights.sum(-1) < 2**16).all())  # the two lowest-numbered experts never have all of it
        reference.seen = None
        for count in (1, 7, len(SHORT)):
            assert torch.equal(reference.forward(SHORT[:count])[0], whole[count - 1])
        reference.feed.picked, model.feed.picked = [], []
        reference.forward(LONG[:120])
        original = model.forward(LONG[:120], plain)
        alike = [float(((mine[:, :, None] == theirs[:, None, :]).any(-1).sum(-1) == CHOSEN).float().mean()) for mine, theirs in zip(reference.feed.picked, model.feed.picked)]
        assert min(alike) > 0.9, alike
        assert int(original[0].argmax()) in reference.forward(LONG[:120])[0].topk(3).indices.tolist()


def test_a_shared_experts_score_and_sums_past_their_limits_are_cut_off(exported_mixture, lib, pool):
    """The expert every position goes through: the score it is counted by, run past 16 bits, is cut off before its
    sigmoid is read; and its sums, run past the limit an expert's sums are cut off at, before they are counted."""
    arrays = dict(exported_mixture["a mixture named apart with a shared expert, runs of 16"])
    for layer in range(LAYERS):
        arrays[f"{layer}.share.f"] = arrays[f"{layer}.share.f"] - 5
        arrays[f"{layer}.shared.down.f"] = arrays[f"{layer}.shared.down.f"] - 5 - integer_spec.REACH
    reference = integer_spec.Reference(arrays)
    reference.cut = {}
    with torch.no_grad():
        reference.forward(SHORT)
    assert 0.05 < reference.cut["share"][0] / reference.cut["share"][1] < 0.95
    assert 0.05 < reference.cut["an expert's sums"][0] / reference.cut["an expert's sums"][1] < 0.95
    checked_by_every_way(arrays, lib, pool)


def test_the_number_drawn_for_a_position_and_the_table_of_weights_are_what_is_written_down():
    """Choosing by chance stands on two things every device has to have the same: the number drawn for a position,
    and the weight of a score under the best. The first is Philox4x32 of ten rounds, set against the three answers
    its authors publish and against numbers kept here for this layout of key and counter. The second is a table
    made by whole numbers alone: kept here by its length and a hash of it, within half a unit of exp everywhere."""
    import hashlib
    import math

    for counter, key, answer in (((0, 0, 0, 0), (0, 0), "6627e8d5 e169c58d bc57ac4c 9b00dbd8"),
                                 ((0xFFFFFFFF,) * 4, (0xFFFFFFFF,) * 2, "408f276d 41c83b0e a20bc7c6 6d5451fd"),
                                 ((0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344), (0xA4093822, 0x299F31D0), "d16cfe09 94fdcceb 5001e420 24126ea1")):
        assert " ".join(f"{word:08x}" for word in integer_spec.philox(counter, key)) == answer
    assert [integer_spec.drawn(seed, position) for seed, position in ((0, 0), (1, 0), (2**53 - 1, 2047))] == [0x6627E8D5E169C58D, 0xE3E80670E50A0EBC, 0xE0CF9FA4ACAEC444]
    table = integer_spec.weights()
    assert len(table) == 116405 and table[0] == 2**integer_spec.WEIGHT and table[-1] == 1
    assert hashlib.sha256(b"".join(weight.to_bytes(8, "little") for weight in table)).hexdigest()[:16] == "add6c34154d57e00"
    assert max(abs(weight - 2**integer_spec.WEIGHT * math.exp(-x / 2**integer_spec.LOGIT)) for x, weight in enumerate(table)) <= 0.5 + 1e-3
    assert [integer_spec.temperature_of(given) for given in (0.7, 1.0, 1e-9, 0.00048828125, 0.00146484375, 2)] == [717, 1024, 1, 1, 2, 2048]  # halves upward


def test_a_token_is_drawn_as_often_as_its_weight_says_and_where_the_running_total_says():
    """The token drawn is the first whose running total of weights is above the drawn number's share of the total.
    Exactly: a number at the edge between two tokens draws the second, one under it the first; a token of no
    weight is never drawn; tokens of equal weight are drawn equally. And over many positions each token comes
    about as often as its weight's share."""
    made = torch.Generator().manual_seed(9)
    row = [int(score) for score in torch.randint(-20000, 20000, (40,), generator=made)]
    row[3] = row[17] = max(row)  # two best
    row[9] = max(row) - 200000  # far past anything that weighs
    temperature, table = integer_spec.temperature_of(0.8), integer_spec.weights()
    weight = [table[x] if (x := ((max(row) - score) * 2048 + temperature) // (2 * temperature)) < len(table) else 0 for score in row]
    assert weight[9] == 0 and weight[3] == weight[17] == 2**integer_spec.WEIGHT
    total, running = sum(weight), 0
    for token, own in enumerate(weight):
        if own:
            first = -(-running * 2**64 // total)  # the least number whose share of the total is this token's first unit
            assert integer_spec.sampled(row, temperature, first) == token
            assert first == 0 or integer_spec.sampled(row, temperature, first - 1) < token
        running += own
    assert integer_spec.sampled(row, temperature, 2**64 - 1) == max(token for token, own in enumerate(weight) if own)
    counts, draws = [0] * len(row), 20000
    for position in range(draws):
        counts[integer_spec.sampled(row, temperature, integer_spec.drawn(77, position))] += 1
    assert counts[9] == 0 and max(abs(count / draws - own / total) for count, own in zip(counts, weight)) < 0.012  # (four standard deviations of the commonest)


def test_the_best_few_and_the_share_of_the_chance_leave_tokens_out_before_the_draw():
    """Asked for the best few, exactly so many stay, the lower number of equals; asked for a share of the chance,
    the shortest run of the best that carries it, the token that reaches it included; the draw among those that
    stayed goes by the tokens' numbers. Asking for all of them, or for the whole chance, changes no draw."""
    made = torch.Generator().manual_seed(4)
    row = [int(score) for score in torch.randint(-9000, 9000, (60,), generator=made)]
    row[5] = row[41] = row[12] = sorted(row)[-4]  # equals from the fourth best on (with the one that was the fourth)
    temperature, numbers = integer_spec.temperature_of(0.7), [integer_spec.drawn(3, position) for position in range(400)] + [0, 2**64 - 1]
    plain = [integer_spec.sampled(row, temperature, u) for u in numbers]
    assert [integer_spec.sampled(row, temperature, u, top_k=len(row), top_p=2**integer_spec.TOP_P) for u in numbers] == plain
    assert [integer_spec.sampled(row, temperature, u, top_k=10**9) for u in numbers] == plain
    standing = sorted(range(len(row)), key=lambda token: (-row[token], token))
    assert standing[3:7] == [5, 12, 39, 41]
    for few in (1, 4, 5, 6, 7, 20):
        stayed = integer_spec.stays(row, temperature, top_k=few)
        assert [token for token, _ in stayed] == sorted(standing[:few])
        assert {integer_spec.sampled(row, temperature, u, top_k=few) for u in numbers} <= set(standing[:few])
    assert {integer_spec.sampled(row, temperature, u, top_k=1) for u in numbers} == {standing[0]} == {integer_spec.best_of(row)}
    # the share: against the weights worked out here
    table = integer_spec.weights()
    weigh = lambda tokens: [table[x] if (x := ((row[standing[0]] - row[token]) * 2048 + temperature) // (2 * temperature)) < len(table) else 0 for token in tokens]
    for few, share in ((None, 0.95), (20, 0.8), (20, 0.95), (None, 0.0001), (7, 1.0), (None, 0.5)):
        among = standing if few is None else standing[:few]
        own, part = weigh(among), integer_spec.top_p_of(share)
        least, kept = -(-part * sum(own) // 2**integer_spec.TOP_P), 0
        while sum(own[:kept]) < least:
            kept += 1
        stayed = integer_spec.stays(row, temperature, top_k=few, top_p=part)
        assert stayed == sorted(zip(among[:kept], own[:kept])) and kept >= 1
        assert sum(own[:kept - 1]) < least <= sum(own[:kept])  # the one that reaches it stays, and none after
        total, wide = sum(own), 2**integer_spec.TOP_P  # the same by 64-bit numbers alone
        assert least == total // wide * part + -(-(total % wide) * part // wide)
        drawn = [integer_spec.sampled(row, temperature, u, top_k=few, top_p=part) for u in numbers]
        assert set(drawn) <= {token for token, _ in stayed} and drawn[-2] == stayed[0][0] and drawn[-1] == max(token for token, weight in stayed if weight)
    # exactly at the edge: twenty tokens of one score, eight tenths of them
    level = [100] * 20
    assert len(integer_spec.stays(level, temperature, top_p=52428)) == 16 and len(integer_spec.stays(level, temperature, top_p=integer_spec.top_p_of(0.8))) == 17
    assert [token for token, _ in integer_spec.stays(level, temperature, top_p=1)] == [0]
    # among the allowed only: the best few of those, and one allowed is that one
    allowed = [token % 3 == 0 for token in range(len(row))]
    assert [token for token, _ in integer_spec.stays(row, temperature, allowed, top_k=4)] == sorted([token for token in standing if allowed[token]][:4])
    only = [token == 33 for token in range(len(row))]
    assert {integer_spec.sampled(row, temperature, u, only, top_k=20, top_p=1) for u in numbers} == {33}
    assert [integer_spec.top_p_of(share) for share in (1.0, 0.95, 0.8, 0.999995, 1e-9, 2**-17)] == [65536, 62259, 52429, 65535, 1, 1]


def test_what_was_written_costs_a_token_its_penalties():
    """A token written already scores less by the presence penalty once and by the frequency penalty for every
    time; one not written is as it was. With no temperature the best of what that leaves is taken, the first of
    the equals a penalty makes."""
    row = [50, 9000, 9000 - 6144, 8000, -70000, 9000 - 2 * 4096]
    assert integer_spec.penalized(row, []) == integer_spec.penalized(row, [1, 1, 3]) == row  # (no penalty: whatever was written)
    presence, frequency = integer_spec.penalty_of(1.5), integer_spec.penalty_of(1.0)
    assert (presence, frequency, integer_spec.penalty_of(-0.5 / 4096), integer_spec.penalty_of(-2.0), integer_spec.penalty_of(0.1)) == (6144, 4096, 0, -8192, 410)
    once = integer_spec.penalized(row, [1], presence)
    assert once == [50, 9000 - 6144, 9000 - 6144, 8000, -70000, 9000 - 8192] and integer_spec.best_of(once) == 3
    assert integer_spec.best_of(integer_spec.penalized(row, [1, 3], presence)) == 1  # two equals now: the lower number
    assert integer_spec.penalized(row, [1, 1, 3], 0, frequency) == [50, 9000 - 8192, 9000 - 6144, 8000 - 4096, -70000, 9000 - 8192]
    assert integer_spec.penalized(row, [4, 4, 4], presence, frequency)[4] == -70000 - 6144 - 3 * 4096
    assert integer_spec.penalized(row, [0], -presence)[0] == 50 + 6144  # one under 0 makes what was written likelier
    many = integer_spec.penalized([2**31 - 1, -(2**31)], [1] * 2**18, 2**15, 2**15)  # the widest these come: within 64 bits
    assert many == [2**31 - 1, -(2**31) - 2**15 - 2**33]
    temperature = integer_spec.temperature_of(1.0)
    drawn = {integer_spec.sampled(integer_spec.penalized(row, [1, 1, 1, 1, 1, 1, 1, 1], presence, frequency), temperature, integer_spec.drawn(5, position), top_k=2)
             for position in range(300)}
    assert drawn == {2, 3}  # the best few are the best after the penalties


def a_model_with_layers_of_two_kinds(directory, tied=False, kinds=None, value_heads=4, experts=0, as_given_out=False, value_wide=24, inner=(24, 40), width=64, feeds=96):
    """A small random model of the kind whose layers are of two kinds (three that keep a matrix to one of
    attention with a gate, or as ``kinds`` says layer by layer), made and saved by the library; skipped where the
    library is not there or has no such model. Every gain and every number a head keeps for itself is moved off
    what it starts as. ``experts``: with so many experts to a layer (two to a position, and one more every
    position goes through), in place of one feed-forward step. ``as_given_out``: saved with a layer's experts
    all in two arrays, as such models are given out (the library, saving one, names every expert on its own)."""
    transformers = pytest.importorskip("transformers")
    feed = dict(moe_intermediate_size=inner[0], shared_expert_intermediate_size=inner[1], num_experts=experts, num_experts_per_tok=2) if experts else dict(intermediate_size=feeds)
    try:
        config = transformers.AutoConfig.for_model(
            "qwen3_5_moe_text" if experts else "qwen3_5_text", vocab_size=VOCAB, hidden_size=width, num_hidden_layers=len(kinds) if kinds else 8, num_attention_heads=4,
            num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=value_heads, linear_key_head_dim=16, linear_value_head_dim=value_wide,
            linear_conv_kernel_dim=4, tie_word_embeddings=tied, max_position_embeddings=512, **feed, **({"layer_types": kinds} if kinds else {}))
    except (KeyError, ValueError):
        pytest.skip("this library has no model with layers of two kinds")
    torch.manual_seed(3)
    theirs = transformers.AutoModelForCausalLM.from_config(config).eval()
    with torch.no_grad():
        for name, value in theirs.named_parameters():
            if value.ndim == 1:
                value.add_(torch.randn_like(value) * 0.3)
            elif "embed_tokens" not in name and "lm_head" not in name:
                value.mul_(4)  # weights as they start are so small that every layer adds next to nothing
    if as_given_out:
        from safetensors.torch import save_file

        config.save_pretrained(directory)
        save_file({name: value.detach().contiguous() for name, value in theirs.state_dict().items()}, str(pathlib.Path(directory) / "model.safetensors"))
    else:
        theirs.save_pretrained(directory)
    return theirs


@pytest.mark.parametrize("tied, experts, as_given_out", [(False, 0, False), (True, 0, False), (False, 6, False), (False, 6, True)],
                         ids=["scores against a table of their own", "scores against the token table", "a mixture of experts, each named on its own",
                              "a mixture of experts, all in two arrays"])
def test_a_model_with_layers_of_two_kinds_is_read_as_the_library_computes_it(tmp_path, tied, experts, as_given_out):
    """Texts shorter and longer than the 64 positions the library reads at a time in the layers that keep a matrix
    (it arranges the sums another way there; the reading takes every position in turn): the scores of every
    position are the library's, to what its 32-bit floating point rounds. Also where every layer's feed-forward
    step is a mixture of experts, kept all in two arrays of the layer's, with one more every position goes through."""
    theirs = a_model_with_layers_of_two_kinds(tmp_path, tied, experts=experts, as_given_out=as_given_out)
    mine, plain = integer_model.Model(tmp_path), integer_model.How("as the library computes it")
    kinds = [type(mixer).__name__ for mixer in mine.mix]
    assert kinds == ["GatedDelta", "GatedDelta", "GatedDelta", "GatedAttention"] * 2 and mine.head == 32 and mine.left_out == {"visual.": 0, "mtp.": 0}
    if experts:
        where = mine.feed.where
        assert (type(where).__name__, where.experts, where.inner, where.shared, mine.feed.chosen) == ("StackedWithShared" if as_given_out else "PerExpert", 6, 24, True, 2)
        assert mine.feed.mixing.name == "softmax of the chosen"
    with torch.no_grad():
        for count in (1, 5, 64, 65, 150):
            text = tokens(count, 40 + count)
            want = theirs(torch.tensor([text])).logits[0].double()
            got = mine.forward(text, plain, at=list(range(count)))
            assert got.shape == want.shape and float(want.std()) > 0.05, "scores that hardly differ would agree whatever was computed"
            assert float((got - want).abs().max()) < 2e-4 * max(1.0, float(want.abs().max())), count


def test_what_a_model_with_layers_of_two_kinds_is_not_read_for_is_said_or_refused(tmp_path):
    """What reads pictures and the layers for guessing several tokens are left out, and counted; any other tensor
    nothing reads, or a kind of layer that is not known, is refused; and such a model is computed only as the
    library computes it."""
    from safetensors.torch import load_file, save_file

    a_model_with_layers_of_two_kinds(tmp_path)
    held = load_file(tmp_path / "model.safetensors")
    save_file({**held, "model.visual.blocks.0.attn.qkv.weight": torch.zeros(3, 3), "mtp.fc.weight": torch.zeros(2, 2), "mtp.norm.weight": torch.zeros(2)}, tmp_path / "model.safetensors")
    model = integer_model.Model(tmp_path)
    assert model.left_out == {"visual.": 1, "mtp.": 2}
    with pytest.raises(NotImplementedError, match="as the library computes it"):
        model.forward(SHORT, integer_model.How("weights in whole numbers", weights=8))
    save_file({**held, "model.layers.0.linear_attn.another.weight": torch.zeros(2, 2)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="not read here"):
        integer_model.Model(tmp_path)
    save_file(held, tmp_path / "model.safetensors")
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    for change, refused in (({"layer_types": ["linear_attention", "something_else"] + said["layer_types"][2:]}, "kind of layer not computed here"),
                            ({"output_gate_type": "sigmoid"}, "output_gate_type = 'sigmoid'"), ({"hidden_act": "gelu"}, "hidden_act"),
                            ({"attn_output_gate": False}, "attn_output_gate = False"),
                            ({"rope_parameters": {**said["rope_parameters"], "rope_type": "yarn"}}, "rope_type = 'yarn'")):
        (tmp_path / "config.json").write_text(json.dumps({**said, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match=refused):
            integer_model.Model(tmp_path)


def test_a_model_is_recognised_by_the_family_it_names_and_by_nothing_else(tmp_path):
    """Which keys a configuration happens to have decides nothing: a family this does not compute is refused by its
    name, even where its configuration reads like one that is computed (another family's ``layer_types`` names
    "full_attention" too, and means attention with no gate by it)."""
    random_weights(tmp_path)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert isinstance(integer_model.Model(tmp_path).family, integer_model.AttentionThroughout)
    kinds = ["sliding_attention", "full_attention"] * (LAYERS // 2) + ["full_attention"] * (LAYERS % 2)
    for change, refused in (({"model_type": None}, "does not say what kind of model"),
                            ({"model_type": "gemma4_unified_text"}, "a kind not computed here: 'gemma4_unified_text'"),
                            ({"model_type": "gemma4_unified", "text_config": {**said, "model_type": "gemma4_unified_text", "layer_types": kinds}}, "not computed here: 'gemma4_unified_text'"),
                            ({"model_type": "qwen3_5", "text_config": {**said, "model_type": "glm4_moe_lite"}}, "not computed here: 'glm4_moe_lite'"),
                            ({"layer_types": ["full_attention"] * LAYERS}, "which its family has none of"),
                            ({"model_type": "qwen3_5_text"}, "does not name its layers' kinds")):
        (tmp_path / "config.json").write_text(json.dumps({key: value for key, value in {**said, **change}.items() if value is not None}), encoding="utf-8")
        with pytest.raises(ValueError, match=refused):
            integer_model.Model(tmp_path)
    two, plain = integer_model.FAMILIES["qwen3_5_text"], integer_model.FAMILIES["qwen2"]
    assert integer_model.family_of({"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text"}}) is two
    assert integer_model.family_of({"model_type": "qwen3_5", "text_config": {"hidden_size": 8}}) is integer_model.FAMILIES["qwen3_5"]  # a text part that names none: the top's
    assert integer_model.family_of({"model_type": "qwen2"}) is plain and plain.gains_over_one is False and two.gains_over_one is True


# A small random model of the kind after the one with layers of two kinds (Qwen4-35B-A3B's and
# Qwen3.8-Flash-Next's structure) with the scores the library gives it, made once (``made_by.py`` beside it says how:
# the library's releases did not have the kind yet).
SEVERAL_STREAMS = pathlib.Path(__file__).parent / "qwen4_small"


def with_several_streams(directory, **said):
    """That model's files copied to ``directory``, its configuration changed by ``said`` (None: the key taken out)."""
    import shutil

    shutil.copy(SEVERAL_STREAMS / "model.safetensors", directory / "model.safetensors")
    config = {**json.loads((SEVERAL_STREAMS / "config.json").read_text(encoding="utf-8")), **said}
    (directory / "config.json").write_text(json.dumps({key: value for key, value in config.items() if value is not None}), encoding="utf-8")
    return directory


def the_librarys_scores():
    import numpy as np

    held = np.load(SEVERAL_STREAMS / "scores.npz")
    return {name: (text, torch.tensor(held[name]).double()) for name, text in json.loads((SEVERAL_STREAMS / "texts.json").read_text(encoding="utf-8")).items()}


def test_a_model_with_several_streams_to_a_position_is_the_librarys():
    """Four streams mixed before every step and each added to after it, a table read by a token and those before it,
    attention over the positions chosen for it, the gate of a layer that keeps a matrix through a sigmoid: the
    scores at every position are the library's, for texts short of what attention may look at (19 positions here)
    and past it, with an end-of-text token in the middle. Only as the library computes it."""
    model, plain = integer_model.Model(SEVERAL_STREAMS), integer_model.How("as the library computes it")
    assert isinstance(model.streams, integer_model.SeveralStreams) and [bool(table) for table in model.tables] == [False, True, False, False]
    for name, (text, want) in the_librarys_scores().items():
        got = model.forward(text, plain, at=list(range(len(text))))
        assert got.shape == want.shape and float(want.std()) > 0.05, "scores that hardly differ would agree whatever was computed"
        assert float((got - want).abs().max()) < 2e-5 * max(1.0, float(want.abs().max())), name
    with pytest.raises(NotImplementedError, match="as the library computes it"):
        model.forward([9, 20, 31], integer_model.How("weights in whole numbers", weights=8))
    for part in (lambda how: model.streams.begun(model, torch.zeros(1, 64, dtype=torch.float64), how), lambda how: model.tables[1].forward(model, 1, None, [9], how, model.streams)):
        with pytest.raises(NotImplementedError, match="as the library computes it"):  # each part says so itself
            part(integer_model.How("weights in whole numbers", weights=8))


def test_each_part_of_a_model_with_several_streams_counts_in_its_scores(tmp_path):
    """The scores would not be the library's with any of these changed: attention looking at every position (a
    budget no text reaches; a text short of the budget is not touched), another token taken for the end of text
    (what is missing before a text's first tokens counts as that token, so every text is touched), the gate through
    the other curve, the chosen experts' weights not made to add up to 1."""
    plain, theirs = integer_model.How("as the library computes it"), the_librarys_scores()

    def farthest(name, **said):
        text, want = theirs[name]
        return float((integer_model.Model(with_several_streams(tmp_path, **said)).forward(text, plain, at=list(range(len(text)))) - want).abs().max())

    assert farthest("70") < 2e-5 and farthest("19", indexer_budget=64) < 2e-5  # short of the budget, every position is looked at either way
    assert farthest("70", indexer_budget=64) > 1e-3 and farthest("21", indexer_budget=64) > 1e-4
    assert farthest("19", eos_token_id=3, bos_token_id=3) > 1e-3 and farthest("40", eos_token_id=3, bos_token_id=3) > 1e-3
    assert farthest("3", output_gate_type="silu") > 1e-3
    assert farthest("3", norm_topk_prob=False) > 1e-3


def test_a_model_with_several_streams_as_it_is_given_out_is_read_the_same(tmp_path):
    """The models of this kind that are given out say what reads text in a part of their configuration, name its
    tensors under a part of their own, call their attention "full_attention" (the library, saving one, says
    "indexed_attention"), and say neither the seed their tables' rows are found by nor whether the chosen experts'
    weights add up to 1. The scores are the same. What reads pictures and the layers for guessing several tokens
    are left out, and counted."""
    from safetensors.torch import load_file, save_file

    said = json.loads((SEVERAL_STREAMS / "config.json").read_text(encoding="utf-8"))
    kinds = ["full_attention" if kind == "indexed_attention" else kind for kind in said["layer_types"]]
    with_several_streams(tmp_path)
    held = load_file(tmp_path / "model.safetensors")
    save_file({**{key.replace("model.", "model.language_model.", 1) if key.startswith("model.") else key: value for key, value in held.items()},
               "model.visual.blocks.0.attn.qkv.weight": torch.zeros(3, 3), "mtp.fc_hidden.weight": torch.zeros(2, 2)}, tmp_path / "model.safetensors")
    text_part = {key: value for key, value in {**said, "layer_types": kinds, "model_type": "qwen4_moe_text"}.items() if key not in ("seed", "norm_topk_prob", "split_ngram_parts")}
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "vision_config": {"depth": 2}, "text_config": text_part}), encoding="utf-8")
    model, plain = integer_model.Model(tmp_path), integer_model.How("as the library computes it")
    assert model.left_out == {"visual.": 1, "mtp.": 1}
    for name in ("3", "40"):
        text, want = the_librarys_scores()[name]
        assert float((model.forward(text, plain, at=list(range(len(text)))) - want).abs().max()) < 2e-5, name


def test_the_rows_of_a_table_are_found_by_whole_numbers_that_follow_from_what_the_model_says(tmp_path):
    """The odd numbers a token and the ones before it are multiplied by, and the primes that are the heads' rows,
    are made from the model's own account of itself; for the model given out (Qwen4-35B-A3B) they are the numbers
    its files carry. A model's files that carry other numbers than its configuration gives are refused: the rows
    read would be other rows, and nothing would show it."""
    assert integer_model.odd_numbers_of_places(248320, 3, 0, 1234) == [23703573157769, 20109073645365, 8052911324071]
    assert integer_model.primes_from(10_000_000, 16) == [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229,
                                                           10000247, 10000253, 10000261, 10000271, 10000303, 10000339]
    assert all(number % 2 == 1 and 248319 * number < 2**63 for number in integer_model.odd_numbers_of_places(248320, 3, 0, 1234))
    assert integer_model.odd_numbers_of_places(248320, 3, 1, 1234) == [3352040966061, 19752442147475, 10742103100073]  # a second table's, as the library makes them
    assert integer_model.odd_numbers_of_places(150, 3, 0, 1234) == [45127795511253869, 17200026167610081, 43784898443810683]
    assert integer_model.primes_from(300, 8) == [307, 311, 313, 317, 331, 337, 347, 349] and integer_model.primes_from(2, 4) == [2, 3, 5, 7]
    table = integer_model.Model(SEVERAL_STREAMS).tables[1]
    assert table.sizes == integer_model.primes_from(300, 4) and table.starts == [0, 307, 307 + 311, 307 + 311 + 313] and all(number > 2**53 for number in table.by)
    plain = integer_model.How("as the library computes it")
    for said, refused in (({"seed": 1235}, "layer_multipliers"), ({"ngram_vocab_size_base": 290}, "ngram_heads_vocab_sizes"), ({"ngram_vocab_size_base": 1000}, "rows")):
        with pytest.raises(ValueError, match=refused):
            integer_model.Model(with_several_streams(tmp_path, **said)).forward([9, 20, 31], plain)


def test_the_tokens_before_do_not_reach_across_the_end_of_a_text():
    """Which rows a position reads: by the token and the one before it (the first half of the heads), by it and the
    two before (the second half). The tokens before are not taken from across an end-of-text token, nor from before
    the text: there they count as that token. So what follows an end of text reads the rows it would read at the
    start of a text; the end-of-text token itself still reads by what came before it; and the third token of a text
    reads by both before it."""
    model = integer_model.Model(SEVERAL_STREAMS)
    table, end = model.tables[1], 7
    rows = lambda text: table.which(model, text)  # noqa: E731
    whole, alone = rows([20, 31, end, 42, 53, 64]), rows([42, 53, 64])
    assert torch.equal(whole[3:], alone) and whole.shape == (6, 4)
    assert not torch.equal(whole[2], rows([end])[0]) and not torch.equal(whole[2, :2], rows([99, end])[1, :2])  # by the tokens before it
    assert torch.equal(rows([31, 42, 53])[2, :2], rows([99, 42, 53])[2, :2]) and not torch.equal(rows([31, 42, 53])[2, 2:], rows([99, 42, 53])[2, 2:])
    assert torch.equal(rows([42])[0], rows([end, 42])[1]) and torch.equal(rows([42])[0], rows([end, end, 42])[2])  # nothing before is the end-of-text token before
    assert all(int(table.starts[head]) <= int(whole[at, head]) < int(table.starts[head]) + int(table.sizes[head]) for at in range(6) for head in range(4))
    by, sizes, starts = table.by, table.sizes, table.starts  # ... and the rows are these whole numbers
    assert whole[1].tolist() == [(31 * by[0] ^ 20 * by[1]) % sizes[head] + starts[head] for head in (0, 1)] + [(31 * by[0] ^ 20 * by[1] ^ end * by[2]) % sizes[head] + starts[head] for head in (2, 3)]


def test_of_groups_scored_alike_the_earlier_are_looked_at(tmp_path):
    """Where every group scores the same (here: the matrix that makes the small queries and keys is nothing, so
    every score is 0), a position past the budget looks at the earliest groups, as the library's own choosing does
    when it is told to be exact, and at the positions of the group not yet full. A position that fills a group has
    that group scored with the others: scored alike, it is the latest and is left out, and the position does not
    look at itself. (Run on the library's function with scores all 0, groups of 4 and a budget of 2 groups: the
    12th position looked at the first 8 and nothing else.)"""
    from safetensors.torch import load_file, save_file

    with_several_streams(tmp_path)
    held = load_file(tmp_path / "model.safetensors")
    name = "model.layers.3.self_attn.indexer.index_qk_proj.weight"
    save_file({**held, name: torch.zeros_like(held[name])}, tmp_path / "model.safetensors")
    model = integer_model.Model(tmp_path)
    chosen, count = model.mix[3].chosen, 30
    assert (chosen.budget, chosen.group) == (16, 4)
    seen = chosen.seen(model, 3, torch.randn(count, 64, dtype=torch.float64), torch.arange(count), 8, 10000.0)
    for at in range(count):
        filled = (at + 1) // 4
        if filled * 4 <= 16:
            want = set(range(at + 1))  # short of the budget: every position so far
        else:
            want = set(range(16)) | set(range(filled * 4, at + 1))  # the four earliest groups, and the group not yet full
        assert set(torch.nonzero(seen[at]).reshape(-1).tolist()) == want, at
    assert bool(seen[18, 18]) and not bool(seen[19, 19]) and not bool(seen[19, 16]) and bool(seen[20, 20]) and not bool(seen[20, 19])  # the 20th position fills the fifth group


def test_a_model_with_several_streams_is_the_same_read_from_a_file_of_blocks(tmp_path):
    """A GGUF file of such a model (the file calls it "qwen4exp") gives every tensor the original's files give,
    under the original's names and in its shapes: the narrow matrix and the rows that say how much goes back taken
    apart again, the gains with the one taken off, the queries and the key that positions are chosen by as one
    matrix, the table as one piece where the original has several, and the whole numbers its rows are found by,
    which the file says of itself. With nothing in the file kept in fewer bits, the scores are the library's. A
    file that does not say those numbers is read the same (they follow from the original's configuration); one
    that says other numbers is refused."""
    from gguf_files import a_gguf_of_several_streams

    said, plain = json.loads((SEVERAL_STREAMS / "config.json").read_text(encoding="utf-8")), integer_model.How("as the library computes it")
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of_several_streams(SEVERAL_STREAMS, tmp_path / "model.gguf", kinds={"": "F32"})), said)
    files = integer_model.Files(SEVERAL_STREAMS)
    pieces = {name for name in files.shapes if ".ngram_embedding." in name}
    assert {name: tuple(shape) for name, shape in source.shapes.items() if ".ngram_embedding." not in name} == {name: shape for name, shape in files.shapes.items() if name not in pieces}
    assert source.shapes["layers.1.ple.ple_embedding.ngram_embedding.weight"] == (sum(files.shapes[name][0] for name in pieces), 16)
    for name in ("layers.0.attn_hyper_connection.block_inject_weight.weight", "layers.2.mlp_hyper_connection.input_mix_weight_down.weight", "layers.3.self_attn.indexer.index_qk_proj.weight",
                 "layers.3.self_attn.indexer.k_layernorm.weight", "layers.1.ple.norm_conv.weight", "layers.1.ple.conv1d.weight", "hyper_connection_mixer.hc_norm.weight",
                 "layers.1.ple.ple_embedding.layer_multipliers", "layers.1.ple.ple_embedding.ngram_heads_offsets"):
        mine, theirs = source.read(name), files.read(name)
        assert mine.dtype == theirs.dtype and mine.shape == theirs.shape and float((mine - theirs).abs().max()) < 1e-6, name
    assert torch.equal(source.rows("layers.1.ple.ple_embedding.ngram_embedding.weight", [0, 500, 311, 1247]),
                       torch.cat([files.read(name) for name in sorted(pieces, key=lambda name: int(name.split("shard_")[1].split(".")[0]))])[[0, 500, 311, 1247]])
    model = integer_model.Model(source)
    assert not any(".ngram_embedding." in name for name in model.raw)  # the table is never read whole
    for name in ("3", "40", "70"):
        text, want = the_librarys_scores()[name]
        assert float((model.forward(text, plain, at=list(range(len(text)))) - want).abs().max()) < 2e-5, name
    quiet = integer_model.Model(gguf.AsItsOriginal(gguf.File(a_gguf_of_several_streams(SEVERAL_STREAMS, tmp_path / "quiet.gguf", kinds={"": "F32"}, told=False)), said))
    text, want = the_librarys_scores()["40"]
    assert "layers.1.ple.ple_embedding.layer_multipliers" not in quiet.shapes and float((quiet.forward(text, plain, at=list(range(len(text)))) - want).abs().max()) < 2e-5
    for changed, refused in (({"ple.layer_multipliers": [3, 5, 7]}, "layer_multipliers"), ({"ple.head_offsets": [0, 307, 618, 932]}, "ngram_heads_offsets")):
        # (a file of its own each time: the one before is still mapped, and where a mapped file cannot be written over that would fail)
        other = gguf.AsItsOriginal(gguf.File(a_gguf_of_several_streams(SEVERAL_STREAMS, tmp_path / f"other_{refused}.gguf", kinds={"": "F32"}, changed=changed)), said)
        with pytest.raises(ValueError, match=refused):
            integer_model.Model(other).forward([9, 20, 31], plain)


def test_a_table_kept_in_sixteen_steps_is_read_a_few_rows_at_a_time(tmp_path):
    """The table of a real file is kept 4 bits a weight, each naming one of sixteen fixed steps, a scale to every
    run of 32; and some of its tensors as the top 16 bits of 32-bit floating-point numbers. Rows asked for are those
    rows multiplied out, in the order asked; such a table is not given as runs to sum by (no core sums by that
    kind); and the model read from the file is the model with the table's rows as the file has them."""
    import numpy as np
    from gguf_files import STEPS, a_file, a_gguf_of_several_streams, half

    scales, generator = [0.5, 0.25, 2.0, 1.0, 0.125, 4.0], np.random.default_rng(5)
    which = generator.integers(0, 16, size=(6, 32)).astype(np.uint8)
    which[0] = np.arange(32) % 16  # every step once in each half
    packed = b"".join(half(scale) + (row[:16] | (row[16:] << 4)).tobytes() for scale, row in zip(scales, which))
    exact = np.array([0.5, -1.75, 3.0, 2.0**-20, 1e30, -0.0078125], dtype="<f4")
    file = gguf.File(a_file(tmp_path / "small.gguf", {"table.weight": (20, (3, 64), packed), "plain.weight": (30, (3, 2), (exact.view("<u4") >> 16).astype("<u2").tobytes())}))
    want = (np.array(scales)[:, None] * STEPS[which]).reshape(3, 64)
    assert file.tensors["table.weight"][0] == "IQ4_NL" and np.array_equal(file.plain("table.weight"), want)
    assert np.array_equal(file.rows("table.weight", np.array([2, 0])), want[[2, 0]]) and np.array_equal(file.rows("table.weight", slice(1, 3)), want[1:])
    cut = (exact.view("<u4") >> 16 << 16).view("<f4").astype(np.float64).reshape(3, 2)
    assert np.array_equal(file.plain("plain.weight"), cut) and np.array_equal(file.rows("plain.weight", np.array([1])), cut[1:2]) and cut[0, 0] == 0.5 and cut[2, 0] != 1e30
    # (the small model's table has rows of 16, less than a run: a matrix of it with rows of 64 is kept so instead)
    said, plain = json.loads((SEVERAL_STREAMS / "config.json").read_text(encoding="utf-8")), integer_model.How("as the library computes it")
    path = a_gguf_of_several_streams(SEVERAL_STREAMS, tmp_path / "model.gguf", kinds={"ple.key_proj.weight": "IQ4_NL", "": "F32"})
    source = gguf.AsItsOriginal(gguf.File(path), said)
    name = "layers.1.ple.key_proj.weight"
    assert source.file.tensors["blk.1.ple_key.weight"][0] == "IQ4_NL" and source.blocks(name) is None
    original = integer_model.Files(SEVERAL_STREAMS).read(name)
    rows = source.rows(name, [7, 200, 7])
    assert rows.shape == (3, 64) and torch.equal(rows[0], rows[2]) and torch.equal(rows, source.read(name)[[7, 200, 7]])
    apart = float((rows - original[[7, 200, 7]]).norm() / original[[7, 200, 7]].norm())
    assert 0.01 < apart < 0.2 and float((rows[:2] - original[[8, 201]]).norm() / original[[8, 201]].norm()) > 1  # the rows asked for, a few bits each; not their neighbours
    text, want = the_librarys_scores()["40"]
    got = integer_model.Model(source).forward(text, plain, at=list(range(len(text))))
    assert 1e-5 < float((got - want).abs().max()) < 0.1  # the same model but for one matrix of fewer bits


def with_several_streams_and_no_table(directory, **said_otherwise):
    """The small model with several streams, without what it reads from a table by its tokens: its files and
    configuration with that part taken out (a model of its own, which the reading here computes like any other).
    ``said_otherwise``: what its configuration is to say differently."""
    from safetensors.torch import load_file, save_file

    save_file({key: value for key, value in load_file(SEVERAL_STREAMS / "model.safetensors").items() if ".ple." not in key}, directory / "model.safetensors")
    said = json.loads((SEVERAL_STREAMS / "config.json").read_text(encoding="utf-8"))
    (directory / "config.json").write_text(json.dumps({**said, "ple_layer_ids": [], **said_otherwise}), encoding="utf-8")
    return directory


def its_tokens(count, seed):
    """Tokens of that small model."""
    return [int(token) for token in np.random.default_rng(seed).integers(8, 150, size=count)]


@pytest.fixture(scope="module")
def exported_several_streams(tmp_path_factory):
    """That model as whole numbers, its attention always looking at more positions than any text here has (so that
    nothing is ever chosen: what a core computes of it so far)."""
    directory = with_several_streams_and_no_table(tmp_path_factory.mktemp("several_streams"), indexer_budget=512)
    torch.manual_seed(0)
    with torch.no_grad():
        return integer_spec.whole_numbers(integer_model.Model(directory), [its_tokens(40, seed) for seed in range(10, 16)], run=16)[0]


def test_several_streams_to_a_position_are_the_references_by_every_way(exported_several_streams, lib, pool):
    """A model that keeps four streams to a position, on the processor's core: every step of every layer is the
    reference's, every way of taking the sums this machine has, with what its layers remember; so are jobs sharing
    a pass and a job read in two parts of the model, between which a position's four streams go side by side. A
    piece takes the room worked out for it. A text longer than its attention always looks at is refused."""
    arrays = exported_several_streams
    assert arrays["streams"].tolist() == [4] and arrays["kept.gate"].tolist() == [1] and arrays["kinds"].tolist() == [2, 2, 2, 1] and arrays["chosen"].tolist()[:2] == [512, 4]
    assert "table" not in arrays and "choose.f" not in arrays and "moe" in arrays
    reference = integer_spec.Reference(arrays)
    short, long = its_tokens(24, 1), its_tokens(300, 2)
    for way, handle in ways_for(lib, arrays):
        name = way.name if way else "own"
        model = loaded(arrays, lib, pool, way, handle, from_=1)
        assert (model.streams, model.stream_width, model.width, model.positions) == (4, 256, 64, 515)
        results = engine.checked(model, arrays, reference, short, long, threads=THREADS)
        different = [what for what, same in results if not same]
        assert not different, f"{name}: {different}"
        texts = [its_tokens(length, 60 + length) for length in (8, 12, 15, 33, 4, 5, 6)]
        jobs = [model.job(64) for _ in texts]
        for job, text in zip(jobs, texts):
            model.part(job, tokens=text[:-2])
        for back in (2, 1):
            _, rows = model.together(jobs, [text[-back] for text in texts], scores=True)
            with torch.no_grad():
                for text, row in zip(texts, rows):
                    assert np.array_equal(row, reference.forward(text[:len(text) - back + 1])[0].numpy()), (name, len(text), back)
        reference.seen = []
        with torch.no_grad():
            want = reference.forward(texts[3], at=list(range(len(texts[3])))).numpy()
        streams, reference.seen = dict(reference.seen), None
        for cut in (1, 3):  # after a layer that keeps a matrix, and before the one of attention
            first, rest = model.job(64, 0, cut, gives_scores=False), model.job(64, cut, 4, reads_tokens=False)
            between = model.part(first, tokens=texts[3])
            assert between.shape == (len(texts[3]), 4 * 64) and np.array_equal(between, streams[f"{cut - 1} stream"].numpy()), (name, cut)
            assert np.array_equal(model.part(rest, hidden=between, wanted=len(texts[3]), scores=True)[1], want), (name, cut)
            with pytest.raises(ValueError):
                model.part(model.job(64, cut, 4, reads_tokens=False), hidden=between[:, :64])  # one stream of the four
            past = between.copy()
            past[-1, -1] = integer_spec.STREAM + 1  # a number no stream holds, in the last of the four
            with pytest.raises(ValueError, match="not what this part of the model reads"):
                model.part(model.job(64, cut, 4, reads_tokens=False), hidden=past)
        apart = core.Whole(arrays, lib, 1, way=way, handle=handle, pool=pool, pieces=[])
        for piece in (0, 3, "scores"):
            apart.hold(piece)
            assert apart.held(piece) == apart.room_for(piece) > 0, (piece, name)
        apart.let_go(0)
        assert apart.held(0) == 0 and not apart.mixed[0].gain and not apart.mixed[1].down.outs and apart.mixed[6].gain
    with pytest.raises(ValueError, match="no room left for these positions"):
        loaded(arrays, lib, pool).read(its_tokens(516, 4))


def test_what_does_not_compute_several_streams_says_so(exported_several_streams, tmp_path, lib, pool):
    """A model laid out beforehand as one file does not take a model of several streams yet: refused in words."""
    from fjotur.engines.whole import image

    arrays = exported_several_streams
    with pytest.raises(ValueError, match="several streams to a position is not written as one file yet"):
        image.write(loaded(arrays, lib, pool), tmp_path / "streams.img")


@pytest.fixture(scope="module")
def exported_choosing():
    """The small model as it is given out (attention that looks at 16 chosen positions, in groups of 4, and at the
    group not yet whole), written from texts long enough for its grids of choosing to be there."""
    torch.manual_seed(0)
    with torch.no_grad():
        return integer_spec.whole_numbers(integer_model.Model(SEVERAL_STREAMS), [its_text(40, seed, ends=(seed,)) for seed in range(10, 16)], run=16)[0]


def gives_back_how_coarse_its_matrices_stood(model, text, matrices=lambda job: job.kept[0][0], coarse=lambda job: np.array(job.kept[2][0]).tolist(), asked=(8, 7, 6), before=0):
    """How coarse a matrix stands is put back with it. No text here makes a matrix large enough to be halved, so a
    job's matrices are made so by hand after its first positions; the positions after them then leave some of them
    coarser, one position after another, and a job that takes some of those back is the job that read only the
    rest, in every number it remembers and in what it reads next. ``matrices(job)``: its first such layer's
    matrices, to be written to; ``coarse(job)``: how coarse each of them stands; ``asked``: of how many of the
    eight positions the pass is asked to give back, each in turn; ``before``: so many of the eight are read in a
    pass of their own first (so that the pass asked begins on matrices that are coarser already)."""
    def grown(more, **how):
        job = model.job(64)
        model.part(job, tokens=text[:6])
        matrix = matrices(job)
        at = np.arange(int(np.prod(matrix.shape))).reshape(tuple(matrix.shape))
        large = np.where(at % 3 == 0, -2**30, 2**30) // (1 + at % 5)
        matrix[...] = large if isinstance(matrix, np.ndarray) else torch.from_numpy(large).to(matrix.device)
        if before and more:
            model.part(job, tokens=text[6:6 + min(before, more)])
        if more > before:
            model.part(job, tokens=text[6 + before:6 + more], **how)
        return job

    def remembers(job):
        return [np.array(numbers) for layer in range(job.first, job.last) for numbers in job.layer(layer)]

    assert coarse(grown(0)) != coarse(grown(2)), "the positions are to leave the matrices coarser"
    for kept in asked:  # from before the first of them, and from after one and two of them (among those that leave matrices coarser)
        for held in range(8 - kept, 9):
            job, never = grown(8, to_take_back=kept), grown(held)
            job.take_back(8 - held)
            assert all(np.array_equal(mine, its) for mine, its in zip(remembers(job), remembers(never), strict=True)), (kept, held)
            read_on = [model.part(each, tokens=text[20:23], wanted=3, scores=True)[1] for each in (job, never)]
            assert np.array_equal(*read_on), (kept, held)


def gives_back_what_was_read_to_be_taken_back(fresh, read, before, more, on=3, reads_first=False):
    """A job whose memory stands only as it is (matrices, what a table gave, a group's keys added up) gives back
    the last positions of a pass that was read for them to be taken back: having read ``before`` positions and
    then ``more`` (in a pass of their own, or in one pass with the positions before them), and taken some of those
    back, it is in every number it remembers, and in what it reads next, the job that never read them; and in
    every number it remembers after that. ``fresh()``: a new job; ``read(job, start, stop, **how)``: positions
    ``start`` up to ``stop`` of a text read in one pass, and what the pass gave. ``reads_first``: its memory is not
    looked at before it reads on (a core that brings the positions that stay to its memory again only when it is
    next read or looked at does so in that pass)."""
    def remembers(job):
        return [np.array(numbers) for layer in range(job.first, job.last) for numbers in job.layer(layer)]

    def never(held):  # the job that read only what stays
        job = fresh()
        for start, stop in ((0, before), (before, before + held)):
            read(job, start, stop) if stop > start else None
        return job

    def taken(*back, kept=more, alone=True):
        job = fresh()
        read(job, 0, before) if before and alone else None
        read(job, before if alone else 0, before + more, to_take_back=kept)
        for count in back:
            job.take_back(count)
        return job

    def as_never(job, held, said):
        other = never(held)

        def remember_the_same():
            mine, its = remembers(job), remembers(other)
            assert len(mine) == len(its) and all(np.array_equal(a, b) for a, b in zip(mine, its)), said

        assert job.read == other.read == before + held, said
        if job.read and not reads_first:
            remember_the_same()
        assert np.array_equal(read(job, before + held, before + held + on), read(other, before + held, before + held + on)), said
        remember_the_same()

    for held in range(more + 1):  # every count of them, in one step
        as_never(taken(more - held), held, (before, more, held))
        as_never(taken(more - held, alone=False), held, (before, more, held, "in one pass with the positions before"))
    assert more >= 3
    as_never(taken(more - 1, -(more - 2), alone=False), more - 1, "in one pass with the positions before: some back, then some of those again")
    as_never(taken(1, kept=more + 5), more - 1, "asked of more positions than the pass has")
    job = taken(kept=2)  # of the last two only: no further back than those (short of everything)
    if before + more > 3:
        with pytest.raises(ValueError, match="all of them or none"):
            job.take_back(3)
    job.take_back(2)
    as_never(job, more - 2, "the last two of a pass")
    as_never(taken(1, more - 2), 1, "in two steps")
    as_never(taken(more - 1, -(more - 2)), more - 1, "some back, then some of those again")
    as_never(taken(more, -more), more, "all of the pass back, then all of it again")
    as_never(taken(before + more, -(before + 1)), 1, "everything back, then again as far as into the pass")
    as_never(taken(before + more, -(before + more), 2), more - 2, "everything back, all again, then some back")
    # not of a pass read like any other; not once the job has read on; not further than the pass
    with pytest.raises(ValueError, match="all of them or none"):
        taken(1, kept=0)
    job = taken()
    read(job, before + more, before + more + 1)
    with pytest.raises(ValueError, match="all of them or none"):
        job.take_back(2)
    assert job.read == before + more + 1
    job = taken()
    read(job, before + more, before + more + 2, to_take_back=2)
    with pytest.raises(ValueError, match="all of them or none"):
        job.take_back(3)
    job.take_back(2)
    as_never(job, more, "the pass before the one taken back whole")


def gives_back_with_its_layers_let_go(model, text, read, **part_of):
    """Positions are given back while the layers the pass went through are out of memory (the job then stands
    where the job that never read them does): what bringing positions again takes of a layer was said by the pass."""
    job, never = model.job(64, **part_of), model.job(64, **part_of)
    read(job, 0, 4), read(job, 4, 11, to_take_back=6), read(never, 0, 4), read(never, 4, 7)
    pieces = [piece for piece in range(job.first, job.last) if model.held(piece)]
    for piece in pieces:
        model.let_go(piece)
    job.take_back(4)
    for piece in pieces:
        model.hold(piece)
    assert pieces and job.read == never.read == 7
    for layer in range(job.first, job.last):
        assert all(np.array_equal(a, b) for a, b in zip(job.layer(layer), never.layer(layer), strict=True)), layer
    assert np.array_equal(read(job, 7, 10), read(never, 7, 10))


def test_a_text_of_many_times_the_groups_looked_at_is_the_references(exported_choosing, lib, pool):
    """A text with fifty times as many groups as a position looks at: the processor's core finds the best groups
    without sorting them all, and gives the reference's scores at every position, read whole and in pieces. So it
    does where every group scores alike, and the earliest groups are the ones looked at."""
    arrays = exported_choosing
    budget, group = int(arrays["chosen"][0]), int(arrays["chosen"][1])
    text = its_text(800, 9, ends=(8, 61, 300))
    assert len(text) // group >= 50 * (budget // group)
    alike = dict(arrays)
    alike["3.choose.q.gain"] = np.zeros_like(arrays["3.choose.q.gain"])
    wants = []
    for name, numbers in (("as it is", arrays), ("every group scored alike", alike)):
        reference, model = integer_spec.Reference(numbers), loaded(numbers, lib, pool)
        reference.seen = []
        with torch.no_grad():
            want = reference.forward(text, at=list(range(len(text)))).numpy()
        seen = dict(reference.seen)["3 seen"]
        assert int(seen.sum(1).max()) == budget + group - 1, name
        if name == "as it is":  # (the groups looked at are not simply the latest or the earliest: finding them is what is tried)
            last = seen[-1].nonzero().flatten().tolist()
            assert last[:budget] != list(range(budget)) and last[:budget] != list(range(len(text) - 3 - budget, len(text) - 3)), last
        else:
            assert seen[-1].nonzero().flatten().tolist()[:budget] == list(range(budget))
        wants.append(want)
        assert np.array_equal(model.read(text, wanted=len(text), scores=True)[1], want), name
        job = core.Job(model, 1024)
        cuts = (0, 5, 6, 30, 67, 301, 302, 640, 800)
        pieces = [model.part(job, tokens=text[start:stop], wanted=stop - start, scores=True)[1] for start, stop in zip(cuts, cuts[1:])]
        assert np.array_equal(np.concatenate(pieces), want), name
    assert not np.array_equal(wants[0][40:], wants[1][40:])


def test_a_model_whose_attention_chooses_is_the_references_past_what_it_always_looks_at(exported_choosing, lib, pool):
    """On the processor's core a text several times as long as such a model's attention always looks at gives the
    reference's scores at every position: read whole, a token at a time, in pieces cut in the middle of a group,
    and by jobs sharing passes (each with groups of its own). So does a model whose every group scores nothing
    (the earlier groups are then looked at, as the reference takes equal scores), which is not the same scores.
    A job of such a model is taken back whole or not at all; a piece takes the room worked out for it; a text may
    be as long as the model's table of turnings."""
    from fjotur.engines.whole import table as by_tokens

    arrays = exported_choosing
    assert "choose.f" in arrays and arrays["chosen"].tolist() == [16, 4, 4, 32] and "table" in arrays and arrays["kinds"].tolist() == [2, 2, 2, 1]
    text = its_text(90, 5, ends=(8, 61))
    alike = dict(arrays)
    alike["3.choose.q.gain"] = np.zeros_like(arrays["3.choose.q.gain"])  # every small query comes to nothing: every group scores 0
    # ... and one that turns fewer of a head's columns by the position than a small key is wide (as the large model of this kind does): the key's first ones are turned
    fewer = dict(arrays, head=np.array([int(arrays["head"][0]), 16]), cos=arrays["cos"][:, :8], sin=arrays["sin"][:, :8])
    assert arrays["head"].tolist()[1] == 32
    wants = []
    for name, numbers in (("as it is", arrays), ("every group scored alike", alike), ("fewer columns turned", fewer)):
        reference, model = integer_spec.Reference(numbers), loaded(numbers, lib, pool)
        assert reference.chooses and model.chooses == (16, 4, 4, 32) and model.positions == 2048 and {at.turned for at in model.at} == {int(numbers["head"][1])}
        reference.seen = []
        with torch.no_grad():
            want = reference.forward(text, at=list(range(len(text)))).numpy()
        looked = dict(reference.seen)["3 seen"].sum(1)
        assert looked[:19].tolist() == list(range(1, 20)) and set(looked[19:].tolist()) == {16, 17, 18, 19}, name  # (the budget, and the group not yet whole; a position that makes a group whole may not look at itself)
        if name == "fewer columns turned":
            assert not np.array_equal(want[40:], wants[0][40:])
        if name == "every group scored alike":
            scored = dict(reference.seen)["3 scores of groups"]
            assert int(scored.abs().max()) == 0 and not np.array_equal(want[40:], wants[0][40:]) and np.array_equal(want[:19], wants[0][:19])
        wants.append(want)
        assert np.array_equal(model.read(text, wanted=len(text), scores=True)[1], want), name
        model.rewind()
        assert np.array_equal(np.stack([(model.step(token), model.scores.copy())[1] for token in text]), want), name
        job = core.Job(model, 128)
        pieces = [model.part(job, tokens=text[start:stop], wanted=stop - start, scores=True)[1] for start, stop in ((0, 5), (5, 6), (6, 30), (30, 67), (67, 90))]
        assert np.array_equal(np.concatenate(pieces), want), name
    reference, model = integer_spec.Reference(arrays), loaded(arrays, lib, pool)
    # read in two parts of the model, the second the layer that chooses alone: the same scores; and that part's job
    # is taken back whole or not at all, though it keeps no matrix
    front, last = core.Job(model, 64, first=0, last=3, gives_scores=False), core.Job(model, 64, first=3)
    assert last.chooses and not front.chooses and not last.keeping
    assert np.array_equal(model.part(last, hidden=model.part(front, tokens=text[:40]), wanted=40, scores=True)[1], wants[0][:40])
    with pytest.raises(ValueError, match="the keys positions are chosen by are kept as they stand only, so all of them or none"):
        last.take_back(3)
    assert last.read == 40
    # ... unless the pass was read to be taken back: within a group, across groups, from the first position
    stream = model.part(core.Job(model, 128, first=0, last=3, gives_scores=False), tokens=text)
    for before, more in ((38, 7), (40, 9), (0, 6), (5, 20)):
        gives_back_what_was_read_to_be_taken_back(lambda: core.Job(model, 128, first=3), lambda job, start, stop, **how: model.part(
            job, hidden=stream[start:stop], wanted=stop - start, scores=True, **how)[1], before, more)
        gives_back_what_was_read_to_be_taken_back(lambda: core.Job(model, 128), lambda job, start, stop, **how: model.part(
            job, tokens=text[start:stop], wanted=stop - start, scores=True, **how)[1], before, more)
    of_all = lambda job, start, stop, **how: model.part(job, tokens=text[start:stop], wanted=stop - start, scores=True, **how)[1]  # noqa: E731
    gives_back_what_was_read_to_be_taken_back(lambda: core.Job(model, 128), of_all, 2, core.MOST_TAKEN_BACK)  # as many as are ever kept so
    gives_back_with_its_layers_let_go(model, text, of_all)
    many = core.Job(model, 128)  # more positions than a pass is asked to keep so: read as any other
    model.part(many, tokens=text[:70], to_take_back=70)
    with pytest.raises(ValueError, match="all of them or none"):
        many.take_back(1)
    assert core.MOST_TAKEN_BACK < 70 and many.back.rows == 0
    jobs, texts = [core.Job(model, 128) for _ in range(3)], [text[:70], its_text(64, 6, ends=(3,)), its_text(33, 7)]
    with torch.no_grad():
        each = [reference.forward(own, at=list(range(len(own)))).numpy() for own in texts]
    for at in range(70):  # each begun alone, then a position of each in one pass, the longest alone again at the end
        some = [(job, own[at], want[at]) for job, own, want in zip(jobs, texts, each) if at < len(own)]
        if at < 5 or len(some) < 2:
            assert all(np.array_equal(model.part(job, tokens=[token], scores=True)[1][0], want) for job, token, want in some), at
        else:
            rows = model.together([job for job, _, _ in some], [token for _, token, _ in some], scores=True)[1]
            assert all(np.array_equal(row, want) for row, (_, _, want) in zip(rows, some)), at
    with pytest.raises(ValueError, match="all of them or none"):
        jobs[0].take_back(3)
    jobs[2].take_back(33)  # (whole: it begins again)
    assert np.array_equal(model.part(jobs[2], tokens=texts[2], wanted=33, scores=True)[1], each[2])
    for piece in (3, 0):
        assert model.held(piece) == model.room_for(piece), piece
    assert by_tokens.said(arrays).wide == model.table_wide


def test_several_streams_to_a_position_as_whole_numbers(tmp_path):
    """A model that keeps four streams to a position, as whole numbers: the file says how many, that the gate of a
    layer that keeps a matrix goes through a sigmoid, and how many positions attention looks at; its sums are
    exact; a text read as prefixes gives the same whole numbers; no step is empty or at its limit, and what goes
    back to a stream is between nothing and twice (of 2^15); it scores as the original does. A text longer than
    attention looks at is refused, in words, by a model written from texts too short for anything to be chosen."""
    import numpy as np

    model, plain = integer_model.Model(with_several_streams_and_no_table(tmp_path)), integer_model.How("as the library computes it")
    generator = np.random.default_rng(3)
    texts = [[int(token) for token in generator.integers(8, 150, size=19)] for _ in range(9)]
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(model, texts[:8], run=16)[0]
        assert arrays["streams"].tolist() == [4] and arrays["kept.gate"].tolist() == [1] and arrays["kinds"].tolist() == [2, 2, 2, 1]
        assert "x_attn.f" not in arrays and "G_attn" not in arrays and arrays["hc.G"].shape == (9, 256) and arrays["hc0.down.w"].shape == (16, 256)
        assert arrays["hc0.back.w"].shape == (4, 256) and "hc8.back.w" not in arrays and arrays["hc8.up.w"].shape == (256, 16)
        reference = integer_spec.Reference(arrays)
        reference.seen, reference.checking, text = [], True, texts[8]
        whole = reference.forward(text, at=list(range(len(text))))
        assert reference.checked
        for what, value in reference.seen:
            if what.startswith("back"):
                assert int(value.min()) >= 0 and int(value.max()) <= 2**16 and 0.02 < float((value > 2**15).double().mean()) < 0.98, what
                continue
            if what.startswith("streams") or what.endswith(("x_attn", "x_mlp", "stream", "stream after attention", "mixture")) or what == "scores":  # (the layers' own steps are tested where they are)
                limit = integer_spec.TOP if what.startswith("streams") or what.endswith(("x_attn", "x_mlp")) else integer_spec.STREAM << (6 if what.endswith("mixture") else 0)
                assert (value != 0).float().mean() > 0.5, what
                assert (value.abs() >= limit).float().mean() < 0.01, what
        seen = {what for what, _ in reference.seen}
        assert seen >= {"streams 0", "streams 8", "back 0", "back 7", "0 x_attn", "3 x_mlp", "3 stream"} and "back 8" not in seen
        streams = dict(reference.seen)
        assert streams["0 stream"].shape == (len(text), 4 * 64) and streams["streams 8"].shape == (len(text), 4 * 64) and streams["0 x_attn"].shape == (len(text), 64)
        assert not torch.equal(streams["3 stream"][:, :64], streams["3 stream"][:, 64:128])  # the streams are not copies of one another
        assert all(torch.equal(reference.forward(text[:n])[0], whole[n - 1]) for n in (1, 2, len(text) - 1))
        original = model.forward(text, plain, at=list(range(len(text))))
        assert "choose.f" not in arrays and arrays["chosen"].tolist() == [16, 4, 4, 32]
        with pytest.raises(ValueError, match="16 chosen positions and the last few, and the model was written from texts too short"):
            reference.forward(texts[0] + texts[1][:1])  # (no text it was written from was long enough for anything to be chosen: it has no grids to choose by)
        # a stream that what goes back would take past its limit is cut off there (no text of the test's reaches it)
        near, all_back, made = torch.full((1, 4 * 64), integer_spec.STREAM - 5), torch.full((1, 4), 2**16), torch.full((1, 64), 2**12)
        assert reference.streams.after(reference, (near, all_back), made, 20, 20).tolist() == [[integer_spec.STREAM] * 256]
        assert reference.streams.after(reference, (-near, all_back), -made, 20, 20).tolist() == [[-integer_spec.STREAM] * 256]
        assert reference.streams.after(reference, (near - 200, all_back), made, 20, 20).tolist() == [[integer_spec.STREAM - 205 + 128] * 256]  # 2^16 of 2^15 is twice: 2^12 over 2^6, twice
        assert reference.streams.after(reference, (near - 200, all_back // 4), made, 21, 20).tolist() == [[(integer_spec.STREAM - 205 + 1) // 2 + 32] * 256]
    assert float(original.std()) > 0.05
    # (these scores lie close together, and the best token changes on little: so over every text here, not the one)
    gaps, same = [], []
    with torch.no_grad():
        for each in texts:
            scores = reference.forward(each, at=list(range(len(each)))).to(torch.float64) / 2.0**integer_spec.LOGIT
            theirs = model.forward(each, plain, at=list(range(len(each))))
            gaps.append(((scores - theirs).abs() / float(theirs.std())).flatten())
            same.append((scores.argmax(-1) == theirs.argmax(-1)).double())
    gaps, same = torch.cat(gaps), torch.cat(same)
    assert float(gaps.median()) < 0.1 and float(gaps.mean()) < 0.15 and float(gaps.max()) < 2.0, "the whole numbers' scores are not the original's"
    assert float(same.mean()) > 0.8 and len(same) == 9 * 19


def test_a_table_read_by_tokens_as_whole_numbers():
    """The whole small model, with what it reads from a table by its tokens before its second layer: the file says
    where, by how many tokens, the end-of-text token and the numbers the rows are found by; the rows a position
    reads are the ones the reading of the original finds (whole numbers on both sides), across an end of text
    too; every sum is exact; a text read as prefixes gives the same whole numbers, whichever side of an end of
    text the prefix stops; no step of it is empty or at its limit, and the stream it is added to is not cut off;
    and the scores follow the original's."""
    import numpy as np

    model, plain = integer_model.Model(SEVERAL_STREAMS), integer_model.How("as the library computes it")
    generator = np.random.default_rng(3)
    texts = [[int(token) for token in generator.integers(8, 150, size=19)] for _ in range(9)]
    for text in texts[::2]:
        text[9] = 7  # an end of text in the middle of every other one
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(model, texts[:8], run=16)[0]
        assert arrays["table"].tolist() == [1, 3, 2, 7, 4] and arrays["1.table.rows"].shape == (1248, 16) and arrays["1.table.rows"].dtype == np.int16
        assert arrays["1.table.by"].tolist() == model.tables[1].by and arrays["1.table.sizes"].tolist() == [307, 311, 313, 317] and arrays["1.table.starts"].tolist() == [0, 307, 618, 931]
        assert arrays["1.table.key.w"].shape == (256, 64) and arrays["1.table.value.w"].shape == (64, 64) and arrays["1.table.taps.w"].shape == (256, 4) and arrays["1.table.root"].tolist() == [4096]
        reference = integer_spec.Reference(arrays)
        reference.seen, reference.checking, text = [], True, texts[8]
        whole = reference.forward(text, at=list(range(len(text))))
        assert reference.checked
        for other in (text, texts[1], [7, 7, 20, 7, 31, 42, 7]):
            assert torch.equal(integer_spec.TABLE.which(reference, 1, torch.as_tensor(other)), model.tables[1].which(model, other))
        seen = dict(reference.seen)
        for what in ("1 table rows", "1 table value", "1 table told", "1 table added", "1 table summed", "1 stream with the table's"):
            limit = integer_spec.STREAM if "stream" in what else integer_spec.TOP
            assert (seen[what] != 0).float().mean() > 0.5 and (seen[what].abs() >= limit).float().mean() < 0.01, what
        assert seen["1 table rows"].shape == (19, 64) and seen["1 table told"].shape == (19, 4) and seen["1 table added"].shape == (19, 256)
        assert not torch.equal(seen["1 stream with the table's"], seen["0 stream"]) and "0 table rows" not in seen
        assert all(torch.equal(reference.forward(text[:n])[0], whole[n - 1]) for n in (1, 2, 3, 9, 10, 11, 12, 13, 18))
        theirs, site = {}, model.site
        model.site = lambda kind, number, x, bits: (theirs.__setitem__(kind, x), site(kind, number, x, bits))[1]  # the original's own numbers at each step of the table
        original = model.forward(text, plain, at=list(range(len(text))))
        model.site = site
        # each step is what floating point makes of it, to what the grids lose: a stream's share of the value (the
        # root, with its sign, of the sum over the root of the width), what is added, and what is summed over positions
        told = theirs["table_told"].reshape(19, 4)
        root = torch.sqrt(told.abs().clamp_min(1e-6)) * torch.sign(told)
        mine = seen["1 table told"].double() / 2.0**integer_spec.SHARE
        assert float(root.abs().max()) > 0.5 and float(root.min()) < -0.2 < 0.2 < float(root.max())
        # (what is under the root is a sum of products of both signs, of values that have come through 8-bit products: it is the original's to a few parts in
        # a hundred of the largest, and the root of a small one is off by more than that: the step of this layer that loses most)
        assert float((mine * mine.abs() - told).abs().max()) < 0.05 * float(told.abs().max()) and float((mine - root).abs().max()) < 0.15
        for what, kind in (("1 table added", "added"), ("1 table summed", "summed"), ("1 table value", "value")):
            mine, original_step = seen[what].double() / 2.0 ** int(arrays[f"table.{kind}.f"][0]), theirs["table_" + kind].reshape(seen[what].shape)
            assert float((mine - original_step).abs().max()) < 0.03 * float(original_step.abs().max()), what
        added = theirs["table_added"].reshape(19, 4, 64)
        assert float((added[:, 0] - added[:, 1]).abs().max()) > 0.1 * float(added.abs().max())  # (the streams' shares are not one share)
        # ... and the stream is cut off at its limit where the table's addition would pass it (no text of the test's does): on a grid three bits finer it is
        finer = {**arrays, "resid.f": arrays["resid.f"] + np.array([0, 0, 3, 0, 0, 0, 0, 0, 0])}
        cut = integer_spec.Reference(finer)
        cut.seen = []
        cut.forward(text)
        there = dict(cut.seen)["1 stream with the table's"]
        assert int(there.abs().max()) == integer_spec.STREAM and float((there.abs() == integer_spec.STREAM).double().mean()) > 0.01
    scores = whole.to(torch.float64) / 2.0**integer_spec.LOGIT
    assert float(original.std()) > 0.05
    gaps = (scores - original).abs() / float(original.std())
    assert float(gaps.median()) < 0.1 and float(gaps.max()) < 1.0, "the whole numbers' scores are not the original's"
    assert float((scores.argmax(-1) == original.argmax(-1)).double().mean()) > 0.85


def test_the_positions_attention_looks_at_chosen_in_whole_numbers(tmp_path):
    """The whole small model written from texts long enough for positions to be chosen (past 19 here): the file
    says by how many small queries, how wide, and has grids for them in its layer of attention. Texts past the
    budget score as the library scores them; a position looks at 16 chosen positions and the group not yet full,
    mostly the ones the reading of the original chooses (their scores differ in the last places, and a group at
    the edge can change places with the next); a text read as prefixes gives the same whole numbers. Where every
    group scores alike, the earlier are taken, by a whole number a group of which no two are alike: a position
    that fills a group then does not look at itself."""
    import numpy as np

    model, plain = integer_model.Model(SEVERAL_STREAMS), integer_model.How("as the library computes it")
    generator = np.random.default_rng(3)
    texts = [[int(token) for token in generator.integers(8, 150, size=size)] for size in (19, 19, 30, 45, 60, 70, 25, 50)]
    for text in texts[::2]:
        text[9] = 7
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(model, texts, run=16)[0]
        assert arrays["chosen"].tolist() == [16, 4, 4, 32] and arrays["3.choose.q.w"].shape == (128, 64) and arrays["3.choose.k.w"].shape == (32, 64)
        assert all(arrays[kind + ".f"][:3].tolist() == [0, 0, 0] and arrays[kind + ".f"][3] > 0 for kind in integer_spec.GatedAttention.choosing)
        reference = integer_spec.Reference(arrays)
        reference.checking = True
        same, positions = 0, 0
        for name, (text, want) in the_librarys_scores().items():
            reference.seen = []
            whole = reference.forward(text, at=list(range(len(text))))
            scores = whole.to(torch.float64) / 2.0**integer_spec.LOGIT
            gaps = (scores - want).abs() / float(want.std())
            assert float(gaps.median()) < 0.1 and float(gaps.max()) < 1.0, name
            assert len(text) < 19 or float((scores.argmax(-1) == want.argmax(-1)).double().mean()) > 0.85, name  # (of three positions, one best token changing is a third)
            seen = dict(reference.seen)
            if len(text) <= 19:
                assert "3 seen" not in seen
                continue
            looked = seen["3 seen"]
            count = torch.arange(1, len(text) + 1)
            assert looked.sum(1).tolist() == torch.where(count <= 19, count, 16 + count % 4).tolist(), name  # the budget, and the group not yet full
            assert not bool(torch.triu(looked, 1).any()) and int(seen["3 scores of groups"].min()) >= 0 and seen["3 keys chosen by"].shape == (len(text) // 4, 32)
            theirs, site = {}, model.site
            model.site = lambda kind, number, x, bits: (theirs.__setitem__(kind, x), site(kind, number, x, bits))[1]
            model.forward(text, plain)
            model.site = site
            each = theirs["choose"]  # positions x groups, as the original scores them
            for at in range(19, len(text)):
                filled = (at + 1) // 4
                best = set(torch.argsort(-each[at, :filled], stable=True)[:4].tolist())
                same += {int(place) // 4 for place in torch.nonzero(looked[at, :filled * 4]).reshape(-1)} == best
                positions += 1
            assert all(torch.equal(reference.forward(text[:n])[0], whole[n - 1]) for n in (19, 20, 21, len(text) - 1)), name
        assert reference.checked and positions == 74, (same, positions)
        assert same / positions > 0.8, (same, positions)
        # every group scored alike (the queries' weights are nothing): the earliest four groups, and the group not yet full
        alike = integer_spec.Reference({**arrays, "3.choose.q.w": np.zeros_like(arrays["3.choose.q.w"])})
        alike.seen, text = [], the_librarys_scores()["40"][0]
        alike.forward(text)
        looked = dict(alike.seen)["3 seen"]
        for at in range(len(text)):
            filled = (at + 1) // 4
            want = set(range(at + 1)) if filled * 4 <= 16 else set(range(16)) | set(range(filled * 4, at + 1))
            assert set(torch.nonzero(looked[at]).reshape(-1).tolist()) == want, at
        assert bool(looked[18, 18]) and not bool(looked[19, 19]) and bool(looked[20, 20])
        with pytest.raises(ValueError, match="said in 2 numbers, where 4 are known"):
            integer_spec.Reference({**arrays, "chosen": arrays["chosen"][:2]})


def test_a_table_kept_in_steps_is_written_as_it_lies_and_read_in_whole_numbers(tmp_path):
    """A table too large to multiply out is kept in the whole-number model as its file has it: the 4 bits of every
    weight where they lie (the file's own bytes, not copied), and for every run's scale, of either sign, a 16-bit
    whole number. A weight is its step times that number over 2^8: within a quarter of a step of the grid from the
    step times the scale. The rows asked for are those rows; and a model's short name takes such an array in
    pieces, the same name as of the same bytes laid end to end."""
    import numpy as np
    from gguf_files import STEPS, a_file, half

    generator = np.random.default_rng(6)
    scales = (generator.uniform(0.0002, 0.018, size=(50, 4)) * generator.choice([-1, 1], size=(50, 4))).astype("<f2")
    which = generator.integers(0, 16, size=(50, 4, 32)).astype(np.uint8)
    packed = b"".join(half(float(scale)) + (row[:16] | (row[16:] << 4)).tobytes() for scale, row in zip(scales.reshape(-1), which.reshape(-1, 32)))
    file = gguf.File(a_file(tmp_path / "table.gguf", {"table.weight": (20, (50, 128), packed), "other.weight": (0, (2, 32), np.zeros((2, 32), dtype="<f4").tobytes())}))
    steps, lying, way = file.steps("table.weight")
    assert way == "steps"
    assert file.steps("other.weight") is None and steps.shape == (50, 4, 16) and not steps.flags.owndata and not steps.flags.c_contiguous
    assert np.array_equal(lying, scales) and np.array_equal(steps, which[:, :, :16] | (which[:, :, 16:] << 4))
    grid = 12
    by = integer_spec.Table.multipliers(lying, grid)
    assert by.dtype == np.int16 and by.shape == (50, 4) and int((by < 0).sum()) > 20 and np.array_equal(by, np.floor(scales.astype(np.float64) * 2.0**20 + 0.5))
    assert np.array_equal(integer_spec.Table.multipliers(lying, grid, at_once=7), by)
    with pytest.raises(ValueError, match="past 16 bits"):
        integer_spec.Table.multipliers(lying, 14)

    class Kept:
        of_table = {"1.table.steps": steps, "1.table.m": by}

    asked = torch.tensor([[3, 49], [0, 3], [17, 17]])
    rows = integer_spec.TABLE.rows(Kept, 1, asked)
    want = STEPS[which].astype(np.float64) * scales.astype(np.float64)[:, :, None]  # each weight as its step times its run's scale
    assert rows.shape == (3, 256) and torch.equal(rows[2, :128], rows[2, 128:]) and torch.equal(rows[0, :128], rows[1, 128:])
    theirs = torch.from_numpy(want.reshape(50, 128)[asked.numpy()].reshape(3, 256))
    assert float((rows.double() / 2.0**grid - theirs).abs().max()) * 2.0**grid <= 127 * 0.5 / 256 + 0.5 and float(theirs.abs().max()) > 1.5
    exact = (torch.from_numpy(STEPS[which].astype(np.int64)) * torch.from_numpy(by.astype(np.int64))[:, :, None] + 128) >> 8
    assert torch.equal(rows, exact.reshape(50, 128)[asked].reshape(3, 256))
    plain = Kept()
    plain.of_table = {"1.table.rows": exact.reshape(50, 128).numpy().astype(np.int16)}
    assert torch.equal(integer_spec.TABLE.rows(plain, 1, asked), rows)  # (the same table multiplied out: the other way a model keeps one)
    arrays = {"1.table.steps": steps, "1.table.m": by, "small": np.arange(7)}
    as_bytes = {"1.table.steps": np.ascontiguousarray(steps), "1.table.m": by.copy(), "small": np.arange(7)}
    assert integer_spec.digest_of(arrays) == integer_spec.digest_of(as_bytes) == integer_spec.digest_of(arrays, at_once=100) == integer_spec.digest_of(as_bytes, at_once=1)
    np.savez(tmp_path / "kept.npz", **arrays)
    again = np.load(tmp_path / "kept.npz")
    assert np.array_equal(again["1.table.steps"], steps) and integer_spec.digest_of({key: again[key] for key in again}) == integer_spec.digest_of(arrays)


def test_the_root_that_keeps_the_sign_is_taken_of_the_top_bits():
    """Of a number of 22 bits or fewer the root is exact (the largest whole number whose square does not pass it),
    with the number's sign, and nothing of nothing; of a larger one it is the root of its top 22 bits, an even
    number of bits dropped and half as many put back: within one part in 2^10 of the true root."""
    numbers = torch.tensor([0, 1, 2, 3, 4, 15, 16, 17, 2**22 - 1, -1, -4, -17, -(2**22 - 1)])
    assert integer_spec.signed_root(numbers).tolist() == [0, 1, 1, 1, 2, 3, 4, 4, 2047, -1, -2, -4, -2047]
    assert integer_spec.signed_root(torch.tensor([2**22, 2**24, -(2**30), 2**40 + 12345])).tolist() == [2048, 4096, -(2**15), 2**20]
    generator = torch.Generator().manual_seed(4)
    large = torch.randint(2**22, 2**44, (2000,), generator=generator)
    root = integer_spec.signed_root(torch.cat([large, -large]))
    true = torch.sqrt(large.double())
    assert torch.equal(root[:2000], -root[2000:]) and bool((root[:2000] <= true).all()) and float(((true - root[:2000]) / true).max()) < 2.0**-10


def test_what_a_model_with_several_streams_says_that_is_not_computed_is_refused(tmp_path):
    """Attention over chosen positions with no budget said, or with more than one key to choose by; a table read by
    tokens in a model with one stream; a tensor nothing reads."""
    from safetensors.torch import load_file, save_file

    for said, refused in (({"indexer_budget": None}, "gives no budget"), ({"indexer_kv_heads": 2}, "indexer_kv_heads = 2"), ({"indexer_budget": 18}, "a budget of 18"),
                          ({"hc_count": 1, "output_gate_type": "silu"}, "ple_layer_ids without several streams"), ({"hc_count": 1}, "output_gate_type = 'sigmoid'")):
        with pytest.raises(ValueError, match=refused):
            integer_model.Model(with_several_streams(tmp_path, **said))
    with_several_streams(tmp_path)
    held = load_file(tmp_path / "model.safetensors")
    save_file({**held, "model.layers.0.attn_hyper_connection.another.weight": torch.zeros(2, 2)}, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="not read here"):
        integer_model.Model(tmp_path)


def test_a_model_with_layers_of_two_kinds_is_read_the_same_inside_one_that_also_takes_pictures(tmp_path):
    """The models of this kind that are given out say what reads text in a part of their configuration and name
    its tensors under a part of their own; some also say what the gate is put through, by either name of the
    curve. The scores are those of the same model saved by itself."""
    from safetensors.torch import load_file, save_file

    theirs = a_model_with_layers_of_two_kinds(tmp_path)
    plain, text = integer_model.How("as the library computes it"), tokens(70, 9)
    alone = integer_model.Model(tmp_path).forward(text, plain, at=list(range(len(text))))
    held = load_file(tmp_path / "model.safetensors")
    save_file({key.replace("model.", "model.language_model.", 1) if key.startswith("model.") else key: value for key, value in held.items()}, tmp_path / "model.safetensors")
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    for gate in ("swish", "silu"):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "vision_config": {"depth": 2}, "text_config": {**said, "output_gate_type": gate}}), encoding="utf-8")
        inside = integer_model.Model(tmp_path)
        assert torch.equal(inside.forward(text, plain, at=list(range(len(text)))), alone), gate
    # one that says at the top, and not in the part that reads text, that its scores have a table of their own (Qwen3.5-9B)
    assert said["tie_word_embeddings"] is False
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "tie_word_embeddings": False, "vision_config": {"depth": 2},
                                                      "text_config": {key: value for key, value in said.items() if key != "tie_word_embeddings"}}), encoding="utf-8")
    assert torch.equal(integer_model.Model(tmp_path).forward(text, plain, at=list(range(len(text)))), alone)
    with torch.no_grad():
        assert float((alone - theirs(torch.tensor([text])).logits[0].double()).abs().max()) < 2e-4 * max(1.0, float(alone.abs().max()))



def test_attention_with_a_gate_as_whole_numbers(tmp_path):
    """A model whose every layer mixes its positions by attention with a gate, as whole numbers: the file says the
    kind of each layer, a head's width and how much of it is turned; its sums are exact; a text read as prefixes
    gives the same whole numbers; no step is empty or at its limit; and it scores as the original does."""
    a_model_with_layers_of_two_kinds(tmp_path, kinds=["full_attention"] * 4)
    model, plain = integer_model.Model(tmp_path), integer_model.How("as the library computes it")
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 16)], run=16)[0]
        assert arrays["kinds"].tolist() == [1] * 4 and arrays["head"].tolist() == [32, 8] and arrays["cos"].shape[1] == 4
        reference = integer_spec.Reference(arrays)
        reference.seen, reference.checking = [], True
        whole = reference.forward(LONG, at=list(range(len(LONG))))
        assert reference.checked
        for what, value in reference.seen:
            limit = integer_spec.STREAM if "stream" in what or what == "scores" else integer_spec.TOP
            assert (value != 0).float().mean() > 0.5, what
            assert (value.abs() >= limit).float().mean() < 0.2, what
        assert {what.split(" ", 1)[-1] for what, _ in reference.seen} >= {"q", "q turned", "let", "mixed"}
        assert all(torch.equal(reference.forward(LONG[:n])[0], whole[n - 1]) for n in (1, 2, len(LONG) - 1))
        original = model.forward(LONG, plain, at=list(range(len(LONG))))
    scores = whole.to(torch.float64) / 2.0**integer_spec.LOGIT
    assert float(original.std()) > 0.05
    gaps = (scores - original).abs() / float(original.std())  # (these scores lie close together: the best token changes on little)
    assert float(gaps.median()) < 0.08 and float(gaps.max()) < 0.8, "the whole numbers' scores are not the original's"
    assert float((scores.argmax(-1) == original.argmax(-1)).double().mean()) > 0.85


def test_a_layer_that_keeps_a_matrix_as_whole_numbers(tmp_path):
    """A model of both kinds of layer as whole numbers. The file says each layer's kind and the matrices' sizes; a
    text read as prefixes gives the same whole numbers (the matrix is changed a position at a time, in order);
    every step of a layer that keeps a matrix is what floating point makes of the same step's own inputs, to
    what the rounding loses; and the scores follow the original's. Half of every layer's heads are made to
    forget slowly (as the model is made, every head forgets nearly all of its matrix at every token): theirs is
    the matrix that stands for only a share of itself."""
    from safetensors.torch import load_file, save_file

    a_model_with_layers_of_two_kinds(tmp_path)
    held = load_file(tmp_path / "model.safetensors")
    for name in [name for name in held if name.endswith("linear_attn.A_log")]:
        held[name][:2] -= 8
    save_file(held, tmp_path / "model.safetensors")
    model, plain = integer_model.Model(tmp_path), integer_model.How("as the library computes it")
    torch.manual_seed(0)
    text = tokens(150, 7)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(model, [tokens(150, seed) for seed in range(10, 16)], run=16)[0]  # texts as long as the one read: a matrix that forgets slowly fills as a text goes on
        assert arrays["kinds"].tolist() == [2, 2, 2, 1] * 2 and arrays["kept"].tolist() == [2, 4, 16, 24]
        for layer, kind in enumerate(arrays["kinds"]):  # every grid a layer's step works on is chosen for it (two kinds of step share some names)
            assert all(arrays[name + ".f"][layer] > 0 for name in (*integer_spec.STEPS[kind].grids, *integer_spec.STEPS[kind].wide)), layer
        assert len(arrays["soft"]) == 2 * integer_spec.TOP + 1 and arrays["keep"][0] == 2**31 - 1 and arrays["keep"][-1] == 0
        reference = integer_spec.Reference(arrays)
        reference.seen, reference.checking, reference.cut = [], True, {}
        whole = reference.forward(text, at=list(range(len(text))))
        seen = dict(reference.seen)
        assert all(torch.equal(reference.forward(text[:n])[0], whole[n - 1]) for n in (1, 2, 3, 4, 5, 70, len(text) - 1))
        original = model.forward(text, plain, at=list(range(len(text))))
    assert not any(reference.cut[kind][0] for kind in ("kept", "given for a key", "written", "value"))
    assert reference.cut["read"][0] < 5 and reference.cut["given"][0] < 5

    def apart(got, want, limit=None):
        within = torch.ones_like(want, dtype=torch.bool) if limit is None else want.abs() < limit
        return float((got - want)[within].norm() / want[within].norm())

    F, grid = torch.float64, lambda kind, layer: 2.0 ** int(arrays[kind + ".f"][layer])
    key_wide, wide = 16, 24
    for layer in (0, 1, 2, 4, 5, 6):
        q, k, v = seen[f"{layer} q"].to(F) / 2.0**15, seen[f"{layer} k"].to(F) / 2.0**15, seen[f"{layer} value"].to(F) / grid("value", layer)
        keeps, written, gate = seen[f"{layer} keeps"].to(F) / 2.0**31, seen[f"{layer} written"].to(F) / 2.0**16, seen[f"{layer} z"].to(F) / grid("z", layer)
        assert float((q * q).sum(-1).sub(1).abs().max()) < 2e-3 and float((k * k).sum(-1).sub(1).abs().max()) < 2e-3  # of length one
        assert 0 <= float(keeps.min()) and float(keeps.max()) <= 1 and float(keeps.max()) > 0.01 and float(written.std()) > 0.01
        kept, read = torch.zeros(4, key_wide, wide, dtype=F), torch.zeros(len(text), 4, wide, dtype=F)
        for at in range(len(text)):
            kept = kept * keeps[at][:, None, None]
            there = (kept * k[at][:, :, None]).sum(1)
            kept = kept + k[at][:, :, None] * ((v[at] - there) * written[at][:, None])[:, None, :]
            read[at] = (kept * q[at][:, :, None]).sum(1)
        # the matrix as it stands counts for a head's share of it, and stands as many times coarser as it was halved
        counts = (seen[f"{layer} share"].to(F) / 2.0**31 * 2.0 ** seen[f"{layer} coarser"].to(F))[:, None, None]
        assert float(seen[f"{layer} share"].min()) > 2**30 and float(seen[f"{layer} share"].max()) <= 2**31
        assert float(seen[f"{layer} share"][:2].max()) < 0.999 * 2**31 and float(keeps[:, :2].min()) > 0.9, "the heads that forget slowly are to have a share of their own"
        assert apart(seen[f"{layer} kept"].to(F) * counts / (grid("value", layer) * 2.0**integer_spec.MATRIX_FINER), kept) < 1e-5, layer
        assert apart(seen[f"{layer} read"].to(F) / grid("read", layer), read, integer_spec.KEPT / grid("read", layer) / 2) < 1e-5, layer
        # what the layer gives of what it read, as the original has it: the query shorter by the root of its width, the mean square with its small number
        short = seen[f"{layer} read"].to(F) / grid("read", layer) / math.sqrt(key_wide)
        gate = gate.reshape(len(text), 4, wide)
        want = short * torch.rsqrt((short * short).mean(-1, keepdim=True) + model.config["rms_norm_eps"]) * model.raw[f"layers.{layer}.linear_attn.norm.weight"] * (gate * torch.sigmoid(gate))
        assert float(((short * short).mean(-1) < 100 * model.config["rms_norm_eps"]).double().mean()) > 0.5, "the small number under the root is to matter here"
        assert apart(seen[f"{layer} mixed"].to(F) / grid("o_in", layer), want.reshape(len(text), -1), 0.99 * integer_spec.TOP / grid("o_in", layer)) < 3e-3, layer
    scores = whole.to(F) / 2.0**integer_spec.LOGIT
    gaps = (scores - original).abs() / float(original.std())
    assert float(original.std()) > 0.05 and float(gaps.median()) < 0.3
    assert float(torch.corrcoef(torch.stack([scores.flatten(), original.flatten()]))[0, 1]) > 0.9


def test_a_row_of_small_numbers_is_brought_to_length_one():
    """Rows from a few units to the full 16 bits, and one of nothing: each comes out of length one (nothing stays
    nothing), in the direction it had. The way the stream's rows are normalised gives a short row when the
    numbers are small; doubled first, it does not."""
    reference = integer_spec.Reference.__new__(integer_spec.Reference)
    torch.manual_seed(5)
    for scale in (3, 40, 500, 6000, 32767):
        rows = torch.randint(-scale, scale + 1, (50, 128))
        unit = reference.bare(rows, integer_spec.UNIT, lifted=True).double() / 2.0**integer_spec.UNIT
        want = rows.double() / rows.double().norm(dim=-1, keepdim=True)
        assert float((unit - want).abs().max()) < 2e-3, scale
    assert not reference.bare(torch.zeros(2, 16, dtype=torch.int64), integer_spec.UNIT, lifted=True).any()
    small = torch.randint(-40, 41, (50, 128))
    short = reference.bare(small, integer_spec.UNIT).double() / 2.0**integer_spec.UNIT
    assert float(short.norm(dim=-1).max()) < 0.9
    large = torch.randint(-(2**31) + 1, 2**31, (50, 128))  # a row of up to 32 bits
    unit = reference.bare(large, integer_spec.UNIT, lifted=True, wide=True).double() / 2.0**integer_spec.UNIT
    assert float((unit - large.double() / large.double().norm(dim=-1, keepdim=True)).abs().max()) < 2e-3
    # with a number under the root beside the squares: its root is what a row far smaller is divided by
    floor = 10**6
    got = reference.bare(small, integer_spec.UNIT, floor=[floor, 1001], lifted=True).double() / 2.0**integer_spec.UNIT
    assert float((got - small.double() / torch.sqrt((small.double() ** 2).sum(-1, keepdim=True) + floor)).abs().max()) < 2e-3


def a_matrix_plainly(k, q, v, written, keeps):
    """What ``integer_spec.a_position_at_a_time`` computes, in floating point: what is read, and the matrices."""
    F = torch.float64
    k, q, v, written, keeps = k.to(F) / 2.0**15, q.to(F) / 2.0**15, v.to(F), written.to(F) / 2.0**16, keeps.to(F) / 2.0**31
    count, heads, wide = v.shape
    kept, read = torch.zeros(heads, k.shape[-1], wide, dtype=F), torch.zeros(count, heads, wide, dtype=F)
    for at in range(count):
        kept = kept * keeps[at][:, None, None]
        there = (kept * k[at][:, :, None]).sum(1)
        kept = kept + k[at][:, :, None] * ((v[at] - there) * written[at][:, None])[:, None, :]
        read[at] = (kept * q[at][:, :, None]).sum(1)
    return read, kept


def meant(kept, share, coarser):
    """A head's matrix as it is meant, in a value's own units."""
    return kept.double() * (share.double() / 2.0**31 * 2.0 ** coarser.double())[:, None, None] / 2.0**integer_spec.MATRIX_FINER


def test_a_matrix_at_the_edges_of_what_it_keeps():
    """A share that comes to exactly a half goes on fading; a head that keeps nothing at a token still takes what
    that token writes; and keeping everything there is to keep, for a long while, loses next to nothing."""
    torch.manual_seed(2)
    count, heads, wide, key_wide = 60, 3, 4, 8
    k = torch.nn.functional.normalize(torch.randn(count, heads, key_wide, dtype=torch.float64), dim=-1)
    k, q = torch.floor(k * 2.0**15 + 0.5).long(), torch.floor(k.roll(1, 0) * 2.0**15 + 0.5).long()
    v = torch.randint(-(2**20), 2**20, (count, heads, wide))
    written = torch.full((count, heads), 2**15)
    keeps = torch.full((count, heads), 2**31 - 1)
    keeps[0, 0] = 2**30 + 1  # the first head's share stands one above a half after the first position, and falls to it at the next
    keeps[30, 1] = 0  # the second head keeps nothing at one position
    cut = {}
    read, kept, share, coarser = integer_spec.a_position_at_a_time(k, q, v, written, keeps, 0, lambda kind, value, limit: cut.__setitem__(kind, cut.get(kind, 0) + int((value.abs() > limit).sum())))
    assert not any(cut.values())
    assert int(share.min()) > 2**30 and int(share.max()) <= 2**31
    assert int(share[0]) < 2**31 - 20, "a share that reached a half is to go on fading afterwards"
    want_read, want_kept = a_matrix_plainly(k, q, v, written, keeps)
    assert float((meant(kept, share, coarser) - want_kept).abs().max()) < 1e-4 * float(want_kept.abs().max())
    assert float((read - want_read).abs().max()) < 1e-4 * float(want_read.abs().max())
    with pytest.raises(ValueError, match="does not fit 64 bits"):  # a grid for what is read too fine for the sums to be brought to it
        integer_spec.a_position_at_a_time(k[:1], q[:1], v[:1], written[:1], keeps[:1], integer_spec.FINEST_READ - 1)
    # what is read fits its grid although, before the share multiplies it, it is past the grid's limit: nothing is cut off
    large = 5_390_000  # on the grid of what is read: 1.29 of the limit as the matrix stands, 0.9 of it once the share (0.7) multiplies
    full = torch.full((2, 1, 1), large)
    along = torch.zeros(2, 1, key_wide, dtype=torch.long)
    along[:, 0, 0] = 2**15 - 1
    both = integer_spec.a_position_at_a_time(along, along, full, torch.tensor([[2**16], [0]]), torch.tensor([[2**31 - 1], [int(0.7 * 2**31)]]), -9)
    assert int(both[2][0]) < 0.75 * 2**31 and large * 2**9 > integer_spec.KEPT and abs(int(both[0][1, 0, 0]) - 0.7 * large * 2**9) < 2**17
    alone = integer_spec.a_position_at_a_time(k[30:31], q[30:31], v[30:31], written[30:31], torch.full((1, heads), 2**31 - 1), 0)
    forgot = integer_spec.a_position_at_a_time(k[:31], q[:31], v[:31], written[:31], keeps[:31], 0)
    assert torch.equal(forgot[0][30, 1], alone[0][0, 1]) and not torch.equal(forgot[0][30, 0], alone[0][0, 0])


def test_a_matrix_that_fills_is_halved_and_not_cut_off():
    """Two keys nearly along one another, with values at their limit and of opposite signs, written in turn: what
    satisfies both is far larger than a value. The matrix stands coarser as it fills, none of its numbers is cut
    off, and it stays what floating point makes of the same positions; and a matrix that then fades stands
    finer again."""
    count, lean = 4000, 1 / 32
    one, other = torch.tensor([math.sqrt(1 - lean**2), lean] + [0.0] * 6, dtype=torch.float64), torch.tensor([math.sqrt(1 - lean**2), -lean] + [0.0] * 6, dtype=torch.float64)
    k = torch.floor(torch.stack([one if at % 2 == 0 else other for at in range(count)])[:, None, :] * 2.0**15 + 0.5).long()
    v = torch.tensor([[[integer_spec.STREAM]] if at % 2 == 0 else [[-integer_spec.STREAM]] for at in range(count)]).expand(count, 1, 3).contiguous()
    written, keeps = torch.full((count, 1), 2**16), torch.full((count, 1), 2**31 - 1)
    cut = {}

    def counted(kind, value, limit):
        cut[kind] = cut.get(kind, 0) + int((value.abs() > limit).sum())

    read, kept, share, coarser = integer_spec.a_position_at_a_time(k, k, v, written, keeps, -4, counted)
    want_read, want_kept = a_matrix_plainly(k, k, v, written, keeps)
    assert float(want_kept.abs().max()) > 20 * integer_spec.STREAM, "the matrix is to grow far past a value's limit"
    assert int(coarser[0]) >= 3 and not cut.get("kept") and not cut.get("written") and not cut.get("given for a key")
    assert float((meant(kept, share, coarser) - want_kept).abs().max()) < 1e-3 * float(want_kept.abs().max())
    # then nothing is written and a tenth is forgotten at every position: the matrix is made finer again, not rounded away
    more = 60
    fading = integer_spec.a_position_at_a_time(torch.cat([k, k[:more]]), torch.cat([k, k[:more]]), torch.cat([v, v[:more]]), torch.cat([written, torch.zeros(more, 1, dtype=torch.long)]),
                                               torch.cat([keeps, torch.full((more, 1), int(0.9 * 2**31))]), -4)
    assert int(fading[3][0]) == 0
    assert float((meant(*fading[1:]) - want_kept * 0.9**more).abs().max()) < 1e-3 * float(want_kept.abs().max()) * 0.9**more


def test_the_core_brings_a_row_of_any_size_to_length_one_as_the_reference_does(lib):
    """A head's query or key: rows from a few units to the full 16 bits, one of nothing, one of a single number,
    each with gains and several shifts after them. The core's whole numbers are the reference's."""
    reference = integer_spec.Reference.__new__(integer_spec.Reference)
    generator = np.random.default_rng(11)
    for wide in (16, 128, 256):
        rows = [generator.integers(-scale, scale + 1, wide) for scale in (1, 3, 40, 500, 6000, 16383, 16384, 32767) for _ in range(4)]
        rows += [np.zeros(wide, dtype=np.int64), np.eye(wide, dtype=np.int64)[3] * 32767, np.eye(wide, dtype=np.int64)[0] * -5, np.full(wide, 32767), np.full(wide, -1)]
        for row in rows:
            for by in (11, 15, 19):
                gain = generator.integers(-2047, 2048, wide).astype(np.int32)
                out = np.zeros(wide, dtype=np.int16)
                row = np.ascontiguousarray(row, dtype=np.int64)
                lib.length_one_alone(row.ctypes.data, wide, gain.ctypes.data, by, out.ctypes.data)
                unit = reference.bare(torch.from_numpy(row)[None], integer_spec.UNIT, lifted=True)
                want = integer_spec.shift(unit * torch.from_numpy(gain.astype(np.int64)), by).clamp(-integer_spec.TOP, integer_spec.TOP)[0].numpy()
                assert np.array_equal(out, want), (wide, int(np.abs(row).max()), by)


@pytest.fixture(scope="module")
def exported_gated(tmp_path_factory):
    """A model whose every layer mixes its positions by attention with a gate, as whole numbers."""
    directory = tmp_path_factory.mktemp("gated")
    a_model_with_layers_of_two_kinds(directory, kinds=["full_attention"] * 3)
    torch.manual_seed(0)
    with torch.no_grad():
        return integer_spec.whole_numbers(integer_model.Model(directory), [tokens(40, seed) for seed in range(10, 16)], run=16)[0]


def test_attention_with_a_gate_is_the_references_by_every_way(exported_gated, lib, pool):
    """Every step of every layer, every way of taking the sums this machine has: the engine's whole numbers are
    the reference's. A head's width is its own here (the heads together are wider than the model), only part of
    a head is turned, and each layer notes its gate."""
    arrays = exported_gated
    assert arrays["kinds"].tolist() == [1, 1, 1] and arrays["head"].tolist() == [32, 8]
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        model = loaded(arrays, lib, pool, way, handle, from_=1)
        assert {(at.head, at.turned, at.across) for at in model.at} == {(32, 8, 128)} and model.width == 64
        results = engine.checked(model, arrays, reference, SHORT, LONG, threads=THREADS)
        different = [what for what, same in results if not same]
        assert not different, f"{way.name if way else 'own'}: {different}"
        # several jobs sharing a pass, each after a text of its own, and a job read in two parts of the model
        texts = [tokens(length, 60 + length) for length in (5, 9, 12, 30, 1)]
        jobs = [model.job(64) for _ in texts]
        for job, text in zip(jobs, texts):
            model.part(job, tokens=text[:-1]) if len(text) > 1 else None
        _, rows = model.together(jobs, [text[-1] for text in texts], scores=True)
        with torch.no_grad():
            for text, row in zip(texts, rows):
                assert np.array_equal(row, reference.forward(text)[0].numpy()), (way.name if way else "own", len(text))
            first, rest = model.job(64, 0, 2, gives_scores=False), model.job(64, 2, 3, reads_tokens=False)
            _, row = model.part(rest, hidden=model.part(first, tokens=texts[3]), scores=True)
            assert np.array_equal(row[-1], reference.forward(texts[3])[0].numpy())


def test_what_does_not_compute_attention_with_a_gate_says_so(exported_gated, tmp_path, lib, pool):
    """A model laid out beforehand as one file does not take such a model yet: it is refused in words."""
    from fjotur.engines.whole import image, shifts

    assert all(of.kind == shifts.GATED for of in shifts.of(exported_gated).layers)
    with pytest.raises(ValueError, match="is not written as one file yet"):
        image.write(loaded(exported_gated, lib, pool), tmp_path / "gated.img")


def core_of(arrays, lib, way, handle, pool):
    """A model on the processor's core with none of its pieces held yet."""
    return core.Whole(arrays, lib, 1, way=way, handle=handle, pool=pool, pieces=[])


def cards_core(how):
    """A card's core on this processor, each way it can go without a card: its steps as the library's, at the sizes
    of what is read or at the fixed sizes of passes that are kept; its weights as bytes; and what jobs remember
    read and written where it lies, by the card's own kernels, their text compiled for this processor."""
    from fjotur.engines.whole import card

    if how.startswith("memory where it lies"):
        import kernels_on_a_processor

        return card.Card("cpu", kept=None if how.endswith("step by step") else card.computed_again, own=kernels_on_a_processor.here(torch))
    if how.startswith(FROM_TEXT):  # the kernels a card's compiler makes of text, of the same text (and the card's own, as above): products as bytes
        import kernels_from_text_on_a_processor

        return card.Card("cpu", kept=None if how.endswith("step by step") else card.computed_again, products=None, maker=kernels_from_text_on_a_processor.FromTextOnAProcessor(torch))
    # (the first three are without kernels of the card's own, and said to be: run on a card whose maker has some
    # (``experiments/other-makers/compared_in_tests.py``), a core not told would be given them)
    return {"step by step": lambda: card.Card("cpu", kept=None, own=None), "passes kept": lambda: card.Card("cpu", kept=card.computed_again, own=None),
            "weights as bytes": lambda: card.Card("cpu", kept=card.computed_again, weights="bytes", own=None),
            # on a card: recorded, with its runs of small steps made one kernel each and its own kernels; and without each of those
            "recorded": lambda: card.Card("cuda"), "recorded, separate steps": lambda: card.Card("cuda", fused=False),
            "recorded, no kernel of its own": lambda: card.Card("cuda", own=None), "on a card, step by step": lambda: card.Card("cuda", kept=None)}[how]()


FROM_TEXT = "runs of steps as kernels"  # (``kernels_from_text_on_a_processor``: what a card with a compiler goes by, without the card)
CARDS = ["step by step", "passes kept", "weights as bytes", "memory where it lies", "memory where it lies, step by step"]
if torch.cuda.is_available():
    CARDS += ["recorded", "recorded, separate steps", "recorded, no kernel of its own", "on a card, step by step"]


@pytest.mark.parametrize("how", CARDS)
def test_attention_with_a_gate_is_the_references_on_a_cards_core(exported_gated, how):
    """A card's core computes attention with a gate: a text read in calls of several sizes, several jobs sharing
    passes after texts of their own, and a job read in two parts of the model give the reference's scores, each
    way the core can go; and a layer takes the room worked out for it beforehand."""
    arrays = exported_gated
    reference = integer_spec.Reference(arrays)
    model = cards_core(how).open(arrays)
    assert (model.head, model.turned, model.heads * model.head, model.width) == (32, 8, 128, 64)
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
        assert model.held(piece) == model.room_for(piece) > 0, piece
    text = tokens(70, 3)
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
    job, got, at = model.job(128), [], 0
    for size in (1, 2, 30, 37):
        got += list(model.part(job, tokens=text[at:at + size], wanted=size, scores=True)[1])
        at += size
    assert np.array_equal(np.stack(got), want), how
    texts = [tokens(length, 60 + length) for length in (5, 9, 12, 30, 2)]
    jobs = [model.job(64) for _ in texts]
    for job, text in zip(jobs, texts):
        model.part(job, tokens=text[:-2], wanted=0) if len(text) > 2 else None
    for back in (2, 1):
        _, rows = model.together(jobs, [text[-back] for text in texts], scores=True)
        with torch.no_grad():
            for text, row in zip(texts, rows):
                assert np.array_equal(row, reference.forward(text[:len(text) - back + 1])[0].numpy()), (how, len(text), back)
    first, rest = model.job(64, 0, 2, gives_scores=False), model.job(64, 2, 3, reads_tokens=False)
    _, row = model.part(rest, hidden=model.part(first, tokens=texts[3]), scores=True)
    with torch.no_grad():
        assert np.array_equal(row[-1], reference.forward(texts[3])[0].numpy()), how


def read_on_a_card_as_the_reference_reads(model, reference, how, sizes=(1, 2, 30, 37), split=1, tokens=tokens):
    """Every piece of a model held in the room worked out for it; then a text read in calls of several sizes,
    several jobs sharing passes after texts of their own, and a job read in two parts of the model (cut after
    ``split`` layers): each gives the reference's scores. ``tokens``: what makes a text of the model's tokens."""
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
        assert model.held(piece) == model.room_for(piece) > 0, piece
    text = tokens(sum(sizes), 3)
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
    job, got, at = model.job(128), [], 0
    for size in sizes:
        got += list(model.part(job, tokens=text[at:at + size], wanted=size, scores=True)[1])
        at += size
    assert np.array_equal(np.stack(got), want), how
    texts = [tokens(length, 60 + length) for length in (5, 9, 12, 30, 2)]
    jobs = [model.job(64) for _ in texts]
    for job, text in zip(jobs, texts):
        model.part(job, tokens=text[:-2], wanted=0) if len(text) > 2 else None
    for back in (2, 1):
        _, rows = model.together(jobs, [text[-back] for text in texts], scores=True)
        with torch.no_grad():
            for text, row in zip(texts, rows):
                assert np.array_equal(row, reference.forward(text[:len(text) - back + 1])[0].numpy()), (how, len(text), back)
    first, rest = model.job(64, 0, split, gives_scores=False), model.job(64, split, model.layers, reads_tokens=False)
    _, row = model.part(rest, hidden=model.part(first, tokens=texts[3]), scores=True)
    with torch.no_grad():
        assert np.array_equal(row[-1], reference.forward(texts[3])[0].numpy()), how


class DividedByOneNumber(torch.utils._python_dispatch.TorchDispatchMode):
    """Notes each division of floating point by one number for all (not a power of two) that is asked of the library."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func).removeprefix("aten.")
        if name.split(".")[0] in ("div", "div_", "true_divide", "true_divide_") and len(args) == 2 and not (kwargs or {}).get("rounding_mode"):
            over, by = args
            one = by if not isinstance(by, torch.Tensor) else by.item() if by.dim() == 0 else None  # (a tensor of one number with a shape is divided by as any tensor is)
            if isinstance(over, torch.Tensor) and over.dtype.is_floating_point and one is not None and math.frexp(float(one))[0] != 0.5:
                self.seen.append((name, tuple(over.shape), float(one)))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("name", FORMATS)
def test_a_cards_core_asks_the_library_for_no_division_by_one_number(exported, name):
    """A card's library may divide floating point by one number for all as it multiplies by one over it (CUDA's does),
    and the last place of what it gives is then not a processor's: the card's core, going by the library's steps
    alone, asks for no such division, whether the values are mixed or not, so that each step's numbers are the
    same on any card and not only what comes of them."""
    arrays = exported[name]
    with DividedByOneNumber() as divided, torch.no_grad():
        model = cards_core("step by step").open(arrays)
        for piece in [*range(model.layers), "table", "scores"]:
            model.hold(piece)
        job, text = model.job(64), tokens(12, 5)
        model.part(job, tokens=text[:9], wanted=9, scores=True)
        model.part(job, tokens=text[9:], wanted=3, scores=True)
    assert not divided.seen, divided.seen[:5]


@pytest.mark.parametrize("how", ["step by step", "memory where it lies", "memory where it lies, step by step", "runs of steps as kernels, step by step"]
                         + (["recorded", "on a card, step by step"] if torch.cuda.is_available() else []))
def test_a_value_that_is_not_16_bits_where_it_enters_a_product_is_refused_by_the_reference_and_on_a_cards_core(exported_several_streams, how):
    """A value that enters a product is a 16-bit number, whatever the file: a model that keeps several streams to a
    position multiplies by what a table (``sigmoid``) has just before a product, and with a table that is not a
    model's the product's values are past 16 bits. The reference sums nothing of them. A card's core, each way it
    can go, refuses the results of the pass (and of the next one: what it counted is asked of each pass anew),
    with the job left at nothing read; and a model whose own steps were given such a value once refuses that
    pass's results and gives the reference's scores to the job after it."""
    arrays = exported_several_streams
    text = its_tokens(24, 3)
    spoiled = {**arrays, "sigmoid": np.full_like(arrays["sigmoid"], 2**20)}
    with torch.no_grad(), pytest.raises(ValueError, match="not a 16-bit number"):
        integer_spec.Reference(spoiled).forward(text, at=[len(text) - 1])
    reference = integer_spec.Reference(arrays)
    key = "0.q.w"
    for value, taken in ((32767, True), (-32768, True), (32768, False), (-32769, False)):  # (the ends of 16 bits, and one past each)
        values = torch.zeros((1, reference.w[key].shape[1]), dtype=torch.int64)
        values[0, -1] = value
        with torch.no_grad(), contextlib.nullcontext() if taken else pytest.raises(ValueError, match="not a 16-bit number"):
            reference.sum_of(values, key)
    with pytest.raises(ValueError, match="sigmoid: its numbers go from .* to 1048576"):  # (a file with such a table is not opened at all;
        cards_core(how).open(spoiled)
    model = cards_core(how).open(arrays)  # so the table a core holds is changed after it, for what the core does should a value come so)
    model.always["sigmoid"] = model.always["sigmoid"] * 0 + 2**20
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
    job = model.job(64)
    for _ in range(2):
        with pytest.raises(ValueError, match="not a 16-bit number"):
            model.part(job, tokens=text, scores=True)
        assert job.read == 0 and model.always["past"].item() == 0
    with pytest.raises(ValueError, match="not a 16-bit number"):
        model.together([model.job(64), model.job(64)], [text[0], text[1]], scores=True)
    model = cards_core(how).open(arrays)
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
    with torch.no_grad():
        want = integer_spec.Reference(arrays).forward(text, at=[len(text) - 1]).numpy()
    t = model.card.t
    x = np.random.default_rng(5).integers(-32768, 32768, (2, model.width))
    not_16_bits = x.copy()
    x[0, 3], x[1, -1], not_16_bits[0, 3], not_16_bits[1, -1] = 0, 0, 40000, -(2**40)
    as_nothing, given = ([part for part in model._narrowed(t.from_numpy(values).to(model.card.device)) if t.is_tensor(part)] for values in (x, not_16_bits))
    assert model.always["past"].item() == 2 and len(given) >= 2 and all(t.equal(one, other) for one, other in zip(given, as_nothing, strict=True)), how
    model.always["past"].zero_()
    for bad in (32768, -32769, 2**40):
        model._narrowed(t.full((2, model.width), bad, dtype=t.int64, device=model.card.device))
        job = model.job(64)
        with pytest.raises(ValueError, match="not a 16-bit number"):
            model.part(job, tokens=text, scores=True)
        assert job.read == 0
        assert np.array_equal(model.part(model.job(64), tokens=text, scores=True)[1], want), (how, bad)
    for good in (-32768, 32767):
        model._narrowed(t.full((2, model.width), good, dtype=t.int64, device=model.card.device))
        assert np.array_equal(model.part(model.job(64), tokens=text, scores=True)[1], want), (how, good)


@pytest.mark.parametrize("how", ["memory where it lies", "memory where it lies, step by step"] + (["recorded", "on a card, step by step"] if torch.cuda.is_available() else []))
def test_several_streams_to_a_position_are_the_references_on_a_cards_core(exported_several_streams, how):
    """A model that keeps four streams to a position, on a card's core: a text read in calls of several sizes, jobs
    sharing passes, and a job read in two parts of the model (a position's four streams side by side between them)
    give the reference's scores, each way the core can go. What mixes the streams is each piece's own: a layer's
    two places, the scores' one, nothing going back at the last. A pass is reckoned to hold more than it would of
    one stream, and a text can be no longer than what the model's attention always looks at."""
    from fjotur.engines.whole import card

    arrays = exported_several_streams
    reference = integer_spec.Reference(arrays)
    model = cards_core(how).open(arrays)
    assert (model.streams, model.stream_width, model.width, model.positions) == (4, 256, 64, 515)
    read_on_a_card_as_the_reference_reads(model, reference, how, sizes=(1, 3, 56), split=3, tokens=its_tokens)
    held, last = model.kept[0], model.kept["scores"]
    assert {f"{called}.{short}" for called in ("first", "second") for short in ("down", "up", "back", "gain")} <= set(held) and "G_attn" not in model.always
    assert {"last.down", "last.up", "last.gain"} <= set(last) and "last.back" not in last and tuple(held["first.gain"].shape) == (4, 64)
    assert [held[f"first.{short}"]["rows"] for short in ("down", "up", "back")] == [16, 256, 4]
    text = its_tokens(40, 9)
    reference.seen = []
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
    streams, reference.seen = dict(reference.seen), None
    between = model.part(model.job(64, 0, 1, gives_scores=False), tokens=text)
    assert between.shape == (len(text), 4 * 64) and np.array_equal(between, streams["0 stream"].numpy()), how
    assert np.array_equal(model.part(model.job(64, 1, 4, reads_tokens=False), hidden=between, wanted=len(text), scores=True)[1], want), how
    with pytest.raises(ValueError):
        model.part(model.job(64, 1, 4, reads_tokens=False), hidden=between[:, :64])  # one stream of the four
    name = model._of_one(0, model.layers, True, 512, 256, 512)
    model.streams = 1
    of_one = model._said(name)
    model.streams = 4
    assert model._said(name) - of_one == card.STREAMS_HOLD * 256 * 256 and name not in model.took
    with pytest.raises(ValueError, match="no room left for these positions"):
        model.part(model.job(600), tokens=its_tokens(516, 4))


@pytest.mark.parametrize("how", CARDS)
@pytest.mark.parametrize("name", MIXTURES)
def test_a_mixture_of_experts_is_the_references_on_a_cards_core(exported_mixture, name, how):
    """A card's core computes a feed-forward step that is a mixture of experts, each way the core can go: both
    families of such models (their experts weighted by the softmax of the chosen ones' scores, or by what each
    has of the softmax over all; with and without an expert every position goes through), values in runs and
    mixed. A layer's experts are on the card as three products, each of all the experts' matrices."""
    from fjotur.engines.whole import card

    arrays = exported_mixture[name]
    model = cards_core(how).open(arrays)
    experts, chosen, mixing, shared = (arrays["moe"].tolist() + [0])[:4]
    assert (model.experts, model.chosen, model.shared, model.counted) == (EXPERTS, CHOSEN, bool(shared), card.MIXINGS[mixing]) and mixing == MIXTURES[name][2]
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(arrays), how)
    held = model.kept[0]
    assert set(held["experts"]) == {"gate", "up", "down"} and ("shared.down" in held) == ("share" in held) == bool(shared) and "gate" not in held
    assert [held["experts"][short]["rows"] for short in ("gate", "up", "down")] == [EXPERT_INNER, EXPERT_INNER, WIDTH]
    assert [len(held["experts"][short]["by"]) for short in ("gate", "up", "down")] == [EXPERTS * EXPERT_INNER, EXPERTS * EXPERT_INNER, EXPERTS * WIDTH]


@pytest.mark.parametrize("how", CARDS)
@pytest.mark.parametrize("name", [name for name, (run, _, _) in MIXTURES.items() if run == 16])
def test_experts_scored_alike_are_chosen_alike_on_a_cards_core(exported_mixture, name, how, monkeypatch):
    """Three experts given the same router row score the same at every position; a card's core sends a position
    through the lower-numbered of them, as the reference does, wherever they are the best or tie for the last
    place: its scores are the reference's at every position. And that does not turn on which of two equal
    numbers the library's step for the largest few takes first: with one that takes the later, the same."""
    arrays = dict(exported_mixture[name])
    for layer in range(LAYERS):
        w, f = arrays[f"{layer}.route.w"].copy(), arrays[f"{layer}.route.f"].copy()
        w[[1, 4]], f[[1, 4]] = w[3], f[3]
        arrays[f"{layer}.route.w"], arrays[f"{layer}.route.f"] = w, f
    reference = integer_spec.Reference(arrays)
    reference.feed.picked = []
    with torch.no_grad():
        want = reference.forward(LONG[:120], at=list(range(120))).numpy()
    picked = torch.cat(reference.feed.picked)
    assert bool(((picked == 1).any(-1) & ~(picked == 3).any(-1)).any()) and not bool((picked == 4).any())  # the lower two of the three, never the third
    model = cards_core(how).open(arrays)
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
    largest_few = torch.topk

    def the_later_of_equals(numbers, count, dim=-1):
        # (a sort that keeps equal numbers in their order: which of them the library's own step takes differs from processor to processor)
        found = torch.sort(numbers.flip(dim), dim=dim, descending=True, stable=True)
        return type("Found", (), {"values": found.values.narrow(dim, 0, count), "indices": numbers.shape[dim] - 1 - found.indices.narrow(dim, 0, count)})

    ties = torch.tensor([[5, 7, 7, 1, 7, 7]])
    assert largest_few(ties, 2).indices.tolist() != the_later_of_equals(ties, 2).indices.tolist() == [[5, 4]]
    for takes in (largest_few, the_later_of_equals):
        monkeypatch.setattr(torch, "topk", takes)
        job, got = model.job(128), []
        for at in range(0, 120, 40):
            got += list(model.part(job, tokens=LONG[at:at + 40], wanted=40, scores=True)[1])
        assert np.array_equal(np.stack(got), want), (how, takes.__name__)
        model.recorded.clear()  # (a pass that is kept is made again with the other step)


@pytest.mark.parametrize("how", ["step by step", "passes kept"] + (["recorded"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("whose", ["the chosen experts'", "the shared expert's"])
def test_what_an_expert_makes_is_cut_off_at_the_streams_limit_on_a_cards_core(exported_mixture, whose, how):
    """What an expert makes is kept finer than the stream and cut off at the stream's limit, that much finer,
    before it is counted: a model whose experts (or whose expert every position goes through) make numbers past
    that limit gives the reference's scores on a card's core, which cuts them off where the reference does."""
    arrays = dict(exported_mixture["a mixture named apart with a shared expert, runs of 16"])
    text = tokens(40, 9)

    def cut_off(given):
        reference = integer_spec.Reference(given)
        reference.cut = {}
        with torch.no_grad():
            scores = reference.forward(text, at=list(range(len(text)))).numpy()
        return reference.cut["an expert's sums"][0], scores

    assert cut_off(arrays)[0] == 0
    for layer in range(LAYERS):  # their last products' sums 2^12 times what they were
        for name in ([f"{layer}.e{expert}.down" for expert in range(EXPERTS)] if whose.startswith("the chosen") else [f"{layer}.shared.down"]):
            arrays[name + ".f"] = arrays[name + ".f"] - 12
    times, want = cut_off(arrays)
    assert times > 0
    model = cards_core(how).open(arrays)
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
    assert np.array_equal(model.part(model.job(64), tokens=text, wanted=len(text), scores=True)[1], want), how


def each_against_a_matrix_of_its_own(model, reference, names, more, x, which, limit):
    """Several matrices of one shape held as one product; each position against the one ``which`` says, with the
    card's steps taking all of it at once and a little at a time. Against the reference's product of that matrix
    alone, for each position."""
    from fjotur.engines.whole import card

    t = model.card.t
    held = model._product(names, more, False)
    with torch.no_grad():
        want = np.concatenate([reference.product(torch.from_numpy(x[at:at + 1]), *names[one].split("."), more, 0, limit).numpy() for at, one in enumerate(which)])
        for at_once in (card.FLOATS_AT_ONCE, 4096):
            before, card.FLOATS_AT_ONCE = card.FLOATS_AT_ONCE, at_once
            try:
                got = model._product_of(model._narrowed(t.from_numpy(x)), held, limit, which=t.from_numpy(which)).numpy()
            finally:
                card.FLOATS_AT_ONCE = before
            assert got.shape == (len(x), held["rows"]) and np.array_equal(got, want), (names[0], at_once)


@pytest.mark.parametrize("weights", ["floats", "bytes", "both"])
@pytest.mark.parametrize("name", ["runs of 16", "runs of 24", "one run, mixed by 32"])
def test_a_card_sums_each_position_against_a_matrix_of_its_own(exported, name, weights):
    """What a mixture of experts asks of a card's products: several matrices kept one under another as one, and
    each position summed against the rows of one of them. However the card keeps its weights, with values in
    runs (the last run not full) and mixed, each row with a shift of its own, up or down."""
    from fjotur.engines.whole import card

    arrays = dict(exported[name])
    names = ("0.gate", "1.gate", "0.up", "1.up")
    made = np.random.default_rng(53)
    for downward in (False, True):
        for each in names:  # every row on a grid of its own: some shifted up, unless all are to go down
            arrays[each + ".f"] = made.integers(-9 if downward else -19, -5, len(arrays[each + ".f"]))
        reference, model = integer_spec.Reference(arrays), card.Card("cpu", kept=None, weights=weights).open(arrays)
        x = made.integers(-32767, 32768, (11, WIDTH))
        x[0], x[1] = 32767, -32767
        each_against_a_matrix_of_its_own(model, reference, names, 14, x, made.integers(0, len(names), len(x)), None if downward else 2**15 - 1)
        assert model._product(names, 14, False)["down"] is downward


def test_a_mixture_a_cards_core_does_not_compute_is_refused_in_words(exported_mixture):
    """A file that says its experts are weighted a way a card's core has not, or says its mixture in a way no core
    knows, is refused where it is opened; one whose experts are not all of one shape and kept one way, where the
    layer is to be held."""
    from fjotur.engines.whole import card

    arrays = exported_mixture["a mixture, runs of 16"]
    assert len(card.MIXINGS) == len(integer_spec.MIXINGS)
    with pytest.raises(ValueError, match="weighted the way numbered 2: a card's core does not compute that"):
        card.Card("cpu", kept=None).open({**arrays, "moe": np.array([EXPERTS, CHOSEN, 2])})
    for said in ([EXPERTS, EXPERTS + 1, 0], [EXPERTS, 0, 0], [EXPERTS, CHOSEN, 0, 2], [EXPERTS, CHOSEN], [EXPERTS, CHOSEN, 0, 1, 0]):
        with pytest.raises(ValueError, match="its mixture of experts is said in a way this program does not know"):
            card.Card("cpu", kept=None).open({**arrays, "moe": np.array(said)})
    fewer = {**arrays, **{f"0.e1.{name}.{what}": arrays[f"0.e1.{name}.{what}"][:-16] for name in ("gate", "up") for what in "wf"}, "0.e1.down.w": arrays["0.e1.down.w"][:, :-16]}
    model = card.Card("cpu", kept=None).open(fewer)
    with pytest.raises(ValueError, match="0.e0.gate and the others of its layer are not of one shape and kept one way"):
        model.hold(0)


@pytest.fixture(scope="module", params=[4, 6], ids=["values narrower than attention's heads together", "values wider"])
def exported_two_kinds(request, tmp_path_factory):
    """A model of three layers that keep a matrix to one of attention with a gate, as whole numbers. Half of every
    layer's heads forget slowly, so that their matrices come to stand for a share of themselves."""
    from safetensors.torch import load_file, save_file

    directory = tmp_path_factory.mktemp("two_kinds")
    a_model_with_layers_of_two_kinds(directory, value_heads=request.param)
    held = load_file(directory / "model.safetensors")
    for name in [name for name in held if name.endswith("linear_attn.A_log")]:
        held[name][:request.param // 2] -= 8
    save_file(held, directory / "model.safetensors")
    torch.manual_seed(0)
    with torch.no_grad():
        return integer_spec.whole_numbers(integer_model.Model(directory), [tokens(150, seed) for seed in range(10, 16)], run=16)[0]


def test_a_layer_that_keeps_a_matrix_is_the_references_by_every_way(exported_two_kinds, lib, pool):
    """Every step of every layer, every way of taking the sums this machine has: the engine's whole numbers are the
    reference's, and so are the matrices, shares and coarseness a text leaves. Then what only an engine has: jobs
    sharing a pass, each after a text of its own (some shorter than the positions a column is summed over); a job
    read in two parts of the model, the second starting after layers of both kinds; and tokens taken back."""
    arrays = exported_two_kinds
    heads = int(arrays["kept"][1])
    assert arrays["kinds"].tolist() == [2, 2, 2, 1] * 2 and arrays["kept"].tolist() == [2, heads, 16, 24] and arrays["0.taps.w"].shape == (64 + heads * 24, 4)
    reference = integer_spec.Reference(arrays)

    def scores(text):
        with torch.no_grad():
            return reference.forward(text)[0].numpy()

    def scores_of_all(text):
        with torch.no_grad():
            return reference.forward(text, at=list(range(len(text)))).numpy()

    for way, handle in ways_for(lib, arrays):
        name = way.name if way else "own"
        model = loaded(arrays, lib, pool, way, handle, from_=1)
        assert model.matrices == (2, heads, 16, 24, 4) and model.own.nbytes > 2 * 2 * model.state.room * 64
        results = engine.checked(model, arrays, reference, SHORT, LONG, threads=THREADS)
        different = [what for what, same in results if not same]
        assert not different, f"{name}: {different}"
        assert max(int(model.own.layer(layer)[1].min()) for layer in (0, 4)) < 2**31, "a head that forgets slowly is to have a share of its own"
        # heads whose own numbers put their fading past either end of the table of what is kept: all kept, or nothing
        ends = dict(arrays)
        ends["0.fade.A"] = np.where(np.arange(heads) % 2, 9 * 2**11, -40 * 2**11)
        ends["4.fade.A"] = np.where(np.arange(heads) % 2, -40 * 2**11, 9 * 2**11)
        at_ends, text = loaded(ends, lib, pool, way, handle, from_=1), tokens(40, 5)
        with torch.no_grad():
            past = integer_spec.Reference(ends)
            past.seen = []
            want = past.forward(text, at=list(range(len(text)))).numpy()
        keeps = dict(past.seen)["0 keeps"]
        assert set(keeps[:, 0].tolist()) == {2**31 - 1} and set(keeps[:, 1].tolist()) == {0}
        assert np.array_equal(at_ends.read(text, wanted=len(text), scores=True)[1], want) and not np.array_equal(want, scores_of_all(text)), name
        # several jobs sharing passes, each after a text of its own: one token each, four times over
        texts = [tokens(length, 60 + length) for length in (8, 12, 15, 33, 4, 5, 6)]
        jobs = [model.job(64) for _ in texts]
        for job, text in zip(jobs, texts):
            model.part(job, tokens=text[:-4]) if len(text) > 4 else None
        for back in (4, 3, 2, 1):
            _, rows = model.together(jobs, [text[-back] for text in texts], scores=True)
            for text, row in zip(texts, rows):
                assert np.array_equal(row, scores(text[:len(text) - back + 1])), (name, len(text), back)
        # a job read in two parts of the model, in two calls
        first, rest = model.job(64, 0, 5, gives_scores=False), model.job(64, 5, 8, reads_tokens=False)
        text = texts[3]
        for some in (text[:2], text[2:]):
            _, row = model.part(rest, hidden=model.part(first, tokens=some), scores=True)
        assert np.array_equal(row[-1], scores(text)), name
        # taking tokens back: all of them (which can be undone until something is read) or none
        job = jobs[3]
        with pytest.raises(ValueError, match="all of them or none"):
            job.take_back(3)
        assert job.read == len(text)
        job.take_back(len(text))
        job.take_back(-len(text))
        assert job.read == len(text) and np.array_equal(model.part(job, tokens=[7], scores=True)[1][0], scores(text + [7])), name
        # ... or some of a pass read to be taken back: fewer positions than a column is summed over and more, from
        # the first position, more than room is first made for; the whole model, and either part of it
        stream = model.part(model.job(64, 0, 5, gives_scores=False), tokens=text)
        for before, more in ((6, 5), (2, 3), (0, 4), (3, 20)):
            gives_back_what_was_read_to_be_taken_back(lambda: model.job(64), lambda job, start, stop, **how: model.part(
                job, tokens=text[start:stop], wanted=stop - start, scores=True, **how)[1], before, more)
            gives_back_what_was_read_to_be_taken_back(lambda: model.job(64, 0, 5, gives_scores=False), lambda job, start, stop, **how: model.part(
                job, tokens=text[start:stop], **how), before, more)
            gives_back_what_was_read_to_be_taken_back(lambda: model.job(64, 5, 8, reads_tokens=False), lambda job, start, stop, **how: model.part(
                job, hidden=stream[start:stop], wanted=stop - start, scores=True, **how)[1], before, more)
        assert model.job(64).nbytes == job.nbytes and job.back.rows == 0  # (nothing is kept for it until a pass asks)
        eighty = tokens(80, 9)  # as many positions as are ever kept so, in a pass of their own and in one with positions before them
        of_all = lambda job, start, stop, **how: model.part(job, tokens=text[start:stop], wanted=stop - start, scores=True, **how)[1]  # noqa: E731
        if way is None:  # (once: by the way of taking sums this build has without being told one)
            gives_back_what_was_read_to_be_taken_back(lambda: model.job(128), lambda job, start, stop, **how: model.part(
                job, tokens=eighty[start:stop], wanted=stop - start, scores=True, **how)[1], 3, core.MOST_TAKEN_BACK)
        gives_back_with_its_layers_let_go(model, text, of_all)
        gives_back_with_its_layers_let_go(model, text, lambda job, start, stop, **how: model.part(job, tokens=text[start:stop], **how), first=0, last=5, gives_scores=False)
        gives_back_how_coarse_its_matrices_stood(model, text)
        # room for more positions is made when a pass asks for more: a pass kept before still gives its positions back where the larger one could not be read
        small, never = model.job(16), model.job(16)
        of_all(small, 0, 6), of_all(small, 6, 9, to_take_back=2), of_all(never, 0, 8)
        with pytest.raises(ValueError, match="no room"):
            of_all(small, 9, 29, to_take_back=19)
        assert small.back.rows >= 19
        small.take_back(1)
        assert all(np.array_equal(mine, its) for mine, its in zip((n for layer in range(8) for n in small.layer(layer)), (n for layer in range(8) for n in never.layer(layer)), strict=True))
        assert np.array_equal(of_all(small, 8, 11), of_all(never, 8, 11))
        several = model.model.threads  # the heads put back by several threads at once, as a model of some size has them put back
        model.model.threads = 3
        try:
            for before, more in ((6, 5), (0, 4), (3, 20)):
                gives_back_what_was_read_to_be_taken_back(lambda: model.job(64), of_all, before, more)
            gives_back_how_coarse_its_matrices_stood(model, text)
        finally:
            model.model.threads = several
        # what a job remembers, taken to another job's memory a layer at a time: the other reads on as this one would
        moved = model.job(64)
        for layer in range(model.layers):
            moved.put(layer, *job.layer(layer), job.read)
        moved.stands_at(job.read)
        moved.take_back(0)  # (where it stands: nothing to do, and nothing refused)
        with pytest.raises(ValueError, match="all of them or none"):
            moved.take_back(1)  # (what gave the first job's positions back does not come along)
        assert np.array_equal(model.part(moved, tokens=[9], scores=True)[1][0], scores(text + [7, 9])), name
        # a job that has read nothing starts from nothing, whatever its memory held
        job.take_back(job.read)
        for numbers, _ in job.kept:
            numbers[:] = 77
        assert job.read == 0 and np.array_equal(model.part(job, tokens=texts[0], scores=True)[1][0], scores(texts[0])), name


def core_matrix(lib, k, q, v, written, keeps, finer_read, calls=(None,)):
    """``integer_spec.a_position_at_a_time`` as the core computes it, a head at a time, the positions in so many calls."""
    count, heads, wide = v.shape
    key_wide = k.shape[-1]
    read = np.zeros((count, heads, wide), dtype=np.int64)
    kept, share, coarser = np.zeros((heads, wide, key_wide), dtype=np.int32), np.full(heads, 2**31, dtype=np.int64), np.zeros(heads, dtype=np.int64)  # (a matrix as the core keeps it: a value's column after another)
    ends = [count if end is None else end for end in calls]
    for head in range(heads):
        for start, end in zip([0, *ends], ends):
            given = [np.ascontiguousarray(value, dtype=dtype) for value, dtype in (
                (k[start:end, head], np.int16), (q[start:end, head], np.int16), (v[start:end, head], np.int32), (written[start:end, head], np.int32), (keeps[start:end, head], np.int64))]
            mine, out = np.ascontiguousarray(kept[head]), np.zeros((end - start, wide), dtype=np.int64)
            lib.matrix_alone(mine.ctypes.data, share[head:].ctypes.data, coarser[head:].ctypes.data, *(value.ctypes.data for value in given),
                             end - start, finer_read, key_wide, wide, out.ctypes.data)
            kept[head], read[start:end, head] = mine, out
    return read, kept.transpose(0, 2, 1), share, coarser


def test_the_core_changes_a_matrix_as_the_reference_does(lib):
    """What no text of a small model brings: a share that comes to exactly a half, a head that keeps nothing, values
    and keys at their limits, a matrix that fills and is halved and one that fades and stands finer again, what
    is read on grids finer and coarser than a value's, and a matrix that can be halved no more. The core's whole
    numbers are the reference's, read in one call and in several."""
    def same(k, q, v, written, keeps, finer_read, calls, began=None):
        want = integer_spec.a_position_at_a_time(k, q, v, written, keeps, finer_read, began=began)
        if began is None:
            got = core_matrix(lib, k.numpy(), q.numpy(), v.numpy(), written.numpy(), keeps.numpy(), finer_read, calls)
        else:  # one head, from where it stood
            mine, share, coarser = (np.ascontiguousarray(value.numpy()[0].T, dtype=dtype) for value, dtype in zip(began, (np.int32, np.int64, np.int64)))
            share, coarser, out = share.reshape(1), coarser.reshape(1), np.zeros((len(v), v.shape[-1]), dtype=np.int64)
            given = [np.ascontiguousarray(value.numpy(), dtype=dtype) for value, dtype in ((k[:, 0], np.int16), (q[:, 0], np.int16), (v[:, 0], np.int32), (written[:, 0], np.int32), (keeps[:, 0], np.int64))]
            lib.matrix_alone(mine.ctypes.data, share.ctypes.data, coarser.ctypes.data, *(value.ctypes.data for value in given), len(v), finer_read, k.shape[-1], v.shape[-1], out.ctypes.data)
            got = (out[:, None], mine.T[None], share, coarser)
        return all(np.array_equal(mine, theirs.numpy()) for mine, theirs in zip(got, want)), want

    torch.manual_seed(2)
    count, heads, wide, key_wide = 60, 3, 4, 8
    k = torch.nn.functional.normalize(torch.randn(count, heads, key_wide, dtype=torch.float64), dim=-1)
    k, q = torch.floor(k * 2.0**15 + 0.5).long().clamp(-32767, 32767), torch.floor(k.roll(1, 0) * 2.0**15 + 0.5).long().clamp(-32767, 32767)
    v = torch.randint(-(2**20), 2**20, (count, heads, wide))
    written, keeps = torch.full((count, heads), 2**15), torch.full((count, heads), 2**31 - 1)
    keeps[0, 0], keeps[30, 1] = 2**30 + 1, 0
    for finer_read in (0, 5, -9, integer_spec.FINEST_READ):
        for calls in ((None,), (1, 2, 31, None), tuple(range(1, count + 1))):
            assert same(k, q, v, written, keeps, finer_read, calls)[0], (finer_read, calls)
    # every number at its limit, of every sign, and any amounts written and kept
    generator = torch.Generator().manual_seed(4)
    for trial in range(20):
        k = torch.randint(-32767, 32768, (40, 2, key_wide), generator=generator)
        q = torch.randint(-32767, 32768, (40, 2, key_wide), generator=generator)
        v = torch.randint(-integer_spec.STREAM, integer_spec.STREAM + 1, (40, 2, wide), generator=generator)
        v[::3] = integer_spec.STREAM * (1 if trial % 2 else -1)
        written = torch.randint(0, 2**16 + 1, (40, 2), generator=generator)
        keeps = torch.randint(0, 2**31, (40, 2), generator=generator)
        keeps[trial % 7::5] = 2**31 - 1
        assert same(k, q, v, written, keeps, -3 * (trial % 4), (7, 8, None))[0], trial
    # a matrix that fills (two keys nearly along one another, values at their limit of opposite signs) and then fades
    filling, lean = 1500, 1 / 16
    one, other = torch.tensor([math.sqrt(1 - lean**2), lean] + [0.0] * 6, dtype=torch.float64), torch.tensor([math.sqrt(1 - lean**2), -lean] + [0.0] * 6, dtype=torch.float64)
    k = torch.floor(torch.stack([one if at % 2 == 0 else other for at in range(filling + 80)])[:, None, :] * 2.0**15 + 0.5).long()
    v = torch.tensor([[[integer_spec.STREAM]] if at % 2 == 0 else [[-integer_spec.STREAM]] for at in range(filling + 80)]).expand(filling + 80, 1, 3).contiguous()
    written = torch.cat([torch.full((filling, 1), 2**16), torch.zeros(80, 1, dtype=torch.long)])
    keeps = torch.cat([torch.full((filling, 1), 2**31 - 1), torch.full((80, 1), int(0.9 * 2**31))])
    alike, want = same(k, k, v, written, keeps, -4, (filling // 2, filling, None))
    assert alike and int(integer_spec.a_position_at_a_time(k[:filling], k[:filling], v[:filling], written[:filling], keeps[:filling], -4)[3][0]) >= 2 and int(want[3][0]) == 0
    # a matrix that stands as coarse as it can and is still filled: its numbers are cut off, here as there
    for coarser in (integer_spec.COARSEST, integer_spec.COARSEST - 1, integer_spec.COARSEST - 3):
        began = (torch.randint(-(2**31) + 1, 2**31, (1, key_wide, 3), generator=generator), torch.tensor([int(0.8 * 2**31)]), torch.tensor([coarser]))
        huge = torch.full((6, 1, 3), integer_spec.STREAM)
        alike, want = same(k[:6], k[:6], huge, torch.full((6, 1), 2**16), torch.full((6, 1), 2**31 - 1), -4, None, began)
        assert alike and int(want[3][0]) == min(coarser + 1, integer_spec.COARSEST), coarser
    cut = []  # (the last of them began as coarse as can be: numbers past the room a position needs were cut off, not halved)
    integer_spec.a_position_at_a_time(k[:6], k[:6], huge, torch.full((6, 1), 2**16), torch.full((6, 1), 2**31 - 1), -4,
                                      lambda kind, value, limit: cut.append(kind) if int((value.abs() > limit).sum()) else None, (began[0], began[1], torch.tensor([integer_spec.COARSEST])))
    assert "kept" in cut
    # on both sides of where what is written no longer goes in as two 32-bit parts: a matrix 3 times coarser and one 4 times,
    # values of every sign at their limit written whole (what is written is then about 2^30, either way)
    for coarser in (0, 2, 3, 4, 5):
        began = (torch.randint(-(2**29), 2**29, (1, key_wide, 3), generator=generator), torch.tensor([int(0.8 * 2**31)]), torch.tensor([coarser]))
        large = torch.randint(0, 2, (30, 1, 3), generator=generator) * 2 * integer_spec.STREAM - integer_spec.STREAM
        any_keys = torch.randint(-32767, 32768, (30, 1, key_wide), generator=generator)
        alike, want = same(any_keys, k[:30], large, torch.full((30, 1), 2**16), torch.full((30, 1), 2**31 - 1), -4, None, began)
        assert alike and int(want[3][0]) >= coarser, coarser
    # a matrix whose largest number is exactly the room a position needs is left as it is; one past it is halved
    for most in (integer_spec.ROOM, -integer_spec.ROOM, integer_spec.ROOM + 1):
        began = (torch.randint(-(2**29), 2**29, (1, key_wide, 3), generator=generator), torch.tensor([int(0.8 * 2**31)]), torch.tensor([1]))
        began[0][0, 3, 1] = most
        alike, want = same(k[:2], k[:2], huge[:2] // 1000, torch.full((2, 1), 2**10), torch.full((2, 1), 2**31 - 1), -4, None, began)
        assert alike and int(want[3][0]) == (2 if most > integer_spec.ROOM else 1), most
    # a share that comes to exactly a half while the matrix stands coarser: doubled, and the matrix one finer, nothing rounded
    began = (torch.randint(-(2**29), 2**29, (1, key_wide, 3), generator=generator), torch.tensor([2**31]), torch.tensor([2]))
    alike, want = same(k[:1], k[:1], huge[:1] // 1000, torch.zeros(1, 1, dtype=torch.long), torch.full((1, 1), 2**30), -4, None, began)
    assert alike and int(want[3][0]) == 1 and int(want[2][0]) == 2**31 and torch.equal(want[1], began[0])


def test_the_core_brings_what_a_matrix_gives_to_length_one_as_the_reference_does(lib):
    """Rows of up to 32 bits, with and without the number the model adds under the root: rows far under that
    number's root, rows far over it, a row of nothing. The core's whole numbers are the reference's."""
    reference = integer_spec.Reference.__new__(integer_spec.Reference)
    generator = np.random.default_rng(13)
    for wide in (24, 128):
        rows = [generator.integers(-scale, scale + 1, wide) for scale in (1, 3, 40, 500, 6000, 16383, 16384, 2**20, 2**23 - 1, 2**24, 2**27, 2**30, 2**31 - 1) for _ in range(3)]
        rows += [np.zeros(wide, dtype=np.int64), np.eye(wide, dtype=np.int64)[3] * (2**31 - 1), np.full(wide, 2**31 - 1), np.full(wide, -(2**31) + 1), np.eye(wide, dtype=np.int64)[0] * -5]
        for row in rows:
            row = np.ascontiguousarray(row, dtype=np.int64)
            for floor in (None, [1, 2], [10**6, 1001], [3 * 10**11, 547723], [2**61, 2**31 - 1]):
                for is_wide in (True, False):
                    if not is_wide and max(int(np.abs(row).max()), floor[1] if floor else 0) >= 2**24:
                        continue  # a row within 24 bits is what the narrower way is for
                    out, under = np.zeros(wide, dtype=np.int16), None if floor is None else np.array(floor, dtype=np.int64)
                    lib.to_length_one_alone(row.ctypes.data, wide, None if under is None else under.ctypes.data, int(is_wide), out.ctypes.data)
                    want = reference.bare(torch.from_numpy(row)[None], integer_spec.UNIT, floor=floor, lifted=True, wide=is_wide)[0].numpy()
                    assert np.array_equal(out, want), (wide, int(np.abs(row).max()), floor, is_wide)


def test_a_layer_of_either_new_kind_takes_the_room_worked_out_beforehand(exported_two_kinds, lib, pool):
    """A layer that keeps a matrix and one of attention with a gate, each held alone: what it takes in memory is
    what was worked out from the sizes of its arrays, for every way of taking the sums."""
    for way, handle in ways_for(lib, exported_two_kinds):
        model = core.Whole(exported_two_kinds, lib, 1, way=way, handle=handle, pool=pool, pieces=[])
        for piece in (0, 3):
            model.hold(piece)
            assert model.held(piece) == model.room_for(piece) > 0, (piece, way and way.name)
        assert model.room_for(0) != model.room_for(3)


def test_what_does_not_compute_a_layer_that_keeps_a_matrix_says_so(exported_two_kinds, tmp_path, lib, pool, monkeypatch):
    """A model laid out beforehand as one file does not take such a model. A card's core without the card's own
    kernels does not either, where going without them is switched off. Each in words."""
    from fjotur.engines.whole import card, image

    assert card.Card.matrix_without_kernels is True  # (since it ran on a real card)
    monkeypatch.setattr(card.Card, "matrix_without_kernels", False)
    for kept in (None, card.computed_again):
        with pytest.raises(ValueError, match="by the card's own kernels.*switched off"):
            card.Card("cpu", kept=kept).open(exported_two_kinds)
    monkeypatch.setattr(card.Card, "matrix_without_kernels", True)
    model = card.Card("cpu", kept=None).open(exported_two_kinds)
    # what a pass holds of a job's matrices while the library's operations change them is in what the core says a pass takes
    name, (_, heads, key_wide, wide, _) = model._of_one(0, model.layers, True, 512, 64, 512), model.matrices
    model.matrix_alone = False
    with_kernels = model._said(name)
    model.matrix_alone = True
    assert model._said(name) - with_kernels == card.MATRIX_BY_LIBRARY * heads * wide * key_wide > 0
    with pytest.raises(ValueError, match="is not written as one file yet"):
        image.write(loaded(exported_two_kinds, lib, pool), tmp_path / "kept.img")


# (on a card: with its own kernels, which a card that keeps its small steps separate does not have)
WHERE_IT_LIES = ["memory where it lies", "memory where it lies, step by step"] + (["recorded", "on a card, step by step"] if torch.cuda.is_available() else [])
# The ways a card's core computes a layer that keeps a matrix: by the card's own kernels, which read a job's memory where
# it lies; and without them, by the library's operations of the job's memory as it is.
KEEPING_A_MATRIX = WHERE_IT_LIES + ["step by step", "passes kept", "weights as bytes"] + (["recorded, no kernel of its own"] if torch.cuda.is_available() else [])


@pytest.fixture
def without_kernels_too(monkeypatch):
    """A card's core takes a model with layers that keep a matrix without the card's own kernels as well, and chooses
    the places a model's attention looks at: said for the test (``Card.matrix_without_kernels``,
    ``Card.choosing_without_kernels``), whatever the two are set to."""
    from fjotur.engines.whole import card

    monkeypatch.setattr(card.Card, "matrix_without_kernels", True)
    monkeypatch.setattr(card.Card, "choosing_without_kernels", True)


@pytest.mark.parametrize("how", KEEPING_A_MATRIX)
def test_a_layer_that_keeps_a_matrix_is_the_references_on_a_cards_core(exported_two_kinds, lib, pool, how, without_kernels_too):
    """A card's core computes both kinds of layer, by the card's own kernels or without them: a text read in calls of
    several sizes, jobs sharing passes after texts of their own, and a job read in two parts of the model give
    the reference's scores. What a job remembers is the processor's core's to the byte at every count of tokens
    read, so a job goes from one core to the other and reads on; and tokens are taken back all or none."""
    arrays = exported_two_kinds
    heads = int(arrays["kept"][1])
    reference = integer_spec.Reference(arrays)

    def scores(text):
        with torch.no_grad():
            return reference.forward(text)[0].numpy()

    model, processor = cards_core(how).open(arrays), loaded(arrays, lib, pool)
    assert model.matrices == (2, heads, 16, 24, 4)
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
        assert model.held(piece) == model.room_for(piece) > 0, piece
    # what is read brought to length one, with numbers under the root that no model here has: rows far under and far over them
    generator = torch.Generator().manual_seed(21)
    for floor in ([1, 2], [10**6, 1001], [3 * 10**11, 547723], [2**61, 2**31 - 1]):
        rows = torch.cat([torch.randint(-scale, scale + 1, (4, 24), generator=generator) for scale in (1, 40, 6000, 2**20, 2**27, 2**31 - 1)] + [torch.zeros(1, 24, dtype=torch.int64)])
        want = reference.bare(rows, integer_spec.UNIT, floor=floor, lifted=True, wide=True)
        assert torch.equal(model._read_to_length_one(rows.to(model.card.device), floor).cpu(), want), floor
    text = tokens(70, 3)
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
    job, twin, got, at = model.job(128), processor.job(128), [], 0
    for size in (1, 1, 3, 2, 26, 37):  # (the first calls shorter than the positions a column is summed over)
        got += list(model.part(job, tokens=text[at:at + size], wanted=size, scores=True)[1])
        processor.part(twin, tokens=text[at:at + size], wanted=0)
        at += size
        for layer in range(model.layers):  # what it remembers, as the processor's core has it after the same tokens
            for mine, theirs in zip(job.layer(layer), twin.layer(layer), strict=True):
                assert mine.dtype == theirs.dtype and np.array_equal(mine, theirs), (how, at, layer)
    assert np.array_equal(np.stack(got), want), how
    assert job.nbytes == model.remembers(0, model.layers, job.size) > 6 * heads * 24 * 16 * 4
    # several jobs sharing passes, each after a text of its own: one token each, three times over
    texts = [tokens(length, 60 + length) for length in (8, 12, 15, 33, 4, 5, 3)]
    jobs = [model.job(64) for _ in texts]
    for one, text in zip(jobs, texts):
        model.part(one, tokens=text[:-3], wanted=0) if len(text) > 3 else None
    assert model.fits_together(jobs[0], len(jobs)) >= len(jobs)
    for back in (3, 2, 1):
        _, rows = model.together(jobs, [text[-back] for text in texts], scores=True)
        for text, row in zip(texts, rows):
            assert np.array_equal(row, scores(text[:len(text) - back + 1])), (how, len(text), back)
    # a job read in two parts of the model, in two calls: the second part starts after layers of both kinds
    first, rest = model.job(64, 0, 5, gives_scores=False), model.job(64, 5, 8, reads_tokens=False)
    text = texts[3]
    for some in (text[:2], text[2:]):
        _, row = model.part(rest, hidden=model.part(first, tokens=some), scores=True)
    assert np.array_equal(row[-1], scores(text)), how
    # from the card to the processor and back, a layer at a time, reading on in each place
    job = jobs[3]
    there = processor.job(64)
    for layer in range(model.layers):
        there.put(layer, *job.layer(layer), job.read)
    there.stands_at(job.read)
    assert np.array_equal(processor.part(there, tokens=[7], scores=True)[1][0], scores(text + [7])), how
    back = model.job(64)
    for layer in range(model.layers):
        back.put(layer, *there.layer(layer), there.read)
    back.stands_at(there.read)
    assert np.array_equal(model.part(back, tokens=[9], scores=True)[1][0], scores(text + [7, 9])), how
    # taking tokens back: all of them or none; all is starting again, whatever the memory held
    with pytest.raises(ValueError, match="all of them or none"):
        job.take_back(3)
    assert job.read == len(text)
    job.take_back(len(text))
    job.take_back(-len(text))
    assert job.read == len(text) and np.array_equal(model.part(job, tokens=[7], scores=True)[1][0], scores(text + [7])), how
    job.take_back(job.read)
    for kept in job.matrices:
        kept.fill_(77)
    for some in (texts[0][:2], texts[0][2:]):
        _, row = model.part(job, tokens=some, scores=True)
    assert np.array_equal(row[0], scores(texts[0])), how
    again = processor.job(64)
    processor.part(again, tokens=texts[0], wanted=0)
    for layer in range(model.layers):  # and what it remembers then is what a job that never held anything remembers
        assert all(np.array_equal(mine, theirs) for mine, theirs in zip(job.layer(layer), again.layer(layer), strict=True)), (how, layer)


@pytest.mark.parametrize("how", KEEPING_A_MATRIX)
def test_a_cards_core_gives_back_the_last_positions_of_a_pass_read_for_that(exported_two_kinds, lib, pool, how, without_kernels_too):
    """A job on a card's core whose layers keep a matrix gives back the last positions of a pass read for that, as
    one on the processor's core does: in every number it remembers and in what it reads next it is the job that
    never read them, whether its memory is looked at before it reads on or not, for the whole model and for either
    part of it, and with how coarse its matrices stood. The positions that stay are read again in the job's next
    pass where they are a few together, so that a guess that fails costs no pass; a long pass ends where the
    positions that may be given back begin; and what it keeps for all this is made when a pass first asks.
    (Every count of positions, each part of the model and the matrices' coarseness where the passes are computed
    step by step; where they are kept, a pass of a few positions is a pass of many on this processor, and it is the
    text written by guessing that is read.)"""
    from fjotur.engines.whole import card

    arrays = exported_two_kinds
    model, processor = cards_core(how).open(arrays), loaded(arrays, lib, pool)
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
    text = tokens(70, 3)
    with torch.no_grad():
        want = integer_spec.Reference(arrays).forward(text, at=list(range(len(text)))).numpy()
    whole = lambda job, start, stop, **asked: model.part(job, tokens=text[start:stop], wanted=stop - start, scores=True, **asked)[1]  # noqa: E731

    def as_the_processors(job, said, text=text):
        twin = processor.job(128)
        processor.part(twin, tokens=text[:job.read], wanted=0)
        for layer in range(model.layers):
            for mine, theirs in zip(job.layer(layer), twin.layer(layer), strict=True):
                assert mine.dtype == theirs.dtype and np.array_equal(mine, theirs), (how, said, layer)

    if how.endswith("step by step"):
        stream = model.part(model.job(128, 0, 5, gives_scores=False), tokens=text)
        for before, more, reads_first in ((6, 5, False), (6, 5, True), (0, 4, True)):
            gives_back_what_was_read_to_be_taken_back(lambda: model.job(64), whole, before, more, reads_first=reads_first)
        gives_back_what_was_read_to_be_taken_back(lambda: model.job(64, 0, 5, gives_scores=False), lambda job, start, stop, **asked: model.part(
            job, tokens=text[start:stop], **asked), 2, 3, reads_first=True)
        gives_back_what_was_read_to_be_taken_back(lambda: model.job(64, 5, 8, reads_tokens=False), lambda job, start, stop, **asked: model.part(
            job, hidden=stream[start:stop], wanted=stop - start, scores=True, **asked)[1], 2, 3, reads_first=True)
        gives_back_with_its_layers_let_go(model, text, whole)
        # (a pass of a few positions is copied before its first, of however many it is asked to give back: one count
        # of them, in a pass that begins on matrices already coarser)
        gives_back_how_coarse_its_matrices_stood(model, text, matrices=lambda job: job.matrices[0][0], coarse=lambda job: job.matrices[2][0].cpu().tolist(), asked=(5,), before=2)
    else:
        gives_back_what_was_read_to_be_taken_back(lambda: model.job(64), whole, 2, 3, reads_first=True)
    # as many positions as are ever kept so, of which more stay than go into a pass with the next: read again in a pass of their own
    eighty, many = tokens(80, 9), model.job(128)
    model.part(many, tokens=eighty[:3], wanted=0)
    model.part(many, tokens=eighty[3:3 + card.MOST_TAKEN_BACK], wanted=0, to_take_back=card.MOST_TAKEN_BACK)
    many.take_back(card.MOST_TAKEN_BACK - 1)
    many.take_back(-20)
    assert many.read == 24 and len(many.owed()) == 21
    model.part(many, tokens=eighty[24:26], wanted=0)
    as_the_processors(many, "of all that are kept so", eighty)
    many = model.job(128)  # and more than that: read as any other
    model.part(many, tokens=eighty[:70], wanted=0, to_take_back=70)
    with pytest.raises(ValueError, match="all of them or none"):
        many.take_back(1)
    assert card.MOST_TAKEN_BACK < 70 and many.back is None

    # nothing is kept for it until a pass asks; then a copy of what stands only as it is, and which pass it is of
    job = model.job(128)
    plainly, most = job.nbytes, job.most_to_take_back()
    whole(job, 0, 5)
    assert job.nbytes == plainly and job.back is None and most == sum(kept.numel() * kept.element_size() for kept in job.matrices) > 0
    # a text written by guessing: a pass reads the position that is sure and three guessed after it, of which some
    # are wrong (not the text's tokens) and taken back. The positions that stay go into the next pass, which is
    # then the only pass, until they are more than a few together.
    passes, read_alone = [], model._pass
    model._pass = lambda job, given, n, wanted: (passes.append(n), read_alone(job, given, n, wanted))[1]
    try:
        at, owed = 5, 0
        for held in (3, 0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1):
            guessed = [*text[at + 1:at + 1 + held], *[(token + 1) % model.vocab for token in text[at + 1 + held:at + 4]]]
            del passes[:]
            got = model.part(job, tokens=[text[at], *guessed], wanted=4, scores=True, to_take_back=3)[1]
            assert np.array_equal(got[:1 + held], want[at:at + 1 + held]), (how, at, held)
            assert passes == ([owed + 4] if owed + 4 <= 16 else [owed, 4]), (how, at, held, owed)
            if owed + 4 > 16:
                owed = 0
            assert job.nbytes == plainly + most and (job.back.start, job.back.first, job.back.end) == (at - owed, at + 1, at + 4)
            job.take_back(3 - held)
            at += 1 + held
            owed = 0 if held == 3 else owed + 1 + held
            assert job.read == at and (0 if job.owed() is None else len(job.owed())) == owed
        assert owed == 2
        as_the_processors(job, "written by guessing")
        assert job.owed() is None and job.back.at == job.read  # (looking at it read them again)
        job.take_back(-1)  # one of those taken back last is remembered again: its memory is brought to it as well
        assert job.read == at + 1 == job.back.end - 1 and len(job.owed()) == 1
        job.take_back(1)
        # its memory moved to where there is more of it, the positions it gave back go along: they may be remembered again
        moved = model.job(128)
        whole(moved, 0, 6), whole(moved, 6, 10, to_take_back=3), moved.take_back(10)
        size = moved.size
        moved.hold(size + 1)
        moved.take_back(-10)
        assert moved.size > size and moved.read == 10 and moved.owed() is None
        as_the_processors(moved, "remembered again after its memory grew")
        # a long pass with a few to give back ends where they begin, and then only what stays of those few is read again
        long = model.job(128)
        del passes[:]
        assert np.array_equal(whole(long, 0, 40, to_take_back=3), want[:40]) and passes == [37, 3] and long.back.start == long.back.first == 37
        long.take_back(2)
        assert long.read == 38 and len(long.owed()) == 1
        del passes[:]
        assert np.array_equal(whole(long, 38, 40), want[38:40]) and passes == [3] and long.back is None
        as_the_processors(long, "a long pass")
        # jobs that share a pass are first brought through what they owe, and the pass they share keeps nothing
        for each, kept in ((job, 2), (long, 1)):
            each.take_back(1) if each is job else None
            model.part(each, tokens=text[each.read:each.read + 3], wanted=0, to_take_back=2)
            each.take_back(kept)
        ends = [job.read, long.read]
        del passes[:]
        rows = model.together([job, long], [text[end] for end in ends], scores=True)[1]
        assert all(np.array_equal(row, want[end]) for row, end in zip(rows, ends)) and len(passes) == 2 and job.back is None and long.back is None
        with pytest.raises(ValueError, match="all of them or none"):
            job.take_back(1)
        as_the_processors(job, "after a pass it shared")
        # nor does a job that is told where it stands (its memory was brought from elsewhere)
        model.part(job, tokens=text[job.read:job.read + 3], wanted=0, to_take_back=2)
        job.stands_at(job.read)
        with pytest.raises(ValueError, match="all of them or none"):
            job.take_back(1)
        # what it owes is read again by its layers: looked at while one of them is let go, it says so and is as it was
        model.part(job, tokens=text[job.read:job.read + 4], wanted=0, to_take_back=3)
        job.take_back(2)
        model.let_go(2)
        with pytest.raises(ValueError, match=r"pieces \[2\] are not held"):
            job.layer(0)
        model.hold(2)
        as_the_processors(job, "its layers let go and held again")
        # a pass with the positions it owes that finds no memory: the job stands at nothing read, and says so
        model.part(job, tokens=text[job.read:job.read + 4], wanted=0, to_take_back=3)
        job.take_back(2)

        def no_memory(*_):
            raise MemoryError

        model._pass = no_memory
        with pytest.raises(MemoryError, match="it stands at nothing read"):
            model.part(job, tokens=text[job.read:job.read + 1])
        assert job.read == 0 and job.back is None
    finally:
        model._pass = read_alone
    assert np.array_equal(whole(job, 0, 9), want[:9]), how
    as_the_processors(job, "begun again")


@pytest.mark.parametrize("how", KEEPING_A_MATRIX)
def test_a_cards_core_gives_back_positions_where_its_attention_chooses(exported_choosing, lib, pool, how, without_kernels_too):
    """So where a job's layers choose the positions they look at: the keys of a group not yet whole, added up, stand
    only as they are, and are put back as the matrices are. A job of a layer that keeps a matrix and the one that
    chooses, and one of the layer that chooses alone, give back positions within a group and across groups, and
    remember what the processor's core remembers of the positions that stay. A pass of such a job that finds no
    memory leaves it at nothing read, and says so."""
    arrays = exported_choosing
    model, processor = cards_core(how).open(arrays), loaded(arrays, lib, pool)
    for piece in [2, 3, "scores"]:
        model.hold(piece)
    text = its_text(90, 5, ends=(8, 61))
    streams = {first: processor.part(core.Job(processor, 128, first=0, last=first, gives_scores=False), tokens=text) for first in (2, 3)}
    for first, combinations in ((2, ((38, 7), (0, 6))), (3, ((38, 7),))):
        fresh = lambda first=first: model.job(128, first, model.layers, reads_tokens=False)  # noqa: E731
        read = lambda job, start, stop, first=first, **asked: model.part(job, hidden=streams[first][start:stop], wanted=stop - start, scores=True, **asked)[1]  # noqa: E731
        assert fresh().chosen and bool(fresh().keeping) == (first == 2)
        for before, more in combinations if how.endswith("step by step") else combinations[:1]:
            gives_back_what_was_read_to_be_taken_back(fresh, read, before, more, reads_first=(before, first) != (38, 2))
        job, twin = fresh(), core.Job(processor, 128, first=first)  # what stays is what the processor's core remembers of it
        read(job, 0, 37), read(job, 37, 43, to_take_back=5), job.take_back(3), read(job, 40, 42)
        processor.part(twin, hidden=streams[first][:42], wanted=0)
        for layer in range(first, model.layers):
            for mine, theirs in zip(job.layer(layer), twin.layer(layer), strict=True):
                assert mine.dtype == theirs.dtype and np.array_equal(mine, theirs), (how, first, layer)
    read(job, 42, 45, to_take_back=2), job.take_back(1)
    read_alone = model._pass

    def no_memory(*_):
        raise MemoryError

    model._pass = no_memory
    try:
        with pytest.raises(MemoryError, match="the keys the job's positions are chosen by are no longer what they were: it stands at nothing read"):
            read(job, 44, 45)
    finally:
        model._pass = read_alone
    assert job.read == 0 and job.back is None and not job.keeping


@pytest.mark.parametrize("how", KEEPING_A_MATRIX)
def test_the_places_a_cards_core_chooses_are_the_references(exported_choosing, how, without_kernels_too):
    """Which groups a position looks at is the reference's choice and not merely one of places it has: past what
    such a model always looks at, a text read in passes of several sizes, a position at a time and by jobs sharing
    passes gives the reference's scores at every position. In this text the newest whole group is looked at by some
    of the positions and left out by others, as any other group is, so that a core which never took it would not pass."""
    arrays = exported_choosing
    budget, group = int(arrays["chosen"][0]), int(arrays["chosen"][1])
    texts, wants, taken = [its_text(90, 5, ends=(8, 61)), its_text(61, 9, ends=(3,))], [], set()
    reference = integer_spec.Reference(arrays)
    for text in texts:
        reference.seen = []
        with torch.no_grad():
            wants.append(reference.forward(text, at=list(range(len(text)))).numpy())
        seen = dict(reference.seen)["3 seen"]
        for at in range(budget + group, len(text)):
            whole = (at + 1) // group
            taken.add(bool(seen[at][(whole - 1) * group:whole * group].all()))
    assert taken == {True, False}
    model = cards_core(how).open(arrays)
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
    text, job, at, said = texts[0], model.job(128), 0, []
    for size in (1, 7, 12, 3, 1, 1, 30, 1, 20, 14):
        said.append(model.part(job, tokens=text[at:at + size], wanted=size, scores=True)[1])
        at += size
    assert at == len(text) and np.array_equal(np.concatenate(said), wants[0]), how
    jobs = [model.job(128) for _ in texts]
    for each, text, start in zip(jobs, texts, (58, 40)):
        model.part(each, tokens=text[:start], wanted=0)
    for step in range(20):
        rows = model.together(jobs, [text[each.read] for each, text in zip(jobs, texts)], scores=True)[1]
        assert all(np.array_equal(row, want[each.read - 1]) for row, want, each in zip(rows, wants, jobs)), (how, step)


def cards_kernels():
    """The card's own kernels, and where their tensors lie: on a card where there is one, else their text compiled
    for this processor (a real thread to a thread of the card)."""
    if torch.cuda.is_available():
        from fjotur.engines import makers
        from fjotur.engines.whole import card_own

        return card_own.OwnKernels(torch, torch.device("cuda"), makers.for_device("cuda", torch, untried=True)), "cuda"
    import kernels_on_a_processor

    return kernels_on_a_processor.here(torch), "cpu"


def kernels_matrix(own, device, k, q, v, written, keeps, finer_read, calls=(None,), began=None, jobs=1):
    """``integer_spec.a_position_at_a_time`` as the card's kernel computes it (its text, on this processor): every
    head in one call, the positions in so many calls; ``jobs``: the same text as so many jobs' in the same calls,
    each with a memory of its own (they are to come out alike)."""
    count, heads, wide = v.shape
    key_wide = k.shape[-1]
    kept = [torch.zeros((heads, wide, key_wide), dtype=torch.int32, device=device) for _ in range(jobs)]
    share, coarser = ([torch.full((heads,), number, dtype=torch.int64, device=device) for _ in range(jobs)] for number in (77, 5))
    start = 0
    if began is not None:  # from where a text left them (and as if a token had been read, so that nothing is started anew)
        start = 1
        for job in range(jobs):
            kept[job].copy_(began[0].transpose(1, 2))
            share[job].copy_(began[1])
            coarser[job].copy_(began[2])
    else:
        for job in range(jobs):
            kept[job].fill_(123)  # what a job that has read nothing holds does not matter
    at = lambda tensors: torch.tensor([tensor.data_ptr() for tensor in tensors], dtype=torch.int64, device=device)  # noqa: E731
    numbers = lambda value: torch.as_tensor(value, dtype=torch.int64, device=device)  # noqa: E731
    read = [[] for _ in range(jobs)]
    ends = [count if end is None else end for end in calls]
    for first, end in zip([0, *ends], ends):
        some = end - first
        given = [torch.cat([value[first:end]] * jobs).contiguous().to(device) for value in (k, q, v, written, keeps)]
        out = own.matrix_kept(*given, at(kept), at(share), at(coarser), numbers(range(0, jobs * some, some)), numbers([some] * jobs), numbers([start + first] * jobs), finer_read)
        for job in range(jobs):
            read[job].append(out[job * some:(job + 1) * some].cpu())
    return [(torch.cat(read[job]), kept[job].transpose(1, 2).long().cpu(), share[job].cpu(), coarser[job].cpu()) for job in range(jobs)]


def librarys_matrix(k, q, v, written, keeps, finer_read, calls=(None,), began=None, jobs=1):
    """``integer_spec.a_position_at_a_time`` as the library's operations compute it of jobs' memories side by side
    (``card_matrix.matrix_kept``): as ``kernels_matrix`` has the card's kernel compute it."""
    count, heads, wide = v.shape
    kept = torch.full((jobs, heads, wide, k.shape[-1]), 123, dtype=torch.int32)  # what a job that has read nothing holds does not matter
    share, coarser, start = torch.full((jobs, heads), 77), torch.full((jobs, heads), 5), 0
    if began is not None:  # from where a text left them (and as if a token had been read, so that nothing is started anew)
        kept, share, coarser, start = began[0].transpose(1, 2).to(torch.int32).expand(jobs, -1, -1, -1), began[1].expand(jobs, -1), began[2].expand(jobs, -1), 1
    read = [[] for _ in range(jobs)]
    ends = [count if end is None else end for end in calls]
    for first, end in zip([0, *ends], ends):
        some = end - first
        given = [torch.cat([value[first:end]] * jobs) for value in (k, q, v, written, keeps)]
        out, kept, share, coarser = card_matrix.matrix_kept(torch, *given, kept, share, coarser, torch.arange(0, jobs * some, some), torch.tensor([some] * jobs),
                                                            torch.tensor([start + first] * jobs), finer_read)
        for job in range(jobs):
            read[job].append(out[job * some:(job + 1) * some])
    return [(torch.cat(read[job]), kept[job].transpose(1, 2).long(), share[job], coarser[job]) for job in range(jobs)]


def a_matrix_changes_as_the_reference_does(through):
    """``through``: what computes a text's positions as ``integer_spec.a_position_at_a_time`` does, in so many calls
    and of so many jobs (``kernels_matrix``, ``librarys_matrix``). Against the reference on what a text of a small
    model does not bring, as the processor's core is set against it; in one call and several, and jobs in one call."""
    def same(k, q, v, written, keeps, finer_read, calls=(None,), began=None, jobs=1):
        want = integer_spec.a_position_at_a_time(k, q, v, written, keeps, finer_read, began=began)
        return all(torch.equal(mine, theirs) for got in through(k, q, v, written, keeps, finer_read, calls, began, jobs) for mine, theirs in zip(got, want)), want

    torch.manual_seed(2)
    count, heads, wide, key_wide = 40, 3, 4, 8
    k = torch.nn.functional.normalize(torch.randn(count, heads, key_wide, dtype=torch.float64), dim=-1)
    k, q = torch.floor(k * 2.0**15 + 0.5).long().clamp(-32767, 32767), torch.floor(k.roll(1, 0) * 2.0**15 + 0.5).long().clamp(-32767, 32767)
    v = torch.randint(-(2**20), 2**20, (count, heads, wide))
    written, keeps = torch.full((count, heads), 2**15), torch.full((count, heads), 2**31 - 1)
    keeps[0, 0], keeps[20, 1] = 2**30 + 1, 0
    for finer_read, calls, jobs in ((0, (None,), 1), (5, (1, 2, 21, None), 2), (integer_spec.FINEST_READ, tuple(range(1, count + 1)), 1), (-9, (7, None), 3)):
        assert same(k, q, v, written, keeps, finer_read, calls, jobs=jobs)[0], (finer_read, calls, jobs)
    generator = torch.Generator().manual_seed(4)
    for trial in range(6):  # every number at its limit, of every sign, and any amounts written and kept
        k = torch.randint(-32767, 32768, (20, 2, key_wide), generator=generator)
        q = torch.randint(-32767, 32768, (20, 2, key_wide), generator=generator)
        v = torch.randint(-integer_spec.STREAM, integer_spec.STREAM + 1, (20, 2, wide), generator=generator)
        v[::3] = integer_spec.STREAM * (1 if trial % 2 else -1)
        written = torch.randint(0, 2**16 + 1, (20, 2), generator=generator)
        keeps = torch.randint(0, 2**31, (20, 2), generator=generator)
        keeps[trial % 7::5] = 2**31 - 1
        assert same(k, q, v, written, keeps, -3 * (trial % 4), (7, 8, None))[0], trial
    # from matrices as coarse as they can stand, at the room a position needs and past it, and a share of exactly a half while coarser
    k = torch.randint(-32767, 32768, (6, 1, key_wide), generator=generator)
    huge = torch.full((6, 1, 3), integer_spec.STREAM)
    for coarser, most in ((integer_spec.COARSEST, None), (integer_spec.COARSEST - 1, None), (3, None), (4, None), (1, integer_spec.ROOM), (1, integer_spec.ROOM + 1), (1, -integer_spec.ROOM)):
        began = (torch.randint(-(2**31) + 1, 2**31, (1, key_wide, 3), generator=generator) if most is None else torch.randint(-(2**29), 2**29, (1, key_wide, 3), generator=generator),
                 torch.tensor([int(0.8 * 2**31)]), torch.tensor([coarser]))
        if most is not None:
            began[0][0, 3, 1] = most
        assert same(k, k.roll(1, 0), huge, torch.full((6, 1), 2**16), torch.full((6, 1), 2**31 - 1), -4, (2, None), began)[0], (coarser, most)
    began = (torch.randint(-(2**29), 2**29, (1, key_wide, 3), generator=generator), torch.tensor([2**31]), torch.tensor([2]))
    alike, want = same(k[:1], k[:1], huge[:1] // 1000, torch.zeros(1, 1, dtype=torch.long), torch.full((1, 1), 2**30), -4, (None,), began)
    assert alike and int(want[3][0]) == 1 and int(want[2][0]) == 2**31
    # one position that writes so much that the matrix is halved four times for it (the most there can be: what is
    # written is under 2^32): the largest values, all of each written, against a share just over a half
    most = 0
    for _ in range(8):
        k = torch.randint(-32767, 32768, (1, 1, key_wide), generator=generator)
        began = (torch.randint(-(2**30), 2**30, (1, key_wide, 3), generator=generator), torch.tensor([2**31]), torch.tensor([0]))
        v = torch.randint(0, 2, (1, 1, 3), generator=generator) * 2 * integer_spec.STREAM - integer_spec.STREAM
        alike, want = same(k, k, v, torch.full((1, 1), 2**16), torch.full((1, 1), 2**30 + 1), -4, (None,), began)
        assert alike
        most = max(most, int(want[3][0]))
    assert most == 4
    # the largest number of the matrix goes from one column to another far from it, as earlier ones fade
    at = torch.arange(12)
    k = torch.zeros(12, 1, 16, dtype=torch.long)
    k[at, 0, at * 5 % 16] = 32767
    v = torch.zeros(12, 1, 128, dtype=torch.long)
    v[at, 0, at * 53 % 128] = integer_spec.STREAM * (1 - 2 * (at % 2))
    assert same(k, k.roll(1, 0), v, torch.full((12, 1), 2**16), torch.full((12, 1), 2**30 + 1), 2, (3, None))[0]
    # as wide as a model's are (more threads to a column than one, where the card's kernel has them), as wide as leaves
    # it half as many, and no whole number of 32s; the matrix at the room there is, by turns up and down along the key,
    # against keys and queries at their limit: a sum goes far past what a number of the matrix may be and comes back,
    # or does not; every column alike, so that what they are compared by is the same in all
    for wide, key_wide in ((128, 128), (200, 16), (5, 24)):
        k = torch.full((3, 1, key_wide), 32767)
        k[1, 0, key_wide // 2:], k[2, 0, 1::2] = -32767, -32767
        for signs in (torch.ones(key_wide), 1 - 2 * (torch.arange(key_wide) >= key_wide // 2).long(), 1 - 2 * (torch.arange(key_wide) % 2)):
            began = ((signs.long() * integer_spec.ROOM)[None, :, None].expand(1, key_wide, wide).contiguous(), torch.tensor([2**31]), torch.tensor([3]))
            huge = torch.full((3, 1, wide), integer_spec.STREAM)
            assert same(k, k.roll(1, 0), huge, torch.full((3, 1), 2**16), torch.full((3, 1), 2**31 - 1), -4, (None,), began)[0], (wide, key_wide, signs[:2])
        k, q = (torch.randint(-32767, 32768, (5, 1, key_wide), generator=generator) for _ in range(2))
        v = torch.randint(-(2**20), 2**20, (5, 1, wide), generator=generator)
        assert same(k, q, v, torch.randint(0, 2**16 + 1, (5, 1), generator=generator), torch.randint(2**30, 2**31, (5, 1), generator=generator), 2, (2, None))[0], (wide, key_wide)
    # one number past the room a position needs, every other one small: in the first column, in one in the middle and
    # in the last (the card's kernel looks for the largest 32 threads at a time, and every thread is to hear of it
    # wherever it was found), of either sign; and what is written into that one column alone being what the matrix
    # is halved for. Each time the matrix does stand coarser afterwards
    for wide, key_wide in ((128, 128), (40, 16)):
        k, q = (torch.randint(-32767, 32768, (4, 1, key_wide), generator=generator) for _ in range(2))
        for column in (0, wide // 2 + 3, wide - 1):
            for sign in (1, -1):
                began = (torch.randint(-(2**20), 2**20, (1, key_wide, wide), generator=generator), torch.tensor([2**31]), torch.tensor([1]))
                began[0][0, key_wide - 3, column] = sign * (integer_spec.ROOM + 1)
                v = torch.randint(-(2**12), 2**12, (4, 1, wide), generator=generator)
                alike, want = same(k, q, v, torch.full((4, 1), 2**10), torch.full((4, 1), 2**31 - 1), 2, (None,), began)
                assert alike and int(want[3][0]) == 2, (wide, key_wide, column, sign)
            v = torch.zeros(2, 1, wide, dtype=torch.long)
            v[1, 0, column] = integer_spec.STREAM
            began = (torch.randint(-(2**20), 2**20, (1, key_wide, wide), generator=generator), torch.tensor([2**31]), torch.tensor([0]))
            alike, want = same(k[:2], q[:2], v, torch.full((2, 1), 2**16), torch.full((2, 1), 2**31 - 1), 2, (None,), began)
            assert alike and int(want[3][0]) >= 1, (wide, key_wide, column)


def test_the_cards_kernel_changes_a_matrix_as_the_reference_does():
    """The card's own kernel for a head's matrix, its text compiled for this processor (a thread to a value's
    column, as on a card)."""
    own, device = cards_kernels()
    a_matrix_changes_as_the_reference_does(lambda *given: kernels_matrix(own, device, *given))


class _AnyShape:
    """Every shape, as a maker's ``kept_held``: those it is held to as it is made are two small ones."""

    def __contains__(self, shape) -> bool:
        return True

    def __iter__(self):
        return iter(((2, 16, 128), (3, 4, 8)))

    def __bool__(self) -> bool:
        return True


def _own_for_kept(kept_held):
    """``card_own.OwnKernels`` as it is made on a card, with what stands in for a maker whose cards were timed
    with the kept matrices of ``kept_held``: its kernels for a layer's kept matrices are their text on this
    processor."""
    import kernels_on_a_processor
    from fjotur.engines.whole import card_own

    return card_own.OwnKernels(torch, "cpu", kernels_on_a_processor.KeptAsAMaker(kept_held))


def test_a_matrix_held_by_its_threads_through_a_pass_changes_as_the_reference_does():
    """The kernel that holds a thread's numbers of a head's matrix from a pass's first position to its last and
    writes them back once: what every position reads and what the pass leaves are the reference's, on everything
    the kernel that reads the matrix where it lies is set against (one call and several, several jobs, numbers
    at their limits, matrices as coarse as they stand, a job that had read nothing)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # (turned away, or other numbers than it is held to: said as a warning)
        own = _own_for_kept(_AnyShape())
    a_matrix_changes_as_the_reference_does(lambda *given: kernels_matrix(own, "cpu", *given))
    assert own.kept_went["held by its threads"] > 100 and own.kept_went["where it lies"] == 0, own.kept_went


def test_only_the_matrices_a_makers_cards_were_timed_with_are_held_by_their_threads():
    """A layer's matrices go by the kernel that holds them only where the maker says its cards were timed with
    that shape (heads, a value's width, a key's width) and no thread would hold more than the text has room for:
    a shape beside it in any of the three, and a listed one that asks 17 numbers of a thread, go by the kernel
    that reads a matrix where it lies, as every matrix does for a maker that lists none. Either way the numbers
    are the reference's. Only AMD lists a shape: the one its card was timed with."""
    from fjotur.engines import makers
    from fjotur.engines.whole import card_own

    assert makers.Maker.kept_held == makers.Nvidia.kept_held == makers.Intel.kept_held == frozenset() and makers.Amd.kept_held == frozenset({(32, 128, 128)})
    assert card_own.held_for(makers.Amd.kept_held, 32, 128, 128) and card_own.KEPT_HELD_MOST == 16 and card_own.beside(128) == 8
    assert not any(card_own.held_for(makers.Amd.kept_held, *shape) for shape in ((16, 128, 128), (32, 64, 128), (32, 128, 64), (32, 128, 136), (64, 128, 128), (32, 256, 128)))
    assert not card_own.held_for(frozenset({(2, 16, 136)}), 2, 16, 136) and card_own.held_for(frozenset({(2, 16, 128)}), 2, 16, 128)  # (17 numbers to a thread, and 16)
    generator = torch.Generator().manual_seed(1226)

    def through(own, heads, wide, key_wide, to_a_key=1):
        k, q = (torch.randint(-32767, 32768, (7, heads // to_a_key, key_wide), generator=generator) for _ in range(2))
        v = torch.randint(-integer_spec.STREAM, integer_spec.STREAM + 1, (7, heads, wide), generator=generator)
        written, keeps = torch.randint(0, 2**16 + 1, (7, heads), generator=generator), torch.randint(2**29, 2**31, (7, heads), generator=generator)
        want = integer_spec.a_position_at_a_time(k.repeat_interleave(to_a_key, 1), q.repeat_interleave(to_a_key, 1), v, written, keeps, 2)
        before = dict(own.kept_went)
        for got in kernels_matrix(own, "cpu", k, q, v, written, keeps, 2, (3, None), jobs=2):
            assert all(torch.equal(mine, theirs) for mine, theirs in zip(got, want)), (heads, wide, key_wide)
        return {way: count - before.get(way, 0) for way, count in own.kept_went.items() if count - before.get(way, 0)}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        own, plain = _own_for_kept(frozenset({(2, 16, 128), (2, 16, 136)})), _own_for_kept(frozenset())
    assert own._matrix_kept_held is not None and plain._matrix_kept_held is None
    assert through(own, 2, 16, 128) == {"held by its threads": 2}
    for shape in ((2, 16, 136), (2, 16, 64), (1, 16, 128), (2, 8, 128), (4, 16, 128), (2, 16, 120)):
        assert through(own, *shape) == {"where it lies": 2}, shape
    assert through(plain, 2, 16, 128) == {"where it lies": 2}
    # Heads of values that share a head of keys: the kernel was held to every such grouping as it was made (each
    # number that divides the heads), and the matrices of each are held.
    assert card_own.key_groupings_held(32) == (1, 2, 4, 8, 16, 32) and card_own.key_groupings_held(8) == (1, 2, 4, 8) and card_own.key_groupings_held(3) == (1, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        grouped = _own_for_kept(frozenset({(8, 16, 128)}))
    assert [through(grouped, 8, 16, 128, to_a_key) for to_a_key in (1, 2, 4, 8)] == [{"held by its threads": 2}] * 4


# Ways the kernel that holds a matrix's numbers could be wrong and still compile: what is right in its text, and
# what it is turned into.
KEPT_HELD_WRONG = {
    "a job that had read nothing begins with what lay there": ("EACH_HELD(j) held[j] = anew ? 0 : column[part + j * beside];", "EACH_HELD(j) held[j] = column[part + j * beside];"),
    "the numbers are not written back": ("    EACH_HELD(j) column[part + j * beside] = held[j];\n", ""),
    "the last of a thread's numbers is not written back": ("    EACH_HELD(j) column[part + j * beside] = held[j];\n", "    EACH_HELD(j) if (j + 1 < many) column[part + j * beside] = held[j];\n"),
    "not halved for what a position writes": ("        if (room) EACH_HELD(j) held[j] = (int)rounds::halved(held[j], room);\n", ""),
    "not halved before a position": ("            EACH_HELD(j) held[j] = (int)rounds::clamp(rounds::halved(held[j], once), rounds::matrix_room());\n", "            ;\n"),
    "not faded": ("            EACH_HELD(j) held[j] = (int)rounds::faded(held[j], share);\n", ""),
    "a key's numbers from the thread beside": ("EACH_HELD(j) sum += (whole)held[j] * (int)key[j * beside];", "EACH_HELD(j) sum += (whole)held[j] * (int)key[j * beside + (part ? -1 : 0)];"),
    "the query's numbers the key's": ("sum += (whole)now * (int)query[j * beside];", "sum += (whole)now * (int)key[j * beside];"),
    "a thread holds one number fewer": ("const int many = upto > part ? (upto - part + beside - 1) / beside : 0;", "const int many = upto > part ? (upto - part + beside - 1) / beside - 1 : 0;"),
    "not a kernel": ("extern \"C\" __global__ void matrix_kept_held(", "extern \"C\" __global__ void matrix_kept_held(not a type "),
}


@pytest.mark.parametrize("wrong", sorted(KEPT_HELD_WRONG))
def test_a_kernel_that_holds_a_matrix_wrongly_is_told_as_it_is_made(monkeypatch, wrong):
    """The kernel that holds a matrix's numbers through a pass could leave a matrix as it lay for a job that had
    read nothing, not write the numbers back or not all of them, leave out a halving or the fading, take a key's
    numbers from another thread or the key for the query, hold a number too few, or be turned away by the
    compiler. Held to the kernel that reads the matrix where it lies as it is made, each is told, and the
    matrices then go by that kernel: the numbers are the reference's."""
    from fjotur.engines.whole import card_own

    right, turned = KEPT_HELD_WRONG[wrong]
    assert card_own.KEPT_HELD.count(right) == 1
    monkeypatch.setattr(card_own, "KEPT_HELD", card_own.KEPT_HELD.replace(right, turned))
    with pytest.warns(UserWarning, match="matrix_kept_held.* is not used here"):
        own = _own_for_kept(frozenset({(2, 16, 128), (3, 4, 8)}))
    assert own._matrix_kept_held is None
    generator = torch.Generator().manual_seed(7)
    k, q = (torch.randint(-32767, 32768, (4, 2, 128), generator=generator) for _ in range(2))
    v = torch.randint(-(2**20), 2**20, (4, 2, 16), generator=generator)
    written, keeps = torch.full((4, 2), 2**15), torch.full((4, 2), 2**31 - 1)
    (got,), want = kernels_matrix(own, "cpu", k, q, v, written, keeps, 0), integer_spec.a_position_at_a_time(k, q, v, written, keeps, 0)
    assert all(torch.equal(mine, theirs) for mine, theirs in zip(got, want)) and dict(own.kept_went) == {"where it lies": 1}


def test_a_kernel_that_holds_a_matrix_and_takes_another_heads_key_where_heads_share_one_is_told_as_it_is_made(monkeypatch):
    """Several heads of values may share a head of keys. A kernel that took a key by the head's number among those
    that share, and not by which head of keys is theirs, is right wherever every head has a key of its own, and
    where all share one. Held as it is made to every number of heads that can share one, it is told, and the
    matrices go by the kernel that reads them where they lie."""
    from fjotur.engines.whole import card_own

    right = "const whole* key = k + (p * (heads / to_a_key) + hd / to_a_key) * key_wide + part;"
    assert card_own.KEPT_HELD.count(right) == 1
    monkeypatch.setattr(card_own, "KEPT_HELD", card_own.KEPT_HELD.replace(right, right.replace("hd / to_a_key)", "hd % (heads / to_a_key))")))
    with pytest.warns(UserWarning, match="matrix_kept_held.* is not used here"):
        own = _own_for_kept(frozenset({(4, 16, 128)}))
    assert own._matrix_kept_held is None


def test_the_librarys_operations_change_a_matrix_as_the_reference_does():
    """What a device with no kernels of the card's own computes a head's matrix by."""
    a_matrix_changes_as_the_reference_does(librarys_matrix)


def test_the_librarys_operations_change_the_matrices_of_jobs_that_have_other_numbers_of_positions_in_a_pass():
    """Jobs in one pass, by the library's operations: one with several positions, one with fewer that had read some
    before, one new with a single position (what it held does not matter), and one that only fills the pass out
    (it keeps what it had). Each as the reference has its own text, alone."""
    generator = torch.Generator().manual_seed(11)
    heads, key_heads, wide, key_wide, finer_read = 4, 2, 3, 8, -2
    counts, starts = [5, 2, 1, 0], [3, 4, 0, 0]  # (the last has read nothing and reads nothing here: not begun anew either)
    texts = []
    for count, start in zip(counts, starts):
        k = torch.randint(-32767, 32768, (start + count, key_heads, key_wide), generator=generator)
        q = torch.randint(-32767, 32768, (start + count, key_heads, key_wide), generator=generator)
        v = torch.randint(-integer_spec.STREAM, integer_spec.STREAM + 1, (start + count, heads, wide), generator=generator)
        written = torch.randint(0, 2**16 + 1, (start + count, heads), generator=generator)
        keeps = torch.randint(2**29, 2**31, (start + count, heads), generator=generator)
        texts.append((k, q, v, written, keeps))
    of_all = lambda each, upto=None: (each[0].repeat_interleave(heads // key_heads, 1)[:upto], each[1].repeat_interleave(heads // key_heads, 1)[:upto], *(value[:upto] for value in each[2:]))  # noqa: E731
    began = [integer_spec.a_position_at_a_time(*of_all(each, start), finer_read)[1:] if start else None for each, start in zip(texts, starts)]
    held = torch.randint(-(2**20), 2**20, (4, heads, wide, key_wide), generator=generator).to(torch.int32)
    shares, coarser = torch.full((4, heads), 2**30 + 5), torch.full((4, heads), 2)
    for job, left in enumerate(began):
        if left is not None:
            held[job], shares[job], coarser[job] = left[0].transpose(1, 2), left[1], left[2]
    # the jobs' positions of the pass lie one job after another, but not in the jobs' order
    order = [2, 0, 3, 1]
    begins, given = [0] * 4, [[] for _ in range(5)]
    for job in order:
        begins[job] = len(torch.cat(given[2])) if given[2] else 0
        for each, value in zip(given, texts[job]):
            each.append(value[starts[job]:])
    read, kept, share, coarse = card_matrix.matrix_kept(torch, *(torch.cat(each) for each in given), held, shares, coarser, torch.tensor(begins), torch.tensor(counts),
                                                        torch.tensor(starts), finer_read)
    # a pass of a fixed shape turns as often as a job may have positions, which is more than any of these has
    longer = card_matrix.matrix_kept(torch, *(torch.cat(each) for each in given), held, shares, coarser, torch.tensor(begins), torch.tensor(counts), torch.tensor(starts), finer_read, turns=7)
    assert all(torch.equal(mine, theirs) for mine, theirs in zip(longer, (read, kept, share, coarse)))
    for job, (each, count, start) in enumerate(zip(texts, counts, starts)):
        if not count:
            assert torch.equal(kept[job], held[job]) and torch.equal(share[job], shares[job]) and torch.equal(coarse[job], coarser[job])
            continue
        want = integer_spec.a_position_at_a_time(*of_all(each), finer_read)
        assert torch.equal(read[begins[job]:begins[job] + count], want[0][start:]), job
        assert torch.equal(kept[job].transpose(1, 2).long(), want[1]) and torch.equal(share[job], want[2]) and torch.equal(coarse[job], want[3]), job


class LastOnesWhereTheyLie:
    """What jobs remember of their last positions, read and written where it lies by the card's kernels."""

    def __init__(self, own, device, jobs, filled, taps, columns, weights, by) -> None:
        self.own, self.taps, self.weights, self.by = own, taps, weights, by
        self.tails = [torch.full((taps - 1, columns), filled, dtype=torch.int16, device=device) for _ in range(jobs)]
        self.at = torch.tensor([tail.data_ptr() for tail in self.tails], dtype=torch.int64, device=device)

    def summed(self, entering, job, first, place):
        return self.own.summed_back(entering, self.at[job].contiguous(), first, place, self.weights, self.by)

    def keep(self, entering, begins, more, start):
        self.own.tail_kept(entering, self.at, begins, more, start, self.taps)

    def tail(self, job):
        return self.tails[job]


class LastOnesSideBySide:
    """The same of jobs' memories side by side, by the library's operations (``card_matrix``)."""

    def __init__(self, jobs, filled, taps, columns, weights, by) -> None:
        self.weights, self.by, self.tails = weights, by, torch.full((jobs, taps - 1, columns), filled, dtype=torch.int16)

    def summed(self, entering, job, first, place):
        return card_matrix.summed_back(torch, entering, self.tails, job, first, place, self.weights, self.by, integer_spec.STREAM)

    def keep(self, entering, begins, more, start):
        self.tails = card_matrix.tail_kept(torch, entering, self.tails, begins, more, start)

    def tail(self, job):
        return self.tails[job]


def test_the_cards_kernels_sum_a_column_over_positions_and_remember_the_last_ones():
    """The card's own kernels for the positions before (their text, on this processor)."""
    own, device = cards_kernels()
    columns_are_summed_over_positions_and_the_last_ones_remembered(device, lambda *of: LastOnesWhereTheyLie(own, device, *of))


def test_the_librarys_operations_sum_a_column_over_positions_and_remember_the_last_ones():
    """What a device with no kernels of the card's own computes them by."""
    columns_are_summed_over_positions_and_the_last_ones_remembered("cpu", LastOnesSideBySide)


def columns_are_summed_over_positions_and_the_last_ones_remembered(device, remembering):
    """Each column summed with the same column of the three positions before it, read in calls shorter and longer
    than that, of one job and of two jobs each a position at a time; and what a job remembers afterwards is its
    last three positions, nothing where the text did not reach back that far, whatever its memory held before.
    ``remembering``: what holds so many jobs' last positions, filled with a number, and sums and keeps by them."""
    generator = torch.Generator().manual_seed(8)
    count, columns, taps = 23, 10, 4
    entering = torch.randint(-32767, 32768, (count, columns), generator=generator)
    entering[5] = 32767
    weights = torch.randint(-127, 128, (columns, taps), generator=generator).to(torch.int8)
    by = torch.randint(3, 9, (columns,), generator=generator)
    before = torch.cat([torch.zeros(taps - 1, columns, dtype=torch.int64), entering])
    want = integer_spec.shift(sum(before[j:j + count] * weights[:, j].long() for j in range(taps)), by).clamp(-integer_spec.STREAM, integer_spec.STREAM)
    numbers = lambda value: torch.as_tensor(value, dtype=torch.int64, device=device)  # noqa: E731
    weights, by = weights.to(device), by.to(device)
    for sizes in ([count], [1, 1, 1, 1, 2, 5, 12], [2, 21], [3, 20], [4, 19]):
        memory, got, start = remembering(1, 99, taps, columns, weights, by), [], 0
        for size in sizes:
            mine = entering[start:start + size].contiguous().to(device)
            got.append(memory.summed(mine, numbers([0] * size), numbers([0] * size), numbers(range(start, start + size))).cpu())
            memory.keep(mine, numbers([0]), numbers([size]), numbers([start]))
            start += size
            assert torch.equal(memory.tail(0).long().cpu(), before[start:start + taps - 1]), (sizes, start)
        assert torch.equal(torch.cat(got), want), sizes
    # two jobs a position at a time in the same calls (the second one position behind), and a third that only fills the pass out
    memory, got = remembering(3, -5, taps, columns, weights, by), [[], []]
    for step in range(count - 1):
        mine = torch.stack([entering[step + 1], entering[step], entering[0]]).to(device)
        start = numbers([step + 1, step, 0])
        out = memory.summed(mine, numbers(range(3)), numbers(range(3)), start).cpu()
        memory.keep(mine, numbers(range(3)), numbers([1, 1, 0]), start)
        got[0].append(out[0])
        got[1].append(out[1])
    assert torch.equal(torch.stack(got[1]), want[:count - 1]) and torch.equal(torch.stack(got[0])[3:], want[4:]) and bool((memory.tail(2) == -5).all())


def test_matrices_whose_heads_do_not_go_into_one_another_are_refused_by_both_cores(exported_two_kinds, lib, pool):
    """A head of keys serves a whole number of heads of values, and the columns summed over positions are the
    queries', the keys' and the values': a file that says otherwise is refused when it is loaded, on a processor
    and on a card (whose kernel would pair the heads wrongly with no word)."""
    wrong = {**exported_two_kinds, "kept": np.array([3, int(exported_two_kinds["kept"][1]), 16, 24])}
    with pytest.raises(ValueError, match="heads of values to 3 of keys|by what the file says of its model it is of 48 x"):
        loaded(wrong, lib, pool)
    with pytest.raises(ValueError, match="heads of values to 3 of keys|by what the file says of its model it is of 48 x"):
        cards_core("memory where it lies").open(wrong)


@pytest.fixture(scope="module")
def exported_two_kinds_mixture(tmp_path_factory):
    """A model of both kinds of layer whose feed-forward step is a mixture of experts (six to a layer, two to a
    position, and one more every position goes through), saved as such models are given out, as whole numbers;
    with it the folder of the model itself. Half of every layer's heads forget slowly."""
    from safetensors.torch import load_file, save_file

    directory = tmp_path_factory.mktemp("two_kinds_mixture")
    a_model_with_layers_of_two_kinds(directory, experts=6, as_given_out=True)
    held = load_file(directory / "model.safetensors")
    for name in [name for name in held if name.endswith("linear_attn.A_log")]:
        held[name][:2] -= 8
    save_file(held, directory / "model.safetensors")
    torch.manual_seed(0)
    with torch.no_grad():
        return directory, integer_spec.whole_numbers(integer_model.Model(directory), [tokens(150, seed) for seed in range(10, 16)], run=16, mix=8)[0]


def test_layers_that_keep_a_matrix_with_a_mixture_of_experts_as_whole_numbers(exported_two_kinds_mixture, lib, pool):
    """The models with layers of two kinds that are mixtures of experts: the file says both, the whole-number
    scores follow the original's, and the processor's core gives the reference's whole numbers at every step of
    every layer by every way of taking the sums, in shared passes and after tokens are taken back."""
    directory, arrays = exported_two_kinds_mixture
    assert arrays["kinds"].tolist() == [2, 2, 2, 1] * 2 and arrays["moe"].tolist() == [6, 2, integer_spec.MIXINGS.index("softmax of the chosen"), 1]
    assert arrays["0.e5.down.w"].shape == (64, 24) and arrays["0.shared.down.w"].shape == (64, 40) and arrays["values.mix"].tolist() == [8]
    model, plain, reference = integer_model.Model(directory), integer_model.How("as the library computes it"), integer_spec.Reference(arrays)
    text = tokens(120, 7)
    with torch.no_grad():
        reference.checking, reference.cut = True, {}
        whole = reference.forward(text, at=list(range(len(text)))).double() / 2.0**integer_spec.LOGIT
        original = model.forward(text, plain, at=list(range(len(text))))
    reference.checking, reference.cut = False, None
    gaps = (whole - original).abs() / float(original.std())
    assert float(original.std()) > 0.05 and float(gaps.median()) < 0.3 and float(torch.corrcoef(torch.stack([whole.flatten(), original.flatten()]))[0, 1]) > 0.9
    checked_by_every_way(arrays, lib, pool)
    core = loaded(arrays, lib, pool)
    texts = [tokens(length, 80 + length) for length in (9, 14, 3, 6)]
    jobs = [core.job(64) for _ in texts]
    for job, mine in zip(jobs, texts):
        core.part(job, tokens=mine[:-2]) if len(mine) > 2 else None
    for back in (2, 1):
        _, rows = core.together(jobs, [mine[-back] for mine in texts], scores=True)
        with torch.no_grad():
            for mine, row in zip(texts, rows):
                assert np.array_equal(row, reference.forward(mine[:len(mine) - back + 1])[0].numpy()), (len(mine), back)
    with pytest.raises(ValueError, match="all of them or none"):
        jobs[0].take_back(2)
    for way, handle in ways_for(lib, arrays):  # a layer of each kind, held alone: the room worked out beforehand from the sizes
        alone = core_of(arrays, lib, way, handle, pool)
        for piece in (0, 3):
            alone.hold(piece)
            assert alone.held(piece) == alone.room_for(piece) > 0, (piece, way and way.name)


# -- weights kept in runs of small whole numbers: a model made from a GGUF file --------------------------------

import gguf  # noqa: E402
import runs  # noqa: E402
from fjotur.engines.whole import runs as engine_runs  # noqa: E402
from gguf_files import a_gguf_of, a_gguf_of_two_kinds  # noqa: E402

# The kinds of runs the cores sum by: all but the last (2 bits a weight, each what its bits say less 1), which so
# far only the reference sums by; a core given a matrix of it refuses the model.
SUMMED = runs.KINDS[:5]

# which kind of block each matrix of the small model is written in: every kind among a layer's (the token table and
# the scores' own are said with the model: with offsets where a token's row is read from it, and without)
IN_RUNS = {"q_proj.weight": "Q4_K", "k_proj.weight": "Q5_K", "v_proj.weight": "Q6_K", "o_proj.weight": "Q8_0", "gate_proj.weight": "Q4_K", "up_proj.weight": "Q6_K",
           "down_proj.weight": "Q5_K"}


@pytest.fixture(scope="module", params=[False, True], ids=["scores against the token table", "scores against a table of their own"])
def exported_in_runs(request, tmp_path_factory):
    """A model whose every matrix is a GGUF file's blocks (256 columns wide, so that a row is whole blocks of every
    kind), as whole numbers: the matrices kept in runs, the values in runs of 32 columns."""
    directory = tmp_path_factory.mktemp("in_runs")
    random_weights(directory, inner=512, heads=4, kv_heads=2, own_scores=request.param, width=256)
    said = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    tables = {"embed_tokens.weight": "Q5_K", "lm_head.weight": "Q6_K"} if request.param else {"embed_tokens.weight": "Q4_K"}
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of(directory, directory / "model.gguf", {**IN_RUNS, **tables})), said)
    torch.manual_seed(0)
    with torch.no_grad():
        return integer_spec.whole_numbers(integer_model.Model(source), [tokens(40, seed) for seed in range(10, 16)], run=32)[0]


def runs_at_their_most(kind, rows, columns, made):
    """A matrix kept in runs, as a model's arrays (by what follows its name): of every eight rows, four whose every
    scale and offset is the largest its array can hold (more than a GGUF file's six bits) and whose small numbers
    have every bit set, none, or are the largest and the least of a byte; four of any numbers. The rows' scales of
    either sign."""
    count = rows * columns // kind.columns
    row_of = np.arange(count) // (columns // kind.columns)
    small = made.integers(0, 256, (count, kind.size)).astype(np.uint8)
    for byte, some in ((255, 0), (0, 1), (127, 2), (128, 3)):
        small[row_of % 8 == some] = byte
    largest = (row_of % 8 < 4)[:, None]
    scale = np.where(largest, np.where(row_of % 8 == 2, 127, -128)[:, None], made.integers(-128, 128, (count, kind.runs))) if kind.scaled else None
    offset = np.where(largest, 255, made.integers(0, 256, (count, kind.runs))) if kind.offsets else None
    d = np.where(row_of % 2, -1.0, 1.0) * np.where(row_of % 8 < 4, 1.0, made.integers(1, 2048, count) / 4096)
    return runs.arrays_of(kind, small, d, -d if kind.offsets else None, scale, offset, rows)


@pytest.mark.parametrize("number", range(len(SUMMED)), ids=[kind.name.split(":")[0] for kind in SUMMED])
def test_the_core_multiplies_a_row_out_as_the_reference_does(either, number):
    """A token's row of a table kept in runs is its weights multiplied out: every kind, with and without a scale
    a run and offsets, numbers at their most."""
    kind = runs.KINDS[number]
    rows, columns = 16, 512
    parts = runs_at_their_most(kind, rows, columns, np.random.default_rng(43))
    want = runs.weights_of({f"m.{what}": value for what, value in parts.items()}, "m")
    assert int(np.abs(want).max()) > 2**20 and (want != 0).mean() > 0.5
    at = lambda what: parts[what].ctypes.data if what in parts else None  # noqa: E731
    given = core.Runs(number, at("small"), at("run.scale"), at("run.less"), at("block.scale"), at("block.less"))
    for row in range(rows):
        mine = np.full(columns + 8, 77, dtype=np.int32)
        either.runs_row_alone(ctypes.byref(given), row, columns, mine.ctypes.data)
        assert np.array_equal(mine[:columns], want[row]) and (mine[columns:] == 77).all(), (kind.name, row)


def test_the_cores_kinds_of_runs_are_the_references():
    """The kinds are said three times (the reference, the loader, the C side) and are to be the same ones."""
    from fjotur.engines.whole import card
    from fjotur.engines.whole import runs as of_the_core

    assert of_the_core.KINDS == tuple((kind.run, kind.runs, kind.size, kind.scaled, kind.offsets) for kind in runs.KINDS)
    assert [of_the_core.parts_of(number) for number in range(len(runs.KINDS))] == [runs.parts_of(kind) for kind in runs.KINDS]
    assert of_the_core.PARTS == runs.PARTS and of_the_core.VALUES_RUN == runs.VALUES_RUN
    # (the cores sum by the first so many; the last kind, 2 bits a weight, is the reference's alone so far, and a model that has it is refused)
    assert core.build().runs_known() == card.RUNS_SUMMED == len(SUMMED) == len(runs.KINDS) - 1


def test_the_core_unpacks_small_numbers_as_the_reference_does(either):
    made = np.random.default_rng(31)
    for number, kind in enumerate(SUMMED):
        blocks = np.concatenate([made.integers(0, 256, (40, kind.size)), np.zeros((1, kind.size)), np.full((1, kind.size), 255), np.full((1, kind.size), 127), np.full((1, kind.size), 128)]).astype(np.uint8)
        want = kind.small(blocks).reshape(len(blocks), -1)
        for block, theirs in zip(blocks, want):
            mine = np.full(kind.columns + 16, 77, dtype=np.int8)
            either.unpack_alone(number, block.ctypes.data, mine.ctypes.data)
            assert np.array_equal(mine[:kind.columns], theirs) and (mine[kind.columns:] == 77).all(), kind.name


def test_every_step_of_a_model_kept_in_runs_is_the_references(exported_in_runs, lib, pool):
    """Every matrix kept in runs, every kind of block among them: the core's whole numbers are the reference's at
    every step, read one at a time and many at once, on one thread and several. Such products go by this program's
    own sums, and by a way that is for such weights (where the processor has one) however few the positions."""
    arrays = exported_in_runs
    assert sorted({int(arrays[key][0]) for key in arrays if key.endswith(".runs")}) == [0, 1, 2, 3] and not any(key.endswith(".w") for key in arrays)
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        model = loaded(arrays, lib, pool, way, handle, from_=1)
        assert set(model.goes.values()) == {way.name if way and way.runs else "own"} and model.tied == ("head.runs" not in arrays)
        model.tally()
        results = engine.checked(model, arrays, reference, SHORT, LONG, threads=THREADS)
        different = [what for what, same in results if not same]
        assert not different, f"{way.name if way else 'own'}: {different}"
        done = {how for how, count in model.tally().items() if count}
        assert done == set(model.goes.values()), "the products did not go the way the model was loaded with"


def test_calls_on_both_sides_of_where_a_way_for_weights_kept_in_runs_takes_over(exported_in_runs, lib, pool):
    """Calls of fewer positions than the way is used from go by the own sums, the others by the way, in one
    reading of a text: the same scores as the reference's either side, and across."""
    arrays = exported_in_runs
    with torch.no_grad():
        want = integer_spec.Reference(arrays).forward(LONG, at=list(range(len(LONG)))).numpy()
    for way, handle in [(way, handle) for way, handle in ways_for(lib, arrays)[1:] if way.runs]:
        model = loaded(arrays, lib, pool, way, handle)
        assert model.model.from_ == way.from_ > 1
        for threads in THREADS:
            model.use(threads)
            model.rewind()
            model.tally()
            rows, at = [], 0
            for size in (1, 2, way.from_ - 1, way.from_, way.from_ + 1, 70, len(LONG)):
                rows += list(model.read(LONG[at:at + size], wanted=len(LONG[at:at + size]), scores=True)[1])
                at += size
            assert np.array_equal(np.stack(rows), want), way.name
            done = model.tally()
            assert done["own"] and done[way.name], "the calls were meant to go both ways"


def test_the_way_for_weights_kept_in_runs_is_preferred_only_by_a_model_that_has_some(exported, exported_in_runs, lib):
    """A way is chosen by how long the runs of a model's values are. The one for weights kept in runs suits the
    runs such weights are summed against, which a model of 8-bit weights may have as well: that model has no
    product the way would take, and is not given it."""
    for_runs = [way for way, _ in engine.ways_here(lib, runs.VALUES_RUN) if way.runs]
    of_8_bits = {**exported["runs of 16"], "values.run": np.array([runs.VALUES_RUN])}
    usual = engine.preferred(lib, of_8_bits)
    assert usual is None or not usual.runs
    chosen = engine.preferred(lib, exported_in_runs)
    assert chosen in for_runs if for_runs else chosen is None  # (no way for 8-bit weights is worth it with runs this short)


def sums_the_reference_takes(weights, x, by):
    """A product's sums as the reference takes them: every weight multiplied out, against the values narrowed in
    runs of 32 columns and multiplied back; then each row's shift."""
    narrow, step = integer_spec.narrowed(torch.from_numpy(x).to(torch.int64), runs.VALUES_RUN)
    total = (narrow * step) @ torch.from_numpy(weights.astype(np.int64)).T
    return integer_spec.shift(total, torch.from_numpy(by.astype(np.int64))).numpy()


def a_product_kept_in_runs_alone(lib, number, parts, by, x, handle, threads):
    """The sums of a product kept in runs with no model around it but what the sums ask of one: by the way whose
    handle is given, or by the core's own sums."""
    at = lambda what: parts[what].ctypes.data if what in parts else None  # noqa: E731
    rows, cols = len(by), x.shape[1]
    kept = core.Runs(number, at("small"), at("run.scale"), at("run.less"), at("block.scale"), at("block.less"))
    product = core.Product(None, by.ctypes.data, None, rows, cols, None, handle, None, ctypes.addressof(kept))
    model = core.Model(threads=threads, threads_one=threads, least=0, from_=1, block=8, run=runs.VALUES_RUN, dot8=1)
    given, out = np.ascontiguousarray(x, dtype=np.int16), np.zeros((len(x), rows), dtype=np.int64)
    lib.sums_alone(ctypes.byref(model), ctypes.byref(product), given.ctypes.data, len(given), out.ctypes.data)
    return out


@pytest.mark.parametrize("number", range(len(SUMMED)), ids=[kind.name.split(":")[0] for kind in SUMMED])
def test_a_product_kept_in_runs_is_summed_as_the_reference_does_whatever_its_shape(lib, number):
    """A way that takes rows in groups of 64, positions in lots of 16 and several lots at a time, and columns 256
    at a time has some left over at every end: rows that fill no group, positions that fill no lot, and (in the
    kind whose runs are their own) columns that fill no 256. Every scale, offset and small number at its most,
    against values at theirs, by the own sums and by every way there is here for such weights."""
    kind = runs.KINDS[number]
    for_runs = [(way, handle) for way, handle in engine.ways_here(lib, runs.VALUES_RUN) if way.runs]
    made = np.random.default_rng(47 + number)
    for rows, cols in [(1, 256), (17, 512), (64, 256), (65, 768), (130, 256)] + ([(40, 32), (70, 288)] if kind.columns == 32 else []):
        parts = runs_at_their_most(kind, rows, cols, made)
        weights = runs.weights_of({f"m.{what}": value for what, value in parts.items()}, "m")
        by = made.integers(-3, 24, rows).astype(np.int32)
        for positions in (1, 15, 16, 17, 127, 128, 129, 200):
            x = made.integers(-32767, 32768, (positions, cols))
            x[0], x[-1] = 32767, -32767 * np.where(np.arange(cols) % 2, -1, 1)
            want = sums_the_reference_takes(weights, x, by)
            for way, handle in [(None, None)] + for_runs:
                for threads in THREADS:
                    mine = a_product_kept_in_runs_alone(lib, number, parts, by, x, handle, threads)
                    assert np.array_equal(mine, want), (kind.name, rows, cols, positions, way.name if way else "own", threads)
    assert int(np.abs(want).max()) > 2**20


def runs_whose_scales_fold(kind, rows, columns, made, beyond=None):
    """A matrix kept in runs whose every scale is small enough to be multiplied into its run's small numbers within
    8 bits (-128 // most .. 127 // most; a file of 3-bit weights has such scales). Of every eight rows: one with
    the least scale and the least small number everywhere (their product, 128, is the one 8 bits hold only with
    its sign turned), one with the least scale and the largest small number, one with the largest scale and the
    least small number, one with the largest of both, one whose runs of even number and one whose runs of odd
    number have the least scale, and two of any numbers. ``beyond`` (a row, a scale): that row has that scale in
    its runs of odd number and the least small number everywhere, for a scale just past what fits."""
    low, high = -128 // kind.most, 127 // kind.most
    count = rows * columns // kind.columns
    row_of = np.arange(count) // (columns // kind.columns)
    small = made.integers(0, 256, (count, kind.size)).astype(np.uint8)
    scale = made.integers(low, high + 1, (count, kind.runs))
    for some, byte, of_all in ((0, 0, low), (1, 255, low), (2, 0, high), (3, 255, high)):
        small[row_of % 8 == some], scale[row_of % 8 == some] = byte, of_all
    scale[row_of % 8 == 4, 0::2], scale[row_of % 8 == 5, 1::2] = low, low
    if beyond:
        small[row_of == beyond[0]], scale[row_of == beyond[0], 1::2] = 0, beyond[1]
    d = np.where(row_of % 2, -1.0, 1.0) * np.where(row_of % 8 < 4, 1.0, made.integers(1, 2048, count) / 4096)
    return runs.arrays_of(kind, small, d, None, scale, None, rows)


FOLDING = [number for number, kind in enumerate(runs.KINDS) if kind.scaled and not kind.offsets and kind.run < runs.VALUES_RUN]


@pytest.mark.parametrize("number", FOLDING, ids=[runs.KINDS[number].name.split(":")[0] for number in FOLDING])
def test_a_product_whose_scales_go_into_its_small_numbers_is_summed_as_the_reference_does(lib, number):
    """Where a group of 64 rows has only small scales, a way may multiply each run's scale into its small numbers
    and take two runs of weights as one (the matrix unit's way does). Scales and small numbers at the ends of what
    fits, in every row of a group and in some; a row with one scale just past either end, in a group between two
    that have none, in the last rows of a matrix, and in a matrix's only group; groups of fewer than 64 rows,
    positions that fill no lot of 16. By the own sums and by every way there is here for such weights."""
    kind = runs.KINDS[number]
    low, high = -128 // kind.most, 127 // kind.most
    assert kind.small(np.zeros((1, kind.size), dtype=np.uint8)).min() == -kind.most and low * -kind.most == 128
    for_runs = [(way, handle) for way, handle in engine.ways_here(lib, runs.VALUES_RUN) if way.runs]
    made = np.random.default_rng(61 + number)
    shapes = [(1, 256, None), (17, 512, None), (64, 256, None), (65, 768, None), (130, 256, None), (200, 512, None)]
    shapes += [(130, 256, (70, low - 1)), (130, 256, (70, high + 1)), (200, 512, (199, high + 1)), (64, 256, (0, low - 1)), (64, 512, (63, high + 1))]
    for rows, cols, beyond in shapes:
        parts = runs_whose_scales_fold(kind, rows, cols, made, beyond)
        scales = parts["run.scale"]
        assert (scales.min(), scales.max()) == (min(low, beyond[1]), max(high, beyond[1])) if beyond else scales.min() >= low and scales.max() <= high
        weights = runs.weights_of({f"m.{what}": value for what, value in parts.items()}, "m")
        by = made.integers(-3, 24, rows).astype(np.int32)
        for positions in (1, 16, 17, 128, 129, 200):
            x = made.integers(-32767, 32768, (positions, cols))
            x[0], x[-1] = 32767, -32767 * np.where(np.arange(cols) % 2, -1, 1)
            want = sums_the_reference_takes(weights, x, by)
            for way, handle in [(None, None)] + for_runs:
                for threads in THREADS:
                    mine = a_product_kept_in_runs_alone(lib, number, parts, by, x, handle, threads)
                    assert np.array_equal(mine, want), (kind.name, rows, cols, beyond, positions, way.name if way else "own", threads)
    assert int(np.abs(want).max()) > 2**20


def test_weights_whose_scales_fold_go_the_matrix_units_way_from_half_as_many_positions(lib):
    """The matrix unit's way reads such weights out half as often, and is taken for them from half as many
    positions as for the others: a call of that many goes by the way, a call of one fewer by the own sums; weights
    of a kind that does not fold go by the way only from the model's own number. The sums are the reference's on
    either side."""
    unit = [(way, handle) for way, handle in engine.ways_here(lib, runs.VALUES_RUN) if way.name == "unit, in runs"]
    if not unit:
        pytest.skip("no matrix unit here")
    (way, handle), names, made = unit[0], core.way_names(lib), np.random.default_rng(71)
    rows, cols, from_ = 70, 512, way.from_
    by = made.integers(8, 20, rows).astype(np.int32)

    def went(number, parts, positions):
        at = lambda what: parts[what].ctypes.data if what in parts else None  # noqa: E731
        kept = core.Runs(number, at("small"), at("run.scale"), at("run.less"), at("block.scale"), at("block.less"))
        product = core.Product(None, by.ctypes.data, None, rows, cols, None, handle, None, ctypes.addressof(kept))
        done = np.zeros(len(names), dtype=np.int64)
        model = core.Model(threads=1, threads_one=1, least=0, from_=from_, block=8, run=runs.VALUES_RUN, dot8=1, done=done.ctypes.data)
        x = np.ascontiguousarray(made.integers(-32767, 32768, (positions, cols)), dtype=np.int16)
        out = np.zeros((positions, rows), dtype=np.int64)
        lib.sums_alone(ctypes.byref(model), ctypes.byref(product), x.ctypes.data, positions, out.ctypes.data)
        weights = runs.weights_of({f"m.{what}": value for what, value in parts.items()}, "m")
        assert np.array_equal(out, sums_the_reference_takes(weights, x, by)), (number, positions)
        return [name for name, count in zip(names, done) if count]

    assert from_ >= 4 and from_ % 2 == 0
    folding, other = runs.KINDS.index(next(kind for kind in runs.KINDS if kind.most == 4)), 0
    small = runs_whose_scales_fold(runs.KINDS[folding], rows, cols, made)
    assert [went(folding, small, positions) for positions in (from_ // 2 - 1, from_ // 2, from_ - 1, from_)] == [["own"], [way.name], [way.name], [way.name]]
    plain = runs_at_their_most(runs.KINDS[other], rows, cols, made)
    assert [went(other, plain, positions) for positions in (from_ // 2, from_ - 1, from_)] == [["own"], ["own"], [way.name]]


def test_every_step_of_a_model_kept_in_runs_without_vector_instructions(exported_in_runs):
    plain = engine.build(plain=True)
    model = loaded(exported_in_runs, plain, None)
    results = engine.checked(model, exported_in_runs, integer_spec.Reference(exported_in_runs), SHORT, LONG, threads=(1, 2))
    assert not [what for what, same in results if not same]


@pytest.mark.parametrize("number", range(len(SUMMED)), ids=[kind.name.split(":")[0] for kind in SUMMED])
def test_the_cores_sums_of_runs_at_the_most_every_number_can_be(exported_in_runs, either, number):
    """One product's matrix put in place of the model's, of a kind at a time: rows whose every scale, small number
    and offset is the largest its array can hold (``runs_at_their_most``), rows of any numbers, against values at
    their largest. No file's quantiser makes such rows; the widths the core sums in have to hold them."""
    kind = runs.KINDS[number]
    arrays = {key: value for key, value in exported_in_runs.items() if not (key.startswith("0.q.") and key[4:] in runs.PARTS)}
    rows, cols = 256, 256
    made = np.random.default_rng(41)
    arrays.update({f"0.q.{what}": value for what, value in runs_at_their_most(kind, rows, cols, made).items()})
    reference = integer_spec.Reference(arrays)
    signs = np.where(np.arange(cols) % 2, -1, 1)
    for way, handle in ways_for(either, arrays):
        model = loaded(arrays, either, None, way, handle, from_=1)
        for row in (np.full(cols, 32767), np.full(cols, -32767), 32767 * signs, None):
            for positions in (1, 3, 4, 9, 17, 130):
                x = made.integers(-32767, 32768, (positions, cols)) if row is None else np.tile(row, (positions, 1))
                for threads in (1, 2):
                    model.use(threads)
                    with torch.no_grad():
                        want = reference.product(torch.from_numpy(x), 0, "q", int(arrays["g_attn.f"][0]), int(arrays["q.f"][0]), None).numpy()
                    assert np.array_equal(model.sums_alone(0, "q", x), want), (kind.name, way.name if way else "own", positions, threads)
    assert int(np.abs(want).max()) > 0


def test_a_model_kept_in_runs_takes_the_room_worked_out_beforehand(exported_in_runs, lib, pool, tmp_path):
    """From a file that is opened and not read: each piece takes what was worked out from the sizes alone; the
    scores taken against the token table keep no second copy of it."""
    np.savez(tmp_path / "model.npz", **exported_in_runs)
    opened = np.load(tmp_path / "model.npz")
    model = core.Whole(opened, lib, 1, pool=pool, pieces=[])
    for piece in (0, 1, "table", "scores"):
        assert model.held(piece) == 0
        model.hold(piece)
        assert model.held(piece) == model.room_for(piece) > 0, piece
    table = sum(exported_in_runs[f"embed.{part}"].nbytes for part in runs.PARTS[1:] if f"embed.{part}" in exported_in_runs)
    assert model.held("table") == table + 4 * VOCAB and (model.held("scores") == 4 * VOCAB) == model.tied
    with torch.no_grad():
        want = integer_spec.Reference(exported_in_runs).forward(LONG[:20], at=list(range(20))).numpy()
    assert np.array_equal(model.part(core.Job(model, 64), tokens=LONG[:20], wanted=20, scores=True)[1], want)
    model.let_go("scores")
    model.let_go("table")
    assert model.held("table") == 0 and not model.model.embed_runs
    opened.close()


def test_what_does_not_compute_weights_kept_in_runs_says_so(exported_in_runs, tmp_path, lib, pool):
    """A model laid out beforehand as one file does not take such a model yet; no core takes one whose values are
    mixed or in runs of another length, or whose runs are of a kind it does not know: each refuses in words."""
    from fjotur.engines.whole import card, image

    arrays = exported_in_runs
    with pytest.raises(ValueError, match="is not written as one file yet"):
        image.write(loaded(arrays, lib, pool), tmp_path / "kept.img")
    for said in ({"values.run": np.array([16])}, {"values.mix": np.array([32]), "mix.signs": np.ones(512, dtype=np.int8)}):
        with pytest.raises(ValueError, match="values in runs of 32 columns, not mixed"):
            loaded({**arrays, **said}, lib, pool)
        with pytest.raises(ValueError, match="values in runs of 32 columns, not mixed"):
            card.Card("cpu", kept=None).open({**arrays, **said})
    for opened in (lambda given: loaded(given, lib, pool), card.Card("cpu", kept=None).open):
        with pytest.raises(ValueError, match="of a kind this program does not know"):
            opened({**arrays, "1.up.runs": np.array([len(runs.KINDS)])})
        with pytest.raises(ValueError, match="are not those of a matrix kept in runs of the kind it says"):
            opened({key: value for key, value in arrays.items() if key != "0.q.run.less"})
        # a kind only the reference sums by so far, and values turned before the sums: neither is summed as something else
        two_bits = runs_at_their_most(runs.KINDS[len(SUMMED)], arrays["1.up.f"].shape[0], 256, np.random.default_rng(3))
        with pytest.raises(ValueError, match=r"1\.up is kept in runs of a kind this core does not sum by yet \(the file's '1\.up\.runs' says 5\)"):
            opened({**{key: value for key, value in arrays.items() if not key.startswith("1.up.")}, **{f"1.up.{what}": value for what, value in two_bits.items()}})
        with pytest.raises(ValueError, match="its sums take values turned first.*no core here computes that yet"):
            opened({**arrays, "values.turned": np.array([64]), "turned.widths": np.array([256]), "turned.signs": np.ones(256, dtype=np.int8)})
    with pytest.raises(ValueError, match="of a kind this does not know"):
        integer_spec.Reference({**arrays, "1.up.runs": np.array([len(runs.KINDS)])})
    with pytest.raises(ValueError, match="computes 8-bit weights a row only"):
        typed.Typed(arrays, typed.Torch("cpu"))


def test_arrays_that_are_not_a_matrix_kept_in_runs_are_refused(exported_in_runs, lib, pool):
    """The C side reads a matrix's arrays by one another's sizes. One that lacks an array of its kind, has one its
    kind has not, or whose arrays do not go together, is refused where the model is opened, by the reference too."""
    arrays = exported_in_runs
    assert arrays["0.q.runs"].tolist() == [0] and arrays["0.v.runs"].tolist() == [2] and arrays["0.o.runs"].tolist() == [3]
    without = lambda *names: {key: value for key, value in arrays.items() if key not in names}  # noqa: E731
    wrong = {
        "a kind with offsets without them": without("0.q.run.less"), "without its scales for offsets": without("0.q.block.less"), "without its runs' scales": without("0.v.run.scale"),
        "without its small numbers": without("0.o.small"), "without its super-blocks' scales": without("0.o.block.scale"),
        "with offsets its kind has not": {**arrays, "0.v.run.less": np.zeros_like(arrays["0.v.run.scale"], dtype=np.uint8), "0.v.block.less": np.zeros_like(arrays["0.v.block.scale"])},
        "said to be of another kind": {**arrays, "0.q.runs": np.array([2])},
        "small numbers that are not whole super-blocks": {**arrays, "0.q.small": arrays["0.q.small"][:, :-1]},
        "a row short of its scales": {**arrays, "0.q.run.scale": arrays["0.q.run.scale"][:-1]},
        "scales of fewer super-blocks": {**arrays, "0.k.block.scale": arrays["0.k.block.scale"][:, :0]},
        "a run's offsets too few": {**arrays, "0.k.run.less": arrays["0.k.run.less"][:, :4]},
    }
    for what, given in wrong.items():
        with pytest.raises(ValueError, match="are not those of a matrix kept in runs of the kind it says"):
            loaded(given, lib, pool)
        with pytest.raises(ValueError, match="are not those of a matrix kept in runs of the kind it says"):
            integer_spec.Reference(given)


def test_rows_too_wide_for_the_references_sums_to_stay_exact_are_refused(exported_in_runs, monkeypatch):
    assert runs.EXACT_COLUMNS * runs.WIDE * 127 * 259 <= 2**53 < (runs.EXACT_COLUMNS + 1) * runs.WIDE * 127 * 259 and runs.EXACT_COLUMNS > 30000
    monkeypatch.setattr(runs, "EXACT_COLUMNS", 300)
    with pytest.raises(ValueError, match="a row's sum is not exact"):
        integer_spec.Reference(exported_in_runs)


def past_the_limit_of_a_run(arrays):
    """Models kept in runs with the numbers of one super-block of one matrix changed (the first of its second row):
    each has a run whose scale and offset make more of a small number than the limit ("past": with the matrix's
    name), or just as much as it ("at")."""
    def with_(name, **parts):
        """``parts``: by an array's name with ``_`` for the point, what its numbers for that super-block become (one for the super-block, or one for each run)."""
        given = dict(arrays)
        for part, value in parts.items():
            changed = arrays[f"{name}.{part.replace('_', '.')}"].copy()
            changed[1, :1 if part.startswith("block") else len(value)] = value
            given[f"{name}.{part.replace('_', '.')}"] = changed
        return given

    wide, six, four = engine_runs.WIDE, [0] * 16, [0] * 8  # (2^23 - 1 is 47 x 178481)
    assert wide == 47 * 178481
    most_of_six, least_of_six = [127] + [0] * 15, [0] * 15 + [-128]
    return {  # (whole bytes: 128 times the run's scale; six bits: 32 times the run's scale times the super-block's; four bits: 15 times both, and the offset times its scale)
        "past": {"whole bytes": ("0.o", with_("0.o", block_scale=wide // 128 + 1)), "whole bytes, a scale below nothing": ("0.o", with_("0.o", block_scale=-(wide // 128 + 1))),
                 "six bits": ("0.v", with_("0.v", block_scale=wide // (32 * 127) + 1, run_scale=most_of_six)),
                 "six bits, the least scale a run can have": ("0.v", with_("0.v", block_scale=wide // (32 * 128) + 1, run_scale=least_of_six)),
                 "four bits, by the offsets alone": ("0.q", with_("0.q", block_less=178481, run_less=[47] * 7 + [48], run_scale=four, block_scale=0)),
                 "four bits, by a run's scale and offset together": ("0.q", with_("0.q", block_less=-3015, run_less=[0, 255] + [0] * 6, run_scale=[0, 127] + [0] * 6, block_scale=-4000)),
                 "four bits, the largest scale and the largest offset in one run": ("0.q", with_("0.q", block_less=3014, run_less=[255, 0] + [0] * 6, run_scale=[127, 0] + [0] * 6, block_scale=4034))},
        "at": {"whole bytes": with_("0.o", block_scale=wide // 128), "six bits": with_("0.v", block_scale=wide // (32 * 127), run_scale=most_of_six),
               "six bits, the least scale": with_("0.v", block_scale=-(wide // (32 * 128)), run_scale=least_of_six),
               "four bits, by the offsets alone, to the number": with_("0.q", block_less=178481, run_less=[47] * 8, run_scale=four, block_scale=0),
               "four bits, to the number": with_("0.q", block_less=-(wide - 15 * 127 * 4000), run_less=[0, 1] + [0] * 6, run_scale=[0, 127] + [0] * 6, block_scale=-4000),
               # the same numbers with the largest scale and the largest offset in two runs: neither run is past the limit
               "four bits, two runs each within it": with_("0.q", block_less=3014, run_less=[0, 255] + [0] * 6, run_scale=[127, 0] + [0] * 6, block_scale=4034)},
    }


def test_a_run_that_makes_more_of_a_small_number_than_the_sums_have_room_for_is_refused_by_both_cores(exported_in_runs, lib, pool):
    """What a kernel adds up in 64 bits, and the reference in floating point, is exact because no run's scale and
    offset make more than 2^23 - 1 of a small number of its kind (``reference/runs.py`` writes none that does).
    A file with a run past that is refused where the matrix is held, by the processor's core and by a card's; one
    with a run just at it is held."""
    from fjotur.engines.whole import card

    assert engine_runs.WIDE == runs.WIDE and engine_runs.EXACT_COLUMNS == runs.EXACT_COLUMNS
    assert engine_runs.MOST == tuple(kind.most for kind in runs.KINDS) and [kind[:2] for kind in engine_runs.KINDS] == [(kind.run, kind.runs) for kind in runs.KINDS]
    arrays = exported_in_runs
    assert arrays["0.q.runs"].tolist() == [0] and arrays["0.v.runs"].tolist() == [2] and arrays["0.o.runs"].tolist() == [3]
    tried = past_the_limit_of_a_run(arrays)
    cards = (lambda: card.Card("cpu", kept=None), lambda: card.Card("cpu", kept=None, checks=core.Checked(lib)))  # (as the reference holds it, and by the library)
    for what, (name, given) in tried["past"].items():
        with pytest.raises(ValueError, match=f"{name}: a run's scale and offset make more of a small number than"):
            loaded(given, lib, pool)
        for a_card in cards:
            model = a_card().open(given)
            with pytest.raises(ValueError, match=f"{name}: a run's scale and offset make more of a small number than"):
                model.hold(0)
    for what, given in tried["at"].items():
        loaded(given, lib, pool)
        for a_card in cards:
            a_card().open(given).hold(0)


def test_a_cards_core_given_the_library_holds_its_pieces_by_it_and_finds_what_the_reference_finds(exported_in_runs, lib, monkeypatch):
    """A card's core holds a matrix kept in runs, and a product's rows, against the limits the processor's core
    holds them against, as the reference does it or, given the compiled library's (``Checked``), by that: it
    then finds of every row what the reference finds, and the reference is asked nothing of a file that is a
    model's (asked, it would take the seconds the library is there to save)."""
    from fjotur.engines.whole import card

    asked = collections.Counter()
    for name in ("refuse_past_limits", "refuse_without_room"):
        monkeypatch.setattr(engine_runs, name, lambda *given, name=name, really=getattr(engine_runs, name), **more: (asked.update([name]), really(*given, **more))[1])

    def held(checks):
        model = card.Card("cpu", kept=None, checks=checks).open(exported_in_runs)
        for piece in [*range(model.layers), "table", "scores"]:
            model.hold(piece)
        return model

    as_the_reference = held(None)
    assert isinstance(as_the_reference.card.checks, card.HeldAsTheReference) and asked["refuse_past_limits"] > 3 and asked["refuse_without_room"] > 3
    asked.clear()
    by_the_library = held(core.Checked(lib))
    assert not asked, asked
    assert as_the_reference.reaches and list(by_the_library.reaches) == list(as_the_reference.reaches)
    for names, reach in as_the_reference.reaches.items():
        assert by_the_library.reaches[names].dtype == reach.dtype == np.int64 and np.array_equal(by_the_library.reaches[names], reach), names


@pytest.mark.parametrize("kind", range(len(engine_runs.KINDS)))
def test_what_a_rows_runs_make_is_judged_as_run_by_run_would(kind):
    """Whether a matrix has room is whether each of its runs has: its super-block's scale times its own, times the
    most a small number of its kind is, with its offset's part, at most 2^23 - 1. The check looks at each
    super-block's largest scale and largest offset, and at each run by itself only where those two together do
    not show room. Rows made so that each of these decides, with scales at both ends of 8 bits: every lot of them
    is judged as its runs one by one would be, and what is given for a row is every weight of a super-block as
    much as its largest scale and offset make of one, or, where runs were looked at, as its largest run does."""
    a_run, to_a_block, _, scaled, offsets = engine_runs.KINDS[kind]
    most, wide = engine_runs.MOST[kind], engine_runs.WIDE
    made = np.random.default_rng(kind)
    blocks, cols = 3, 3 * a_run * to_a_block
    decided = collections.Counter()
    for trial in range(400):
        rows = int(made.integers(1, 5))
        run_scale = made.integers(-128, 128, (rows, blocks * to_a_block)).astype(np.int8) if scaled else None
        run_less = made.integers(0, 256, (rows, blocks * to_a_block)).astype(np.uint8) if offsets else None
        if scaled and trial % 2:
            run_scale[made.integers(0, rows), made.integers(0, blocks * to_a_block)] = made.choice([-128, 127])  # (the ends of 8 bits, one of which has no size in 8 bits)
        near = wide // (most * (int(np.abs(run_scale.astype(np.int64)).max()) if scaled else 1))
        block_scale = (made.integers(near // 3, near * 4 // 3 + 2, (rows, blocks)) * made.choice([-1, 1], (rows, blocks))).astype(np.int32)
        block_less = (made.integers(0, 4000 if trial % 3 else 40, (rows, blocks)) * made.choice([-1, 1], (rows, blocks))).astype(np.int32) if offsets else None
        if trial % 5 == 0:
            block_scale[:] = block_scale // 4  # (lots that have room at once)
        if offsets and trial % 4 == 1:  # a super-block's largest scale in one run and its largest offset in another: more together than either run makes
            run_scale = made.integers(-40, 41, (rows, blocks * to_a_block)).astype(np.int8)
            alone = np.arange(blocks) * to_a_block + made.integers(0, to_a_block, (rows, blocks))
            np.put_along_axis(run_scale, alone, made.choice([-128, 127], (rows, blocks)).astype(np.int8), axis=1)
            np.put_along_axis(run_less, alone, 0, axis=1)
            block_scale = (np.full((rows, blocks), wide * 9 // 10 // (most * 128)) * made.choice([-1, 1], (rows, blocks))).astype(np.int32)
            block_less = (np.full((rows, blocks), wide * 3 // 10 // 255) * made.choice([-1, 1], (rows, blocks))).astype(np.int32)
        of = lambda per_block: np.repeat(np.abs(per_block.astype(np.int64)), to_a_block, axis=1)  # noqa: E731
        sizes = np.abs(run_scale.astype(np.int64)) if scaled else np.ones((rows, blocks * to_a_block), dtype=np.int64)
        by_run = of(block_scale) * sizes * most + (of(block_less) * run_less.astype(np.int64) if offsets else 0)
        in_blocks = lambda per_run: per_run.reshape(rows, blocks, to_a_block).max(axis=2)  # noqa: E731
        by_block = np.abs(block_scale.astype(np.int64)) * in_blocks(sizes) * most + (np.abs(block_less.astype(np.int64)) * in_blocks(run_less.astype(np.int64)) if offsets else 0)
        has_room = bool((by_run <= wide).all())
        shown = "by its super-blocks' largest" if (by_block <= wide).all() else "by its runs only" if has_room else "refused"
        decided[shown] += 1
        if not has_room:
            with pytest.raises(ValueError, match=f"x: a run's scale and offset make more of a small number than .*\\({int(by_run.max() if offsets else by_block.max())}, past {wide}\\)"):
                engine_runs.refuse_past_limits("x", kind, cols, block_scale, run_scale, run_less, block_less)
            continue
        together = engine_runs.refuse_past_limits("x", kind, cols, block_scale, run_scale, run_less, block_less)
        assert together.dtype == np.int64 and together.tolist() == ((by_block if shown.startswith("by its super") else in_blocks(by_run)).sum(axis=1) * a_run * to_a_block).tolist(), (kind, trial, shown)
        assert (by_run.sum(axis=1) * a_run <= together).all() and (together <= cols * wide).all()
    assert decided["refused"] > 20 and decided["by its super-blocks' largest"] > 20, decided
    assert not offsets or decided["by its runs only"] > 20, decided
    assert engine_runs.largest_of_each(np.array([[[3, 250, 0], [7, 7, 7]]], dtype=np.uint8)).tolist() == [[250, 7]]
    with pytest.raises(ValueError, match="x: a matrix kept in runs of .* columns: more than a row's sum is exact for"):
        engine_runs.refuse_past_limits("x", kind, engine_runs.EXACT_COLUMNS + 1, block_scale, run_scale, run_less, block_less)


def said_or_given(check, *given):
    """What a check gives, or the words it refuses with."""
    try:
        made = check(*given)
    except ValueError as refused:
        return str(refused)
    return None if made is None else (str(made.dtype), made.tolist())


@pytest.mark.parametrize("kind", range(len(engine_runs.KINDS)))
def test_the_library_holds_a_matrix_kept_in_runs_against_its_limits_as_the_reference_does(lib, kind, monkeypatch):
    """The processor's core has its compiled library look through a matrix's scales and offsets where a piece is
    held. For lots of rows made so that each way of deciding decides (the super-blocks' largest, the runs one by
    one, refused), gone through a few rows at a time and many, it gives for every row the number the reference
    gives and refuses what the reference refuses, in its words; the reference is asked only for those words.
    Arrays that do not lie as the library reads them go to the reference as they come."""
    a_run, to_a_block, _, scaled, offsets = engine_runs.KINDS[kind]
    most, wide, really = engine_runs.MOST[kind], engine_runs.WIDE, engine_runs.refuse_past_limits
    made, checked, decided, asked = np.random.default_rng(100 + kind), core.Checked(lib), collections.Counter(), []
    monkeypatch.setattr(engine_runs, "refuse_past_limits", lambda *given: asked.append(given[0]) or really(*given))
    blocks, cols = 3, 3 * a_run * to_a_block
    for trial in range(600):
        rows = int(made.integers(1, 9))
        monkeypatch.setattr(engine_runs, "CHECKED_AT_ONCE", int(made.choice([1, 2 * blocks * to_a_block, 3 * blocks * to_a_block, 1 << 20])))
        run_scale = made.integers(-128, 128, (rows, blocks * to_a_block)).astype(np.int8) if scaled else None
        run_less = made.integers(0, 256, (rows, blocks * to_a_block)).astype(np.uint8) if offsets else None
        if scaled and trial % 2:
            run_scale[made.integers(0, rows), made.integers(0, blocks * to_a_block)] = made.choice([-128, 127])
        near = wide // (most * (int(np.abs(run_scale.astype(np.int64)).max()) if scaled else 1))
        block_scale = (made.integers(near // 3, near * 4 // 3 + 2, (rows, blocks)) * made.choice([-1, 1], (rows, blocks))).astype(np.int32)
        block_less = (made.integers(0, 4000 if trial % 3 else 40, (rows, blocks)) * made.choice([-1, 1], (rows, blocks))).astype(np.int32) if offsets else None
        if trial % 5 == 0:
            block_scale[:] = block_scale // 4
        if trial % 7 == 0:  # most rows have room at once, and one may not: what is given for the others depends on the lot they are gone through in
            block_scale[1:] = block_scale[1:] // 8
        if offsets and trial % 4 == 1:  # a super-block's largest scale in one run and its largest offset in another
            run_scale = made.integers(-40, 41, (rows, blocks * to_a_block)).astype(np.int8)
            alone = np.arange(blocks) * to_a_block + made.integers(0, to_a_block, (rows, blocks))
            np.put_along_axis(run_scale, alone, made.choice([-128, 127], (rows, blocks)).astype(np.int8), axis=1)
            np.put_along_axis(run_less, alone, 0, axis=1)
            block_scale = (np.full((rows, blocks), wide * 9 // 10 // (most * 128)) * made.choice([-1, 1], (rows, blocks))).astype(np.int32)
            block_less = (np.full((rows, blocks), wide * 3 // 10 // 255) * made.choice([-1, 1], (rows, blocks))).astype(np.int32)
            if trial % 8 == 5:  # (and only the first row so: the others have room at once)
                block_scale[1:], block_less[1:] = block_scale[1:] // 8, block_less[1:] // 8
        if trial % 11 == 0:  # the ends of 32 bits, the least of which has no size in 32 bits
            block_scale[made.integers(0, rows), made.integers(0, blocks)] = made.choice([-(2**31), 2**31 - 1])
            if offsets:
                block_less[made.integers(0, rows), made.integers(0, blocks)] = made.choice([-(2**31), 2**31 - 1])
        given = ("x", kind, cols, block_scale, run_scale, run_less, block_less)
        want = said_or_given(really, *given)
        asked.clear()
        assert said_or_given(checked.past_limits, *given) == want, (kind, trial)
        assert asked == (["x"] if isinstance(want, str) else []), (kind, trial, asked)  # (asked for its words alone)
        in_blocks = lambda per_run: per_run.reshape(rows, blocks, to_a_block).max(axis=2)  # noqa: E731
        sizes = np.abs(run_scale.astype(np.int64)) if scaled else np.ones((rows, blocks * to_a_block), dtype=np.int64)
        loose = np.abs(block_scale.astype(np.int64)) * in_blocks(sizes) * most + (np.abs(block_less.astype(np.int64)) * in_blocks(run_less.astype(np.int64)) if offsets else 0)
        decided["refused" if isinstance(want, str) else "by its super-blocks' largest" if want[1] == (loose.sum(axis=1) * a_run * to_a_block).tolist() else
                "by its runs, of some lot"] += 1
        if not isinstance(want, str) and (loose <= wide).all(axis=1).any() and not (loose <= wide).all():
            decided["a row with room at once, in a lot gone through run by run"] += 1
    assert decided["refused"] > 30 and decided["by its super-blocks' largest"] > 30, decided
    assert not offsets or (decided["by its runs, of some lot"] > 30 and decided["a row with room at once, in a lot gone through run by run"] > 5), decided
    # what does not lie as the library reads it: numbers of another kind, numbers not one after another, a shape that is not rows of super-blocks
    monkeypatch.setattr(engine_runs, "CHECKED_AT_ONCE", 1 << 20)
    block_scale = np.full((4, blocks), near // 8, dtype=np.int32)
    run_scale = np.full((4, blocks * to_a_block), 3, dtype=np.int8) if scaled else None
    run_less = np.full((4, blocks * to_a_block), 2, dtype=np.uint8) if offsets else None
    block_less = np.full((4, blocks), 5, dtype=np.int32) if offsets else None
    plain = said_or_given(really, "x", kind, cols, block_scale, run_scale, run_less, block_less)
    assert not isinstance(plain, str)
    apart = lambda array: None if array is None else np.repeat(array, 2, axis=0)[::2]  # noqa: E731
    for what, other in (("of 64 bits", (block_scale.astype(np.int64), run_scale, run_less, block_less)),
                        ("not one after another", (apart(block_scale), apart(run_scale), apart(run_less), apart(block_less))),
                        ("a list", (block_scale.tolist(), run_scale, run_less, block_less))):
        asked.clear()
        if what == "a list":  # (the reference takes none: so then does this, in the reference's words)
            with pytest.raises(AttributeError):
                checked.past_limits("x", kind, cols, *other)
        else:
            assert said_or_given(checked.past_limits, "x", kind, cols, *other) == plain, what
        assert asked == ["x"], what
    asked.clear()
    assert "more than a row's sum is exact for" in said_or_given(checked.past_limits, "x", kind, engine_runs.EXACT_COLUMNS + 1, block_scale, run_scale, run_less, block_less)
    assert asked == ["x"]
    if scaled:  # runs that are not so many to a super-block (the reference cannot lay them out), or not in rows (it can): neither is handed to the library
        for refused, other in ((True, np.full((4, blocks * to_a_block + 1), 3, dtype=np.int8)), (False, np.full(4 * blocks * to_a_block, 3, dtype=np.int8))):
            asked.clear()
            said = said_or_given(checked.past_limits, "x", kind, cols, block_scale, other, run_less, block_less)
            assert isinstance(said, str) == refused and said == said_or_given(really, "x", kind, cols, block_scale, other, run_less, block_less) and asked == ["x"], (refused, said)
    # at the limit and one past it, where the super-blocks' largest decide and where the runs do (the limit set to what these numbers make)
    block_scale, run_scale = np.full((2, blocks), 1000, dtype=np.int32), np.full((2, blocks * to_a_block), 3, dtype=np.int8) if scaled else None
    run_less, block_less = (np.zeros((2, blocks * to_a_block), dtype=np.uint8), np.full((2, blocks), 10, dtype=np.int32)) if offsets else (None, None)
    if scaled:
        run_scale[1, to_a_block] = 7  # (the second row's second super-block has the largest scale)
    if offsets:
        run_less[1, to_a_block + 1] = 9  # (and its largest offset in another run)
    makes = 1000 * (7 if scaled else 1) * most + (10 * 9 if offsets else 0)  # what that super-block's largest make together
    alone = max(1000 * 7 * most, 1000 * 3 * most + 10 * 9) if offsets else makes  # and the most a run of it makes by itself
    for limit, held in ((makes, "at once"), (makes - 1, "by its runs" if offsets else None), (alone, "by its runs" if offsets else "at once"), (alone - 1, None)):
        monkeypatch.setattr(engine_runs, "WIDE", limit)
        given = ("x", kind, cols, block_scale, run_scale, run_less, block_less)
        want = said_or_given(really, *given)
        assert isinstance(want, str) == (held is None), (kind, limit, held, want)
        asked.clear()
        assert said_or_given(checked.past_limits, *given) == want and asked == (["x"] if held is None else []), (kind, limit, held)
        if held == "by its runs":  # (the first row too is then given by its runs: the two are gone through as one lot)
            assert want[1][1] == (2 * 1000 * 3 * most + alone) * a_run * to_a_block and want[1][0] == 3 * 1000 * 3 * most * a_run * to_a_block


def test_the_library_holds_a_products_rows_against_their_room_as_the_reference_does(lib, monkeypatch):
    """So with the room a row's sum has to be ended in 64 bits: for reaches, shifts and biases about every limit
    there is, alone and among rows that have room, with what a sum is multiplied by before and after it is
    shifted, the compiled library takes what the reference takes and refuses what it refuses, in its words."""
    limit, really, asked = 2**63 - 1, engine_runs.refuse_without_room, []
    checked, made, decided = core.Checked(lib), np.random.default_rng(31), collections.Counter()
    monkeypatch.setattr(engine_runs, "refuse_without_room", lambda *given, **more: asked.append(given[0]) or really(*given, **more))
    for reach, by, bias, held in ((0, 63, None, True), (0, 64, None, False), (0, -62, None, True), (0, -63, None, False), (limit - 2**62, 63, None, True),
                                  (limit - 2**62 + 1, 63, None, False), (limit - 1, 1, None, True), (limit, 1, None, False), (limit, 0, None, True), (2**63, 0, None, False),
                                  (limit >> 9, -9, None, True), ((limit >> 9) + 1, -9, None, False), (1, -62, None, True), (2, -62, None, False),
                                  (0, 5, limit - 16, True), (0, 5, limit - 15, False), (0, 5, 16 - limit, True), (0, 5, 15 - limit, False),
                                  (0, 0, -(2**63), False), (0, 0, 1 - 2**63, True), (10**30, 0, None, False), (7, 5, 3 - 2**62, True), (-1, 0, None, False)):
        for rows in (1, 3):
            for as_array in (False, True):
                if as_array and not 0 <= reach < 2**63:
                    continue
                most = np.array([0] * (rows - 1) + [reach], dtype=np.int64) if as_array else reach
                given = ("x", most, np.array(([1] * (rows - 1) if as_array else [by] * (rows - 1)) + [by], dtype=np.int64), None if bias is None else [0] * (rows - 1) + [bias])
                want = said_or_given(really, *given)
                assert (want is None) == held, (reach, by, bias, rows, as_array, want)
                asked.clear()
                assert said_or_given(checked.without_room, *given) == want and asked == ([] if held else ["x"]), (reach, by, bias, rows, as_array)
    about = lambda: int(made.choice([0, 1, 2, 3, 2**15, 2**31, 2**40, 2**61, 2**62 - 1, 2**62, limit - 1, limit]) >> int(made.integers(0, 64)))  # noqa: E731
    for trial in range(30000):
        rows = int(made.integers(1, 5))
        by = made.integers(-64, 66, rows) if trial % 3 else made.choice([-63, -62, -61, -1, 0, 1, 2, 62, 63, 64], rows)
        if trial % 2:
            by = np.clip(by, -62, 63)
        reach = np.array([about() for _ in range(rows)], dtype=np.int64) if trial % 4 else about()
        if trial % 97 == 0:
            reach = -1 - reach
        bias = None if trial % 5 == 0 else np.array([about() * int(made.choice([-1, 1])) - int(made.integers(0, 2)) for _ in range(rows)], dtype=np.int64)
        times = int(made.choice([1, 1, 1, 2, 3, 2**17, 2**40, 0, -1]))
        shared = int(made.choice([1, 1, 2, 2**16, 2**40, 0]))
        back = int(made.choice([0, 0, 1, 21, 62, 63, 64, -1, -5, -62, -63]))
        given = ("x", reach, by.astype(np.int64), bias, times, shared, back)
        want = said_or_given(really, *given)
        asked.clear()
        assert said_or_given(checked.without_room, *given) == want, (trial, given)
        assert asked == ([] if want is None else ["x"]), (trial, given, asked)
        decided[("held", "refused")[want is not None], "shared" if shared > 1 else "times" if times > 1 else "plain"] += 1
    assert all(decided[how, what] > 200 for how in ("held", "refused") for what in ("shared", "times", "plain")), decided
    # what the library is not handed: one shift for all rows, a reach past 64 bits or without a sign, a bias of another length, numbers past 64 bits
    for given in (("x", 5, 3), ("x", 5, 64), ("x", np.array([5, 6], dtype=np.uint64), np.array([1, 2])), ("x", 10**30, np.array([1, 2])),
                  ("x", 5, np.array([1, 2]), None, 2**70), ("x", 5, np.array([1, 2]), None, 1, 2**70, 0), ("x", np.array([5], dtype=np.int64), np.array([1, 2])),
                  ("x", 5, np.array([1, 2]), [7]), ("x", 5, np.array([1, 2]), [limit])):  # (the last two: one bias for both rows)
        asked.clear()
        assert said_or_given(checked.without_room, *given) == said_or_given(really, *given) and asked == ["x"], given
    asked.clear()
    assert checked.without_room("x", 5, np.array([], dtype=np.int64)) is None and not asked  # (no rows: nothing to hold)


def test_numbers_and_arrays_of_other_kinds_are_held_as_the_reference_holds_them(lib, monkeypatch):
    """Shifts, biases and reaches that are not 64-bit whole numbers in a row (without a sign, not whole, of fewer
    bits, of any size, one for all rows, in more rows than one), and scales that are no rows at all: the
    processor's core takes or refuses each as the reference does, with the same error."""
    checked, two = core.Checked(lib), np.array([3, 3])

    def said(check, *given):
        try:
            made = check(*given)
        except Exception as error:  # noqa: BLE001 (whatever the reference raises, the core raises)
            return type(error).__name__, str(error)
        return None if made is None else made.tolist()

    rows = [("x", 5, np.array([2**64 - 1, 3], dtype=np.uint64)), ("x", 5, np.array([2**63 + 3, 3], dtype=np.uint64)), ("x", 5, np.array([3.5, 3.0])), ("x", 5, np.array([1e30, 3.0])),
            ("x", 5, np.array([3, 70], dtype=np.int8)), ("x", 5, np.array([True, False])), ("x", 5, np.array([3, 2**70], dtype=object)), ("x", 5, np.array([[3, 4], [5, 64]])),
            ("x", 5, two, np.array([2**63, 1], dtype=np.uint64)), ("x", 5, two, np.array([1.5, 2.5])), ("x", 5, two, np.array(7)), ("x", 5, two, 7), ("x", 2**63 - 9, two, 7),
            ("x", np.array([5, 2**63], dtype=np.uint64), two), ("x", np.array([5, 6], dtype=np.int32), two), ("x", np.array(5), two), ("x", np.int64(5), two), ("x", True, two),
            ("x", 5.5, two), ("x", 2**62, two, None, np.int64(3)), ("x", 5, two, None, 2.5), ("x", 2**40, np.array([-20, -30]), None, 1, np.int64(2), np.int64(-70)),
            ("x", 2**62, np.array([-1, 0]), None, np.int64(4)), ("x", 2**62, np.array([-1, 0]), None, np.uint8(4)), ("x", 2**61, np.array([0, 0]), None, np.int64(8)), ("x", 5, two, None, True)]
    # Numbers that do not start where a number of their size may (as a file's bytes may lie), arrays of another
    # kind than numpy's own (one whose rows multiply as a matrix's, one with some of its numbers left out, one that
    # says of itself that it is longer than it is), and a bias that is no row of 64-bit numbers beside a shift no core does:
    def aside(numbers, dtype):
        """The same numbers of that kind, lying a byte off from where one may start."""
        numbers = np.asarray(numbers, dtype=dtype)
        there = np.frombuffer(b"\0" + numbers.tobytes(), dtype=dtype, offset=1).reshape(numbers.shape)
        assert there.flags.c_contiguous and not there.flags.aligned and np.array_equal(there, numbers)
        return there

    class Longer(np.ndarray):
        size = property(lambda self: 2)

    longer = np.array([2**62, -1], dtype=np.int64)[:1].view(Longer)  # (what lies after it is no reach at all)
    assert longer.size == 2 and isinstance(longer, np.ndarray)
    left_out = np.ma.masked_array(np.array([2**62, 5], dtype=np.int64), mask=[True, False])
    none_left = np.ma.masked_array(np.array([5, 5], dtype=np.int64), mask=[True, True])
    others = [("x", none_left, two), ("x", aside([5, 2**62], np.int64), two), ("x", aside([5, 6], np.int64), two), ("x", 5, aside([3, 64], np.int64)), ("x", 2**62, aside([3, 3], np.int64)),
             ("x", 5, two, aside([7, -(2**63)], np.int64)), ("x", 5, two, aside([7, -9], np.int64)), ("x", 2**62, two, aside([2**62, 1], np.int64)), ("x", left_out, two), ("x", left_out, np.array([-1, 0])),
             ("x", longer, two), ("x", longer, np.array([-1, 0])), ("x", np.matrix([[5, 2**62]]), two), ("x", 5, np.matrix([[3, 3]])), ("x", 5, left_out.astype(np.int64) % 60),
             ("x", 5, two, np.ma.masked_array(np.array([2**63 - 1, 5], dtype=np.int64), mask=[True, False])),
             ("x", 0, np.array([64]), [2**70]), ("x", -1, np.array([3]), [2**70]), ("x", 0, np.array([3]), [2**70]), ("x", 0, np.array([64]), np.array([2**70], dtype=object)),
             ("x", 0, np.array([3]), "no bias"), ("x", 0, np.array([3, 3]), [[1, 2], [3]])]
    for given in rows + others:
        assert said(checked.without_room, *given) == said(engine_runs.refuse_without_room, *given), given
    assert sum(isinstance(said(engine_runs.refuse_without_room, *given), tuple) for given in rows + others) >= 16  # (and many of them are refused)
    # ... and each of those is the reference's to read, not the library's
    asked, really = [], engine_runs.refuse_without_room
    monkeypatch.setattr(engine_runs, "refuse_without_room", lambda *given, **more: asked.append(given[0]) or really(*given, **more))
    for given in others:
        said(checked.without_room, *given)
    assert len(asked) == len(others) >= 20
    monkeypatch.setattr(engine_runs, "refuse_without_room", really)
    block_scale = np.full((4, 3), 1000, dtype=np.int32)
    # (a matrix's rows multiplied as a matrix's are past the limits where the same numbers one by one are within them)
    as_a_matrix = np.matrix([[200_000, 200_000], [0, 0]], dtype=np.int32)
    some_left_out = np.ma.masked_array(np.array([[1, 2]], dtype=np.int32), mask=[[False, True]])
    for given in (("x", 2, 512, as_a_matrix, np.ones((2, 32), dtype=np.int8)), ("x", 3, 64, some_left_out), ("x", 3, 96, aside(block_scale, np.int32)),
                  ("x", 0, 96, block_scale, np.full((4, 48), 3, dtype=np.int8), np.full((4, 48), 3, dtype=np.uint8), aside(block_scale, np.int32)),
                  ("x", 0, 96, aside(block_scale, np.int32), np.full((4, 48), 3, dtype=np.int8), np.full((4, 48), 3, dtype=np.uint8), block_scale),
                  ("x", 0, 96, block_scale, np.full((4, 48), 3, dtype=np.int8).view(np.matrix), np.full((4, 48), 3, dtype=np.uint8), block_scale)):
        assert said(checked.past_limits, *given) == said(engine_runs.refuse_past_limits, *given), given
        assert checked.held_to_limits(*given)[1] is None if not isinstance(said(checked.past_limits, *given), tuple) else True, given  # (no such array is one the C side is given to read)
    assert isinstance(said(checked.past_limits, "x", 2, 512, as_a_matrix, np.ones((2, 32), dtype=np.int8)), tuple)  # (refused, as the reference refuses it)
    assert said(checked.past_limits, "x", 3, 64, some_left_out) == [4096]  # (the number left out is no part of the row's reach, as the reference has it)
    for given in (("x", 2, 768, block_scale, np.array(3, dtype=np.int8)), ("x", 2, 768, block_scale, np.full((4, 3, 16), 3, dtype=np.int8)), ("x", 2, 768, block_scale, np.zeros((4, 0), dtype=np.int8)),
                  ("x", 2, 768, block_scale, np.full((4, 3, 8), 3, dtype=np.int8)), ("x", 3, 96, np.zeros((0, 3), dtype=np.int32)), ("x", 3, 96, np.zeros((4, 0), dtype=np.int32)),
                  ("x", np.int64(3), 96, block_scale), ("x", 3, 96.0, block_scale), ("x", 3, 96, np.full((4, 3, 1), 1000, dtype=np.int32)), ("x", 6, 96, block_scale), ("x", -1, 96, block_scale)):
        assert said(checked.past_limits, *given) == said(engine_runs.refuse_past_limits, *given), given


@pytest.mark.parametrize("which", ["matrices in runs", "8 bits a weight"])
def test_the_processors_core_holds_its_pieces_by_the_librarys_checks_and_keeps_the_references_numbers(exported_in_runs, exported, lib, pool, which, monkeypatch):
    """Holding a model, the processor's core asks the reference for nothing where the file is a model's, and what
    it keeps of each matrix (the most a row's sum can be) is what it keeps where every check is the reference's."""
    arrays = exported_in_runs if which == "matrices in runs" else exported["runs of 16"]
    asked = collections.Counter()
    for name in ("refuse_past_limits", "refuse_without_room"):
        really = getattr(engine_runs, name)
        monkeypatch.setattr(engine_runs, name, lambda *given, _name=name, _really=really, **more: asked.update([_name]) or _really(*given, **more))
    asked.clear()
    quick = loaded(arrays, lib, pool)
    for piece in [*range(quick.layers), "table", "scores"]:
        quick.hold(piece)
    assert not asked["refuse_past_limits"] and asked["refuse_without_room"] <= 2, asked  # (the scores' one shift for all rows goes to the reference as it comes)
    monkeypatch.setattr(core.Checked, "held_to_limits", lambda self, *given: (engine_runs.refuse_past_limits(*given), None))
    monkeypatch.setattr(core.Checked, "without_room", lambda self, *given, **more: engine_runs.refuse_without_room(*given, **more))
    asked.clear()
    plain = loaded(arrays, lib, pool)
    for piece in [*range(plain.layers), "table", "scores"]:
        plain.hold(piece)
    assert (asked["refuse_past_limits"] > 0) == (which == "matrices in runs") and asked["refuse_without_room"] > 4 * plain.layers
    assert quick.reaches.keys() == plain.reaches.keys() and len(plain.reaches) > 4 * plain.layers
    for name, most in plain.reaches.items():
        assert np.array_equal(np.asarray(quick.reaches[name]), np.asarray(most)) and np.asarray(quick.reaches[name]).dtype == np.asarray(most).dtype, name
    # each piece keeps what it kept (the arrays the C side reads are the piece's for as long as it is held) ...
    kept = [[(type(one).__name__, getattr(one, "nbytes", None)) for one in model.kept[piece]] for model in (quick, plain) for piece in [*range(plain.layers), "table", "scores"]]
    assert sorted(map(str, sum(kept[:len(kept) // 2], []))) == sorted(map(str, sum(kept[len(kept) // 2:], [])))
    # ... and what the C side then reads of each matrix is the matrix: the scores of a text are the same, number for number
    text = its_text(24, 3)
    read = [list(model.part(model.job(64), tokens=text, wanted=len(text), scores=True)[1]) for model in (quick, plain)]
    assert len(read[0]) == len(text) and all(np.array_equal(mine, theirs) for mine, theirs in zip(*read, strict=True))


def test_what_a_piece_keeps_for_the_library_starts_where_its_numbers_may(exported, lib, pool):
    """What a piece keeps for the C side to read is numbers one after another, each where a number of its size may
    start: an array that lies otherwise is copied to where they do, and one that lies so already is kept as it is."""
    model = loaded(exported["runs of 16"], lib, pool)
    keep = model._keeper("aside")
    for dtype in (np.int8, np.int32, np.int64):
        numbers = np.arange(-3, 4, dtype=dtype)
        off = np.frombuffer(b"\0" + numbers.tobytes(), dtype=dtype, offset=1)
        assert off.flags.c_contiguous and (off.flags.aligned == (dtype is np.int8))
        for given in (off, numbers, numbers.astype(np.int16), numbers[::-1]):
            at = keep(given, dtype)
            there = model.kept["aside"][-1]
            assert at == there.ctypes.data and at % np.dtype(dtype).itemsize == 0 and there.flags.aligned and there.flags.c_contiguous
            assert there.dtype == dtype and np.array_equal(there, given)
            assert (there is given) == (given is numbers or (given is off and dtype is np.int8))  # (nothing that lies as it should is copied)
    del model.kept["aside"]


@pytest.mark.parametrize("kept", ["in runs", "8 bits a weight"])
def test_a_row_whose_bias_and_shift_leave_its_sum_no_room_is_refused_by_both_cores(exported_in_runs, exported, lib, pool, kept):
    """A row's sum has its bias added and is shifted, in 64 bits: by -62 to 63 places, and with room for the
    most the sum can be, the bias, and the half that is added before a shift down. A file whose row is shifted by
    more, or whose bias leaves the sum no room, is refused where the product is held, by the processor's core and
    by a card's; one whose bias is large and has room is held. What a row's sum can be is reckoned from the
    scales of its runs: no less than its weights multiplied out come to, and no more than every weight at the
    most a run can make of one."""
    from fjotur.engines.whole import card

    arrays = exported_in_runs if kept == "in runs" else exported["runs of 16"]
    assert ("0.q.runs" in arrays) == (kept == "in runs") and "0.q.b" in arrays
    limit = 2**63 - 1
    for reach, by, bias, held in ((0, 63, None, True), (0, 64, None, False), (0, -62, None, True), (0, -63, None, False), (limit - 2**62, 63, None, True),
                                  (limit - 2**62 + 1, 63, None, False), (limit - 1, 1, None, True), (limit, 1, None, False), (limit, 0, None, True), (2**63, 0, None, False),
                                  (limit >> 9, -9, None, True), ((limit >> 9) + 1, -9, None, False), (1, -62, None, True), (2, -62, None, False),
                                  (0, 5, limit - 16, True), (0, 5, limit - 15, False), (0, 5, 16 - limit, True), (0, 5, 15 - limit, False),
                                  (0, 0, -(2**63), False), (0, 0, 1 - 2**63, True), (10**30, 0, None, False), (7, 5, 3 - 2**62, True)):
        for rows in (1, 3):  # (alone, and the last of several that have room)
            given = (np.array([0] * (rows - 1) + [reach], dtype=np.uint64) if reach < 2**64 else reach, [1] * (rows - 1) + [by], None if bias is None else [0] * (rows - 1) + [bias])
            if reach >= 2**64 and rows > 1:
                continue
            with contextlib.nullcontext() if held else pytest.raises(ValueError, match="x: .*the file is not a model's"):
                engine_runs.refuse_without_room("x", *given)
    with pytest.raises(ValueError, match="x: a row's sum can be 9223372036854775808, more than 64 bits hold"):  # (not taken for a small one, its bias added around 2^64)
        engine_runs.refuse_without_room("x", np.array([2**63, 5], dtype=np.uint64), [0, 0], [-(2**63), 0])
    assert engine_runs.VALUE_MOST == 127 * 259 == int(integer_spec.narrowed(torch.tensor([[-32768]]), 1)[1].item()) * 127 and engine_runs.value_most(0) == engine_runs.VALUE_MOST
    for mix in (32, 64, 256):  # (values mixed first: so many 16-bit numbers added up, narrowed)
        narrow, step = integer_spec.narrowed(torch.tensor([[-32768 * mix]]), 1)
        assert engine_runs.value_most(mix) == 127 * int(step.item()) >= int((narrow * step).abs().item()) >= 32768 * mix
    if kept == "in runs":
        for name in ("0.q", "0.v", "0.o"):
            kind = runs.KINDS[int(arrays[name + ".runs"][0])]
            parts = {what: arrays.get(f"{name}.{what}") for what in ("block.scale", "run.scale", "run.less", "block.less")}
            weights = runs.multiplied_out(kind, arrays[name + ".small"], parts["block.scale"], parts["block.less"], parts["run.scale"], parts["run.less"])
            together = engine_runs.refuse_past_limits(name, runs.KINDS.index(kind), weights.shape[1], parts["block.scale"], parts["run.scale"], parts["run.less"], parts["block.less"])
            assert together.shape == (len(weights),) and (np.abs(weights).sum(axis=1) <= together).all() and (together <= weights.shape[1] * runs.WIDE).all() and together.max() > 0
    refused = {"shifted by more places down": ({"0.q.f": arrays["0.q.f"] + 200}, "0.q: a row's sum is shifted by"),
               "shifted by more places up": ({"0.q.f": arrays["0.q.f"] - 200}, "0.q: a row's sum is shifted by"),
               "a bias as large as 64 bits hold": ({"0.q.b": np.where(np.arange(len(arrays["0.q.b"])) == 3, limit, arrays["0.q.b"])}, "0.q: row 3's sum, as much as .* has no room to be shifted"),
               "a bias the least 64 bits hold": ({"0.q.b": np.where(np.arange(len(arrays["0.q.b"])) == 5, -(2**63), arrays["0.q.b"])}, "0.q: row 5's sum, as much as .* has no room to be shifted")}
    cards = (lambda: card.Card("cpu", kept=None), lambda: card.Card("cpu", kept=None, checks=core.Checked(lib)))  # (as the reference holds it, and by the library)
    for what, (changed, said) in refused.items():
        given = {**arrays, **changed}
        with pytest.raises(ValueError, match=said):
            loaded(given, lib, pool)
        for a_card in cards:
            model = a_card().open(given)
            with pytest.raises(ValueError, match=said):
                model.hold(0)
    given = {**arrays, "0.q.b": np.where(np.arange(len(arrays["0.q.b"])) % 2, 2**61, -(2**61))}  # (large, and with room)
    loaded(given, lib, pool)
    for a_card in cards:
        a_card().open(given).hold(0)


def test_a_curves_table_that_is_not_whole_or_past_its_curve_is_refused_by_both_cores(exported_two_kinds, lib, pool):
    """A core reads a curve from a table by a number it has cut to the table's range, so the table must be there at
    its full length; and what it reads goes on as the curve's value, so no number may be past what the curve
    gives. A file without one of the four, with one a number short or long, not of whole numbers, or with a number
    past its curve at either end, is refused by the processor's core and by a card's as they open it; one whose
    numbers are at the ends of what the curve gives is opened. The lengths and ends are the spec's."""
    from fjotur.engines.whole import card, curves

    arrays = exported_two_kinds
    assert (curves.TOP, curves.SLOWEST, curves.FASTEST) == (integer_spec.TOP, integer_spec.SLOWEST, integer_spec.FASTEST)
    assert curves.CURVES["sigmoid"][2] == 2**16 and curves.CURVES["keep"][2] == 2**integer_spec.KEEPS - 1 and set(curves.CURVES) == {"sigmoid", "soft", "keep", "exp"}
    assert int(arrays["exp"][0]) == curves.CURVES["exp"][2] and int(arrays["exp"][-1]) == 0  # (e^0 of 2^16 down to nothing: the table's ends)
    for name, (length, least, most) in curves.CURVES.items():
        table = arrays[name]
        assert table.shape == (length,) and least <= table.min() and table.max() <= most and curves.given(arrays, name) is not None
        wide = table.astype(np.int64)

        def one(at, value):
            changed = wide.copy()
            changed[at] = value
            return changed

        refused = {"none": (None, f"{name}: the model reads this table and the file has none"),
                   "a number short": (table[:-1], f"{name}: (a table of {length} whole numbers is read|by what the file says of its model it is of {length})"),
                   "a number long": (np.concatenate([table, table[-1:]]), f"{name}: (a table of {length} whole numbers is read|by what the file says of its model it is of {length})"),
                   "two rows of it": (np.stack([table, table]), f"{name}: (a table of {length} whole numbers is read|by what the file says of its model it is of {length})"),
                   "not whole numbers": (table.astype(np.float32), f"{name}: (a table of {length} whole numbers is read|written as numbers of the kind float32)"),
                   "one past the most, at its end": (one(-1, most + 1), f"{name}: its numbers go from .* to {most + 1}, and the curve gives"),
                   "one past the least, at its start": (one(0, least - 1), f"{name}: its numbers go from {least - 1} to .*, and the curve gives"),
                   "one past the most, in the middle": (one(length // 2, most + 1), f"{name}: its numbers go from .* to {most + 1}, and the curve gives")}
        for what, (changed, said) in refused.items():
            given = {key: value for key, value in arrays.items() if key != name} if changed is None else {**arrays, name: changed}
            with pytest.raises(ValueError, match=said + ".*the file is not a model's"):
                curves.given(given, name)
            with pytest.raises(ValueError, match=said):
                loaded(given, lib, pool)
            with pytest.raises(ValueError, match=said):
                card.Card("cpu", kept=None).open(given)
        first = curves.FIRST_AT_LEAST.get(name, least)
        given = {**arrays, name: one(0, first)}  # (the ends of what the curve gives, both in one table)
        given[name][-1] = most
        loaded(given, lib, pool)
        card.Card("cpu", kept=None).open(given)
        if first != least:  # a score at the largest that counts for nothing: the parts of a position's keys would add up to nothing, and they are divided by their sum
            for opens in (lambda given: curves.given(given, name), lambda given: loaded(given, lib, pool), lambda given: card.Card("cpu", kept=None).open(given)):
                with pytest.raises(ValueError, match=f"{name}: its first number is {least}, and the curve gives at least {first} there: the file is not a model's"):
                    opens({**arrays, name: one(0, least)})
    assert curves.FIRST_AT_LEAST == {"exp": 1}


def curve_of_a_layer_refused(arrays, name, lib, pool):  # noqa: F811
    """See both cores refuse the file as they open it when the table called ``name`` (a feed-forward step's own
    curve, in whichever layer) is not there, a number short or long, not one row, not of whole numbers, or has a
    number past a value either way; and open it with the table's numbers at the ends of a value."""
    from fjotur.engines.whole import card, curves

    length, least, most = curves.OF_A_LAYER
    table = np.asarray(arrays[name])
    assert (length, least, most) == (2 * integer_spec.TOP + 1, -integer_spec.TOP, integer_spec.TOP)
    assert table.shape == (length,) and table.dtype == np.int16 and least <= table.min() and table.max() <= most
    wide = table.astype(np.int64)

    def one(at, value, kind=np.int64):
        changed = wide.copy()
        changed[at] = value
        return changed.astype(kind)

    refused = {"a number short": (table[:-1], f"{name}: (a table of {length} whole numbers is read|by what the file says of its model it is of {length})"),
               "none": (None, f"{name}: the model reads this table and the file has none"),
               "a number long": (np.concatenate([table, table[-1:]]), f"{name}: (a table of {length} whole numbers is read|by what the file says of its model it is of {length})"),
               "two rows of it": (np.stack([table, table]), f"{name}: (a table of {length} whole numbers is read|by what the file says of its model it is of {length})"),
               "as many numbers, as a row of a table of rows": (table[None], f"{name}: (a table of {length} whole numbers is read|by what the file says of its model it is of {length})"),
               "not whole numbers": (table.astype(np.float32), f"{name}: (a table of {length} whole numbers is read|written as numbers of the kind float32)"),
               "one past the most, at its end": (one(-1, most + 1), f"{name}: its numbers go from .* to {most + 1}, and the curve gives"),
               "one past the least, in 16 bits still": (one(0, least - 1, np.int16), f"{name}: its numbers go from {least - 1} to .*, and the curve gives"),
               "one far past the most, in the middle": (one(length // 2, 2**16 + 7), f"{name}: its numbers go from .* to {2**16 + 7}, and the curve gives")}
    for what, (changed, said) in refused.items():
        given = {key: value for key, value in arrays.items() if key != name} if changed is None else {**arrays, name: changed}
        with pytest.raises(ValueError, match=said + ".*the file is not a model's"):
            loaded(given, lib, pool)
        with pytest.raises(ValueError, match=said):
            card.Card("cpu", kept=None).open(given)
    ends = one(0, least, np.int16)  # (the ends of a value, both in one table)
    ends[-1] = most
    loaded({**arrays, name: ends}, lib, pool)
    card.Card("cpu", kept=None).open({**arrays, name: ends})


def test_a_layers_own_curve_that_is_short_or_past_a_value_is_refused_by_both_cores(exported, exported_mixture, lib, pool):
    """A feed-forward step puts its gate through a curve read from the layer's own table, by the gate cut to a
    value: so the table has a number for every value, and each of them is a value. The expert every position goes
    through, where a model has one, has such a table of its own. A file in which one of them, in whichever layer,
    is not so is refused by the processor's core and by a card's as they open it, with the same words; one whose
    numbers are at the ends of a value is opened."""
    arrays = exported["runs of 16"]
    last = int(arrays["shape"][0]) - 1
    assert last > 0
    for layer in (0, last):
        curve_of_a_layer_refused(arrays, f"{layer}.curve", lib, pool)
    shared = exported_mixture["a mixture named apart with a shared expert, runs of 16"]
    last = int(shared["shape"][0]) - 1
    for name in (f"{last}.shared.curve", "0.shared.curve", f"{last}.curve"):
        curve_of_a_layer_refused(shared, name, lib, pool)
    apart = exported_mixture["a mixture, runs of 16"]  # (no expert every position goes through: no table of one is asked for)
    assert "0.shared.curve" not in apart
    loaded(apart, lib, pool)


def a_member(array):
    """An array as a member of a file of arrays holds it."""
    held = io.BytesIO()
    np.save(held, array)
    return held.getvalue()


def test_a_file_with_a_member_that_is_not_one_array_by_its_name_is_refused_by_both_cores(exported, tmp_path, lib, pool):
    """What a core checks of a file it reads from each array's header, by the array's name; what it then computes
    with it reads by the name as well. In a file that has, beside the member an array is written as, another that
    goes by the same name (the name without ".npy", or the same member twice), the two need not be the same
    array: so such a file is refused by both cores as they open it, wherever in the file the other lies; and so
    is one with a member that is no array's, and one in which a member goes by another name where it lies than
    in the file's list. The same arrays, each written once, are opened."""
    from fjotur.engines.whole import card
    from fjotur.engines.whole import stored as engine_stored

    arrays = exported["runs of 16"]
    name = "0.q.w"
    wider = a_member(arrays[name].astype(np.int16))  # (not the kind of number a core reads weights as)
    members = [(key + ".npy", a_member(value)) for key, value in arrays.items()]
    at = [key for key, _ in members].index(name + ".npy")
    files = {"as it is written": (members, None),
             "the name without .npy, before": ([(name, wider), *members], f"{name}: .* this one is not called so"),
             "the name without .npy, after": ([*members, (name, wider)], f"{name}: .* this one is not called so"),
             "the name without .npy, right after its array": ([*members[:at + 1], (name, wider), *members[at + 1:]], f"{name}: .* this one is not called so"),
             "the same member twice, the other first": ([(name + ".npy", wider), *members], f"{name}.npy: .* this one comes twice"),
             "the same member twice, the other last": ([*members, (name + ".npy", wider)], f"{name}.npy: .* this one comes twice"),
             "a member that is no array's": ([*members, ("notes.txt", b"nothing")], "notes.txt: .* this one is not called so"),
             "another name where it lies than in the list": (members, f"{name}.npy: this member of the file cannot be read as the file's list has it")}
    for what, (inside, said) in files.items():
        path = tmp_path / f"{list(files).index(what)}.npz"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # (the library that writes the file says a name comes twice)
            with zipfile.ZipFile(path, "w") as file:
                for called, bytes_ in inside:
                    file.writestr(called, bytes_)
        if what == "another name where it lies than in the list":  # the name before the member itself, as long as the list's and not it
            whole, there, other = path.read_bytes(), (name + ".npy").encode(), b"0.q.x.npy"
            assert whole.count(there) == 2 and len(other) == len(there)
            path.write_bytes(whole.replace(there, other, 1))
            with zipfile.ZipFile(path) as file:
                assert name + ".npy" in file.namelist() and "0.q.x.npy" not in file.namelist()
        for opens in (core.written_of, lambda given: loaded(given, lib, pool), lambda given: card.Card("cpu", kept=None).open(given)):
            with np.load(path) as given:
                if said is None:
                    opens(given)
                else:
                    with pytest.raises(ValueError, match=said + ".*: the file is not a model's"):
                        opens(given)
        # ... and whoever takes the arrays where they lie, having looked at nothing before, is refused the same file
        if said is None:
            lying = engine_stored.where_they_lie(path)
            assert set(lying.at) == set(arrays) and np.array_equal(lying.get(name), arrays[name])
        else:
            there = "where it lies in the file this member goes by another name than in the file's list" if "cannot be read" in said else said.split(": ", 1)[1]
            with pytest.raises(engine_stored.NotAModels, match=f"{said.split(':')[0]}: .*{there}: the file is not a model's"):
                engine_stored.where_they_lie(path)


def test_a_file_written_in_another_kind_of_number_than_a_models_is_refused_by_both_cores(exported, exported_mixture, lib, pool):
    """A model's file is whole numbers of 8, 16, 32 or 64 bits with a sign, or of 8 without: what the checks and
    the cores reckon in holds every one of them as it is. A file with an array of another kind (not whole, of
    more bits without a sign, the other way round in its bytes, not numbers at all) is refused by both cores as
    they open it, whichever array it is: brought to the kind that is reckoned in, such a number can come out as
    another, and a check then passes what the file does not say."""
    from fjotur.engines.whole import card

    arrays = exported["runs of 16"]
    assert core.WRITTEN_AS == {np.dtype(kind) for kind in ("int8", "uint8", "int16", "int32", "int64")}
    for made in (arrays, exported_mixture["a mixture named apart with a shared expert, runs of 16"]):
        assert {np.asarray(value).dtype for value in made.values()} <= core.WRITTEN_AS  # (what the reference writes)
    core.refuse_other_numbers({kind.name: kind for kind in core.WRITTEN_AS})
    others = ("uint64", "uint32", "uint16", "float16", "float32", "float64", "bool", ">i2", ">i4", ">i8", "complex64", "<U4", "S4", "object")
    for name in ("shape", "q.f", "exp", "0.curve", "embed.f"):
        assert name in arrays
        for other in others:
            said = f"{name}: written as numbers of the kind {np.dtype(other)}, where a model's file has whole numbers"
            with pytest.raises(ValueError, match=said):
                core.refuse_other_numbers({**{key: np.asarray(value).dtype for key, value in arrays.items()}, name: np.dtype(other)})
            if other in ("<U4", "S4", "object", "complex64"):
                continue
            with np.errstate(over="ignore"):  # (a kind too narrow for the numbers: the file is refused for the kind, whatever they come to)
                given = {**arrays, name: np.asarray(arrays[name]).astype(other)}
            with pytest.raises(ValueError, match=said + ".*: the file is not a model's"):
                loaded(given, lib, pool)
            with pytest.raises(ValueError, match=said):
                card.Card("cpu", kept=None).open(given)
    # a number that is another once it has a sign: a product's shift of 2^64 - 1 would be taken for -1
    wrapped = np.asarray(arrays["q.f"]).astype(np.uint64)
    wrapped[0] = 2**64 - 1
    for opens in (lambda given: loaded(given, lib, pool), lambda given: card.Card("cpu", kept=None).open(given)):
        with pytest.raises(ValueError, match="q.f: written as numbers of the kind uint64"):
            opens({**arrays, "q.f": wrapped})
    # ... and the kinds a model's file has, where the numbers fit them, are the same model
    narrower = {**arrays, "q.f": np.asarray(arrays["q.f"]).astype(np.int8), "exp": np.asarray(arrays["exp"]).astype(np.int64), "0.curve": np.asarray(arrays["0.curve"]).astype(np.int32)}
    loaded(narrower, lib, pool)
    card.Card("cpu", kept=None).open(narrower)
    # a matrix's kind of runs that is no whole number, asked of the check itself
    for bad in (np.array([0.75]), np.array([], dtype=np.int64), np.array(0), np.array(["0"])):
        with pytest.raises(ValueError, match="x: the kind of runs it is kept in .* is a whole number, and the file's is .*: the file is not a model's"):
            engine_runs.refuse_unless_computed({"x.runs": bad, "x.small": np.zeros(1, np.uint8)}, engine_runs.VALUES_RUN, 0, len(engine_runs.KINDS))


def test_scores_on_a_grid_the_table_of_exp_is_not_read_by_are_refused_by_both_cores(exported, exported_mixture, lib, pool):
    """What a key counts for is read from the table of exp by how far its score is under the best, brought to
    128ths by a shift of the scores' grid less 7; what an expert counts for, by its router's scores, the same
    way. A grid so coarse or so fine that the shift does not leave that number within 64 bits is refused by both
    cores as they open the file, in whichever layer: what the table would be read by is then not how far under
    the best the score is. So is one so fine that a query's sum against a key has no room to be shifted onto
    it. On the grids at the ends of what is let through a text is read as the reference reads it; a file that
    says the grid every model has had is the same model."""
    from fjotur.engines.whole import card
    from fjotur.engines.whole import shifts as engine_shifts

    coarsest, finest = engine_shifts.COARSEST_SCORES, engine_shifts.FINEST_SCORES
    assert (coarsest, finest) == (-31, 69) and (2**24 << (7 - coarsest)) == 2**62 and coarsest <= engine_shifts.SCORE <= finest
    engine_shifts.refuse_scores_grid("x", coarsest), engine_shifts.refuse_scores_grid("x", finest)
    arrays = exported["runs of 16"]
    layers = int(arrays["shape"][0])
    assert "score.f" not in arrays and layers > 1
    opens = (lambda given: loaded(given, lib, pool), lambda given: card.Card("cpu", kept=None).open(given))
    for layer in (0, layers - 1):
        for fine in (coarsest - 1, finest + 1, -(10**6), 2**40):
            said = np.full(layers, engine_shifts.SCORE, dtype=np.int64)
            said[layer] = fine
            for open_ in opens:
                with pytest.raises(ValueError, match=f"layer {layer}: its attention's scores .* are kept {fine} bits fine, and .* from {coarsest} to {finest} bits fine: the file is not a model's"):
                    open_({**arrays, "score.f": said})
    for open_ in opens:
        open_({**arrays, "score.f": np.full(layers, engine_shifts.SCORE, dtype=np.int64)})
    # A query against a key, summed over a head's columns, is shifted onto the scores' grid, and has room for that in
    # 64 bits: the finest grid that leaves it room is opened, and the next is refused by both cores.
    _, width, heads, _ = (int(n) for n in arrays["shape"])
    assert "layout" not in arrays

    def has_room(fine):
        return all(((width // heads) * 32767 * 32767) << max(fine - (int(arrays["q.f"][n]) + int(arrays["k.f"][n]) + 3), 0) < 2**63 for n in range(layers))

    last = max(fine for fine in range(engine_shifts.SCORE, finest + 1) if has_room(fine))
    assert engine_shifts.SCORE + 16 < last < finest
    for open_ in opens:
        with pytest.raises(ValueError, match=r"layer \d+: a query against a key \(the file's 'q.f', 'k.f' and 'score.f'\): .* has no room to be shifted by -\d+ places in 64 bits: the file is not a model's"):
            open_({**arrays, "score.f": np.full(layers, last + 1, dtype=np.int64)})
    # ... and grids of queries and keys that leave no shift at all (their sum past what 64 bits hold) are refused the same way
    far = {key: np.full(layers, 2**63 - 1, dtype=np.int64) for key in ("q.f", "k.f")}
    for open_ in opens:
        with pytest.raises(ValueError, match=f"layer 0: a query against a key .*: a row's sum is shifted by {2**64 - 2 + 3 - engine_shifts.SCORE} places, and a core shifts by -62 to 63: the file is not a model's"):
            open_({**arrays, **far})
    # a text read at the ends of what is let through, and where the shift is of 31 and 32 bits either way: both cores give the reference's scores
    for fine in (coarsest, 7 - 32, 7 - 31, 7 + 31, 7 + 32, last):
        given = {**arrays, "score.f": np.full(layers, fine, dtype=np.int64)}
        with torch.no_grad():
            want = integer_spec.Reference(given).forward(SHORT, at=list(range(len(SHORT)))).numpy()
        assert np.array_equal(loaded(given, lib, pool).read(SHORT, wanted=len(SHORT), scores=True)[1], want), fine
        on_a_card = card.Card("cpu", kept=None).open(given)
        for piece in [*range(on_a_card.layers), "table", "scores"]:
            on_a_card.hold(piece)
        assert np.array_equal(on_a_card.part(on_a_card.job(64), tokens=SHORT, wanted=len(SHORT), scores=True)[1], want), fine
    mixture = exported_mixture["a mixture named apart with a shared expert, runs of 16"]
    layers = int(mixture["shape"][0])
    assert mixture["route.f"].shape == (layers,) and all(coarsest <= int(n) <= finest for n in mixture["route.f"])
    for layer in (0, layers - 1):
        for fine in (coarsest - 1, finest + 1):
            said = np.asarray(mixture["route.f"]).astype(np.int64)
            said[layer] = fine
            for open_ in opens:
                with pytest.raises(ValueError, match=f"layer {layer}: its router's scores .* are kept {fine} bits fine"):
                    open_({**mixture, "route.f": said})


def test_tables_of_turnings_that_are_short_or_past_one_are_refused_by_both_cores(exported, lib, pool):
    """A layer turns a head's columns by a cosine and a sine read by the position and the pair of columns: so the
    two tables have a row for every position and a column for every pair, and no number of them is past one
    (2^14) either way. A file whose tables are not so is refused by both cores as they open it, with the same
    words; one whose numbers are at one, either way, is opened."""
    from fjotur.engines.whole import card, curves
    from fjotur.engines.whole import shifts as engine_shifts

    arrays = exported["runs of 16"]
    cos, sin = arrays["cos"], arrays["sin"]
    assert cos.shape == sin.shape and cos.max() == curves.ONE == 2**14 and min(cos.min(), sin.min()) >= -curves.ONE

    def one(table, value):
        changed = table.astype(np.int32)
        changed[len(table) // 2, -1] = value
        return changed

    refused = {"no sines": ({"sin": None}, "cos, sin: the model's layers are turned by these tables and the file has not both"),
               "sines a pair of columns short": ({"sin": sin[:, :-1]}, "(layer 0 turns .* its table of turnings .* is not of|(cos|sin): by what the file says of its model it is of)"),
               "cosines a pair of columns short": ({"cos": cos[:, :-1]}, "(layer 0 turns .* its table of turnings .* is not of|(cos|sin): by what the file says of its model it is of)"),
               "both a pair of columns short": ({"cos": cos[:, :-1], "sin": sin[:, :-1]}, "(layer 0 turns .* its table of turnings .* is not of|(cos|sin): by what the file says of its model it is of)"),
               "sines a position short": ({"sin": sin[:-1]}, "(layer 0 turns .* its table of turnings .* is not of|(cos|sin): by what the file says of its model it is of)"),
               "not whole numbers": ({"cos": cos.astype(np.float32)}, "(cos, sin: tables of whole numbers, .* are read|cos: written as numbers of the kind float32)"),
               "a row of them only": ({"cos": cos[0], "sin": sin[0]}, "(cos, sin: tables of whole numbers, .* are read|cos: by what the file says of its model it is of)"),
               "a cosine past one": ({"cos": one(cos, curves.ONE + 1)}, f"cos, sin: their numbers go from .* to {curves.ONE + 1}, and a cosine or a sine is within"),
               "a sine past one the other way": ({"sin": one(sin, -curves.ONE - 1)}, f"cos, sin: their numbers go from {-curves.ONE - 1} to .*, and a cosine or a sine is within")}
    for what, (changed, said) in refused.items():
        given = {key: value for key, value in {**arrays, **changed}.items() if value is not None}
        with pytest.raises(ValueError, match=said):
            curves.turnings(given, engine_shifts.layouts(given))
        with pytest.raises(ValueError, match=said):
            loaded(given, lib, pool)
        with pytest.raises(ValueError, match=said):
            card.Card("cpu", kept=None).open(given)
    given = {**arrays, "cos": one(cos, -curves.ONE), "sin": one(sin, curves.ONE)}  # (at one, either way)
    loaded(given, lib, pool)
    card.Card("cpu", kept=None).open(given)
    fewer = {**arrays, "cos": cos[:-1], "sin": sin[:-1]}  # (both a position short: the same model, for texts a position shorter)
    loaded(fewer, lib, pool)
    card.Card("cpu", kept=None).open(fewer)


def test_tables_of_turnings_of_which_one_is_empty_are_judged_by_the_other():
    """A table of cosines or of sines with no numbers in it has no least and no most: the other's are then what
    is judged, and a layer that turns still finds the empty one short. (One of them empty and the other past one
    would else go through, or be refused in other words than a model's file is.)"""
    import types

    from fjotur.engines.whole import curves

    turning, still = [types.SimpleNamespace(table="", turned=8)], [types.SimpleNamespace(table="", turned=0)]
    whole, empty, past = np.zeros((8, 4), dtype=np.int16), np.empty((8, 0), dtype=np.int16), np.full((8, 1), 10**6, dtype=np.int32)
    for cos, sin in ((whole, empty), (empty, whole)):
        with pytest.raises(ValueError, match="layer 0 turns 8 columns of a head by the position, and its table of turnings .* is not of 8 positions by 4 pairs"):
            curves.turnings({"cos": cos, "sin": sin}, turning)
    for cos, sin in ((empty, past), (past, empty)):
        with pytest.raises(ValueError, match="cos, sin: their numbers go from 1000000 to 1000000, and a cosine or a sine is within 16384 either way: the file is not a model's"):
            curves.turnings({"cos": cos, "sin": sin}, still)
    assert [table.shape for table in curves.turnings({"cos": empty, "sin": empty}, still)[""]] == [(8, 0), (8, 0)]  # (a model none of whose layers turns)


def test_a_mixing_of_values_that_would_go_past_them_is_refused_by_both_cores(exported_wide, lib, pool):
    """A model whose values are mixed gives each column a sign and then takes sums and differences inside every
    block of columns, in place: so its block is a power of two, each product's columns are a whole number of
    blocks, and there is a sign, +1 or -1, for every column of the widest product. A file that says otherwise
    (a block that is no power of two; signs a column short, not whole numbers, not signs, or none) is refused by
    both cores as they open it, and a product whose columns are not a whole number of blocks by the processor's
    core as it holds the product. (A card's core mixes by a product of the library's, which says so itself.)"""
    from fjotur.engines.whole import card
    from fjotur.engines.whole import shifts as engine_shifts

    arrays = exported_wide
    block, signs = int(arrays["values.mix"][0]), arrays["mix.signs"]
    widest = max(value.shape[-1] for key, value in arrays.items() if key.endswith(".w"))
    assert block == 32 and len(signs) == widest and WIDE % block == 0 and WIDE % (2 * block) and set(np.unique(signs)) == {-1, 1}
    assert engine_shifts.mixed_said(arrays) == block and engine_shifts.mixed_said({key: value for key, value in arrays.items() if key != "values.mix"}) == 0

    def one(at, value):
        changed = signs.astype(np.int64)
        changed[at] = value
        return changed

    def without(at, value):
        changed = np.ones(len(signs), dtype=np.uint64)
        changed[at] = value
        return changed

    # asked of the checks themselves, which a core comes to after it has seen the kinds of number the file is written in
    for bad, said in ((without(0, 2**64 - 1), r"a sign is \+1 or -1, and the file's go from 1 to 18446744073709551615"), (without(widest - 1, 2**63), r"a sign is \+1 or -1"),
                      (np.full(len(signs), 255, dtype=np.uint8), r"a sign is \+1 or -1, and the file's go from 255 to 255")):
        with pytest.raises(ValueError, match="mix.signs: " + said + ".*: the file is not a model's"):
            engine_shifts.signs_said({**arrays, "mix.signs": bad}, block, widest)
    for good in (np.ones(len(signs), dtype=np.uint8), signs.astype(np.int8), signs.astype(np.int64)):
        assert engine_shifts.signs_said({**arrays, "mix.signs": good}, block, widest) is good
    for bad in (np.array([32.75]), np.array(["32"]), np.array([32, 24]), np.array([], dtype=np.int32), np.array(32, dtype=np.int32), np.array([np.inf])):
        with pytest.raises(ValueError, match="the block its values are mixed in .* is one whole number, and the file's is .*: the file is not a model's"):
            engine_shifts.mixed_said({**arrays, "values.mix": bad})
    refused = {"a block that is no power of two": ({"values.mix": np.array([24])}, "mixed in blocks of 24 columns .*a block is a power of two"),
               "a block of no columns": ({"values.mix": np.array([0])}, "mixed in blocks of 0 columns .*a block is a power of two"),
               "a block of 16-bit values that adds up past the limit": ({"values.mix": np.array([1024])}, r"a block of 1024 16-bit values can add up past 2\^24"),
               "signs a column short": ({"mix.signs": signs[:-1]}, f"(mix.signs: a sign for each of the widest product's {widest} columns is read|its values are mixed in blocks of .* columns by {len(signs) - 1} signs)"),
               "signs that are not whole numbers": ({"mix.signs": signs.astype(np.float32)}, "mix.signs: written as numbers of the kind float32"),
               "a sign that is none, of 64 bits without one": ({"mix.signs": without(0, 2**64 - 1)}, "mix.signs: written as numbers of the kind uint64"),
               "a block that is no whole number": ({"values.mix": np.array([32.75])}, "values.mix: written as numbers of the kind float64"),
               "two signs a column": ({"mix.signs": np.stack([signs, signs], axis=1)}, "mix.signs: a sign for each of the widest product's .* columns is read"),
               "a sign of nothing": ({"mix.signs": one(3, 0)}, r"mix.signs: a sign is \+1 or -1, and the file's go from -1 to 1"),
               "a sign of two": ({"mix.signs": one(widest - 1, 2)}, r"mix.signs: a sign is \+1 or -1, and the file's go from -1 to 2"),
               "a sign of three the other way": ({"mix.signs": one(0, -3)}, r"mix.signs: a sign is \+1 or -1, and the file's go from -3 to 1"),
               "no signs": ({"mix.signs": None}, "its values are mixed (and the file has no signs for their columns|in blocks of 32 columns by 0 signs)")}
    for what, (changed, said) in refused.items():
        given = {key: value for key, value in {**arrays, **changed}.items() if value is not None}
        with pytest.raises(ValueError, match=said):
            loaded(given, lib, pool)
        with pytest.raises(ValueError, match=said):
            card.Card("cpu", kept=None).open(given)
    # a block the widest product is not a whole number of: the processor's core, which mixes in place, refuses the product as it holds it
    with pytest.raises(ValueError, match=f"(down: )?its values are mixed in blocks of {2 * block} columns(, and its {WIDE} columns are not a whole number of them| by {len(signs)} signs, over matrices up to {WIDE} wide)"):
        loaded({**arrays, "values.mix": np.array([2 * block])}, lib, pool)
    engine_shifts.refuse_part_of_a_block("x", 4 * block, block), engine_shifts.refuse_part_of_a_block("x", 5, 0)
    longer = {**arrays, "mix.signs": np.concatenate([signs, signs[:5]])}  # (signs for more columns than any product has: the first ones are read)
    loaded(longer, lib, pool)
    card.Card("cpu", kept=None).open(longer)


def test_weights_written_as_another_kind_of_number_are_refused_by_both_cores(exported, exported_in_runs, lib, pool):
    """A core takes a file's weights as they lie in it, or makes them numbers of the kind it reads: so 8-bit
    weights are written as signed bytes, and each part of a matrix kept in runs as its own kind of number. A file
    that has one as another kind is refused by both cores as they open it, with the same words: made the kind
    read, a number past that kind's range would go on as another number. Arrays that are not weights or parts of
    a matrix kept in runs, though their names end as a part's does, are not held to a part's kind: to the kinds a
    model's file is written in, as every array is."""
    from fjotur.engines.whole import card

    plain, in_runs = exported["runs of 16"], exported_in_runs
    assert plain["0.q.w"].dtype == plain["embed.w"].dtype == engine_runs.WEIGHTS_AS == np.int8 and in_runs["0.q.runs"].tolist() == [0]
    assert {part: in_runs[f"0.q.{part}"].dtype for part in engine_runs.KEPT_AS} == engine_runs.KEPT_AS  # (kind 0 has every part)
    tried = [(plain, "0.q.w", np.int16), (plain, "embed.w", np.int64), (plain, "0.o.w", np.uint8), (plain, "0.q.w", np.float32)]
    tried += [(in_runs, f"0.q.{part}", other) for part, other in (("small", np.int8), ("run.scale", np.int16), ("run.less", np.int8), ("block.scale", np.int64), ("block.less", np.int16))]
    for arrays, name, other in tried:
        given = {**arrays, name: arrays[name].astype(other)}
        said = f"{name}: written as numbers of the kind {np.dtype(other)}, where a core reads {arrays[name].dtype}: the file is not a model's"
        if np.dtype(other) not in core.WRITTEN_AS:  # (no kind a model's file has: refused for that, before a core asks what the weights are read as)
            said = f"{name}: written as numbers of the kind {np.dtype(other)}, where a model's file has whole numbers .*: the file is not a model's"
        with pytest.raises(ValueError, match=said):
            loaded(given, lib, pool)
        with pytest.raises(ValueError, match=said):
            card.Card("cpu", kept=None).open(given)
    for arrays in (plain, in_runs):  # shifts written narrower, and arrays of no matrix under the names of parts: as ever
        given = {**arrays, "0.q.f": arrays["0.q.f"].astype(np.int32), "notes.block.scale": np.zeros(3, dtype=np.int16), "notes.small": np.zeros(3, dtype=np.int64)}
        loaded(given, lib, pool)
        card.Card("cpu", kept=None).open(given)


def test_rows_too_wide_for_a_cores_sums_are_refused_by_both_cores(exported_in_runs, lib, pool, monkeypatch):
    from fjotur.engines.whole import card

    widest = max(engine_runs.shape({key: value.shape for key, value in exported_in_runs.items()}, int(exported_in_runs[name + ".runs"][0]), name)[1] for name in engine_runs.names(exported_in_runs))
    monkeypatch.setattr(engine_runs, "EXACT_COLUMNS", widest)
    loaded(exported_in_runs, lib, pool)
    card.Card("cpu", kept=None).open(exported_in_runs).hold(0)
    monkeypatch.setattr(engine_runs, "EXACT_COLUMNS", widest - 1)
    with pytest.raises(ValueError, match=f"of {widest} columns: more than a row's sum is exact for"):
        loaded(exported_in_runs, lib, pool)
    model = card.Card("cpu", kept=None).open(exported_in_runs)
    with pytest.raises(ValueError, match=f"of {widest} columns: more than a row's sum is exact for"):
        model.hold(0)


def test_layers_of_two_kinds_kept_in_runs_are_the_references(tmp_path, lib, pool):
    """A model with layers of two kinds made from a GGUF file: the products a layer that keeps a matrix and
    attention with a gate have besides (some of them rows of one matrix of the file) are kept in runs too, and
    every step of every layer is the reference's."""
    a_model_with_layers_of_two_kinds(tmp_path, value_heads=2)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "model.gguf")), said)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(source), [tokens(150, seed) for seed in range(10, 16)], run=32)[0]
    assert {"0.q.runs", "0.k.runs", "0.v.runs", "0.z.runs", "0.write.runs", "0.fade.runs", "3.q.runs", "3.let.runs", "3.o.runs"} <= set(arrays) and "0.o.w" in arrays
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):  # (a way is for weights kept in runs or for those of 8 bits each: the others go by the own sums)
        model = loaded(arrays, lib, pool, way, handle, from_=1)
        in_runs, of_8_bits = (way.name if way and way.runs else "own"), (way.name if way and not way.runs else "own")
        assert model.goes["0.o"] == of_8_bits and model.goes["0.v"] == model.goes["3.let"] == in_runs
        model.tally()
        results = engine.checked(model, arrays, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"
        assert {how for how, count in model.tally().items() if count} == set(model.goes.values())


def test_values_are_turned_by_sums_and_differences_as_the_mixing_matrix_gives_them():
    """What a matrix kept turned is summed against: the values times their signs, every block of columns times the
    matrix of +1 and -1 (taken by sums and differences of halves: the same numbers), over the block's root,
    halves upward. Worked by hand for a block of four; any numbers for larger blocks, against the matrix itself.
    A block whose root is not a shift, and columns that are not whole blocks, are refused. A value past 16 bits,
    where a block's columns all pull one way, is cut off there and counted."""
    made = torch.Generator().manual_seed(4)
    for block in (2, 4, 16, 64, 1024):
        x = torch.randint(-integer_spec.TOP, integer_spec.TOP + 1, (3, 2 * block if block < 1024 else block), generator=made)
        want = integer_spec.mixed(x, block, torch.ones(x.shape[1], dtype=torch.int64)).to(torch.int64)
        assert torch.equal(integer_spec.mixed_whole(x, block), want) and int(want.abs().max()) > integer_spec.TOP
        if block > 2 and block != 1024:
            signs = torch.randint(0, 2, (x.shape[1],), generator=made) * 2 - 1
            root = math.isqrt(block)
            by_hand = torch.tensor([[(int(n) * 2 + root) // (2 * root) for n in row] for row in integer_spec.mixed(x, block, signs).to(torch.int64).tolist()])
            assert torch.equal(integer_spec.turned(x, block, signs), by_hand)
    signs = torch.tensor([1, -1, 1, 1])
    assert integer_spec.turned(torch.tensor([[1, 2, 3, 4]]), 4, signs).tolist() == [[3, 1, -4, 2]]  # (1, -2, 3, 4: sums 6, 2, -8, 4, halved)
    assert integer_spec.turned(torch.tensor([[1, 0, 0, 0], [-1, 0, 0, 0], [0, 3, 0, 0]]), 4, signs).tolist() == [[1, 1, 1, 1], [0, 0, 0, 0], [-1, 2, -1, 2]]  # (halves upward)
    for block in (2, 8, 32, 12, 0):
        with pytest.raises(ValueError, match="only blocks of a power of four"):
            integer_spec.turned(torch.zeros(1, 96, dtype=torch.int64), block, torch.ones(96, dtype=torch.int64))
    with pytest.raises(ValueError, match="96 columns are not mixed in blocks of 64"):
        integer_spec.turned(torch.zeros(1, 96, dtype=torch.int64), 64, torch.ones(96, dtype=torch.int64))

    class Counting:
        a, seen = {"m.turned": torch.tensor([1])}, []

        def counted(self, kind, value, limit):
            self.seen.append((kind, int((value.abs() >= limit).sum()), limit))

    values, most, asked = integer_spec.TurnedWhereKeptSo(4, {4: signs}), integer_spec.TOP, Counting()
    one_way = torch.tensor([[most, -most, most, most], [5, 0, 0, 0]])
    assert values.of(asked, one_way, "m").tolist() == [[most, 0, 0, 0], [3, 3, 3, 3]] and asked.seen == [("turned", 1, most)]
    assert values.of(asked, one_way, "another") is one_way and len(asked.seen) == 1  # (a matrix not said to be kept turned takes the values as they come)
    with pytest.raises(ValueError, match="values of 8 columns are to be turned, and the file has signs for \\[4\\] columns only"):
        values.of(asked, torch.zeros(1, 8, dtype=torch.int64), "m")
    assert values.of_rows(torch.tensor([[1, 2, 3, 4]]))[0].tolist() == [[10, 2, -4, 0]] and values.of_rows(torch.tensor([[1, 2, 3, 4]]))[1] == 1  # (mixed, then the signs; finer by the root's bit)


def packed_in_two_bits(name):
    """How the small model kept turned has each matrix packed: the three ways a file packs weights that are each one
    of three, a layer each; and one matrix with a scale to every 64 that its neighbour does not share."""
    if name == "blk.0.ffn_up.weight":
        return "Q2_0"
    return {"blk.1.": "PTQ1_0", "blk.2.": "Q2_0 in pairs"}.get(name[:6], "PQ2_0")


@pytest.mark.parametrize("put_back", [True, False], ids=["the heads in the original's order", "the heads in the file's order"])
def test_a_model_kept_turned_in_two_bits_is_written_as_its_file_keeps_it(tmp_path, put_back):
    """A model whose file keeps every matrix turned (times signs and a mixing of its columns) with weights that are
    each one of three: the whole-number model has each such matrix as the file's own 2 bits a weight, said to be
    kept turned, and its sums take the values turned the same way; a row read from the table is turned back. The
    scores are near those of the model the file is (its matrices turned back, in floating point), and nowhere
    near them with the turning left out, the table's rows left as they lie, or other signs.

    A matrix the file keeps in floating point is turned as the others are and kept 8 bits a weight, so that
    every sum of a value takes the value turned; so is one whose 2 bits have a scale to every 64 columns that are
    not the same two by two. The matrix that takes its columns by head of values was turned in the original's
    order of heads: it is kept as it lies where the model gives it its heads in that order, and turned again
    from its numbers, 8 bits a weight, where the model gives them in the file's."""
    a_model_with_layers_of_two_kinds(tmp_path, value_heads=4, value_wide=32, width=128, feeds=256, kinds=["linear_attention"] * 3 + ["full_attention"])
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    a_gguf_of_two_kinds(tmp_path, tmp_path / "turned.gguf", kinds={"": "F32"}, turned=(64, np.random.default_rng(5), packed_in_two_bits))
    lying = gguf.File(tmp_path / "turned.gguf")
    source = gguf.AsItsOriginal(gguf.opened(tmp_path / "turned.gguf"), said, heads_put_back=put_back)
    assert source.turning.block == 64 and sorted(source.turning.signs) == [128, 256] and source.heads_out == (0 if put_back else 1)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(source), [tokens(150, seed) for seed in range(10, 16)], run=32)[0]
    # what the file says of the turning, as the model's own arrays
    assert arrays["values.turned"].tolist() == [64] and arrays["turned.widths"].tolist() == [128, 256] and arrays["turned.signs"].dtype == np.int8 and "values.mix" not in arrays
    widths, values = lying.said["prism.hadamard.sign_widths"], np.array(lying.said["prism.hadamard.sign_values"])
    theirs = {wide: values[sum(widths[:at]):sum(widths[:at + 1])] for at, wide in enumerate(widths)}
    assert np.array_equal(arrays["turned.signs"], np.concatenate([theirs[128], theirs[256]])) and set(np.unique(arrays["turned.signs"]).tolist()) == {-1, 1}
    # every matrix is said to be kept turned; those of 2 bits are the file's bytes as they lie (the rows the original has), the rest 8 bits a weight
    kinds = {key[:-len(".runs")]: int(value[0]) for key, value in arrays.items() if key.endswith(".runs")}
    assert all(f"{name}.turned" in arrays and arrays[f"{name}.turned"].tolist() == [1] for name in kinds) and not [key for key in arrays if key.endswith(".w") and "taps" not in key]
    in_bytes = {f"{layer}.{short}" for layer in range(3) for short in ("write", "fade")} | {"0.up"} | (set() if put_back else {f"{layer}.o" for layer in range(3)})
    assert {name for name, kind in kinds.items() if kind == 3} == in_bytes and {kind for name, kind in kinds.items() if name not in in_bytes} == {5}
    assert {"embed", "head", "0.q", "0.k", "0.v", "0.z", "0.gate", "0.down", "3.q", "3.k", "3.v", "3.let", "3.o", "3.up"} <= kinds.keys() and len(kinds) == 40
    keys = 2 * 16
    for name, mine, rows in (("1.o", "blk.1.ssm_out.weight", slice(None)), ("2.o", "blk.2.ssm_out.weight", slice(None)), ("0.o", "blk.0.ssm_out.weight", slice(None)),
                             ("0.q", "blk.0.attn_qkv.weight", slice(0, keys)), ("1.k", "blk.1.attn_qkv.weight", slice(keys, 2 * keys)), ("3.down", "blk.3.ffn_down.weight", slice(None)),
                             ("2.gate", "blk.2.ffn_gate.weight", slice(None)), ("embed", "token_embd.weight", slice(None)), ("head", "output.weight", slice(None))):
        if kinds[name] == 5:
            kept = lying.blocks(mine)
            assert kept.kind is runs.KINDS[5] and np.array_equal(arrays[f"{name}.small"], kept.small.reshape(kept.shape[0], -1)[rows]), name
    assert (kinds["0.o"], kinds["1.o"], kinds["2.o"]) == ((5, 5, 5) if put_back else (3, 3, 3)) and arrays["kept"].tolist()[4:] == ([] if put_back else [1])
    assert lying.blocks("blk.0.ffn_up.weight").kind is runs.IN_TWO_BITS_OF_64 and source.turned("layers.0.mlp.up_proj.weight") is None
    # the scores: near the model the file is, and far from it once the turning is not what the file's is
    text, how = LONG[:120], integer_model.How("as the library computes it")
    reference = integer_spec.Reference(arrays)
    reference.cut = {}
    with torch.no_grad():
        original = integer_model.Model(source).forward(text, how, at=list(range(len(text))))
        scores = reference.forward(text, at=list(range(len(text)))).double() / 2.0 ** integer_spec.LOGIT
    apart = lambda got: float((got - original).pow(2).mean().sqrt())  # noqa: E731
    assert float(original.std()) > 0.2 and apart(scores) < 0.035 and float((scores.argmax(-1) == original.argmax(-1)).double().mean()) > 0.85
    assert reference.cut["turned"][0] == 0 and reference.cut["turned"][1] > 100_000  # (counted at every sum; none past 16 bits on this text)
    signs = arrays["turned.signs"].copy()
    signs[5] = -signs[5]
    for what, changed in (("the turning left out", {key: value for key, value in arrays.items() if not key.endswith(".turned") or key in ("values.turned", "embed.turned")}),
                          ("the table's rows as they lie", {key: value for key, value in arrays.items() if key != "embed.turned"}),
                          ("one matrix's turning left out", {key: value for key, value in arrays.items() if key != "1.v.turned"}),
                          ("one column's sign the other", {**arrays, "turned.signs": signs})):
        with torch.no_grad():
            got = integer_spec.Reference(changed).forward(text, at=list(range(len(text)))).double() / 2.0 ** integer_spec.LOGIT
        assert apart(got) > 2 * apart(scores), what
    # a file that says of the turning what is not known is refused in words
    for wrong, why in (({"values.turned": np.array([32])}, "only blocks of a power of four"),
                       ({"turned.signs": np.where(np.arange(384) == 7, 0, arrays["turned.signs"])}, "not \\+1 or -1 a column for each width"),
                       ({"turned.widths": np.array([128, 250])}, "not \\+1 or -1 a column for each width"),
                       ({"turned.widths": np.array([384])}, "values of 128 columns are to be turned, and the file has signs for \\[384\\] columns only"),
                       ({"values.mix": np.array([32]), "mix.signs": np.ones(256, dtype=np.int8)}, "mixed"),
                       ({"0.q.turned": np.array([2])}, "'0.q.turned' is not a matrix of the file said to be kept turned the one way known"),
                       ({"0.nothing.turned": np.array([1])}, "'0.nothing.turned' is not a matrix of the file")):
        with pytest.raises(ValueError, match=why), torch.no_grad():
            integer_spec.Reference({**arrays, **wrong}).forward(text[:8])
    with pytest.raises(ValueError, match="'0.down.turned' says a matrix is kept turned, in a file that does not say how values are turned"):
        integer_spec.Reference({key: value for key, value in arrays.items() if key != "values.turned"})
    with pytest.raises(ValueError, match="the table of tokens is kept turned, and the scores have no weights of their own"):
        integer_spec.Reference({key: value for key, value in arrays.items() if not key.startswith("head.")})
    # (the weights are turned by what a file's are, not by a mixing of this program's choosing as well)
    with pytest.raises(ValueError, match="its values are not mixed another way as well"), torch.no_grad():
        integer_spec.whole_numbers(integer_model.Model(source), [tokens(40, 3)], run=32, mix=32)


# (where there is a card: recorded, with and without its runs of small steps made one kernel each and its own kernels; and step by step)
ON_A_CARD = ["recorded", "recorded, separate steps", "recorded, no kernel of its own", "on a card, step by step"] if torch.cuda.is_available() else []


@pytest.mark.parametrize("how", CARDS + ON_A_CARD)
def test_a_model_kept_in_runs_is_the_references_on_a_cards_core(exported_in_runs, how):
    """A card's core computes weights kept in runs of every kind, each way the core can go: a text read in calls of
    several sizes, several jobs sharing passes after texts of their own, and a job read in two parts of the model
    give the reference's scores; each piece takes the room worked out for it beforehand, the weights staying
    packed, and the scores taken against the token table keep no second copy of it."""
    arrays = exported_in_runs
    reference = integer_spec.Reference(arrays)
    model = cards_core(how).open(arrays)
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
        assert model.held(piece) == model.room_for(piece) > 0, piece
    shorts = ("q", "k", "v", "o", "gate", "up", "down")
    packed = sum(arrays[f"0.{short}.small"].nbytes for short in shorts)
    weights = sum(value.numel() * value.element_size() for short in shorts for value in model._tensors(model.kept[0][short]["runs"]))
    assert packed < weights < 1.35 * packed, "a layer's weights are to stay packed on the card: the small numbers as the file has them, and their scales"
    assert (model.held("scores") == 16 * VOCAB) == ("head.runs" not in arrays)
    text = tokens(70, 3)
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
    job, got, at = model.job(128), [], 0
    for size in (1, 2, 30, 37):
        got += list(model.part(job, tokens=text[at:at + size], wanted=size, scores=True)[1])
        at += size
    assert np.array_equal(np.stack(got), want), how
    texts = [tokens(length, 60 + length) for length in (5, 9, 12, 30, 2)]
    jobs = [model.job(64) for _ in texts]
    for job, text in zip(jobs, texts):
        model.part(job, tokens=text[:-2], wanted=0) if len(text) > 2 else None
    for back in (2, 1):
        _, rows = model.together(jobs, [text[-back] for text in texts], scores=True)
        with torch.no_grad():
            for text, row in zip(texts, rows):
                assert np.array_equal(row, reference.forward(text[:len(text) - back + 1])[0].numpy()), (how, len(text), back)
    first, rest = model.job(64, 0, 1, gives_scores=False), model.job(64, 1, 2, reads_tokens=False)
    _, row = model.part(rest, hidden=model.part(first, tokens=texts[3]), scores=True)
    with torch.no_grad():
        assert np.array_equal(row[-1], reference.forward(texts[3])[0].numpy()), how


@pytest.mark.parametrize("number", range(len(SUMMED)), ids=[kind.name.split(":")[0] for kind in SUMMED])
def test_a_cards_sums_of_runs_at_the_most_every_number_can_be(exported_in_runs, number):
    """As for the processor's core: one product's matrix put in place of the model's, rows whose every number is
    the largest its array can hold among rows of any numbers, against values at their largest; some rows at a
    time and all at once. And a token's row of a table kept so is its weights multiplied out."""
    from fjotur.engines.whole import card

    kind = runs.KINDS[number]
    arrays = {key: value for key, value in exported_in_runs.items() if not (key.startswith("0.q.") and key[4:] in runs.PARTS)}
    rows, cols = 256, 256
    made = np.random.default_rng(47)
    parts = runs_at_their_most(kind, rows, cols, made)
    arrays.update({f"0.q.{what}": value for what, value in parts.items()})
    reference = integer_spec.Reference(arrays)
    model = cards_core("step by step").open(arrays)
    model.hold(0)
    held, t = model.kept[0]["q"], model.card.t
    assert np.array_equal(model._unpacked(number, held["runs"]["small"].reshape(-1, kind.size)).numpy(), kind.small(parts["small"].reshape(-1, kind.size)))
    some = t.from_numpy(made.integers(0, rows, 9))
    assert np.array_equal(model._rows_multiplied_out(held["runs"], some).numpy(), runs.weights_of({f"m.{what}": value for what, value in parts.items()}, "m")[some.numpy()])
    signs = np.where(np.arange(cols) % 2, -1, 1)
    for at_once in (card.FLOATS_AT_ONCE, 4096):  # every row at once, and a few rows at a time
        for row in (np.full(cols, 32767), np.full(cols, -32767), 32767 * signs, None):
            for positions in (1, 5):
                x = made.integers(-32767, 32768, (positions, cols)) if row is None else np.tile(row, (positions, 1))
                with torch.no_grad():
                    want = reference.product(torch.from_numpy(x), 0, "q", int(arrays["g_attn.f"][0]), int(arrays["q.f"][0]), None).numpy()
                    before, card.FLOATS_AT_ONCE = card.FLOATS_AT_ONCE, at_once
                    try:
                        got = model._product_of(model._narrowed(t.from_numpy(x)), held, None).numpy()
                    finally:
                        card.FLOATS_AT_ONCE = before
                assert np.array_equal(got, want), (kind.name, positions, at_once)


@pytest.mark.parametrize("how", ["step by step", "memory where it lies"] + (["recorded", "on a card, step by step"] if torch.cuda.is_available() else []))
def test_layers_of_two_kinds_kept_in_runs_are_the_references_on_a_cards_core(tmp_path, how, without_kernels_too):
    a_model_with_layers_of_two_kinds(tmp_path, value_heads=2)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "model.gguf")), said)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(source), [tokens(150, seed) for seed in range(10, 16)], run=32)[0]
    reference = integer_spec.Reference(arrays)
    model = cards_core(how).open(arrays)
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
        assert model.held(piece) == model.room_for(piece) > 0, piece
    text = tokens(60, 5)
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
    job, got, at = model.job(128), [], 0
    for size in (1, 3, 56):
        got += list(model.part(job, tokens=text[at:at + size], wanted=size, scores=True)[1])
        at += size
    assert np.array_equal(np.stack(got), want), how


def two_kinds_with_the_last_matrix_as_it_lies(directory):
    """A model with layers of two kinds, eight heads of values to a head of keys, made from a GGUF file that keeps
    the matrix taking what was read in super-blocks of several heads' columns in two of its layers (and in runs
    that are each a super-block in the third): that matrix stays as the file has it in every layer, and the
    model says that its heads of values are given to it a key apart."""
    a_model_with_layers_of_two_kinds(directory, value_heads=16, value_wide=32, kinds=["linear_attention"] * 3 + ["full_attention"])
    said = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    kinds = {"layers.0.linear_attn.out_proj.weight": "Q4_K", "layers.2.linear_attn.out_proj.weight": "Q6_K"}
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of_two_kinds(directory, directory / "model.gguf", kinds=kinds)), said)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(source), [tokens(150, seed) for seed in range(10, 16)], run=32)[0]
    assert source.heads_out == 1 and arrays["kept"].tolist() == [2, 16, 16, 32, 1] and [int(arrays[f"{layer}.o.runs"][0]) for layer in range(3)] == [0, 3, 2]
    return arrays


def test_layers_whose_last_matrix_takes_its_heads_in_the_files_order_are_the_references(tmp_path, lib, pool):
    """Where a model says that the heads of values go to the last product of a layer that keeps a matrix a key
    apart, the processor's core gives them so: every step of every layer is the reference's (what is given to
    that product among them). A model that says an order no core knows is refused in words."""
    arrays = two_kinds_with_the_last_matrix_as_it_lies(tmp_path)
    model = loaded(arrays, lib, pool)
    results = engine.checked(model, arrays, integer_spec.Reference(arrays), SHORT, LONG, threads=THREADS)
    assert not [what for what, same in results if not same]
    for said in ([2, 16, 16, 32, 2], [2, 16, 16, 32, 1, 0]):
        with pytest.raises(ValueError, match="written by a later one"):
            loaded({**arrays, "kept": np.array(said)}, lib, pool)


@pytest.mark.parametrize("how", KEEPING_A_MATRIX)
def test_layers_whose_last_matrix_takes_its_heads_in_the_files_order_are_the_references_on_a_cards_core(tmp_path, how, without_kernels_too):
    """... and a card's core gives them so, each way it can go: a text read in calls of several sizes gives the
    reference's scores, and they are not the scores of the same arrays with the order left unsaid."""
    arrays = two_kinds_with_the_last_matrix_as_it_lies(tmp_path)
    text = tokens(60, 5)
    with torch.no_grad():
        want = integer_spec.Reference(arrays).forward(text, at=list(range(len(text)))).numpy()

    def read_by(some):
        model = cards_core(how).open(some)
        for piece in [*range(model.layers), "table", "scores"]:
            model.hold(piece)
        job, got, at = model.job(128), [], 0
        for size in (1, 3, 56):
            got += list(model.part(job, tokens=text[at:at + size], wanted=size, scores=True)[1])
            at += size
        return np.stack(got)

    assert np.array_equal(read_by(arrays), want), how
    assert not np.array_equal(read_by({**arrays, "kept": arrays["kept"][:4]}), want)
    with pytest.raises(ValueError, match="written by a later one"):
        cards_core(how).open({**arrays, "kept": np.array([2, 16, 16, 32, 2])})


def its_first_rows(held, rows):
    """A product kept in runs as a card holds it, of its first so many rows only."""
    cut = lambda value: value[:rows] if torch.is_tensor(value) else value  # noqa: E731
    return {key: {part: cut(value) for part, value in kept.items()} if isinstance(kept, dict) else cut(kept) for key, kept in held.items()}


ROWS_TRIED = 20  # of a product, by the card's kernel: every sort of row more than twice, and the last block of threads not full


def products_at_their_most(arrays, kind, made):
    """A model kept in runs with two of its first layer's products replaced by ones at their most
    (``runs_at_their_most``): by a product's short name, its rows, its columns and the grids it lies between: one
    with a bias whose rows are one super-block, and one without whose rows are two."""
    replaced = {"q": (256, 256, "g_attn", int(arrays["q.f"][0])), "down": (256, 512, "down_in", int(arrays["resid.f"][2]))}
    arrays = {key: value for key, value in arrays.items() if not any(key.startswith(f"0.{short}.") and key[len(short) + 3:] in runs.PARTS for short in replaced)}
    for short, (rows, cols, _, _) in replaced.items():
        arrays.update({f"0.{short}.{what}": value for what, value in runs_at_their_most(kind, rows, cols, made).items()})
    return arrays, replaced


def test_the_cards_kernels_for_rows_give_what_the_separate_steps_give(exported_two_kinds, without_kernels_too):
    """Rows brought to length one, and values narrowed in long runs, each by one kernel (on a card where there is
    one, else its text run on this processor): rows of nothing, of little, of the most there is, and of one number
    alone at every size; gains one for all, a number a column, and for several rows by turns; with a floor under the
    root and a least for the largest; rows a block of threads divides and not, longer than it and shorter."""
    from fjotur.engines.whole import card, shifts

    own, device = cards_kernels()
    core = cards_core("on a card, step by step" if device == "cuda" else "step by step").open(exported_two_kinds)
    made = np.random.default_rng(67)
    plain = card.OnCard
    one = lambda n: torch.tensor([n], device=device)  # noqa: E731
    for cols in (5, 32, 48, 128, 300, 1024):
        for most in (2**31 - 1, 2**23 - 1, 32767, 300, 3):
            x = made.integers(-most, most + 1, (24 + 32, cols))
            x[0], x[1], x[2] = 0, most, -most
            x[24:] = 0
            x[np.arange(24, 56), made.integers(0, cols, 32)] = np.minimum(2 ** np.arange(32), most) * made.choice([-1, 1], 32)
            v = torch.from_numpy(x).to(device)
            gains = [torch.from_numpy(made.integers(-32767, 32768, shape)).to(device) for shape in ((cols,), (1,), (4, cols))]
            if most <= 2**23 - 1:
                for bare, after in ((0, 9), (5, -1), (-2, 4)):
                    for floor in (None, (1, 1), (32761, 181), (2**24, 4096)):
                        assert torch.equal(own.over_root(v, gains[0], *map(one, floor or (0, 0)), bare, after, False, False), plain._norm(core, v, gains[0], bare, after, floor)), (cols, most)
                heads = v.reshape(14, 4, cols)
                for gain in (*gains, 1):
                    want = plain._length_one(core, heads, gain, 13)
                    assert torch.equal(own.over_root(heads, gain if torch.is_tensor(gain) else one(gain), one(0), one(0), shifts.UNIT, 13, False, True), want), (cols, most)
            for floor in ((1, 1), (65536, 256), (2**30, 32768), (2**54 + 2**31, 2**27 + 1)):  # (the last as large as a model's is)
                assert torch.equal(own.over_root(v, None, *map(one, floor), shifts.UNIT, 0, True, True), plain._read_to_length_one(core, v, floor)), (cols, most)
    table = core.always["sigmoid"]
    for rows, cols in ((1, 7), (3, 48), (9, 300)):
        for most in (2**23 - 1, 32767, 9):
            x = torch.from_numpy(made.integers(-most, most + 1, (rows, 3 * cols))).to(device)
            x[0, cols] = -most
            for to_table, by, limit in ((8, 16, None), (0, 3, 2**23 - 1), (-1, 12, 32767)):
                part = x[:, cols:2 * cols]
                assert torch.equal(own.times_looked_up(part, table, one(2**62 if limit is None else limit), to_table, by), plain._times_sigmoid(core, part, to_table, by, limit))
            a, b = (x[:, start:start + cols].clamp(-32767, 32767) for start in (0, cols))
            for read_in in (None, table):
                for gain in (None, *(torch.from_numpy(made.integers(-32767, 32768, shape)).to(device) for shape in ((cols,), (rows, cols)))):
                    for by in (-1, 9, 22):
                        assert torch.equal(own.multiplied(a, b, read_in, gain, one(rows * cols), by), plain._multiplied(core, a, b, by, read_in, gain)), (rows, cols, most, by)
    for cols, run in ((5, 5), (64, 64), (100, 48), (1024, 1024), (2000, 1024), (2048, 1024), (96, 33)):
        runs_ = -(-cols // run)
        for positions in (1, 3):
            for most in (32767, 0, 5, 127, 128, 254, 255, 4000):
                x = made.integers(-most, most + 1, (positions, cols))
                x[0, ::7] = most
                filled = np.zeros((positions, runs_ * run), dtype=np.int64)
                filled[:, :cols] = x
                in_runs = filled.reshape(positions, runs_, run).swapaxes(0, 1)
                largest = np.abs(in_runs).max(axis=-1)
                step = np.where(largest > 127, (largest + 126) // 127, 1)
                said = torch.zeros(1, dtype=torch.int64, device=device)
                values, steps = own.narrowed_long(torch.from_numpy(x).to(device), runs_, run, said)
                assert np.array_equal(steps.cpu().numpy(), step) and np.array_equal(values.cpu().numpy(), (2 * in_runs + step[..., None]) // (2 * step[..., None])), (cols, run, most)
                assert said.item() == 0
    for cols, run, mix in ((32, 32, 32), (64, 64, 64), (2560, 1024, 64), (2048, 1024, 128), (512, 256, 256), (320, 128, 32), (320, 320, 32), (800, 320, 32), (1792, 1024, 256)):  # (mixed first: sums and differences of a block's values)
        runs_, together = -(-cols // run), np.ones((1, 1), dtype=np.int64)
        while len(together) < mix:
            together = np.block([[together, together], [together, -together]])
        signs = made.choice([-1, 1], cols)
        for most in (32767, 0, 5, 300):
            x = made.integers(-most, most + 1, (3, cols))
            x[1] = most * signs  # (every block's first sum the most there is)
            x[2] = -x[1]
            filled = np.zeros((3, runs_ * run), dtype=np.int64)
            filled[:, :cols] = ((x * signs).reshape(3, -1, mix) @ together).reshape(3, cols)
            in_runs = filled.reshape(3, runs_, run).swapaxes(0, 1)
            largest = np.abs(in_runs).max(axis=-1)
            step = np.where(largest > 127, (largest + 126) // 127, 1)
            said = torch.zeros(1, dtype=torch.int64, device=device)
            values, steps = own.mixed_and_narrowed(torch.from_numpy(x).to(device), torch.from_numpy(signs.astype(np.int8)).to(device), mix, runs_, run, said)
            assert np.array_equal(steps.cpu().numpy(), step) and np.array_equal(values.cpu().numpy(), (2 * in_runs + step[..., None]) // (2 * step[..., None])), (cols, run, mix, most)
            assert said.item() == 0


def given_to_the_kernel(model, x, device):
    """Positions' values as the card's kernel for runs takes them: 8-bit, each run's step, and each run's step times its sum."""
    t, positions = model.card.t, len(x)
    narrow, step = model._narrowed(t.from_numpy(x).to(device))
    steps = step.reshape(-1, positions).T.contiguous()
    return narrow.to(t.int8).swapaxes(0, 1).reshape(positions, -1).contiguous(), steps, (narrow.sum(dim=-1).long().T * steps).contiguous()

def test_the_cards_kernel_narrows_values_as_it_is_written_down():
    """The card's own kernel that narrows positions' values for the products (on a card where there is one, else
    its text run on this processor): runs of 32 columns and of 16, a last run that is not full, a lone run shorter;
    rows at the largest a value can be, of nothing, of small numbers, and of numbers just to either side of where a
    step changes. The values, each run's step and each run's step times its values' sum are what the rule gives
    (a run's step is its largest number over 127, rounded up, at least 1; a value is itself over the step, to the
    nearest, halves upward)."""
    own, device = cards_kernels()
    made = np.random.default_rng(61)
    for cols, most_in_a_run in ((5, 32), (32, 32), (64, 32), (200, 32), (2048, 32), (40, 16), (16, 16), (7, 16), (96, 16)):  # (a model's runs may be shorter than 32)
        runs_, run = (1, cols) if cols <= most_in_a_run else (-(-cols // most_in_a_run), most_in_a_run)
        for positions in (1, 3, 9):
            for most in (32767, 0, 5, 127, 128, 254, 255, 4000):
                x = made.integers(-most, most + 1, (positions, cols))
                x[0, :: 7] = most  # (one position unlike the others, and its largest there for sure)
                if positions > 1:
                    x[1] = -most
                filled = np.zeros((positions, runs_ * run), dtype=np.int64)
                filled[:, :cols] = x
                in_runs = filled.reshape(positions, runs_, run)
                largest = np.abs(in_runs).max(axis=-1)
                step = np.where(largest > 127, (largest + 126) // 127, 1)
                narrow = (2 * in_runs + step[..., None]) // (2 * step[..., None])
                assert np.abs(narrow).max() <= 127
                said = torch.zeros(1, dtype=torch.int64, device=device)
                values, steps, offs = own.narrowed(torch.from_numpy(x).to(device), runs_, run, said)
                assert values.dtype == torch.int8 and np.array_equal(values.cpu().numpy(), narrow.reshape(positions, -1)), (cols, positions, most)
                assert np.array_equal(steps.cpu().numpy(), step) and np.array_equal(offs.cpu().numpy(), step * narrow.sum(axis=-1)), (cols, positions, most)
                assert said.item() == 0


NOT_16_BITS = (32768, -32769, 2**31 - 1, -(2**31), 2**31, 2**40, 2**63 - 1, -(2**63))  # values that are not 16-bit numbers, the nearest and the furthest


def test_the_cards_kernels_take_a_value_that_is_not_16_bits_as_nothing_and_count_it():
    """The card's own kernels that narrow positions' values for the products (on a card where there is one, else
    their text run on this processor), given values that are not 16-bit numbers among ones that are: each such
    value is narrowed as nothing would be, so that the run's step is 259 at most and its values within 127 whatever
    was given, and each is counted in the number the kernel is handed (to what it held before). The two ends of 16
    bits themselves are narrowed as the rule gives, and not counted."""
    own, device = cards_kernels()
    made = np.random.default_rng(67)
    ways = [("narrowed", cols, run, None) for cols, run in ((5, 5), (64, 32), (200, 32), (40, 16))]
    ways += [("narrowed_long", cols, run, None) for cols, run in ((64, 64), (100, 48), (2000, 1024), (96, 33))]
    ways += [("mixed_and_narrowed", cols, run, mix) for cols, run, mix in ((64, 64, 64), (2560, 1024, 64), (512, 256, 256), (800, 320, 32))]
    for name, cols, run, mix in ways:
        runs_ = -(-cols // run)
        signs = torch.from_numpy(made.choice([-1, 1], cols).astype(np.int8)).to(device)

        def narrowed(x, said, name=name, run=run, mix=mix, runs_=runs_, signs=signs):
            given = torch.from_numpy(x).to(device)
            if mix:
                return own.mixed_and_narrowed(given, signs, mix, runs_, run, said)
            return getattr(own, name)(given, runs_, run, said)

        for positions in (1, 3):
            x = made.integers(-32768, 32768, (positions, cols))
            x[0, 0], x[-1, -1] = -32768, 32767  # (the ends of 16 bits: values as any other)
            said = torch.zeros(1, dtype=torch.int64, device=device)
            want = [part.cpu().numpy() for part in narrowed(x, said)]
            assert said.item() == 0 and np.abs(want[0]).max() <= 127 and want[1].max() <= (259 if not mix else 259 * mix), (name, cols, run)
            for many in (1, len(NOT_16_BITS), 3 * len(NOT_16_BITS)):
                spoiled, there = x.copy(), made.choice(positions * cols, min(many, positions * cols), replace=False)
                for at, bad in zip(there, NOT_16_BITS * 3):
                    x.reshape(-1)[at], spoiled.reshape(-1)[at] = 0, bad
                if many > 1:  # (and at a run's end, and the row's)
                    x[0, min(run, cols) - 1], spoiled[0, min(run, cols) - 1] = 0, NOT_16_BITS[0]
                    x[-1, -1], spoiled[-1, -1] = 0, NOT_16_BITS[-1]
                said.zero_()
                want = [part.cpu().numpy() for part in narrowed(x, said)]
                assert said.item() == 0
                said.fill_(5)
                got = [part.cpu().numpy() for part in narrowed(spoiled, said)]
                assert said.item() == 5 + int((spoiled != x).sum()), (name, cols, run, positions, many)
                assert all(np.array_equal(one, other) for one, other in zip(got, want, strict=True)), (name, cols, run, positions, many)
                assert got[1].max() <= (259 if not mix else 259 * mix)




@pytest.mark.parametrize("exported_in_runs", [False], indirect=True, ids=["scores against the token table"])  # the scores are not what is tried
@pytest.mark.parametrize("number", range(len(SUMMED)), ids=[kind.name.split(":")[0] for kind in SUMMED])
def test_the_cards_kernel_sums_positions_against_runs_as_the_reference_does(exported_in_runs, number):
    """The card's own kernel for the sums against weights kept in runs (on a card where there is one, else its
    text run on this processor): one position and several, rows whose every number is the largest its array can
    hold among rows of any numbers, values at their largest, with and without a limit; a product with a bias whose
    rows are one super-block, and one without whose rows are two; of each its first rows, which do not fill the
    last block of threads. What it gives is the reference's product, bias and shift and all."""
    from fjotur.engines.whole import card_fused

    kind = runs.KINDS[number]
    own, device = cards_kernels()
    made = np.random.default_rng(59)
    arrays, replaced = products_at_their_most(exported_in_runs, kind, made)
    reference = integer_spec.Reference(arrays)
    model = cards_core("on a card, step by step" if device == "cuda" else "step by step").open(arrays)
    model.hold(0)
    for short, (rows, cols, f_in, f_out) in replaced.items():
        whole = model.kept[0][short]
        assert ("b" in whole) == (short == "q") and whole["runs"]["kind"] == number and whole["runs"]["block.scale"].shape[1] == cols // kind.columns
        assert all(len(part) == rows for part in (whole["by"], whole["runs"]["small"], whole["runs"]["block.scale"]))
        held = its_first_rows(whole, ROWS_TRIED)
        signs = np.where(np.arange(cols) % 2, -1, 1)
        for row in (np.full(cols, 32767), np.full(cols, -32767), 32767 * signs, None, None):
            for positions in (1, 3):
                x = made.integers(-32767, 32768, (positions, cols)) if row is None else np.tile(row, (positions, 1))
                x[0, ::5] = 0  # one position unlike the others
                x[:, cols // 2:] //= 3  # and a row's later super-blocks unlike its first
                values, steps, offs = given_to_the_kernel(model, x, device)
                for limit in (None, integer_spec.TOP):
                    with torch.no_grad():
                        want = reference.product(torch.from_numpy(x), 0, short, int(arrays[f_in + ".f"][0]), f_out, limit).numpy()[:, :ROWS_TRIED]
                    got = own.runs_ended(held, values, steps, offs, card_fused.FREE if limit is None else limit).cpu().numpy()
                    assert np.array_equal(got, want), (kind.name, short, positions, limit)


def test_the_cards_kernel_adds_up_a_stretch_of_three_bit_weights_in_32_bits():
    """What the kernel holds in 32 bits of weights of three bits is a stretch of 32 numbers times its two scales and its
    step: at the most each can be. (Stretches are added up in 64 bits, whatever a row's width.)"""
    kind = runs.KINDS[4]
    number, scale, step = 4, 128, -(-integer_spec.TOP // 127)
    assert kind.columns == 256 and kind.runs == 16 and step == 259
    assert kind.columns // kind.runs * number * 127 * scale * 2 * step < 2**31
    # and in 64 bits any part of a row's sum, however its threads share it out: a file's grids keep a weight within
    # WIDE and a row no wider than EXACT_COLUMNS
    assert runs.WIDE * 127 * step * runs.EXACT_COLUMNS <= 2**53


def test_the_cards_kernel_adds_up_a_run_of_four_or_five_bit_weights_in_32_bits():
    """What the kernel holds in 32 bits of weights of four or five bits is a run's 32 numbers against their values,
    times the run's scale: at the most each can be. (Its step is multiplied in 64 bits, and runs are added up in
    64, whatever a row's width.)"""
    step = -(-integer_spec.TOP // 127)
    for kind in runs.KINDS[:2]:
        assert kind.run == 32 and kind.runs == 8 and kind.scaled and kind.offsets
        assert kind.run * kind.most * 127 * 128 < 2**31 <= kind.run * runs.KINDS[1].most * 127 * 128 * step


def test_more_numbers_than_the_cards_kernel_counts_are_refused():
    """The kernel finds which position's row a thread takes in 32 bits."""
    from fjotur.engines.whole import card_own

    assert card_own.blocks_for_rows(4, 3, 50) == -(-3 * 50 * card_own.FEW_A_ROW // card_own.BLOCK)
    assert card_own.blocks_for_rows(0, 3, 50) == card_own.blocks_for_rows(1, 3, 50) == card_own.blocks_for_rows(4, 3, 50)
    assert card_own.blocks_for_rows(2, 3, 50) == card_own.blocks_for_rows(3, 3, 50) == -(-3 * 50 * 32 // card_own.BLOCK)
    with pytest.raises(ValueError, match="more numbers than one call makes"):
        card_own.blocks_for_rows(4, 2**15, 2**15)
    assert [card_own.beside(wide) for wide in (3, 128, 129, 256, 512, 1024)] == [8, 8, 4, 4, 2, 1] and card_own.threads_to_keep(3) == 32
    with pytest.raises(ValueError, match="1024 threads"):
        card_own.beside(1025)


def test_a_model_whose_heads_are_not_whole_eights_says_that_it_looks_back_the_slower_way(exported, monkeypatch):
    """Which way what jobs remember is read is said by the model on the card, not only done."""
    from fjotur.engines.whole import card

    arrays = exported["runs of 16"]
    on_a_card = cards_core("memory where it lies")
    model = on_a_card.open(arrays)
    assert model.at[0].head % 8 == 0 and card.BY_EIGHTS not in model.goes_without
    monkeypatch.setattr(card, "by_eights", lambda head: False)
    assert "numbers wide" in on_a_card.open(arrays).goes_without[card.BY_EIGHTS][0]


def several_at_once(from_, most, of_their_own=()):
    """The card's kernels with those for several positions at once before them (``card_several``), and where their
    tensors lie: on a card where there is one, else their text compiled for this processor. ``of_their_own``: the
    kinds of run that go by the kernel of their own."""
    from fjotur.engines.whole import card_several

    if torch.cuda.is_available():
        from fjotur.engines import makers

        own, device = cards_kernels()
        several = card_several.SeveralAtOnce.here(own, torch, torch.device(device), makers.for_device("cuda", torch, untried=True), from_, most, of_their_own)
        assert isinstance(several, card_several.SeveralAtOnce), "the card's compiler turned the kernels away"
        return several, device
    import kernels_on_a_processor

    return kernels_on_a_processor.several_here(torch, from_, most, of_their_own=tuple(of_their_own)), "cpu"


@pytest.mark.parametrize("exported_in_runs", [False], indirect=True, ids=["scores against the token table"])
@pytest.mark.parametrize("number", range(len(SUMMED)), ids=[kind.name.split(":")[0] for kind in SUMMED])
def test_the_cards_kernel_for_several_positions_at_once_gives_what_a_position_at_a_time_gives(exported_in_runs, number):
    """The card's kernel that reads a row's weights once for a few positions (on a card where there is one, else
    its text run on this processor), for every count of positions it takes at once: passes of one position fewer
    than that, of just that many, of one more, and of twice that and three (so a last few that are not full, and
    more than one full), each position unlike the others; rows at their most, a product with a bias and one
    without, with and without a limit; a kind that has a kernel of its own by the kernel for every kind and by
    its own, and by its own as AMD's compiler takes the text where it runs on this processor. What it gives is the
    reference's product, and the numbers the kernel for a position at a time gives."""
    import kernels_on_a_processor
    from fjotur.engines.whole import card_fused, card_several

    kind = runs.KINDS[number]
    made = np.random.default_rng(73)
    arrays, replaced = products_at_their_most(exported_in_runs, kind, made)
    reference = integer_spec.Reference(arrays)
    own, device = cards_kernels()
    model = cards_core("on a card, step by step" if device == "cuda" else "step by step").open(arrays)
    model.hold(0)
    has_its_own = number in card_several.OF_THEIR_OWN
    assert has_its_own == (number in (2, 3))
    for most, theirs in [(most, theirs) for most in card_several.SIZES for theirs in (((), (number,)) if has_its_own else ((),))]:
        several, _ = several_at_once(2, most, theirs)
        assert tuple(several.of_their_own) == theirs
        as_amd = kernels_on_a_processor.several_here(torch, 2, most, of_their_own=theirs, as_amd=True) if theirs and device == "cpu" else None
        for short, (rows, cols, f_in, f_out) in replaced.items():
            held = its_first_rows(model.kept[0][short], ROWS_TRIED)
            for positions in sorted({max(2, most - 1), most, most + 1, 2 * most + 3}):
                x = made.integers(-32767, 32768, (positions, cols))
                x[0], x[-1, ::3] = 32767 * np.where(np.arange(cols) % 2, -1, 1), 0  # the first at its most, the last unlike any
                x[1, cols // 2:] //= 5  # and a position whose later super-blocks are unlike its first
                values, steps, offs = given_to_the_kernel(model, x, device)
                for limit in (None, integer_spec.TOP):
                    with torch.no_grad():
                        want = reference.product(torch.from_numpy(x), 0, short, int(arrays[f_in + ".f"][0]), f_out, limit).numpy()[:, :ROWS_TRIED]
                    top = card_fused.FREE if limit is None else limit
                    got = several.runs_ended(held, values, steps, offs, top)
                    assert got.shape == (positions, ROWS_TRIED) and np.array_equal(got.cpu().numpy(), want), (kind.name, most, short, positions, limit)
                    assert torch.equal(got, own.runs_ended(held, values, steps, offs, top)), (kind.name, most, short, positions, limit)
                    assert as_amd is None or torch.equal(as_amd.runs_ended(held, values, steps, offs, top), got), ("as AMD's compiler takes it", kind.name, most, short, positions, limit)


@pytest.mark.parametrize("exported_in_runs", [False], indirect=True, ids=["scores against the token table"])
def test_the_cards_kernel_for_several_positions_takes_only_the_passes_it_is_for(exported_in_runs):
    """Fewer positions than it is told to begin at, and positions each against a matrix of its own (a layer's
    experts), go to the kernel for a position at a time, as does everything else the card's kernels give; a pass
    of as many positions as it begins at is its own. Sizes it has no kernel for are turned away."""
    from fjotur.engines.whole import card_fused, card_several

    made = np.random.default_rng(79)
    arrays, replaced = products_at_their_most(exported_in_runs, runs.KINDS[0], made)
    own, device = cards_kernels()
    model = cards_core("on a card, step by step" if device == "cuda" else "step by step").open(arrays)
    model.hold(0)
    several, _ = several_at_once(3, 4)
    asked, started = [], several.started

    class Told:
        def __getattr__(self, name):
            return getattr(own, name)

        def runs_ended(self, held, values, steps, offs, limit, which=None):
            asked.append((values.shape[0], which is not None))
            return own.runs_ended(held, values, steps, offs, limit, which)

    told = card_several.SeveralAtOnce(Told(), started, torch, device, 3, 4)
    (rows, cols, _, _), = [replaced["down"]]
    held = its_first_rows(model.kept[0]["down"], ROWS_TRIED)
    for positions in (1, 2, 3, 6):
        given = given_to_the_kernel(model, made.integers(-32767, 32768, (positions, cols)), device)
        assert torch.equal(told.runs_ended(held, *given, card_fused.FREE), own.runs_ended(held, *given, card_fused.FREE)), positions
    assert asked == [(1, False), (2, False)]
    assert told.narrowed == own.narrowed and told.at == own.at  # (what it has not is the kernels' own)
    assert [card_several.size_for(positions, 8) for positions in (2, 3, 4, 7, 8, 9, 4096)] == [2, 2, 4, 4, 8, 8, 8]
    assert [card_several.size_for(4096, most) for most in card_several.SIZES] == list(card_several.SIZES)
    # Not told how many at once: as many as were found fastest for the kind of run (whole bytes fewer than the others).
    sizes, by_kind = [], card_several.SeveralAtOnce(own, lambda size, tensors, numbers, blocks: (sizes.append((numbers[0], size)), started(size, tensors, numbers, blocks)), torch, device)
    for kind in (0, 3):
        arrays_of, replaced_of = products_at_their_most(exported_in_runs, runs.KINDS[kind], made)
        other = cards_core("on a card, step by step" if device == "cuda" else "step by step").open(arrays_of)
        other.hold(0)
        held_of = its_first_rows(other.kept[0]["down"], ROWS_TRIED)
        given = given_to_the_kernel(other, made.integers(-32767, 32768, (37, replaced_of["down"][1])), device)
        assert torch.equal(by_kind.runs_ended(held_of, *given, card_fused.FREE), own.runs_ended(held_of, *given, card_fused.FREE)), kind
    assert sizes == [(0, 16), (3, card_several.AT_ONCE[3])] and card_several.AT_ONCE[3] == 8
    its_own = card_several.SeveralAtOnce(own, started, torch, device, at_once={3: 4})
    assert its_own.at_once == {**card_several.AT_ONCE, 3: 4}
    with pytest.raises(ValueError, match="at once"):
        card_several.SeveralAtOnce(own, started, torch, device, at_once={3: 5})
    assert card_several.blocks_for(9, 20, 4) == (3 * 20 * 32 + 255) // 256
    for from_, most in ((1, 8), (2, 3), (2, 32)):
        with pytest.raises(ValueError, match="at once"):
            card_several.SeveralAtOnce(own, started, torch, device, from_, most)


def test_whole_bytes_by_their_own_kernel_give_what_a_position_at_a_time_gives():
    """The kernel whole bytes have of their own for several positions (``card_several.BYTES``; on a card where there
    is one, else its text run on this processor), where a thread takes a whole run: rows of one run, of a few (so
    fewer threads to a row than 32, and several rows to a group of threads, the last group not full), of runs that
    are not a power of two, and of more runs than threads; weights, values, steps and scales at their most; with a
    bias and without; every count of positions at once, the last few full and not. The numbers are those the
    kernel for a position at a time gives; and, where the text runs on this processor, the same when it is taken as
    AMD's compiler takes it (no product of four pairs of bytes in one word, a mask of 64 bits)."""
    import kernels_on_a_processor
    from fjotur.engines.whole import card_fused, card_several

    made = np.random.default_rng(83)
    own, device = cards_kernels()
    assert [card_several.lanes_for(runs_) for runs_ in (1, 2, 3, 7, 8, 31, 32, 33, 4096)] == [1, 2, 2, 4, 8, 16, 32, 32, 32]
    under = card_several.STEP_UNDER
    assert 32 * 128 * 128 * (under[3] - 1) < 1 << 31 <= 32 * 128 * 128 * under[3]  # (and 259, a step's most today, is well under)
    assert 2 * 4 * 32 * 127 * 128 * (under[2] - 1) < 1 << 31 <= 2 * 4 * 32 * 127 * 128 * under[2]
    assert card_several.blocks_for(9, 20, 4, 8) == (3 * 20 * 8 + 255) // 256
    tried = 0
    for most in card_several.SIZES:
        several, _ = several_at_once(2, most, (3,))
        assert tuple(several.of_their_own) == (3,)
        for rows, runs_ in ((1, 1), (7, 1), (40, 2), (9, 3), (33, 5), (5, 8), (3, 20), (2, 33), (11, 64)):
            small = made.integers(-128, 128, (rows, runs_ * 32), dtype=np.int8)
            small[0], scales = 127 * np.where(np.arange(runs_ * 32) % 2, -1, 1), made.integers(-(1 << 15), 1 << 15, (rows, runs_), dtype=np.int32)
            scales[0] = (1 << 15) - 1
            small[-1], scales[-1] = -128, np.where(np.arange(runs_) % 2, -1, 1) * ((1 << 15) - 1)  # the last row: every weight the least there is, runs of either sign
            for biased in (False, True):
                held = {"runs": {"kind": 3, "small": torch.from_numpy(small).to(device), "block.scale": torch.from_numpy(scales).to(device)},
                        "by": torch.from_numpy(made.integers(8, 24, rows)).to(device)}
                if biased:
                    held["b"] = torch.from_numpy(made.integers(-(1 << 30), 1 << 30, rows)).to(device)
                for positions in sorted({max(2, most - 1), most, most + 1, 2 * most + 3}):
                    values = made.integers(-127, 128, (positions, runs_ * 32), dtype=np.int8)
                    values[0], steps = 127 * np.where(np.arange(runs_ * 32) % 2, -1, 1), made.integers(1, 260, (positions, runs_))
                    steps[0] = 259
                    values[-1], steps[-1] = -127, under[3] - 1  # the last position: against the last row the largest product 32 bits are to hold
                    given = [torch.from_numpy(values).to(device), torch.from_numpy(steps).to(device), torch.zeros((positions, runs_), dtype=torch.int64, device=device)]
                    for limit in (card_fused.FREE, integer_spec.TOP):
                        got = several.runs_ended(held, *given, limit)
                        assert torch.equal(got, own.runs_ended(held, *given, limit)), (most, rows, runs_, biased, positions, limit)
                        tried += 1
                        if device == "cpu":
                            as_amd = kernels_on_a_processor.several_here(torch, 2, most, of_their_own=(3,), as_amd=True)
                            assert torch.equal(as_amd.runs_ended(held, *given, limit), got), ("as AMD's compiler takes it", most, rows, runs_, biased, positions, limit)
    assert tried == (4 * len(card_several.SIZES) - 1) * 9 * 2 * 2  # (two at once: a position fewer is two again)


MAKERS_WITH_MATRICES = ("amd", "nvidia")  # the makers a kernel for a matrix instruction is written for; each has something standing in for its instruction on a processor


def _matrices_of(of: str, kind: int = 3):
    from fjotur.engines import makers

    return {"amd": makers.Amd, "nvidia": makers.Nvidia}[of].by_matrices[kind]


def _by_matrices(spec, of: str, kind: int = 3):
    """``own``, the several-positions kernels with the matrix kernel of the maker ``of`` for runs of ``kind`` before
    them as ``spec`` says, and the device: on that maker's card by its runtime, else its text on this processor with
    what stands in for the instruction."""
    import kernels_on_a_processor
    from fjotur.engines import makers
    from fjotur.engines.whole import card_several

    own, device = cards_kernels()
    if device == "cpu":
        return own, kernels_on_a_processor.several_here(torch, 2, None, of_their_own=(kind,), as_amd=of == "amd", by_matrices=((kind, spec),)), device
    maker = makers.for_device("cuda", torch, untried=True)
    if maker.name != of:
        pytest.skip(f"the card here is {maker.name}'s: its own kernel is the one tried on it")
    maker.by_matrices = {kind: spec}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # (turned away, or other sums than a position at a time: said as a warning)
        return own, card_several.SeveralAtOnce.here(own, torch, torch.device(device), maker, by_matrices=True), device


def _bytes_product(made, rows, runs_, positions, biased, device, under):
    small = made.integers(-128, 128, (rows, runs_ * 32), dtype=np.int8)
    small[0], scales = 127 * np.where(np.arange(runs_ * 32) % 2, -1, 1), made.integers(-(1 << 15), 1 << 15, (rows, runs_), dtype=np.int32)
    scales[0] = (1 << 15) - 1
    small[-1], scales[-1] = -128, np.where(np.arange(runs_) % 2, -1, 1) * ((1 << 15) - 1)  # the last row: every weight the least there is, runs of either sign
    held = {"runs": {"kind": 3, "small": torch.from_numpy(small).to(device), "block.scale": torch.from_numpy(scales).to(device)},
            "by": torch.from_numpy(made.integers(8, 24, rows)).to(device)}
    if biased:
        held["b"] = torch.from_numpy(made.integers(-(1 << 30), 1 << 30, rows)).to(device)
    values = made.integers(-127, 128, (positions, runs_ * 32), dtype=np.int8)
    values[0], steps = 127 * np.where(np.arange(runs_ * 32) % 2, -1, 1), made.integers(1, 260, (positions, runs_))
    steps[0] = 259
    values[-1], steps[-1] = -127, under - 1  # the last position: against the last row the largest product 32 bits are to hold
    return held, [torch.from_numpy(values).to(device), torch.from_numpy(steps).to(device), torch.zeros((positions, runs_), dtype=torch.int64, device=device)]


@pytest.mark.parametrize("of", MAKERS_WITH_MATRICES)
def test_whole_bytes_by_a_cards_matrix_instruction_give_what_a_position_at_a_time_gives(of):
    """Sums of whole bytes by a maker's kernel for its cards' matrix instruction (AMD's: 16 rows against 16
    positions to a group of threads; NVIDIA's: 16 against 8), from products of one row and two positions up: rows and positions that are
    whole groups, one more, one fewer, and fewer than a group of either; runs of one and several; weights, scales,
    values and steps at their edges; with a bias and without, with a limit and without. The numbers are those of the
    kernel for a position at a time, each in its place, and nothing is written past them. It is the way those
    products went; smaller than the maker says it goes from, a product goes as before."""
    from fjotur.engines import makers
    from fjotur.engines.whole import card_fused, card_several

    made = np.random.default_rng(1224)
    spec = _matrices_of(of)
    assert (spec.rows, spec.positions) == {"amd": (16, 16), "nvidia": (16, 8)}[of] and spec.from_rows >= 16 and spec.from_positions >= 16
    assert makers.Maker.by_matrices == {} and makers.Intel.by_matrices == {} and not any(m.kinds_by_matrices for m in (makers.Maker, makers.Nvidia, makers.Amd, makers.Intel))
    own, several, device = _by_matrices(spec._replace(from_rows=1, from_positions=2), of)
    assert sorted(several.by_matrices) == [3] and several.differing_by_matrices() is None
    assert card_several.matrix_blocks(17, 33, 16, 16) == 1 and card_several.matrix_blocks(512, 2048, 16, 16) == 128 * 32 * 32 // 256
    tried = 0
    for rows, runs_ in ((1, 1), (15, 1), (16, 2), (17, 3), (33, 2), (48, 1), (64, 5), (9, 33)):
        for positions in (2, 7, 8, 9, 15, 16, 17, 33, 48):
            for biased in (False, True):
                held, given = _bytes_product(made, rows, runs_, positions, biased, device, card_several.STEP_UNDER[3])
                for limit in (card_fused.FREE, integer_spec.TOP):
                    assert torch.equal(several.runs_ended(held, *given, limit), own.runs_ended(held, *given, limit)), (rows, runs_, positions, biased, limit)
                    tried += 1
    assert tried == 8 * 9 * 2 * 2 and several.went == {"by matrices": tried}
    # from the rows and positions the maker says, and whole bytes only
    _, as_said, _ = _by_matrices(spec._replace(from_rows=32, from_positions=16), of)
    for rows, positions, way in ((31, 16, "several at once"), (32, 15, "several at once"), (32, 16, "by matrices")):
        held, given = _bytes_product(made, rows, 2, positions, True, device, card_several.STEP_UNDER[3])
        before = dict(as_said.went)
        assert torch.equal(as_said.runs_ended(held, *given, card_fused.FREE), own.runs_ended(held, *given, card_fused.FREE))
        assert {k: v - before.get(k, 0) for k, v in as_said.went.items() if v != before.get(k, 0)} == {way: 1}, (rows, positions)


READ_AT_THE_END = r"""
import ctypes, mmap, sys
import numpy as np, torch
import kernels_on_a_processor
from fjotur.engines import makers

PAGE = mmap.PAGESIZE
libc = ctypes.CDLL(None, use_errno=True)
libc.mprotect.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
kept = []  # (the pages live as long as the tensors made of them)


def at_the_end(array):
    # The array's bytes ending where a page that cannot be read begins.
    size = array.nbytes
    pages = -(-size // PAGE) + 1
    held = mmap.mmap(-1, pages * PAGE)
    first = ctypes.addressof(ctypes.c_char.from_buffer(held))
    if libc.mprotect(first + (pages - 1) * PAGE, PAGE, 0):
        raise OSError(ctypes.get_errno(), "the page after the array could not be closed to reading")
    there = np.frombuffer(held, dtype=array.dtype, count=array.size, offset=(pages - 1) * PAGE - size).reshape(array.shape)
    there[...] = array
    kept.append(held)
    return torch.from_numpy(there)


made = np.random.default_rng(7)
of = sys.argv[1]
specs = {kind: spec._replace(from_rows=1, from_positions=2) for kind, spec in {"amd": makers.Amd, "nvidia": makers.Nvidia}[of].by_matrices.items()}
several = kernels_on_a_processor.several_here(torch, 2, None, of_their_own=(2, 3), as_amd=of == "amd", by_matrices=tuple(sorted(specs.items())))
for rows, runs, positions in ((17, 2, 17), (1, 1, 2), (33, 3, 47), (9, 1, 9), (24, 2, 7)):
    for kind in (3, 2):  # whole bytes in runs of 32 columns; six-bit weights in super-blocks of 256
        if kind == 3:
            packed = {"small": at_the_end(made.integers(-128, 128, (rows, runs * 32), dtype=np.int8))}
        else:
            packed = {"small": at_the_end(made.integers(0, 256, (rows, runs * 192), dtype=np.uint8)), "run.scale": at_the_end(made.integers(-128, 128, (rows, runs * 16), dtype=np.int8))}
        columns, steps = (32, 1) if kind == 3 else (256, 8)
        held = {"runs": {"kind": kind, **packed, "block.scale": at_the_end(made.integers(-(1 << 15), 1 << 15, (rows, runs), dtype=np.int32))},
                "by": at_the_end(made.integers(8, 24, rows)), "b": at_the_end(made.integers(-(1 << 30), 1 << 30, rows))}
        given = [at_the_end(made.integers(-127, 128, (positions, runs * columns), dtype=np.int8)), at_the_end(made.integers(1, 260, (positions, runs * steps))),
                 torch.zeros((positions, runs * steps), dtype=torch.int64)]
        before = several.went["by matrices"]
        assert torch.equal(several.runs_ended(held, *given, 2**62), several.own.runs_ended(held, *given, 2**62)), (kind, rows, runs, positions)
        assert several.went["by matrices"] == before + 1
print("read within")
"""


@pytest.mark.skipif(sys.platform == "win32", reason="a page is closed to reading by the system's own call, which Windows names otherwise")
def _sums_reckoned(small, scales, values, steps, bias, limit):
    """What sums of whole bytes are, shifted by nothing, reckoned here with 64-bit whole numbers and no kernel: for a
    position and a row, each run's sum of 32 products of bytes, times the position's step for the run, times the
    row's scale for it; the runs added, the bias joined, cut off at the limit either way. (Nothing here passes 32
    bits where the kernels keep 32, or 64 at all: the numbers the callers give are chosen so.)"""
    rows, positions, runs_ = small.shape[0], values.shape[0], scales.shape[1]
    w, v = small.astype(np.int64).reshape(rows, runs_, 32), values.astype(np.int64).reshape(positions, runs_, 32)
    dots = np.einsum("irk,jrk->jir", w, v)
    assert np.abs(dots * steps[:, None, :]).max() < 1 << 31
    return np.clip((dots * steps[:, None, :] * scales[None].astype(np.int64)).sum(axis=2) + bias[None], -limit, limit)


@pytest.mark.parametrize("of", MAKERS_WITH_MATRICES)
def test_the_matrix_kernels_sums_are_those_reckoned_without_any_kernel(of):
    """The matrix kernel held to arithmetic and not to another kernel (which could share a mistake with it): first
    with one weight in each row and one value in each position, at every byte of two runs in turn, so that a byte of
    a row meets the wrong byte of a position, or the wrong row or position gets the sum, nowhere unseen (every sum
    but those where the two bytes are the same one is nothing); then with every byte filled, at sizes that are
    partial groups of either maker's, with and without a bias and a limit."""
    spec = _matrices_of(of)
    own, several, device = _by_matrices(spec._replace(from_rows=1, from_positions=2), of)
    made = np.random.default_rng(1225)

    def by_the_kernel(small, scales, values, steps, bias, limit):
        held = {"runs": {"kind": 3, "small": torch.from_numpy(small).to(device), "block.scale": torch.from_numpy(scales).to(device)},
                "by": torch.zeros(small.shape[0], dtype=torch.int64, device=device)}
        if bias is not None:
            held["b"] = torch.from_numpy(bias).to(device)
        given = [torch.from_numpy(values).to(device), torch.from_numpy(steps).to(device), torch.zeros(steps.shape, dtype=torch.int64, device=device)]
        return several.runs_ended(held, *given, limit).cpu().numpy()

    rows, positions, runs_, met = 37, 23, 2, 0
    for first in range(64):  # a row's one weight at byte (row + first) % 64, a position's one value at byte (2 * position + first) % 64
        small, values = np.zeros((rows, 64), dtype=np.int8), np.zeros((positions, 64), dtype=np.int8)
        small[np.arange(rows), (np.arange(rows) + first) % 64] = -128
        values[np.arange(positions), (2 * np.arange(positions) + first) % 64] = -127
        scales, steps = made.integers(-(1 << 15), 1 << 15, (rows, runs_), dtype=np.int32), made.integers(1, 260, (positions, runs_))
        scales[scales == 0] = 1
        reckoned = _sums_reckoned(small, scales, values, steps, np.zeros(rows, dtype=np.int64), 2**62)
        meet = np.zeros((positions, rows), dtype=bool)
        meet[np.arange(positions)[2 * np.arange(positions) < rows], (2 * np.arange(positions))[2 * np.arange(positions) < rows]] = True  # (the same byte: row = 2 * position)
        assert ((reckoned != 0) == meet).all() and (np.abs(reckoned[meet]) >= 16256).all()
        assert (by_the_kernel(small, scales, values, steps, None, 2**62) == reckoned).all(), first
        met += int(meet.sum())
    assert met == 64 * 19
    for rows, runs_, positions in ((37, 3, 39), (45, 2, 9), (1, 1, 2), (17, 2, 17), (9, 5, 7), (64, 1, 33)):
        small, values = made.integers(-128, 128, (rows, runs_ * 32), dtype=np.int8), made.integers(-127, 128, (positions, runs_ * 32), dtype=np.int8)
        small[-1], values[-1] = -128, -127  # (the largest sum of a run, against the largest step and scale below)
        scales, steps = made.integers(-(1 << 15), 1 << 15, (rows, runs_), dtype=np.int32), made.integers(1, 260, (positions, runs_))
        scales[-1], steps[-1] = (1 << 15) - 1, 4095
        bias = made.integers(-(1 << 30), 1 << 30, rows)
        for limit in (2**62, 2**31 - 1):
            assert (by_the_kernel(small, scales, values, steps, None, limit) == _sums_reckoned(small, scales, values, steps, np.zeros(rows, dtype=np.int64), limit)).all(), (rows, runs_, positions, limit)
            assert (by_the_kernel(small, scales, values, steps, bias, limit) == _sums_reckoned(small, scales, values, steps, bias, limit)).all(), (rows, runs_, positions, limit, "bias")
    assert set(several.went) == {"by matrices"}


@pytest.mark.parametrize("of", MAKERS_WITH_MATRICES)
def test_a_matrix_kernel_is_made_only_where_asked_and_used_only_where_it_gives_the_sums(of):
    """``SeveralAtOnce.here`` with a maker that has a kernel for a matrix instruction: it is not compiled unless the
    maker or the caller asks; made, it is held to the kernel for a position at a time and kept where its sums are
    those; where they are not, or the compiler turns it away, a word says so and the sums go as they went. And a
    product in which each position has rows of its own never goes by it."""
    from fjotur.engines.whole import card_own, card_several

    if cards_kernels()[1] != "cpu":
        pytest.skip("this is the making of a kernel with a compiler standing in: the card's own is tried by the tests beside this")
    spec = _matrices_of(of)
    right, turned = {"amd": ("const int* x = values + at * words + 2 * h;", "const int* x = values + at * words + 2 * (1 - h);"),
                     "nvidia": ("const int* x = values + at * words + t;", "const int* x = values + at * words + (3 - t);")}[of]
    own, as_written, _ = _by_matrices(spec, of)
    _, otherwise, _ = _by_matrices(spec._replace(text=spec.text.replace(right, turned)), of)

    class Compiles:
        positions_at_once, kinds_of_their_own, by_matrices, kinds_by_matrices = {}, frozenset(), {3: spec}, frozenset()
        each_by_matrices, kinds_each_by_matrices = {}, frozenset()

        def __init__(self, made):
            self.made, self.asked = made, []

        def compile_kernel(self, text, name):
            self.asked.append(name)
            if name != card_several.BY_MATRICES[3][0]:
                return lambda **given: None
            assert text == card_own.BEGINNING + spec.text
            if self.made is None:
                raise RuntimeError("no such instruction here")
            return lambda grid, block, args: self.made(args[:8], args[8:], grid[0])  # (eight tensors, then the numbers)

    not_asked = Compiles(as_written.by_matrices[3][0])
    assert card_several.SeveralAtOnce.here(own, torch, "cpu", not_asked).by_matrices == {} and card_several.BY_MATRICES[3][0] not in not_asked.asked
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        asked = card_several.SeveralAtOnce.here(own, torch, "cpu", Compiles(as_written.by_matrices[3][0]), by_matrices=True)
        says_so = Compiles(as_written.by_matrices[3][0])
        says_so.kinds_by_matrices = frozenset({3})
        assert sorted(card_several.SeveralAtOnce.here(own, torch, "cpu", says_so).by_matrices) == [3]
        assert card_several.SeveralAtOnce.here(own, torch, "cpu", says_so, by_matrices=False).by_matrices == {}
        another_kind = Compiles(as_written.by_matrices[3][0])  # (asked for a kind the maker has no such kernel for: nothing is made)
        assert card_several.SeveralAtOnce.here(own, torch, "cpu", another_kind, by_matrices=(2,)).by_matrices == {} and card_several.BY_MATRICES[2][0] not in another_kind.asked
    assert sorted(asked.by_matrices) == [3] and asked.by_matrices[3][1] is spec and asked.differing_by_matrices() is None
    with pytest.warns(UserWarning, match=r"matrix instruction is not used here \(ValueError: of \d+ sums of the products it is held to, \d+ are not those"):
        other_sums = card_several.SeveralAtOnce.here(own, torch, "cpu", Compiles(otherwise.by_matrices[3][0]), by_matrices=True)
    with pytest.warns(UserWarning, match=r"matrix instruction is not used here \(RuntimeError: no such instruction here\)"):
        turned_away = card_several.SeveralAtOnce.here(own, torch, "cpu", Compiles(None), by_matrices=True)
    assert other_sums.by_matrices == {} and turned_away.by_matrices == {}
    assert isinstance(other_sums, card_several.SeveralAtOnce) and other_sums.own is own  # (the other kernels for several positions stay)

    class Told:
        def runs_ended(self, held, values, steps, offs, limit, which=None):
            return "a position at a time", which

    def never(*given):
        raise AssertionError("each position has rows of its own: not a product for the matrix kernel, nor for several positions at once")

    told = card_several.SeveralAtOnce(Told(), never, torch, "cpu", 2, None, by_matrices={3: (never, spec._replace(from_rows=1, from_positions=2))})
    with pytest.raises(ValueError, match="kinds of run a kernel for a matrix instruction can be for"):
        card_several.SeveralAtOnce(Told(), never, torch, "cpu", 2, None, by_matrices={0: (never, spec)})
    which = torch.zeros(64, dtype=torch.int64)
    bytes_held = {"runs": {"kind": 3, "small": torch.zeros((512, 32), dtype=torch.int8)}}
    assert told.runs_ended(bytes_held, torch.zeros((64, 32), dtype=torch.int8), None, None, 1, which) == ("a position at a time", which) and not told.went


@pytest.mark.parametrize("of", MAKERS_WITH_MATRICES)
def test_the_matrix_kernel_reads_nothing_past_the_arrays_it_is_given(of):
    """A group of 16 rows against 16 positions (or 8) has rows and positions past a product's last when those are not
    whole groups: it is to read the last again, not what lies after the arrays. Here each array the kernel reads
    ends where a page that cannot be read begins, so a read past it stops the process (run by itself for that)."""
    import subprocess

    if cards_kernels()[1] != "cpu":
        pytest.skip("a card's memory has no page to close: this is the kernel's text on a processor")
    ran = subprocess.run([sys.executable, "-c", READ_AT_THE_END, of], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert ran.returncode == 0 and "read within" in ran.stdout, (ran.returncode, ran.stderr[-600:])


@pytest.mark.parametrize("of", MAKERS_WITH_MATRICES)
def test_a_matrix_kernel_that_takes_the_bytes_in_another_order_is_told_as_it_is_made(of):
    """A card may lay the two matrices out among a group's threads otherwise than the one the kernel was written
    on (no page says how): the kernel then gives other sums. Held to the kernel for a position at a time for one
    product, it is told: here the text reads each position's values from other columns of a run than the row's weights."""
    if cards_kernels()[1] != "cpu":
        pytest.skip("on a card the instruction is the card's own: what stands in for it here is what is turned round")
    spec = _matrices_of(of)
    right, turned = {"amd": ("const int* x = values + at * words + 2 * h;", "const int* x = values + at * words + 2 * (1 - h);"),
                     "nvidia": ("const int* x = values + at * words + t;", "const int* x = values + at * words + (3 - t);")}[of]
    wrong = spec.text.replace(right, turned)
    assert wrong != spec.text
    _, several, _ = _by_matrices(spec._replace(text=wrong, from_rows=1, from_positions=2), of)
    differing = several.differing_by_matrices()
    assert differing is not None and differing[0] > differing[1] // 2, differing


def _sixes_product(made, rows, blocks, positions, biased, device):
    """A product against six-bit weights with its edges in it: the small numbers themselves, the scales, values and
    steps (for reckoning), what is kept of it as a card keeps it, and what a kernel is given."""
    from fjotur.engines.whole import card_several

    q = made.integers(-32, 32, (rows * blocks, 16, 16), dtype=np.int8)
    q[0], q[-1] = -32, 31  # (either end of what six bits hold, in every place of a word)
    scale, block_scale = made.integers(-128, 128, (rows, blocks * 16), dtype=np.int8), made.integers(-(1 << 18), 1 << 18, (rows, blocks), dtype=np.int32)
    scale[0], block_scale[0] = np.where(np.arange(blocks * 16) % 2, 127, -128), (1 << 18) - 1  # (a super-block's scale past 16 bits, as a file's may be)
    scale[-1], block_scale[-1] = -128, -(1 << 18)
    values, steps = made.integers(-127, 128, (positions, blocks * 256), dtype=np.int8), made.integers(1, 260, (positions, blocks * 8))
    values[0], steps[0] = 127, card_several.STEP_UNDER[2] - 1  # (the largest step the kernel for a position at a time holds in 32 bits)
    values[-1], steps[-1] = -127, card_several.STEP_UNDER[2] - 1
    held = {"runs": {"kind": 2, "small": torch.from_numpy(runs.six_bits_packed(q).reshape(rows, blocks * 192)).to(device), "run.scale": torch.from_numpy(scale).to(device),
                     "block.scale": torch.from_numpy(block_scale).to(device)},
            "by": torch.from_numpy(made.integers(8, 24, rows)).to(device)}
    if biased:
        held["b"] = torch.from_numpy(made.integers(-(1 << 30), 1 << 30, rows)).to(device)
    return (q, scale, block_scale, values, steps), held, [torch.from_numpy(values).to(device), torch.from_numpy(steps).to(device), torch.zeros((positions, blocks * 8), dtype=torch.int64, device=device)]


def _sixes_reckoned(q, scale, block_scale, values, steps, bias, limit):
    """What sums against six-bit weights are, shifted by nothing, reckoned here in 64 bits from the small numbers
    themselves and no kernel: a weight times its stretch's scale and its super-block's, a value times its run's
    step (a run is two stretches), every column's product added; the bias joined, cut off at the limit either way."""
    rows, blocks = block_scale.shape
    w = q.reshape(rows, blocks, 16, 16).astype(np.int64) * scale.reshape(rows, blocks, 16, 1).astype(np.int64) * block_scale.reshape(rows, blocks, 1, 1).astype(np.int64)
    v = values.reshape(-1, blocks, 16, 16).astype(np.int64) * np.repeat(steps.reshape(-1, blocks, 8), 2, axis=2)[..., None]
    return np.clip(np.einsum("rbsc,pbsc->pr", w, v) + bias[None], -limit, limit)


@pytest.mark.parametrize("of", MAKERS_WITH_MATRICES)
def test_six_bit_weights_by_a_cards_matrix_instruction_give_what_a_position_at_a_time_gives(of):
    """Sums against six-bit weights by a maker's kernel for its cards' matrix instruction (one instruction to a
    stretch of 16 columns, where the scale changes), from products of one row and two positions up: rows and positions
    that are whole groups, one more, one fewer, and fewer than a group of either; one super-block and several;
    weights, scales, values and steps at their edges; with a bias and without, with a limit and without. The numbers
    are those of the kernel for a position at a time, each in its place, and nothing is written past them. Smaller
    than the maker says it goes from, a product goes as before; and whole bytes, for which no such kernel was made
    here, go as before too."""
    from fjotur.engines.whole import card_fused, card_several

    made = np.random.default_rng(1225)
    spec = _matrices_of(of, 2)
    assert (spec.rows, spec.positions) == {"amd": (16, 16), "nvidia": (16, 32)}[of] and spec.from_rows >= 16 and spec.from_positions >= 16
    own, several, device = _by_matrices(spec._replace(from_rows=1, from_positions=2), of, 2)
    assert sorted(several.by_matrices) == [2] and several.differing_by_matrices() is None and several.differing_by_matrices(2) is None
    tried = 0
    for rows, blocks in ((1, 1), (15, 1), (16, 2), (17, 3), (33, 1), (48, 2)):
        for positions in (2, 7, 8, 9, 16, 17, 31, 32, 33, 65):  # (a group of NVIDIA's threads takes 32 positions, in four groups of the instruction's 8)
            for biased in (False, True):
                _, held, given = _sixes_product(made, rows, blocks, positions, biased, device)
                for limit in (card_fused.FREE, integer_spec.TOP):
                    assert torch.equal(several.runs_ended(held, *given, limit), own.runs_ended(held, *given, limit)), (rows, blocks, positions, biased, limit)
                    tried += 1
    assert tried == 6 * 10 * 2 * 2 and several.went == {"by matrices": tried}
    _, as_said, _ = _by_matrices(spec._replace(from_rows=32, from_positions=16), of, 2)
    for rows, positions, way in ((31, 16, "several at once"), (32, 15, "several at once"), (32, 16, "by matrices")):
        _, held, given = _sixes_product(made, rows, 2, positions, True, device)
        before = dict(as_said.went)
        assert torch.equal(as_said.runs_ended(held, *given, card_fused.FREE), own.runs_ended(held, *given, card_fused.FREE))
        assert {k: v - before.get(k, 0) for k, v in as_said.went.items() if v != before.get(k, 0)} == {way: 1}, (rows, positions)
    held, given = _bytes_product(made, 32, 2, 16, True, device, card_several.STEP_UNDER[3])
    before = dict(as_said.went)
    assert torch.equal(as_said.runs_ended(held, *given, card_fused.FREE), own.runs_ended(held, *given, card_fused.FREE))
    assert {k: v - before.get(k, 0) for k, v in as_said.went.items() if v != before.get(k, 0)} == {"several at once": 1}


@pytest.mark.parametrize("of", MAKERS_WITH_MATRICES)
def test_the_six_bit_matrix_kernels_sums_are_those_reckoned_without_any_kernel(of):
    """The matrix kernel for six-bit weights held to arithmetic and not to another kernel: first with one weight in
    each row and one value in each position, at every column of a super-block in turn, so that a column of a row
    meets the wrong column of a position, or the wrong row, position, stretch's scale or run's step gets the
    product, nowhere unseen (every sum but those where the two columns are the same one is nothing); then every
    six-bit number there is, a row of each in every place, against values at their edges; then every column
    filled, at sizes that are partial groups of either maker's, with and without a bias and a limit."""
    spec = _matrices_of(of, 2)
    own, several, device = _by_matrices(spec._replace(from_rows=1, from_positions=2), of, 2)
    made = np.random.default_rng(1226)

    def by_the_kernel(q, scale, block_scale, values, steps, bias, limit):
        rows, blocks = block_scale.shape
        held = {"runs": {"kind": 2, "small": torch.from_numpy(runs.six_bits_packed(q).reshape(rows, blocks * 192)).to(device), "run.scale": torch.from_numpy(scale).to(device),
                         "block.scale": torch.from_numpy(block_scale).to(device)},
                "by": torch.zeros(rows, dtype=torch.int64, device=device)}
        if bias is not None:
            held["b"] = torch.from_numpy(bias).to(device)
        given = [torch.from_numpy(values).to(device), torch.from_numpy(steps).to(device), torch.zeros(steps.shape, dtype=torch.int64, device=device)]
        return several.runs_ended(held, *given, limit).cpu().numpy()

    def any_scales(rows, blocks, positions):
        scale, block_scale = made.integers(-128, 128, (rows, blocks * 16), dtype=np.int8), made.integers(-(1 << 18), 1 << 18, (rows, blocks), dtype=np.int32)
        scale[scale == 0], block_scale[block_scale == 0] = 1, 1
        return scale, block_scale, made.integers(1, 260, (positions, blocks * 8))

    rows, positions, met = 17, 9, 0
    for first in range(256):  # a row's one weight at column (row + first) % 256, a position's one value at column (2 * position + first) % 256
        q, values = np.zeros((rows, 256), dtype=np.int8), np.zeros((positions, 256), dtype=np.int8)
        q[np.arange(rows), (np.arange(rows) + first) % 256] = -32
        values[np.arange(positions), (2 * np.arange(positions) + first) % 256] = -127
        scale, block_scale, steps = any_scales(rows, 1, positions)
        reckoned = _sixes_reckoned(q, scale, block_scale, values, steps, np.zeros(rows, dtype=np.int64), 2**62)
        meet = np.zeros((positions, rows), dtype=bool)
        meet[np.arange(positions), 2 * np.arange(positions)] = True  # (the same column: row = 2 * position)
        assert ((reckoned != 0) == meet).all() and (np.abs(reckoned[meet]) >= 32 * 127).all()
        assert (by_the_kernel(q.reshape(rows, 16, 16), scale, block_scale, values, steps, None, 2**62) == reckoned).all(), first
        met += int(meet.sum())
    assert met == 256 * 9
    q = np.repeat(np.arange(-32, 32, dtype=np.int8), 256).reshape(64, 16, 16)  # row i: every weight i - 32
    values = made.integers(-127, 128, (9, 256), dtype=np.int8)
    values[:5] = np.array([-127, -1, 0, 1, 127], dtype=np.int8)[:, None]
    scale, block_scale, steps = any_scales(64, 1, 9)
    assert (by_the_kernel(q, scale, block_scale, values, steps, None, 2**62) == _sixes_reckoned(q, scale, block_scale, values, steps, np.zeros(64, dtype=np.int64), 2**62)).all()
    # (eight super-blocks and nine: a model's matrices are of eight and more; a bias past 32 bits)
    for rows, blocks, positions in ((37, 3, 39), (45, 2, 9), (1, 1, 2), (17, 2, 17), (9, 1, 7), (64, 1, 33), (33, 8, 10), (5, 9, 3), (18, 16, 2)):
        (q, scale, block_scale, values, steps), _, _ = _sixes_product(made, rows, blocks, positions, False, device)
        bias = made.integers(-(1 << 40), 1 << 40, rows)
        for limit in (2**62, 2**31 - 1):
            assert (by_the_kernel(q, scale, block_scale, values, steps, None, limit) == _sixes_reckoned(q, scale, block_scale, values, steps, np.zeros(rows, dtype=np.int64), limit)).all(), (rows, blocks, positions, limit)
            assert (by_the_kernel(q, scale, block_scale, values, steps, bias, limit) == _sixes_reckoned(q, scale, block_scale, values, steps, bias, limit)).all(), (rows, blocks, positions, limit, "bias")
    assert set(several.went) == {"by matrices"}


# Ways the kernel for six-bit weights by a matrix instruction could be wrong and still compile, by maker: what its
# text says, and what it would say.
SIXES_BY_MATRICES_WRONG = {
    "a position's values of other columns": {"amd": ("v = {x[word], x[word + 1]}", "v = {x[word + 1], x[word]}"),
                                             "nvidia": ("b0 = x[n][(long long)b * 64 + r * 8 + q]", "b0 = x[n][(long long)b * 64 + r * 8 + (q ^ 1)]")},
    "the scale of a run's other stretch": {"amd": ("+ 2 * r + u]", "+ 2 * r + 1 - u]"),
                                           "nvidia": ("s0 = sc0[2 * r + u], s1 = sc1[2 * r + u]", "s0 = sc0[2 * r + 1 - u], s1 = sc1[2 * r + 1 - u]")},
    "the top bits of another run": {"amd": (">> (2 * ((r) & 3)))", ">> (2 * (3 - ((r) & 3))))"), "nvidia": (">> (2 * ((r) & 3)))", ">> (2 * (3 - ((r) & 3))))")},
    "the step of another run": {"amd": ("by_step = step[(long long)b * 8 + r]", "by_step = step[(long long)b * 8 + (r ^ 1)]"),
                                "nvidia": ("by0 = (int)step0[n][(long long)b * 8 + r], by1 = (int)step1[n][(long long)b * 8 + r]",
                                           "by0 = (int)step0[n][(long long)b * 8 + (r ^ 1)], by1 = (int)step1[n][(long long)b * 8 + (r ^ 1)]")},
    # (a group of NVIDIA's threads takes several groups of the instruction's 8 positions: one group's values or steps given to another)
    "the values of another group of positions": {"nvidia": ("b0 = x[n][(long long)b * 64 + r * 8 + q]", "b0 = x[GROUPS - 1 - n][(long long)b * 64 + r * 8 + q]")},
    "the steps of another group of positions": {"nvidia": ("by0 = (int)step0[n][(long long)b * 8 + r], by1 = (int)step1[n][(long long)b * 8 + r]",
                                                           "by0 = (int)step0[GROUPS - 1 - n][(long long)b * 8 + r], by1 = (int)step1[GROUPS - 1 - n][(long long)b * 8 + r]")},
    "the sums of one group of positions written for another": {"nvidia": ("position = from + 8 * n + 2 * t + (i & 1)", "position = from + 8 * (GROUPS - 1 - n) + 2 * t + (i & 1)")},
    "a super-block's scale as 16 bits": {"amd": ("block_scale[theirs[i] + b]", "(short)block_scale[theirs[i] + b]"),
                                         "nvidia": ("t1 = block_scale[lower * blocks + b]", "t1 = (short)block_scale[lower * blocks + b]")},
    "no more than three super-blocks": {"amd": ("b < (there ? blocks : 0)", "b < (there ? (blocks < 3 ? blocks : 3) : 0)"),
                                        "nvidia": ("b < (there ? blocks : 0)", "b < (there ? (blocks < 3 ? blocks : 3) : 0)")},
    "the super-block's scale of the row before": {"amd": ("block_scale[theirs[i] + b]", "block_scale[(theirs[i] >= blocks ? theirs[i] - blocks : theirs[i]) + b]"),
                                                  "nvidia": ("t0 = block_scale[upper * blocks + b]", "t0 = block_scale[(upper ? upper - 1 : 0) * blocks + b]")},
}


@pytest.mark.parametrize("of, wrong", [(of, wrong) for wrong in sorted(SIXES_BY_MATRICES_WRONG) for of in MAKERS_WITH_MATRICES if of in SIXES_BY_MATRICES_WRONG[wrong]])
def test_a_matrix_kernel_for_six_bit_weights_that_is_wrong_is_told_as_it_is_made(of, wrong):
    """The kernel for six-bit weights could take a position's values from other columns than the row's weights, a
    stretch's scale or a run's step or top bits from its neighbour, a super-block's scale from another row, one group
    of positions' values, steps or sums for another's: each compiles and gives other sums. Held to the kernel for a position at a time for products of any numbers as it is
    made, each is told."""
    if cards_kernels()[1] != "cpu":
        pytest.skip("on a card the instruction is the card's own: this is the kernel's text, changed, on a processor")
    spec = _matrices_of(of, 2)
    right, turned = SIXES_BY_MATRICES_WRONG[wrong][of]
    assert spec.text.count(right) == 1
    _, several, _ = _by_matrices(spec._replace(text=spec.text.replace(right, turned), from_rows=1, from_positions=2), of, 2)
    differing = several.differing_by_matrices()
    assert differing is not None and differing[0] > differing[1] // 4, differing


# Ways a kernel by a matrix instruction, of either kind, could be wrong in a few of a product's sums only and still
# compile: what its text says, and what it would say.
BY_MATRICES_WRONG_IN_PLACES = {
    "nothing cut off at the limit": ("top[0])", "rounds::no_limit())"),
    "every block of threads taken for the first": ("(long long)blockIdx.x * blockDim.x + threadIdx.x", "(long long)threadIdx.x"),
    "a group too many across where the rows are whole groups": ("((long long)rows + 15) / 16", "((long long)rows / 16 + 1)"),
    "a bias cut to 32 bits": ("biased ? bias[row] : 0", "biased ? (int)bias[row] : 0"),
}


@pytest.mark.parametrize("of, kind, wrong", [(of, kind, wrong) for wrong in sorted(BY_MATRICES_WRONG_IN_PLACES) for kind in (3, 2) for of in MAKERS_WITH_MATRICES])
def test_a_matrix_kernel_wrong_in_a_few_of_a_products_sums_only_is_told_as_it_is_made(of, kind, wrong):
    """A kernel that cut no sum off at the limit is right wherever no limit is given; one that took every block
    of threads for the first is right for a product one block holds; one that counted a group too many across
    where the rows are whole groups is right wherever a row is left over, or the last block has threads to spare;
    and one that cut the bias to 32 bits is right for a bias that small. As it is made a kernel is held to a limit
    its sums pass, to a product of more blocks than one, to one of whole groups and whole blocks, and to a bias
    of more than 32 bits, and each of these is told."""
    if cards_kernels()[1] != "cpu":
        pytest.skip("on a card the instruction is the card's own: this is the kernel's text, changed, on a processor")
    spec = _matrices_of(of, kind)
    right, turned = BY_MATRICES_WRONG_IN_PLACES[wrong]
    assert spec.text.count(right) == 1
    _, several, _ = _by_matrices(spec._replace(text=spec.text.replace(right, turned), from_rows=1, from_positions=2), of, kind)
    assert several.differing_by_matrices() is not None


def _threes_product(made, rows, blocks, positions, device, step):
    """A product against three-bit weights (``runs.three_bits``: a super-block's 256 in 96 bytes) with its edges in
    it: the small numbers themselves, the scales, values and steps (for reckoning: they lie as six-bit weights' do,
    16 stretches of 16 columns with a scale each and a step to two stretches), and what is kept of it as a card
    keeps it. The first row is the least number there is (-4) under the least scale (-128) throughout, the last the
    most (3) under scales of either sign; the first position and the last are values at either end with ``step``
    for every run: against the first row, the largest products there are, one of each sign."""
    small = made.integers(0, 256, (rows, blocks * 96), dtype=np.uint8)
    small[0], small[-1] = 0, 255
    scale, block_scale = made.integers(-128, 128, (rows, blocks * 16), dtype=np.int8), made.integers(-(1 << 18), 1 << 18, (rows, blocks), dtype=np.int32)
    scale[0], block_scale[0] = -128, (1 << 18) - 1
    scale[-1], block_scale[-1] = np.where(np.arange(blocks * 16) % 2, 127, -128), -(1 << 18)
    values, steps = made.integers(-127, 128, (positions, blocks * 256), dtype=np.int8), made.integers(1, 260, (positions, blocks * 8))
    values[0], steps[0] = -127, step
    values[-1], steps[-1] = 127, step
    held = {"runs": {"kind": 4, "small": torch.from_numpy(small).to(device), "run.scale": torch.from_numpy(scale).to(device), "block.scale": torch.from_numpy(block_scale).to(device)},
            "by": torch.zeros(rows, dtype=torch.int64, device=device)}
    return (runs.three_bits(small.reshape(-1, 96)), scale, block_scale, values, steps), held


def test_three_bit_weights_a_position_at_a_time_are_arithmetics_up_to_the_step_32_bits_hold():
    """The kernel for a position at a time adds two runs' sums against three-bit weights, each times its scale, and
    multiplies by their step in 32 bits: 2 x 16 x 4 x 127 x 128 times the step at most, which 32 bits hold for a step
    under ``STEP_UNDER[4]`` (a step is 259 at most today). Held to arithmetic in 64 bits from the small numbers
    themselves at the largest such step, with that largest product in it in either sign: one super-block and
    several, rows and positions that fill no group of threads, with a bias and without, with a limit and without.
    One step further the product is past 32 bits, and this processor's build of the text, in which such a
    product wraps, gives another number: the bound is the kernel's and not only reckoned. The kernels for several
    positions at once have a fourth of that sum in their 32-bit product: they are arithmetic's at the same step,
    and up to four times it (``THREES_HERE_STEP_UNDER``), and not one further."""
    from fjotur.engines.whole import card_several

    own, device = cards_kernels()
    under, most = card_several.STEP_UNDER[4], 2 * 16 * 4 * 127 * 128
    assert most * (under - 1) < 1 << 31 <= most * under and under > 259
    made = np.random.default_rng(1227)

    def both(rows, blocks, positions, step, bias, limit):
        (q, scale, block_scale, values, steps), held = _threes_product(made, rows, blocks, positions, device, step)
        if bias is not None:
            held["b"] = torch.from_numpy(bias).to(device)
        of_two_runs = np.einsum("rbsuc,pbsuc->prbs", q.reshape(rows, blocks, 8, 2, 16).astype(np.int64) * scale.reshape(rows, blocks, 8, 2, 1), values.reshape(positions, blocks, 8, 2, 16).astype(np.int64))
        product = of_two_runs * steps.reshape(positions, 1, blocks, 8)  # what the kernel has in 32 bits
        given = [torch.from_numpy(values).to(device), torch.from_numpy(steps).to(device), torch.zeros(steps.shape, dtype=torch.int64, device=device)]
        reckoned = _sixes_reckoned(q, scale, block_scale, values, steps, np.zeros(rows, dtype=np.int64) if bias is None else bias, limit)
        return [kernels.runs_ended(held, *given, limit).cpu().numpy() for kernels in (own, *several)], reckoned, int(product.min()), int(product.max())

    several = [several_at_once(2, size)[0] for size in card_several.SIZES]
    tried = 0
    for rows, blocks, positions in ((2, 1, 2), (5, 1, 3), (17, 2, 9), (33, 3, 5), (9, 8, 4), (3, 9, 34)):
        for bias in (None, made.integers(-(1 << 40), 1 << 40, rows)):
            for limit in (2**62, 2**31 - 1):
                got, reckoned, least, largest = both(rows, blocks, positions, under - 1, bias, limit)
                assert (least, largest) == (-most * (under - 1), most * (under - 1)), (rows, blocks, positions)
                for number, one in enumerate(got):  # (the kernel for a position at a time, then those for 2, 4, 8 and 16 at once)
                    assert one.shape == (positions, rows) and (one == reckoned).all(), (number, rows, blocks, positions, bias is not None, limit)
                tried += 1
    assert tried == 6 * 2 * 2 and all(set(one.went) == {"several at once"} for one in several)
    here = card_several.THREES_HERE_STEP_UNDER
    assert most // 4 * (here - 1) < 1 << 31 <= most // 4 * here and here > under
    (_, *got), reckoned, _, _ = both(17, 2, 9, here - 1, None, 2**62)
    assert all((one == reckoned).all() for one in got)
    if device == "cpu":
        (got, *others), reckoned, least, largest = both(17, 2, 9, under, None, 2**62)
        assert largest >= 1 << 31 and least < -(1 << 31) and all((one == reckoned).all() for one in others)
        assert (got[0, 0], got[-1, 0]) != (reckoned[0, 0], reckoned[-1, 0]) and (got[1:-1, 1:-1] == reckoned[1:-1, 1:-1]).all()
        (_, *got), reckoned, _, _ = both(17, 2, 9, here, None, 2**62)
        assert all((one[0, 0], one[-1, 0]) != (reckoned[0, 0], reckoned[-1, 0]) and (one[1:-1, 1:-1] == reckoned[1:-1, 1:-1]).all() for one in got)


@pytest.mark.parametrize("of", MAKERS_WITH_MATRICES)
def test_only_the_kinds_asked_have_their_matrix_kernel_made_and_each_kind_goes_by_its_own(of):
    """A maker with a kernel for the matrix instruction for two kinds of run: none is compiled unless the maker or
    the caller asks; asked for one kind, only that one is; each is handed the text the maker has for it; and with
    both made, a product of either kind goes by its own and gives the numbers of a position at a time."""
    import kernels_on_a_processor
    from fjotur.engines.whole import card_fused, card_own, card_several

    own, device = cards_kernels()
    if device != "cpu":
        pytest.skip("this is the making of the kernels with a compiler standing in: the card's own are tried by the tests beside this")
    specs = {kind: _matrices_of(of, kind)._replace(from_rows=1, from_positions=2) for kind in (2, 3)}
    both = kernels_on_a_processor.several_here(torch, 2, None, of_their_own=(2, 3), as_amd=of == "amd", by_matrices=tuple(sorted(specs.items())))

    class Compiles:
        positions_at_once, kinds_of_their_own, by_matrices, kinds_by_matrices = {}, frozenset(), specs, frozenset()
        each_by_matrices, kinds_each_by_matrices = {}, frozenset()

        def __init__(self):
            self.asked = []

        def compile_kernel(self, text, name):
            self.asked.append(name)
            for kind, (called, _, _) in card_several.BY_MATRICES.items():
                if name == called:
                    assert text == card_own.BEGINNING + specs[kind].text
                    tensors = {3: 8, 2: 9}[kind]  # (the tensors a kernel takes, then its numbers)
                    return lambda grid, block, args, kind=kind, tensors=tensors: both.by_matrices[kind][0](args[:tensors], args[tensors:], grid[0])
            return lambda **given: None

    made = np.random.default_rng(1227)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for asked, kinds in ((None, []), (False, []), (True, [2, 3]), ((2,), [2]), ((3,), [3]), ((0, 2), [2])):
            maker = Compiles()
            several = card_several.SeveralAtOnce.here(own, torch, "cpu", maker, by_matrices=asked)
            assert sorted(several.by_matrices) == kinds and [name for name in maker.asked if name.endswith("_by_matrices")] == [card_several.BY_MATRICES[kind][0] for kind in kinds], asked
        says_so = Compiles()
        says_so.kinds_by_matrices = frozenset({2})
        assert sorted(card_several.SeveralAtOnce.here(own, torch, "cpu", says_so).by_matrices) == [2]
    # the last made has the matrix kernel for six-bit weights only (its other kernels are the stand-in compiler's, which compute nothing)
    _, held, given = _sixes_product(made, 17, 2, 9, True, device)
    assert torch.equal(several.runs_ended(held, *given, card_fused.FREE), own.runs_ended(held, *given, card_fused.FREE)) and several.went == {"by matrices": 1}
    held, given = _bytes_product(made, 17, 2, 9, True, device, card_several.STEP_UNDER[3])
    several.runs_ended(held, *given, card_fused.FREE)
    assert several.went == {"by matrices": 1, "several at once": 1}
    for product in (_sixes_product(made, 17, 2, 9, True, device)[1:], _bytes_product(made, 17, 2, 9, True, device, card_several.STEP_UNDER[3])):
        held, given = product
        before = both.went["by matrices"]
        assert torch.equal(both.runs_ended(held, *given, card_fused.FREE), own.runs_ended(held, *given, card_fused.FREE)) and both.went["by matrices"] == before + 1


MAKERS_WITH_EACH = ("nvidia", "amd")  # the makers with a kernel that sums each position against a matrix of its own by the matrix instruction


def _each_by_matrices(spec, of: str, kind: int = 4):
    """``own``, the several-positions kernels with the maker ``of``'s kernel for each position against a matrix of
    its own in runs of ``kind`` before them as ``spec`` says (and the kernel that lays the pairs for it), and the
    device: on that maker's card by its runtime, else their text on this processor."""
    import kernels_on_a_processor
    from fjotur.engines import makers
    from fjotur.engines.whole import card_several

    own, device = cards_kernels()
    if device == "cpu":
        return own, kernels_on_a_processor.several_here(torch, 2, None, as_amd=of == "amd", each_by_matrices=((kind, spec),)), device
    maker = makers.for_device("cuda", torch, untried=True)
    if maker.name != of:
        pytest.skip(f"the card here is {maker.name}'s: its own kernel is the one tried on it")
    maker.each_by_matrices = {kind: spec}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # (turned away, or other numbers than it is held to: said as a warning)
        return own, card_several.SeveralAtOnce.here(own, torch, torch.device(device), maker, each_by_matrices=True), device


def _chosen(made, pairs, matrices, how, places: int = 16):
    """Each pair's matrix: 'any'; 'one' (all the pairs one matrix's); 'each in turn'; 'few' (the first matrix none,
    the second one pair, then half a chunk of ``places`` less one, half a chunk, half and one, a chunk less one, a
    chunk, a chunk and one, two chunks and one, by what is left, as far as the pairs go)."""
    if how == "any":
        return made.integers(0, matrices, pairs)
    if how == "one":
        return np.full(pairs, matrices - 1)
    if how == "each in turn":
        return np.arange(pairs) % matrices
    half = places // 2
    counts = [0, 1, half - 1, half, half + 1, places - 1, places, places + 1, 2 * places + 1][:matrices]
    which = np.repeat(np.arange(len(counts)), counts)[:pairs]
    which = np.concatenate([which, np.full(pairs - len(which), matrices - 1)])
    return made.permutation(which)


@pytest.mark.parametrize("of", MAKERS_WITH_EACH)
def test_pairs_are_laid_in_chunks_by_matrix_each_once_in_their_order(of):
    """The kernel that lays a pass's pairs for a kernel that takes them by matrix (``card_several.LAID``), held to
    what the tables are to be and not to another way of making them: every pair lies in one place; a chunk's pairs
    are all of the matrix it says, in its first places, and it counts them; a matrix's pairs lie in their order
    through chunks that are full but for its last; the chunks that hold pairs are the first, and the others say
    so. One pair and many, one matrix and as many as the kernel has room for, pairs that fill a stretch of every
    thread and that do not, every way of choosing. And the same tables as the library's steps give, which a
    kernel is held to as it is made."""
    from fjotur.engines.whole import card_several

    spec = _matrices_of_each(of)
    _, several, device = _each_by_matrices(spec, of)
    places, made, tried = spec.positions, np.random.default_rng(1228), 0
    for matrices, some in ((1, (1, 2, 16, 17, 100)), (2, (1, 5, 33)), (9, (1, 8, 31, 32, 33, 64, 65, 97, 300)), (256, (7, 255, 256, 2048, 2051)), (card_several.MATRICES_MOST, (3, 4099)),
                          (33, (31, 32, 33)), (card_several.MATRICES_MOST - 1, (600,)), (3, (card_several.PAIRS_UNDER - 2, card_several.PAIRS_UNDER - 1))):
        for pairs in some:
            for how in ("any", "one", "each in turn", "few"):
                which = _chosen(made, pairs, matrices, how)
                given = torch.from_numpy(which.astype(np.int64)).to(device)
                table, their, count = (one.cpu().numpy() for one in several._laid(4, given, matrices))
                assert table.shape == (card_several.chunks_for(pairs, matrices, places), places) and their.shape == count.shape == table.shape[:1]
                assert sorted(table[table >= 0].tolist()) == list(range(pairs)), (matrices, pairs, how)
                holding = int((count > 0).sum())
                assert (count[:holding] > 0).all() and (count[holding:] == 0).all() and (their[holding:] == -1).all() and (table[holding:] == -1).all()
                assert ((table >= 0) == (np.arange(places)[None] < count[:, None])).all()
                assert (np.diff(their[:holding]) >= 0).all() and all((which[table[c, :count[c]]] == their[c]).all() for c in range(holding))
                in_order = table[:holding][table[:holding] >= 0]  # (matrix after matrix, each one's pairs as they lie)
                assert (in_order == np.argsort(which, kind="stable")).all(), (matrices, pairs, how)
                last_of = np.r_[their[1:holding] != their[:holding - 1], True]
                assert (count[:holding][~last_of] == places).all()
                for mine, by_steps in zip((table, their, count), card_several.laid_by_steps(torch, given, matrices, places)):
                    assert (mine == by_steps.cpu().numpy()).all(), (matrices, pairs, how)
                tried += 1
    assert tried == (5 + 3 + 9 + 5 + 2 + 3 + 1 + 2) * 4 and several.differing_layings() is None
    assert several._laid(4, torch.zeros(card_several.PAIRS_UNDER, dtype=torch.int64, device=device), 3) is None  # (a stretch's count of a matrix is 16 bits)
    assert several._laid(4, torch.zeros(5, dtype=torch.int64, device=device), card_several.MATRICES_MOST + 1) is None


@pytest.mark.parametrize("of", MAKERS_WITH_EACH)
def test_a_choice_of_matrices_that_is_not_one_number_of_64_bits_a_position_is_refused(of, monkeypatch):
    """A kernel reads each position's matrix as a number of 64 bits, one for each position: a choice that is
    shorter, of two axes or of narrower numbers would be read past its end, so it is refused in words before any
    kernel is given it (neither the matrix kernel's laying nor the engine's own kernel is reached)."""
    _, several, device = _each_by_matrices(_matrices_of_each(of)._replace(from_rows=1, from_positions=1), of)
    reached = []
    monkeypatch.setattr(several, "_laid", lambda *given: reached.append("laid"))  # (put back after: the kernels under them are shared by the tests)
    monkeypatch.setattr(several.own, "runs_ended", lambda *given: reached.append("own"))
    held = {"runs": {"kind": 4, "small": torch.zeros((3 * 32, 96), dtype=torch.uint8, device=device)}, "rows": 32}
    values, steps = torch.zeros((40, 256), dtype=torch.int8, device=device), torch.ones((40, 8), dtype=torch.int64, device=device)
    for which in (torch.zeros(39, dtype=torch.int64), torch.zeros(41, dtype=torch.int64), torch.zeros(40, dtype=torch.int32), torch.zeros((40, 1), dtype=torch.int64)):
        with pytest.raises(ValueError, match="one number of 64 bits for each of the 40"):
            several.runs_ended(held, values, steps, None, 2**62, which.to(device))
    assert reached == []
    several.runs_ended(held, values, steps, None, 2**62, torch.zeros(40, dtype=torch.int64, device=device))
    assert reached == ["laid", "own"]  # (a laying that gives None: the engine's own kernel takes the product)


def _matrices_of_each(of: str, kind: int = 4):
    from fjotur.engines import makers

    return {"amd": makers.Amd, "nvidia": makers.Nvidia}[of].each_by_matrices[kind]


def _threes_of_each(made, matrices, rows, blocks, which, biased, device, step):
    """Matrices of three-bit weights one under another with pairs against them, as ``_threes_product`` makes one
    matrix: the first row of all and the last at the edges of weights and scales, the first pair and the last at
    the edges of values with ``step`` for every run."""
    (q, scale, block_scale, values, steps), held = _threes_product(made, matrices * rows, blocks, len(which), device, step)
    held.update({"rows": rows, "by": torch.from_numpy(made.integers(8, 24, matrices * rows)).to(device)})
    if biased:
        held["b"] = torch.from_numpy(made.integers(-(1 << 30), 1 << 30, matrices * rows)).to(device)
    given = [torch.from_numpy(values).to(device), torch.from_numpy(steps).to(device), torch.zeros(steps.shape, dtype=torch.int64, device=device)]
    return (q, scale, block_scale, values, steps), held, given, torch.from_numpy(which.astype(np.int64)).to(device)


@pytest.mark.parametrize("of", MAKERS_WITH_EACH)
def test_each_position_against_a_matrix_of_its_own_by_a_cards_matrix_instruction_gives_what_a_position_at_a_time_gives(of):
    """A layer's experts of three-bit weights, each pair against the rows of the expert it chose, by a maker's
    kernel for its cards' matrix instruction, the pairs laid by matrix first: matrices of rows that are whole
    groups, one more, one fewer and fewer than a group; one super-block and several; pairs chosen every way, so
    that a matrix has none, one, a chunk less one, a chunk, a chunk and one, and many chunks; weights, scales,
    values and steps at their edges (the step the largest the 32-bit product holds); with a bias and without, with
    a limit and without. The numbers are those of the kernel for a position at a time, each in its place, and
    nothing is written past them. Fewer rows or pairs than the maker says it goes from, a product goes as before;
    so do matrices of a kind no such kernel was made for, and a product whose every position takes every row."""
    from fjotur.engines.whole import card_fused, card_several

    made = np.random.default_rng(1229)
    spec = _matrices_of_each(of)
    assert (spec.rows, spec.positions) == {"nvidia": (16, 16), "amd": (16, 32)}[of] and spec.from_rows >= 16 and spec.from_positions >= 16
    chunks_of = spec.positions // 16  # (the pairs of 'few' are as many times those that fill chunks of 16 as far)
    own, several, device = _each_by_matrices(spec._replace(from_rows=1, from_positions=1), of)
    assert sorted(several.each_by_matrices) == [4] and several.differing_each_by_matrices() is None and several.differing_layings() is None
    tried, went = 0, dict(several.went)  # (what stands in for a card's kernels is built once for a text, and other tests' products are counted in it)
    for matrices, rows, blocks in ((1, 16, 1), (2, 1, 1), (3, 15, 2), (6, 17, 1), (9, 33, 3), (4, 48, 2)):
        for pairs, how in ((1, "one"), (2, "any"), (9, "any"), (17, "one"), (33, "each in turn"), (40 * chunks_of, "few"), (97 * chunks_of, "few"), (70, "any")):
            which = _chosen(made, pairs, matrices, how, spec.positions)
            for biased in (False, True):
                _, held, given, chose = _threes_of_each(made, matrices, rows, blocks, which, biased, device, card_several.STEP_UNDER[4] - 1)
                for limit in (card_fused.FREE, integer_spec.TOP):
                    got = several.runs_ended(held, *given, limit, chose)
                    assert got.shape == (pairs, rows) and torch.equal(got, own.runs_ended(held, *given, limit, chose)), (matrices, rows, blocks, pairs, how, biased, limit)
                    tried += 1
    assert tried == 6 * 8 * 2 * 2 and {k: v - went.get(k, 0) for k, v in several.went.items()} == {"each by matrices": tried}
    _, as_said, _ = _each_by_matrices(spec._replace(from_rows=32, from_positions=20), of)
    for rows, pairs, way in ((31, 20, {}), (32, 19, {}), (32, 20, {"each by matrices": 1})):
        _, held, given, chose = _threes_of_each(made, 3, rows, 2, _chosen(made, pairs, 3, "any"), True, device, 259)
        before = dict(as_said.went)
        assert torch.equal(as_said.runs_ended(held, *given, card_fused.FREE, chose), own.runs_ended(held, *given, card_fused.FREE, chose))
        assert {k: v - before.get(k, 0) for k, v in as_said.went.items() if v != before.get(k, 0)} == way, (rows, pairs)
    # (six-bit weights, each position against a matrix of its own: no such kernel; and three bits with every position against every row)
    (q, scale, block_scale, values, steps), held, given = _sixes_product(made, 3 * 32, 2, 20, True, device)
    held["rows"], chose, before = 32, torch.from_numpy(_chosen(made, 20, 3, "any").astype(np.int64)).to(device), dict(as_said.went)
    assert torch.equal(as_said.runs_ended(held, *given, card_fused.FREE, chose), own.runs_ended(held, *given, card_fused.FREE, chose)) and as_said.went == before
    _, held, given, _ = _threes_of_each(made, 1, 32, 2, np.zeros(20, dtype=np.int64), True, device, 259)
    assert torch.equal(as_said.runs_ended(held, *given, card_fused.FREE), own.runs_ended(held, *given, card_fused.FREE))
    assert {k: v - before.get(k, 0) for k, v in as_said.went.items() if v != before.get(k, 0)} == {"several at once": 1}


@pytest.mark.parametrize("of", MAKERS_WITH_EACH)
def test_the_sums_of_each_position_against_its_own_matrix_are_those_reckoned_without_any_kernel(of):
    """The same kernel held to arithmetic and not to another kernel: each pair's sums against the rows of the
    matrix it chose, reckoned in 64 bits from the small numbers themselves, with the largest product 32 bits hold
    in it in either sign; shifted by nothing, with a bias past 32 bits and without, with a limit and without."""
    from fjotur.engines.whole import card_several

    spec = _matrices_of_each(of)
    _, several, device = _each_by_matrices(spec._replace(from_rows=1, from_positions=1), of)
    made, tried, went = np.random.default_rng(1230), 0, dict(several.went)
    for matrices, rows, blocks, pairs, how in ((1, 5, 1, 3, "one"), (3, 17, 2, 41, "any"), (9, 37, 3, 97 * (spec.positions // 16), "few"), (5, 9, 8, 33, "each in turn"), (4, 33, 9, 18, "any")):
        which = _chosen(made, pairs, matrices, how, spec.positions)
        (q, scale, block_scale, values, steps), held, given, chose = _threes_of_each(made, matrices, rows, blocks, which, False, device, card_several.STEP_UNDER[4] - 1)
        held["by"] = torch.zeros(matrices * rows, dtype=torch.int64, device=device)
        for bias in (None, made.integers(-(1 << 40), 1 << 40, matrices * rows)):
            if bias is not None:
                held["b"] = torch.from_numpy(bias).to(device)
            for limit in (2**62, 2**31 - 1):
                got = several.runs_ended(held, *given, limit, chose).cpu().numpy()
                every = _sixes_reckoned(q, scale, block_scale, values, steps, np.zeros(matrices * rows, dtype=np.int64) if bias is None else bias, limit)  # (pairs x every matrix's rows)
                reckoned = np.stack([every[pair, which[pair] * rows:(which[pair] + 1) * rows] for pair in range(pairs)])
                assert got.shape == reckoned.shape and (got == reckoned).all(), (matrices, rows, blocks, pairs, how, bias is not None, limit)
                tried += 1
    assert tried == 5 * 2 * 2 and {k: v - went.get(k, 0) for k, v in several.went.items()} == {"each by matrices": tried}


# Ways the kernel for each position against a matrix of its own could be wrong and still compile, by maker: what its
# text says, and what it would say.
THREES_EACH_WRONG = {
    "a pair's values of other columns": {"nvidia": ("b0 = x[n][(long long)b * 64 + r * 8 + q]", "b0 = x[n][(long long)b * 64 + r * 8 + (q ^ 1)]"),
                                         "amd": ("const words_2 v = {x[n][word], x[n][word + 1]};", "const words_2 v = {x[n][word ^ 4], x[n][(word ^ 4) + 1]};")},
    "the scale of a run's other stretch": {"nvidia": ("s0 = sc0[2 * r + u], s1 = sc1[2 * r + u]", "s0 = sc0[2 * r + 1 - u], s1 = sc1[2 * r + 1 - u]"),
                                           "amd": ("scale[(theirs[i] * blocks + b) * 16 + 2 * r + u]", "scale[(theirs[i] * blocks + b) * 16 + 2 * r + 1 - u]")},
    "the top bit of another run": {of: ("(((unsigned)(m)[(q)] >> (r)) & 0x01010101u)", "(((unsigned)(m)[(q)] >> ((r) ^ 1)) & 0x01010101u)") for of in ("nvidia", "amd")},
    "the step of another run": {"nvidia": ("by0 = (int)step0[n][(long long)b * 8 + r], by1 = (int)step1[n][(long long)b * 8 + r]",
                                           "by0 = (int)step0[n][(long long)b * 8 + (r ^ 1)], by1 = (int)step1[n][(long long)b * 8 + (r ^ 1)]"),
                                "amd": ("by_step = (int)step[n][(long long)b * 8 + r];", "by_step = (int)step[n][(long long)b * 8 + (r ^ 1)];")},
    "the step of the pair beside it": {"nvidia": ("step1[n] = steps + (long long)(odd[n] < 0 ? first : odd[n]) * each;", "step1[n] = step0[n];"),
                                       "amd": ("step[n] = steps + at * each;", "step[n] = steps + (long long)(places[16 * n + (m ^ 1)] < 0 ? first : places[16 * n + (m ^ 1)]) * each;")},
    "the rows of the matrix before": {of: ("const long long first_row = (pairs ? (long long)of[chunk] : 0) * rows;", "const long long first_row = (pairs && of[chunk] ? (long long)of[chunk] - 1 : 0) * rows;")
                                      for of in ("nvidia", "amd")},
    "the first matrix's bias": {of: ("biased ? bias[first_row + row] : 0", "biased ? bias[row] : 0") for of in ("nvidia", "amd")},
    "the first matrix's shift": {of: ("by[first_row + row], top[0]", "by[row], top[0]") for of in ("nvidia", "amd")},
    "all but a chunk's first pairs left out": {"nvidia": ("used = (pairs + 7) / 8;", "used = pairs ? 1 : 0;"), "amd": ("used = (pairs + 15) / 16;", "used = pairs ? 1 : 0;")},
    "no more than three super-blocks": {of: ("b < (used ? blocks : 0)", "b < (used ? (blocks < 3 ? blocks : 3) : 0)") for of in ("nvidia", "amd")},
    "a row's sums written to the row eight away": {"amd": ("const long long row = row0 + 8 * h + i, pair = pair_of[n];", "const long long row = row0 + 8 * (1 - h) + i, pair = pair_of[n];")},
    "the weights of the row eight away": {"amd": ("const long long mine = first_row + (row0 + m < rows ? row0 + m : rows - 1);", "const long long mine = first_row + (row0 + (m ^ 8) < rows ? row0 + (m ^ 8) : rows - 1);")},
}
# The same of the kernel that lays the pairs.
LAID_WRONG = {
    "the stretches of the pairs counted from the last": ("for (int stretch = 0; stretch < STRETCHES; stretch++)", "for (int stretch = STRETCHES - 1; stretch >= 0; stretch--)"),
    "a chunk too many to a matrix whose pairs fill its chunks": ("sum += (counts[m] + PLACES - 1) / PLACES; }", "sum += counts[m] / PLACES + 1; }"),
    "the chunks with no pair left as they were": ("{ of[c] = -1; count[c] = 0; }", "{ }"),
    "a full chunk's count one short": (": PLACES; }", ": PLACES - 1; }"),
    "the places with no pair left as they were": ("at += threads) table[at] = -1;", "at += 2 * threads) table[at] = -1;"),
}


# Ways AMD's kernel for experts of four-bit and five-bit weights could be wrong and still compile: what is right in
# its text, and what it is turned into. ``only``: the kinds it is a mistake for (None: both).
FEWS_EACH_WRONG = {
    "a run's sum times its scale and the step in 32 bits": ("inner[8 * n + i] += (whole)(d[n][i] * of_rows[i]) * by_step;", "inner[8 * n + i] += (whole)(d[n][i] * of_rows[i] * (int)by_step);", None),
    "the high halves read as the low": (">> (4 * (j & 1))) & 0x0f0f0f0fu, second", ">> 0) & 0x0f0f0f0fu, second", None),
    "the second word of a 16 from the run beside it": ("second = ((unsigned)w[8 * (j / 2) + q + 1] >> (4 * (j & 1)))", "second = ((unsigned)w[8 * (j / 2) + q + 1] >> (4 * (~j & 1)))", None),
    "a fifth bit from the run beside it": ("first |= (((unsigned)w[q - 8] >> j) & 0x01010101u) << 4;", "first |= (((unsigned)w[q - 8] >> (j ^ 1)) & 0x01010101u) << 4;", (1,)),
    "the fifth bits of the second word from the first": ("second |= (((unsigned)w[q - 7] >> j)", "second |= (((unsigned)w[q - 8] >> j)", (1,)),
    "no fifth bit": ("if (FIFTH) {", "if (0) {", (1,)),
    "the second 16 of a run's columns not summed": ("for (int u = 0; u < 2; u++) {  /* its two 16s of columns, into the same sums */", "for (int u = 0; u < 1; u++) {  /* its two 16s of columns, into the same sums */", None),
    "a run's scale from the run before": ("of_rows[i] = scale[(theirs[i] * blocks + b) * 8 + j];", "of_rows[i] = scale[(theirs[i] * blocks + b) * 8 + (j ? j - 1 : 0)];", None),
    "a run's scale from the row whose weights are handed in": ("of_rows[i] = scale[(theirs[i] * blocks + b) * 8 + j];", "of_rows[i] = scale[(mine * blocks + b) * 8 + j];", None),
    "a step from the pair beside it": ("const whole by_step = step[n][(long long)b * 8 + j];", "const whole by_step = step[n ^ (used > 1)][(long long)b * 8 + j];", None),
    "the offsets added": ("total[8 * n + i] += inner[8 * n + i] * of_block - less_block * taken;", "total[8 * n + i] += inner[8 * n + i] * of_block + less_block * taken;", None),
    "no offsets": ("total[8 * n + i] += inner[8 * n + i] * of_block - less_block * taken;", "total[8 * n + i] += inner[8 * n + i] * of_block;", None),
    "seven of a super-block's eight offsets": ("for (int j = 0; j < 8; j++) taken +=", "for (int j = 0; j < 7; j++) taken +=", None),
    "a pair's offsets from the first super-block": ("taken += (whole)less[at * 8 + j] * off[n][(long long)b * 8 + j];", "taken += (whole)less[at * 8 + j] * off[n][j];", None),
    "the offsets of another matrix's rows": ("const whole of_block = block_scale[at], less_block = block_less[at];", "const whole of_block = block_scale[at], less_block = block_less[at - first_row];", None),
    "the bias of another matrix's rows": ("biased ? bias[first_row + row] : 0", "biased ? bias[row] : 0", None),
    "the last super-block left out": ("for (int b = 0; b < (used ? blocks : 0); b++) {", "for (int b = 0; b < (used ? blocks - 1 : 0); b++) {", None),
    "a chunk's second 16 left out": ("const int pairs = there ? count[chunk] : 0, used = (pairs + 15) / 16;", "const int pairs = there ? count[chunk] : 0, used = pairs ? 1 : 0;", None),
    "the first matrix's pairs left out": ("const int pairs = there ? count[chunk] : 0, used = (pairs + 15) / 16;", "const int pairs = there ? count[chunk] : 0, used = pairs && of[chunk] ? (pairs + 15) / 16 : 0;", None),
}
FEWS_KINDS = {0: "four bits", 1: "five bits"}


@pytest.mark.parametrize("kind", sorted(FEWS_KINDS), ids=FEWS_KINDS.get)
def test_experts_of_four_and_five_bits_by_amds_matrix_instruction_give_what_a_pair_at_a_time_gives(kind):
    """A layer's experts of four-bit weights, or five-bit, each pair against the rows of the expert it chose, by
    AMD's kernel for its cards' matrix instruction (those went a pair at a time while three-bit ones went by
    matrix): matrices of rows that are whole groups, one more, one fewer and fewer than a group; one super-block
    and several; pairs chosen every way; weights, scales, offsets, values and steps at their edges, so that a
    run's sum times its step is past 32 bits; with a bias and without, with a limit and without. The numbers are
    those of the kernel for a pair at a time, each in its place, and nothing is written past them; fewer rows or
    pairs than the maker says it goes from go as before. No maker says that its cards' sums go this way."""
    import functools

    from fjotur.engines import makers
    from fjotur.engines.whole import card_fused, card_several

    made, drawn = np.random.default_rng(1226), torch.Generator().manual_seed(1226)
    spec = _matrices_of_each("amd", kind)
    assert (spec.rows, spec.positions) == (16, 32) and kind not in makers.Amd.kinds_each_by_matrices and sorted(makers.Nvidia.each_by_matrices) == [4]
    own, several, device = _each_by_matrices(spec._replace(from_rows=1, from_positions=1), "amd", kind)
    assert sorted(several.each_by_matrices) == [kind] and several.differing_each_by_matrices() is None and several.differing_layings() is None
    there = functools.partial(torch.Tensor.to, device=device) if device != "cpu" else (lambda tensor: tensor)
    any_of = card_several.EACH_BY_MATRICES[kind][1]
    tried, went, largest = 0, dict(several.went), 0

    def a_product(matrices, rows, blocks, which, biased):
        packed, values, steps, offs, _ = any_of(torch, drawn, matrices, rows, blocks, len(which))
        held = {"runs": {name: there(what) if torch.is_tensor(what) else what for name, what in packed.items()}, "rows": rows,
                "by": there(torch.from_numpy(made.integers(8, 24, matrices * rows)))}
        if biased:
            held["b"] = there(torch.from_numpy(made.integers(-(1 << 30), 1 << 30, matrices * rows)))
        return held, [there(values), there(steps), there(offs)], there(torch.from_numpy(which.astype(np.int64)))

    for matrices, rows, blocks in ((1, 16, 1), (2, 1, 1), (3, 15, 2), (6, 17, 1), (9, 33, 3), (4, 48, 2)):
        for pairs, how in ((1, "one"), (2, "any"), (9, "any"), (17, "one"), (33, "each in turn"), (80, "few"), (194, "few"), (70, "any")):
            for biased in (False, True):
                held, given, chose = a_product(matrices, rows, blocks, _chosen(made, pairs, matrices, how, spec.positions), biased)
                for limit in (card_fused.FREE, integer_spec.TOP):
                    got, want = several.runs_ended(held, *given, limit, chose), own.runs_ended(held, *given, limit, chose)
                    assert got.shape == (pairs, rows) and torch.equal(got, want), (matrices, rows, blocks, pairs, how, biased, limit)
                    largest, tried = max(largest, int(want.abs().max())), tried + 1
    assert tried == 6 * 8 * 2 * 2 and {k: v - went.get(k, 0) for k, v in several.went.items()} == {"each by matrices": tried}
    assert largest > 2**31  # (the sums asked of it are not all small ones)
    _, as_said, _ = _each_by_matrices(spec._replace(from_rows=32, from_positions=20), "amd", kind)
    for rows, pairs, way in ((31, 20, {}), (32, 19, {}), (32, 20, {"each by matrices": 1})):
        held, given, chose = a_product(3, rows, 2, _chosen(made, pairs, 3, "any"), True)
        before = dict(as_said.went)
        assert torch.equal(as_said.runs_ended(held, *given, card_fused.FREE, chose), own.runs_ended(held, *given, card_fused.FREE, chose))
        assert {k: v - before.get(k, 0) for k, v in as_said.went.items() if v - before.get(k, 0)} == way


@pytest.mark.parametrize("kind, wrong", [(kind, wrong) for wrong in sorted(FEWS_EACH_WRONG) for kind in sorted(FEWS_KINDS) if FEWS_EACH_WRONG[wrong][2] in (None, (kind,))])
def test_a_kernel_for_experts_of_four_or_five_bits_that_is_wrong_is_told_as_it_is_made(kind, wrong):
    """The kernel could multiply a run's sum by its step in 32 bits, take the halves of a byte, a fifth bit, a
    scale or a step from a neighbour, leave out or add what the weights are less by, read another matrix's rows,
    or leave out part of a run, of a row or of a chunk: each compiles and gives other sums. Held to the kernel for
    a pair at a time for matrices and pairs of any numbers as it is made, each is told."""
    if cards_kernels()[1] != "cpu":
        pytest.skip("on a card the instruction is the card's own: this is the kernel's text, changed, on a processor")
    spec = _matrices_of_each("amd", kind)
    right, turned, _ = FEWS_EACH_WRONG[wrong]
    assert spec.text.count(right) == 1
    _, several, _ = _each_by_matrices(spec._replace(text=spec.text.replace(right, turned)), "amd", kind)
    assert several.differing_each_by_matrices() is not None


@pytest.mark.parametrize("of, wrong", [(of, wrong) for wrong in sorted(THREES_EACH_WRONG) for of in MAKERS_WITH_EACH if of in THREES_EACH_WRONG[wrong]])
def test_a_kernel_for_each_position_against_its_own_matrix_that_is_wrong_is_told_as_it_is_made(of, wrong):
    """The kernel could take a pair's values from other columns than the row's weights, a stretch's scale or a
    run's step or top bit from its neighbour, a step from the pair beside it, the rows, bias or shift of another
    matrix than the pair's, or leave out part of a chunk or of a row: each compiles and gives other sums. Held to
    the kernel for a position at a time for matrices and pairs of any numbers as it is made, each is told."""
    if cards_kernels()[1] != "cpu":
        pytest.skip("on a card the instruction is the card's own: this is the kernel's text, changed, on a processor")
    spec = _matrices_of_each(of)
    right, turned = THREES_EACH_WRONG[wrong][of]
    assert spec.text.count(right) == 1
    _, several, _ = _each_by_matrices(spec._replace(text=spec.text.replace(right, turned)), of)
    differing = several.differing_each_by_matrices()
    assert differing is not None and differing[0] > differing[1] // 100, differing
    assert several.differing_layings() is None


# What such a kernel could have wrong that sums of any numbers do not show: they come nowhere near what a type holds.
THREES_EACH_WRONG_AT_THE_MOST = {
    "a super-block's runs added up in 32 bits": {"nvidia": ("whole inner[4 * GROUPS];", "int inner[4 * GROUPS];"), "amd": ("whole inner[8 * GROUPS];", "int inner[8 * GROUPS];")},
    # (a thread keeps each of its rows and each of a chunk's pairs in a number of its own: one of them alone could be too narrow)
    "those of a chunk's pairs past its first in 32 bits": {
        "nvidia": ("total[4 * n] += inner[4 * n] * t0;", "total[4 * n] += (n ? (int)inner[4 * n] : inner[4 * n]) * t0;"),
        "amd": ("total[8 * n + i] += inner[8 * n + i] * of_block;", "total[8 * n + i] += (n ? (int)inner[8 * n + i] : inner[8 * n + i]) * of_block;")},
    "those of a group's rows eight down in 32 bits": {
        "nvidia": ("total[4 * n + 2] += inner[4 * n + 2] * t1;", "total[4 * n + 2] += (int)inner[4 * n + 2] * t1;"),
        "amd": ("total[8 * n + i] += inner[8 * n + i] * of_block;", "total[8 * n + i] += (h ? (int)inner[8 * n + i] : inner[8 * n + i]) * of_block;")},
    "those of a pair in an odd place in 32 bits": {"nvidia": ("total[4 * n + 1] += inner[4 * n + 1] * t0;", "total[4 * n + 1] += (int)inner[4 * n + 1] * t0;")},
    # (a file's steps end at 259, the kernels hold any under 1,033: one that kept ten bits of a step would show at neither's numbers drawn)
    "a step's bits past its tenth dropped": {
        "nvidia": ("const int by0 = (int)step0[n][(long long)b * 8 + r],", "const int by0 = (int)step0[n][(long long)b * 8 + r] & 1023,"),
        "amd": ("const int by_step = (int)step[n][(long long)b * 8 + r];", "const int by_step = (int)step[n][(long long)b * 8 + r] & 1023;")},
    "a step past a file's largest taken for it": {
        "nvidia": ("by1 = (int)step1[n][(long long)b * 8 + r];", "by1 = (int)step1[n][(long long)b * 8 + r] > 259 ? 259 : (int)step1[n][(long long)b * 8 + r];"),
        "amd": ("const int by_step = (int)step[n][(long long)b * 8 + r];", "const int by_step = (int)step[n][(long long)b * 8 + r] > 259 ? 259 : (int)step[n][(long long)b * 8 + r];")},
    # (and what is done to a sum as it is written, which numbers drawn one way do not show)
    "no limit kept": {of: ("by[first_row + row], top[0]);", "by[first_row + row], rounds::no_limit());") for of in ("nvidia", "amd")},
    "a shift below nothing taken for none": {of: ("by[first_row + row], top[0]);", "by[first_row + row] < 0 ? 0 : by[first_row + row], top[0]);") for of in ("nvidia", "amd")},
}


@pytest.mark.parametrize("of, wrong", [(of, wrong) for wrong in sorted(THREES_EACH_WRONG_AT_THE_MOST) for of in MAKERS_WITH_EACH if of in THREES_EACH_WRONG_AT_THE_MOST[wrong]])
def test_a_kernel_for_each_position_against_its_own_matrix_that_is_wrong_for_the_largest_numbers_only_is_told_as_it_is_made(of, wrong):
    """The kernel could add up in too narrow a type what fits it for any numbers drawn and not for the largest a
    file can hold (weights of -4 under the largest scales, against values of 127 with the largest step): it
    compiles, and gives every sum of numbers drawn right. So could it for some of a thread's rows or of a chunk's
    pairs only; or keep no limit, or shift no sum the other way. What it is held to as it is made has rows and
    pairs of the largest for every thread's every number, a limit some sums are past and shifts either way, and
    it is told."""
    if cards_kernels()[1] != "cpu":
        pytest.skip("on a card the instruction is the card's own: this is the kernel's text, changed, on a processor")
    spec = _matrices_of_each(of)
    right, turned = THREES_EACH_WRONG_AT_THE_MOST[wrong][of]
    assert spec.text.count(right) == 1
    _, several, _ = _each_by_matrices(spec._replace(text=spec.text.replace(right, turned)), of)
    assert several.differing_each_by_matrices() is not None


@pytest.mark.parametrize("wrong", sorted(LAID_WRONG))
def test_a_laying_of_pairs_that_is_wrong_is_told_as_it_is_made(wrong, monkeypatch):
    """The kernel that lays the pairs could put a matrix's pairs in another order, give a matrix a chunk too many,
    or leave what holds no pair as it found it: each compiles and gives other tables. Held to the laying by the
    library's steps as it is made, each is told."""
    import kernels_on_a_processor
    from fjotur.engines.whole import card_several

    if cards_kernels()[1] != "cpu":
        pytest.skip("this is the kernel's text, changed, on a processor")
    right, turned = LAID_WRONG[wrong]
    assert card_several.LAID.count(right) == 1
    spec = _matrices_of_each("nvidia")
    monkeypatch.setattr(card_several, "LAID", card_several.LAID.replace(right, turned))
    several = kernels_on_a_processor.several_here.__wrapped__(torch, 2, None, each_by_matrices=((4, spec),))
    differing = several.differing_layings()
    assert differing is not None and differing[0] > 0, differing


def test_the_kernel_for_each_position_against_its_own_matrix_is_made_only_where_asked_and_turned_away_where_it_is_wrong():
    """A maker with such a kernel: it is not compiled unless the maker or the caller asks; asked, it and the kernel
    that lays its pairs are compiled from the maker's text and the laying's for the maker's places, and held to
    what they are to give; where either gives other numbers, a warning says so and the sums go a position at a
    time. No maker says yet that its cards' sums go this way."""
    import kernels_on_a_processor
    from fjotur.engines import makers
    from fjotur.engines.whole import card_fused, card_own, card_several

    assert makers.Maker.each_by_matrices == {} and makers.Intel.each_by_matrices == {} and sorted(makers.Nvidia.each_by_matrices) == [4]
    # (AMD's cards have another instruction than NVIDIA's: a kernel of their own, not the one their class would take from NVIDIA's)
    assert sorted(makers.Amd.each_by_matrices) == [0, 1, 4] and "MATRICES_OF_BYTES(a, v, d)" in makers.Amd.each_by_matrices[4].text and "mma.sync" not in makers.Amd.each_by_matrices[4].text
    assert not any(maker.kinds_each_by_matrices for maker in (makers.Maker, makers.Nvidia, makers.Amd, makers.Intel))
    own, device = cards_kernels()
    if device != "cpu":
        pytest.skip("this is the making of the kernels with a compiler standing in: the card's own are tried by the tests beside this")
    spec = _matrices_of_each("nvidia")._replace(from_rows=1, from_positions=1)
    right = kernels_on_a_processor.several_here(torch, 2, None, each_by_matrices=((4, spec),))
    wrong_sums = kernels_on_a_processor.several_here(torch, 2, None, each_by_matrices=((4, spec._replace(text=spec.text.replace("biased ? bias[first_row + row] : 0", "biased ? bias[row] : 0"))),))

    class Compiles:
        positions_at_once, kinds_of_their_own, by_matrices, kinds_by_matrices = {}, frozenset(), {}, frozenset()
        each_by_matrices, kinds_each_by_matrices = {4: spec}, frozenset()

        def __init__(self, sums=right, lays=right):
            self.sums, self.lays, self.asked = sums, lays, []

        def compile_kernel(self, text, name):
            self.asked.append(name)
            if name == "threes_each_by_matrices":
                assert text == card_own.BEGINNING + spec.text
                return lambda grid, block, args: self.sums.each_by_matrices[4][0](args[:12], args[12:], grid[0])
            if name == "pairs_laid":
                assert text == card_several.laid_text(spec.positions) and spec.positions == 16
                return lambda grid, block, args: self.lays.each_by_matrices[4][2](args[:4], args[4:]) if (grid, block) == ((1, 1, 1), (card_several.BLOCK, 1, 1)) else None
            return lambda **given: None

    made = np.random.default_rng(1231)
    _, held, given, chose = _threes_of_each(made, 3, 17, 2, _chosen(made, 41, 3, "any"), True, device, 259)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for asked, kinds in ((None, []), (False, []), (True, [4]), ((4,), [4]), ((2, 4), [4]), ((3,), [])):
            maker = Compiles()
            several = card_several.SeveralAtOnce.here(own, torch, "cpu", maker, each_by_matrices=asked)
            assert sorted(several.each_by_matrices) == kinds and [name for name in maker.asked if name in ("threes_each_by_matrices", "pairs_laid")] == ["threes_each_by_matrices", "pairs_laid"] * len(kinds), asked
        says_so = Compiles()
        says_so.kinds_each_by_matrices = frozenset({4})
        several = card_several.SeveralAtOnce.here(own, torch, "cpu", says_so)
        assert sorted(several.each_by_matrices) == [4]
        assert torch.equal(several.runs_ended(held, *given, card_fused.FREE, chose), own.runs_ended(held, *given, card_fused.FREE, chose)) and several.went == {"each by matrices": 1}

    class LaysNothing:
        each_by_matrices = {4: (None, spec, lambda tensors, numbers: [tensor.fill_(0) for tensor in tensors[1:]])}

    for maker, told in ((Compiles(sums=wrong_sums), "are not those of the kernel a position at a time"), (Compiles(lays=LaysNothing), "are not those of the laying by the library's steps")):
        with pytest.warns(UserWarning, match=told):
            several = card_several.SeveralAtOnce.here(own, torch, "cpu", maker, each_by_matrices=True)
        assert several.each_by_matrices == {}
        assert torch.equal(several.runs_ended(held, *given, card_fused.FREE, chose), own.runs_ended(held, *given, card_fused.FREE, chose)) and not several.went


def test_six_bit_runs_by_their_own_kernel_give_what_a_position_at_a_time_gives_at_every_edge():
    """The kernel six-bit runs have of their own for several positions (``card_several.SIXES``), given weights
    packed by hand so that every edge of making them signed bytes is met in every place of a word: six bits of 0,
    31, 32 and 63 (the least, either side of nothing, the most), each kind beside each other in one word, rows of
    any bits; scales of a run at their least and most, a row's scale of either sign; values at their most of either
    sign, and the largest step the 32-bit product holds; rows of one super-block and of three, with a bias and
    without, every count of positions at once, the last few full and not. The numbers are those the kernel for a
    position at a time gives; and the same as AMD's compiler takes the text, where it runs on this processor."""
    import kernels_on_a_processor
    from fjotur.engines.whole import card_fused, card_several

    made = np.random.default_rng(89)
    own, device = cards_kernels()
    # A super-block as it is packed: 128 bytes of two nibbles (the low four bits of two weights), then 64 of four
    # pairs of bits (the two bits above them). All of one six-bit number: its low nibble twice in a byte, its top pair four times.
    all_of = lambda six: np.concatenate([np.full(128, (six & 15) * 17, dtype=np.uint8), np.full(64, (six >> 4) * 85, dtype=np.uint8)])  # noqa: E731
    edges = [all_of(six) for six in (0, 31, 32, 63)]
    beside = np.concatenate([np.tile(np.array([0x0f, 0xf0, 0x00, 0xff], dtype=np.uint8), 32), np.tile(np.array([0x1b, 0xe4, 0x4e, 0xb1], dtype=np.uint8), 16)])  # unlike neighbours in every word
    tried = 0
    for most in card_several.SIZES:
        several, _ = several_at_once(2, most, (2,))
        as_amd = kernels_on_a_processor.several_here(torch, 2, most, of_their_own=(2,), as_amd=True) if device == "cpu" else None
        for blocks in (1, 3):
            rows = len(edges) + 1 + 3
            small = made.integers(0, 256, (rows, blocks, 192), dtype=np.uint8)
            for row, block in enumerate([*edges, beside]):
                small[row] = block
            scale = made.integers(-128, 128, (rows, blocks * 16), dtype=np.int8)
            scale[0], scale[3], scale[1, ::2], scale[1, 1::2] = -128, 127, -128, 127
            block_scale = made.integers(-(1 << 15), 1 << 15, (rows, blocks), dtype=np.int32)
            block_scale[0], block_scale[3] = (1 << 15) - 1, -(1 << 15)
            for biased in (False, True):
                held = {"runs": {"kind": 2, "small": torch.from_numpy(small.reshape(rows, -1)).to(device), "run.scale": torch.from_numpy(scale).to(device),
                                 "block.scale": torch.from_numpy(block_scale).to(device)},
                        "by": torch.from_numpy(made.integers(8, 24, rows)).to(device)}
                if biased:
                    held["b"] = torch.from_numpy(made.integers(-(1 << 30), 1 << 30, rows)).to(device)
                for positions in sorted({max(2, most - 1), most, most + 1, 2 * most + 3}):
                    values = made.integers(-127, 128, (positions, blocks * 256), dtype=np.int8)
                    steps = made.integers(1, 260, (positions, blocks * 8))
                    values[0], steps[0] = 127, card_several.STEP_UNDER[2] - 1  # against the rows of 0 (-32) and 63 (31) with a scale of -128 and 127: the largest products
                    values[-1], steps[-1] = -127, card_several.STEP_UNDER[2] - 1
                    given = [torch.from_numpy(values).to(device), torch.from_numpy(steps).to(device), torch.zeros((positions, blocks * 8), dtype=torch.int64, device=device)]
                    for limit in (card_fused.FREE, integer_spec.TOP):
                        got = several.runs_ended(held, *given, limit)
                        assert torch.equal(got, own.runs_ended(held, *given, limit)), (most, blocks, biased, positions, limit)
                        assert as_amd is None or torch.equal(as_amd.runs_ended(held, *given, limit), got), ("as AMD's compiler takes it", most, blocks, biased, positions, limit)
                        tried += 1
    assert tried == (4 * len(card_several.SIZES) - 1) * 2 * 2 * 2


def test_a_compiler_that_turns_a_kinds_own_kernel_away_leaves_the_kernel_for_every_kind():
    """Where the card's compiler makes the kernel for every kind of run and not the one a kind has of its own, the
    first is used for that kind too, and a word says so, and another kind keeps its own; where it does not make
    the one for every kind, the kernels for a position at a time are handed back as they were; a maker whose cards
    use no kernel of a kind's own has none compiled; a kind that has none is turned away."""
    from fjotur.engines.whole import card_several

    class Compiles:
        positions_at_once, kinds_of_their_own = {}, frozenset({2, 3})
        by_matrices, kinds_by_matrices = {}, frozenset()  # (no kernel for a matrix instruction: what a maker says where it has none)
        each_by_matrices, kinds_each_by_matrices = {}, frozenset()

        def __init__(self, turned_away=()):
            self.turned_away, self.asked = turned_away, []

        def compile_kernel(self, text, name):
            self.asked.append(name)
            assert f" {name}(" in text
            if any(f" {unwanted}" in text for unwanted in self.turned_away):  # (by what it is handed, whatever it is asked for out of it)
                raise RuntimeError(f"no {name} here")
            return lambda **given: None

    own = object()
    both = Compiles()
    assert sorted(card_several.SeveralAtOnce.here(own, torch, "cpu", both).of_their_own) == [2, 3]
    assert both.asked == [f"{kind}_of_{size}" for kind in ("runs", "sixes", "bytes") for size in card_several.SIZES]
    one = Compiles(("bytes_of_",))
    with pytest.warns(UserWarning, match=r"runs of kind 3 \(bytes\) could not be made"):
        several = card_several.SeveralAtOnce.here(own, torch, "cpu", one)
    assert isinstance(several, card_several.SeveralAtOnce) and sorted(several.of_their_own) == [2] and several.own is own
    with pytest.warns(UserWarning, match="kept in runs could not be made"):
        assert card_several.SeveralAtOnce.here(own, torch, "cpu", Compiles(("runs_of_",))) is own
    said_not, asked_not = Compiles(), Compiles()
    said_not.kinds_of_their_own = frozenset()
    assert not card_several.SeveralAtOnce.here(own, torch, "cpu", said_not).of_their_own and all(name.startswith("runs") for name in said_not.asked)
    assert not card_several.SeveralAtOnce.here(own, torch, "cpu", asked_not, of_their_own=()).of_their_own
    assert sorted(card_several.SeveralAtOnce.here(own, torch, "cpu", said_not, of_their_own=(3,)).of_their_own) == [3]
    with pytest.raises(ValueError, match="kernel of their own"):
        card_several.SeveralAtOnce(own, lambda *given: None, torch, "cpu", of_their_own={0: lambda *given: None})


@pytest.mark.parametrize("exported_in_runs", [False], indirect=True, ids=["scores against the token table"])
@pytest.mark.parametrize("number", range(len(SUMMED)), ids=[kind.name.split(":")[0] for kind in SUMMED])
def test_the_cards_kernel_sums_each_position_against_runs_of_its_own(exported_in_runs, number, monkeypatch):
    """The same kernel told which of several matrices kept one under another each position is summed against (a
    layer's experts): every kind, one position and several, the last matrix among them, rows of two super-blocks
    that do not fill the last block of threads, with and without a limit. Each position's sums are the
    reference's product of its matrix alone."""
    from fjotur.engines.whole import card_fused

    monkeypatch.setattr("fjotur.engines.whole.card.refuse_unless_sized", lambda *given: None)  # (single matrices of a size of their own: no model's)
    kind = runs.KINDS[number]
    own, device = cards_kernels()
    names = ("0.gate", "1.gate", "0.up", "1.up")
    arrays = {key: value for key, value in exported_in_runs.items() if not key.startswith(tuple(name + "." for name in names))}
    rows, cols = 12, 512
    made = np.random.default_rng(67)
    for name in names:
        arrays.update({f"{name}.{what}": value for what, value in runs_at_their_most(kind, rows, cols, made).items()})
    reference = integer_spec.Reference(arrays)
    model = cards_core("on a card, step by step" if device == "cuda" else "step by step").open(arrays)
    held = model._product(names, 3, False)
    assert held["rows"] == rows and held["runs"]["small"].shape[0] == len(names) * rows
    for positions in (1, 5):
        x = made.integers(-32767, 32768, (positions, cols))
        x[0], x[-1, cols // 2:] = 32767 * np.where(np.arange(cols) % 2, -1, 1), 0
        which = made.integers(0, len(names), positions)
        which[0] = len(names) - 1
        values, steps, offs = given_to_the_kernel(model, x, device)
        for limit in (None, integer_spec.TOP):
            with torch.no_grad():
                want = np.concatenate([reference.product(torch.from_numpy(x[at:at + 1]), *names[one].split("."), 3, 0, limit).numpy() for at, one in enumerate(which)])
            got = own.runs_ended(held, values, steps, offs, card_fused.FREE if limit is None else limit, torch.from_numpy(which).to(device)).cpu().numpy()
            assert np.array_equal(got, want), (kind.name, positions, limit)


@pytest.mark.parametrize("number", [0, 1], ids=["4 bits", "5 bits"])
def test_the_cards_kernel_takes_each_weight_of_four_and_five_bits_where_it_lies(number):
    """The kernel's sums against weights of four and of five bits a weight, set against the weights multiplied out
    one by one (``runs.multiplied_out``) and nothing else: no bias, no shift and no limit, so that a sum is given
    as it was added up. Rows of two super-blocks; of five bits, each row with the fifth bit of one weight alone
    set, every weight of a super-block in turn, in the first super-block and in the second (and a row with all of
    them set, and one with none); every run with a scale, an offset and a step of its own, the scales and the
    super-blocks' of either sign and some nothing; values at the ends of 16 bits among them. The first 1, 7, 8,
    9, 63, 64 and 65 rows (blocks of threads not full, full, and one row more), and positions each against one
    of four such matrices kept one under another, not in order and some the same."""
    from fjotur.engines.whole import card_fused

    kind = runs.KINDS[number]
    own, device = cards_kernels()
    made = np.random.default_rng(73)
    rows, cols, blocks = 2 * kind.columns + 8, 2 * kind.columns, 2
    small = made.integers(0, 256, (rows, blocks, kind.size)).astype(np.uint8)
    if number == 1:  # the fifth bits lie before the rest: a bit a weight, 32 bytes a super-block
        small[:, :, :32] = 0
        for row in range(2 * kind.columns):
            small[row, row // kind.columns, row % kind.columns // 8] = 1 << row % 8
        small[-8:-4, :, :32] = 255
        told = lambda some: kind.small(np.ascontiguousarray(some).reshape(-1, kind.size)).reshape(len(some), -1).astype(np.int64)  # noqa: E731
        without = small.copy()
        without[:, :, :32] = 0
        more = told(small) - told(without)  # (one weight alone is 16 more than without, a different one each row)
        assert set(np.unique(more).tolist()) == {0, 16} and (np.count_nonzero(more[:2 * kind.columns], axis=1) == 1).all()
        assert sorted(np.argmax(more[:2 * kind.columns], axis=1).tolist()) == list(range(2 * kind.columns))
    scale = made.integers(-128, 128, (rows, blocks * kind.runs))
    scale[:, ::5], scale[1::3, 3] = 0, -128
    offset = made.integers(0, 256, (rows, blocks * kind.runs))
    offset[:, 2::7], offset[2::3, 1] = 0, 255
    D, Dm = (made.integers(-1000, 1001, (rows, blocks)) for _ in range(2))
    D[4::9], Dm[5::9] = 0, 0
    assert int((np.abs(D)[:, :, None] * np.abs(scale).reshape(rows, blocks, -1) * kind.most + np.abs(Dm)[:, :, None] * offset.reshape(rows, blocks, -1)).max()) <= runs.WIDE
    weights = runs.multiplied_out(kind, small.reshape(rows, -1), D, Dm, scale, offset)
    assert weights.shape == (rows, cols)
    as_held = lambda value, dtype: torch.from_numpy(np.ascontiguousarray(value).astype(dtype)).to(device)  # noqa: E731
    held = {"runs": {"kind": number, "small": as_held(small.reshape(rows, -1), np.uint8), "run.scale": as_held(scale, np.int8), "run.less": as_held(offset, np.int16),
                     "block.scale": as_held(D, np.int32), "block.less": as_held(Dm, np.int32)},
            "by": torch.zeros(rows, dtype=torch.int64, device=device), "rows": rows}
    said = torch.zeros(1, dtype=torch.int64, device=device)
    for positions in (1, 6):
        most = np.stack([made.permutation(32767 // (1 + 2 * np.arange(cols // 32))) for _ in range(positions)]).repeat(32, axis=1)  # (a step of its own a run)
        x = made.integers(-most, most + 1)
        x[:, ::32] = most[:, ::32]
        x[0, 1::3], x[-1, 5], x[-1, 40] = 0, -32768, 32767
        narrow, step = integer_spec.narrowed(torch.from_numpy(x), 32)
        assert len(set(step[0].tolist())) >= cols // 32 - 4
        want = (narrow * step).numpy() @ weights.T
        values, steps, offs = own.narrowed(torch.from_numpy(x).to(device), cols // 32, 32, said)
        for first in (1, 7, 8, 9, 63, 64, 65, rows):
            got = own.runs_ended(its_first_rows(held, first), values, steps, offs, card_fused.FREE).cpu().numpy()
            assert np.array_equal(got, want[:, :first]), (kind.name, positions, first, np.argwhere(got != want[:, :first])[:4].tolist())
        each = rows // 4
        which = np.array([3, 0, 3, 1, 2, 0][:positions])
        got = own.runs_ended({**held, "rows": each}, values, steps, offs, card_fused.FREE, torch.from_numpy(which).to(device)).cpu().numpy()
        assert np.array_equal(got, np.stack([want[at, one * each:(one + 1) * each] for at, one in enumerate(which)])), (kind.name, positions)
    assert said.item() == 0


@pytest.mark.parametrize("name", ["runs of 16", "runs of 24", "one run, mixed by 32"])
def test_the_cards_kernel_sums_each_position_against_bytes_of_its_own(exported, name):
    """And the kernel that reads weights kept as bytes so: several matrices as one product, each position against
    its own, the values in runs (rows filled out to whole pieces, the last run not full) and mixed, with and
    without a limit."""
    from fjotur.engines.whole import card, card_fused

    own, device = cards_kernels()
    arrays = exported[name]
    reference, model = integer_spec.Reference(arrays), card.Card(device, kept=None, weights="bytes", fused=False).open(arrays)
    names = ("0.gate", "1.gate", "0.up", "1.up")
    held, t = model._product(names, 14, False), model.card.t
    runs_, all_rows, wide = held["bytes"].shape
    assert all_rows == len(names) * held["rows"] and wide % card.PIECE == 0
    made = np.random.default_rng(71)
    for positions in (1, 5):
        x = made.integers(-32767, 32768, (positions, WIDTH))
        x[0] = 32767 * np.where(np.arange(WIDTH) % 2, -1, 1)
        which = made.integers(0, len(names), positions)
        which[0] = len(names) - 1
        narrow, step = model._narrowed(t.from_numpy(x).to(device))
        values = t.nn.functional.pad(narrow.to(t.int8), (0, wide - narrow.shape[-1])).contiguous()
        for limit in (None, integer_spec.TOP):
            with torch.no_grad():
                want = np.concatenate([reference.product(torch.from_numpy(x[at:at + 1]), *names[one].split("."), 14, 0, limit).numpy() for at, one in enumerate(which)])
            got = own.product_of_each(held, values, step.reshape(runs_, positions).contiguous(), t.from_numpy(which).to(device), card_fused.FREE if limit is None else limit)
            assert np.array_equal(got.cpu().numpy(), want), (name, positions, limit)


@pytest.mark.parametrize("exported_in_runs", [False], indirect=True, ids=["scores against the token table"])
def test_a_cards_kernels_give_the_same_whichever_way_their_threads_take_turns(exported_in_runs):
    """The card's kernels run on this processor give the same whether a block's threads take turns on one thread
    of the system or are a thread of the system each: one whose threads hand each other numbers (the sums against
    runs), and one whose threads wait for each other (a head's matrix, kept by two jobs over two calls)."""
    import kernels_on_a_processor

    from fjotur.engines.whole import card_fused

    in_one, real = (kernels_on_a_processor.here(torch, turns) for turns in kernels_on_a_processor.TURNS)
    made = np.random.default_rng(61)
    arrays, replaced = products_at_their_most(exported_in_runs, runs.KINDS[0], made)
    model = cards_core("step by step").open(arrays)
    model.hold(0)
    for short, (rows, cols, _, _) in replaced.items():
        held = its_first_rows(model.kept[0][short], 9)
        given = given_to_the_kernel(model, made.integers(-32767, 32768, (2, cols)), "cpu")
        one, other = (own.runs_ended(held, *given, card_fused.FREE) for own in (in_one, real))
        assert torch.equal(one, other) and bool(one.any()), short
    generator = torch.Generator().manual_seed(8)
    k, q = (torch.randint(-32767, 32768, (6, 2, 8), generator=generator) for _ in range(2))
    v = torch.randint(-integer_spec.STREAM, integer_spec.STREAM + 1, (6, 2, 4), generator=generator)
    written, keeps = torch.randint(0, 2**16 + 1, (6, 2), generator=generator), torch.randint(0, 2**31, (6, 2), generator=generator)
    one, other = (kernels_matrix(own, "cpu", k, q, v, written, keeps, 5, (2, None), jobs=2) for own in (in_one, real))
    assert all(torch.equal(mine, theirs) for a_job, another in zip(one, other) for mine, theirs in zip(a_job, another))
    assert all(torch.equal(mine, theirs) for mine, theirs in zip(one[0], integer_spec.a_position_at_a_time(k, q, v, written, keeps, 5)))


@pytest.mark.parametrize("exported_in_runs", [False], indirect=True, ids=["scores against the token table"])
def test_a_cards_kernels_are_text_amds_compiler_takes_and_give_the_same_there(exported, exported_in_runs, monkeypatch):
    """AMD's cards compile the same kernels with a compiler that has no product of four pairs of bytes in one
    word and takes the mask of the threads that hand each other numbers only as 64 bits. Taken that way (as far
    as its headers say; no card of AMD's has compiled them), the text compiles and the sums against runs are
    the same: against runs of every kind, and against weights kept as bytes, as the reference gives them."""
    import kernels_on_a_processor

    as_amd, whose = kernels_on_a_processor.here(torch, as_amd=True), kernels_on_a_processor.here
    monkeypatch.setattr(kernels_on_a_processor, "here", lambda t, *more, **said: as_amd if not more and not said else whose(t, *more, **said))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # (where there is a card too: this is of the text on a processor)
    assert cards_kernels()[0] is as_amd
    for number in range(len(SUMMED)):
        test_the_cards_kernel_sums_positions_against_runs_as_the_reference_does(exported_in_runs, number)
    for name in ("runs of 16", "runs of 24", "one run, mixed by 32"):
        test_the_cards_kernel_sums_each_position_against_bytes_of_its_own(exported, name)


def test_the_kernel_made_from_text_that_sums_byte_products_gives_the_same_as_either_makers_compiler_reads_it(tmp_path, monkeypatch):
    """The kernel a card makes from text for sums of byte products (``card_fused``'s ``dotted``) has the product of
    four pairs of bytes as one word, which NVIDIA's compiler has and AMD's has not: AMD's maker says it before the
    text. The text each maker hands on to be made a kernel, compiled here (no stand-in runs the kernels made from
    text), gives the sums multiplied out a byte at a time, bytes of either sign and the largest among them."""
    import subprocess

    from torch.cuda import jiterator

    from fjotur.engines import makers
    from fjotur.engines.whole import card, card_fused

    monkeypatch.setattr(jiterator, "_create_jit_fn", lambda code, **named: code)  # (what would be made a kernel: its text)
    piece, (results, named, text) = card.PIECE, card_fused.KERNELS["dotted"]
    main = r"""
int main() {
    const long long runs = 3, rows = 5, positions = 4, wide = PIECE * 3;
    static signed char w[3 * 5 * PIECE * 3], x[3 * 4 * PIECE * 3];
    unsigned seed = 12345;
    for (auto& one : w) { seed = seed * 1103515245u + 12345u; one = (signed char)(seed >> 16); }
    for (auto& one : x) { seed = seed * 1103515245u + 12345u; one = (signed char)(seed >> 16); }
    w[0] = -128; x[0] = -128; w[1] = 127; x[1] = -128;
    long long all = 0;
    for (long long run = 0; run < runs; run++) for (long long row = 0; row < rows; row++) for (long long position = 0; position < positions; position++) for (long long piece = 0; piece < 3; piece++) {
        const long long got = dotted<long long>(position, run, row, piece, (long long)w, (long long)x, rows, wide, positions);
        long long want = 0;
        for (int i = 0; i < PIECE; i++) want += (int)w[(run * rows + row) * wide + piece * PIECE + i] * (int)x[(run * positions + position) * wide + piece * PIECE + i];
        if (got != want) { printf("differs at %lld %lld %lld %lld: %lld, not %lld\n", run, row, position, piece, got, want); return 1; }
        all = all * 31 + got;
    }
    printf("%lld\n", all);
    return 0;
}
""".replace("PIECE", str(piece))
    nvidias_word = """static inline int __dp4a(int a, int b, int sum) {
    for (int i = 0; i < 4; i++) sum += (int)(signed char)(a >> (8 * i)) * (int)(signed char)(b >> (8 * i));
    return sum;
}
"""
    compiler, _, system, _ = core.compiling()
    said = []
    for maker, has in ((makers.Nvidia(torch), nvidias_word), (makers.Amd(torch), "")):
        handed_on = maker.kernel_from_text(text, results, named)
        assert ("__dp4a(a, b, sum)" in handed_on) == (maker.name == "amd")  # (only AMD's is told what the word means)
        (tmp_path / "dotted.cpp").write_text("#include <cstdio>\ntypedef long long whole;\n" + has + handed_on + main)
        subprocess.run([*compiler[:-1], "c++", "-std=c++17", "-O1", "-o", str(tmp_path / "dotted.exe"), str(tmp_path / "dotted.cpp"), *system], check=True)
        ran = subprocess.run([str(tmp_path / "dotted.exe")], capture_output=True, text=True)
        assert ran.returncode == 0, ran.stdout
        said.append(ran.stdout)
    assert said[0] == said[1] and said[0].strip() not in ("", "0")


def test_a_cards_kernels_give_the_same_on_a_card_whose_threads_work_together_in_64s(exported_in_runs):
    """The kernels were written on cards where 32 threads work together, and take a row among 32 or among a few.
    Another maker's card may have 64 work together, so that a thread can be handed a number from the next row's
    threads: the sums against runs are the same there, since a row's threads only use what was handed on among
    themselves. (Where only 16 work together the sums of a kind whose row is taken among 32 are others, so this
    would see a kernel that went by more than its own 32; a kind whose row is taken among a few gives the same
    there too.)"""
    import kernels_on_a_processor

    from fjotur.engines.whole import card_fused, card_own

    by_32, by_64, by_16 = (kernels_on_a_processor.here(torch, lanes=lanes) for lanes in (32, 64, 16))
    made = np.random.default_rng(67)
    for number in (0, 1, 2):
        arrays, replaced = products_at_their_most(exported_in_runs, runs.KINDS[number], made)
        model = cards_core("step by step").open(arrays)
        model.hold(0)
        differs = False
        for short, (rows, cols, _, _) in replaced.items():
            held = its_first_rows(model.kept[0][short], 9)
            given = given_to_the_kernel(model, made.integers(-32767, 32768, (2, cols)), "cpu")
            one, other, few = (own.runs_ended(held, *given, card_fused.FREE) for own in (by_32, by_64, by_16))
            assert torch.equal(one, other) and bool(one.any()), (number, short)
            differs = differs or not torch.equal(one, few)
        assert differs == (number not in card_own.FEW_KINDS), number


def test_a_model_with_a_longer_table_of_turnings_is_the_same_model(tmp_path, lib, pool):
    """How long a text a model's table of turnings is for changes nothing else of the model: written for more
    positions, every other array is the same and the shorter table is the start of the longer; a file already
    written is given the longer table without being made again, and is then the file that would have been
    written so. A text longer than the shorter table is read by the longer one's model, and refused by the other."""
    import integer_spec_large

    random_weights(tmp_path)
    texts = [tokens(40, seed) for seed in range(10, 16)]
    made = {}
    for positions in (64, 200):
        torch.manual_seed(0)
        made[positions] = integer_spec.whole_numbers(integer_model.Model(tmp_path), texts, run=16, positions=positions)[0]
    short, long = made[64], made[200]
    assert short["cos"].shape == (64, 32) and long["cos"].shape == (200, 32) and integer_spec.POSITIONS == 2048
    assert set(short) == set(long) and all(np.array_equal(short[key], long[key]) for key in short if key not in ("cos", "sin"))
    assert np.array_equal(long["cos"][:64], short["cos"]) and np.array_equal(long["sin"][:64], short["sin"]) and long["sin"][64:].any()
    np.savez(tmp_path / "short.npz", **short)
    integer_spec_large.longer(integer_model.Model(tmp_path), tmp_path / "short.npz", tmp_path / "longer.npz", 200)
    again = np.load(tmp_path / "longer.npz")
    assert again.files == list(short) and integer_spec.digest_of(again) == integer_spec.digest_of(long) != integer_spec.digest_of(short)
    # (The tables follow from what the model says of itself: without its weights the file comes out the same, byte for byte.)
    said = integer_model.Said(json.loads((tmp_path / "config.json").read_text(encoding="utf-8")))
    integer_spec_large.longer(said, tmp_path / "short.npz", tmp_path / "by_config.npz", 200)
    assert (tmp_path / "by_config.npz").read_bytes() == (tmp_path / "longer.npz").read_bytes()
    other = dict(short, cos=short["cos"] + 1)
    np.savez(tmp_path / "other.npz", **other)
    with pytest.raises(SystemExit, match="is not this model's"):
        integer_spec_large.longer(integer_model.Model(tmp_path), tmp_path / "other.npz", tmp_path / "refused.npz", 200)
    text = tokens(150, 7)
    with torch.no_grad():
        want = integer_spec.Reference(long).forward(text, at=list(range(150))).numpy()
    model = core.Whole(again, lib, 1, room=160, pool=pool)
    assert np.array_equal(model.part(core.Job(model, 160), tokens=text, wanted=150, scores=True)[1], want)
    assert core.Whole(short, lib, 1, room=160, pool=pool).model.positions == 64


def test_several_texts_a_layer_at_a_time_are_each_texts_own_reading(tmp_path):
    """The reading of the original and the reference can each take several texts through the model once, every
    text through a layer before any goes on: each text's scores are the ones it gets read by itself, and what
    the original's reading records at every site is recorded in the same order, so that the whole-number model
    made from it is the same. A model whose weights are read as they are asked for reads each layer's once."""
    random_weights(tmp_path)
    texts = [tokens(length, seed) for seed, length in enumerate((40, 7, 23, 1))]
    plain = integer_model.How("as the library computes it")
    with torch.no_grad():
        model = integer_model.Model(tmp_path)
        alone = [model.forward(text, plain) for text in texts]
        together = model.forward_each(texts, plain)
        assert all(torch.equal(mine, theirs) for mine, theirs in zip(together, alone))
        at = [0]
        assert all(torch.equal(mine, model.forward(text, plain, at=at)) for mine, text in zip(model.forward_each(texts, plain, at=at), texts))
        # what is recorded at a site is drawn by each text's own generator: the same whatever order the texts come in,
        # and not what reading them one after another draws
        recorded = {}
        for way, order in (("each", (0, 1, 2, 3)), ("each, the other way round", (3, 2, 1, 0)), ("one after another", None)):
            model = integer_model.Model(tmp_path)
            model.recording = True
            torch.manual_seed(5)
            if order is None:
                [model.forward(text, plain) for text in texts]
            else:
                model.forward_each([texts[number] for number in order], plain)
            recorded[way] = {site: torch.cat(kept) for site, kept in model.samples.items()}
        first, turned, apart = recorded.values()
        assert first.keys() == turned.keys() == apart.keys() and all(len(first[site]) == len(apart[site]) for site in first)
        assert all(torch.equal(first[site].sort().values, first[site].sort().values) for site in first)
        assert any(not torch.equal(first[site], apart[site]) for site in first)
        made = []
        for a_layer_at_a_time in (True, True, False):
            torch.manual_seed(0)
            made.append(integer_spec.whole_numbers(integer_model.Model(tmp_path), [tokens(40, seed) for seed in range(10, 16)], run=16, a_layer_at_a_time=a_layer_at_a_time)[0])
        assert integer_spec.digest_of(made[0]) == integer_spec.digest_of(made[1]), "written again the same way, a model is the same file"
        assert all(abs(int(made[0][key][n]) - int(made[2][key][n])) <= 1 for key in ("q.f", "gate.f", "down_in.f", "resid.f") for n in range(len(made[2][key]))), "the grids chosen either way are a bit apart at most"
        torch.manual_seed(0)
        arrays = integer_spec.whole_numbers(integer_model.Model(tmp_path), [tokens(40, seed) for seed in range(10, 16)], run=16)[0]
        reference = integer_spec.Reference(arrays)
        assert all(torch.equal(mine, reference.forward(text)) for mine, text in zip(reference.forward_each(texts), texts))
        # read as they are asked for, with room for one layer's weights and not for the model's: taken a layer at a time
        # each tensor is read once for all the texts; text after text, once for every text
        read = []
        source = integer_model.Files(tmp_path)
        counted = type("Counted", (), {"said": source.said, "shapes": source.shapes, "heads_out": source.heads_out, "read": lambda self, name: (read.append(name), source.read(name))[1], "rows": lambda self, name, which: source.rows(name, which), "blocks": lambda self, name: None})()
        a_layer = 8 * sum(math.prod(shape) for name, shape in source.shapes.items() if name.startswith("layers.0."))
        assert a_layer < 1_200_000 < 8 * sum(math.prod(shape) for shape in source.shapes.values())
        model = integer_model.Model(counted, room=1_200_000)
        each = model.forward_each(texts, plain)
        assert all(torch.equal(mine, theirs) for mine, theirs in zip(each, alone))
        layered = [name for name in read if name.startswith("layers.")]
        assert len(layered) == len(set(layered)) == 24, "a layer's tensors were read more than once"
        del read[:]
        [model.forward(text, plain) for text in texts]
        assert len([name for name in read if name.startswith("layers.")]) == 24 * len(texts)


@pytest.mark.parametrize("how", ["memory where it lies", "memory where it lies, step by step"] + (["recorded", "on a card, step by step"] if torch.cuda.is_available() else []))
def test_layers_of_two_kinds_with_a_mixture_of_experts_are_the_references_on_a_cards_core(exported_two_kinds_mixture, how):
    """The models with layers of two kinds that are mixtures of experts, on a card's core: layers that keep a
    matrix and layers of attention with a gate, each with a router, six experts and one every position goes
    through, its values mixed."""
    _, arrays = exported_two_kinds_mixture
    model = cards_core(how).open(arrays)
    assert (model.experts, model.chosen, model.shared, model.mix, model.kinds) == (6, 2, True, 8, [2, 2, 2, 1] * 2)
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(arrays), how, sizes=(1, 3, 56), split=3)


@pytest.mark.parametrize("how", ["memory where it lies", "memory where it lies, step by step"] + (["recorded", "on a card, step by step"] if torch.cuda.is_available() else []))
def test_a_mixture_of_experts_kept_in_runs_is_the_references_on_a_cards_core(tmp_path, how):
    """A model with layers of two kinds and a mixture of experts made from a GGUF file, on a card's core: every
    expert's gate, up and down stay packed there as the file has them, all the experts' of a kind as one
    product, and each position is summed against its own experts' rows of it."""
    a_model_with_layers_of_two_kinds(tmp_path, experts=6, as_given_out=True, value_heads=4, value_wide=32, inner=(32, 64))
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "model.gguf")), said)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(source), [tokens(150, seed) for seed in range(10, 16)], run=32)[0]
    model = cards_core(how).open(arrays)
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(arrays), how, sizes=(1, 3, 56), split=3)
    held = model.kept[0]["experts"]
    for short in ("gate", "up", "down"):
        packed = sum(arrays[f"0.e{expert}.{short}.small"].nbytes for expert in range(6))
        assert held[short]["runs"]["small"].numel() == packed and held[short]["rows"] == arrays[f"0.e0.{short}.small"].shape[0], short


@pytest.mark.parametrize("number", range(len(SUMMED)), ids=[kind.name.split(":")[0] for kind in SUMMED])
def test_a_card_sums_each_position_against_a_matrix_of_its_own_kept_in_runs(exported_in_runs, number, monkeypatch):
    """The same of matrices kept in runs, every kind: several as one product, their rows still packed, rows whose
    every number is the largest its array can hold among them, against values at their largest."""
    monkeypatch.setattr("fjotur.engines.whole.card.refuse_unless_sized", lambda *given: None)  # (single matrices of a size of their own: no model's)
    kind = runs.KINDS[number]
    names = ("0.gate", "1.gate", "0.up", "1.up")
    arrays = {key: value for key, value in exported_in_runs.items() if not key.startswith(tuple(name + "." for name in names))}
    rows, cols = 48, 256
    made = np.random.default_rng(59)
    for name in names:
        arrays.update({f"{name}.{what}": value for what, value in runs_at_their_most(kind, rows, cols, made).items()})
    reference, model = integer_spec.Reference(arrays), cards_core("step by step").open(arrays)
    x = made.integers(-32767, 32768, (9, cols))
    x[0], x[1], x[2] = 32767, -32767, 32767 * np.where(np.arange(cols) % 2, -1, 1)
    each_against_a_matrix_of_its_own(model, reference, names, 0, x, made.integers(0, len(names), len(x)), None)
    assert model._product(names, 0, False)["runs"]["small"].numel() == sum(arrays[name + ".small"].nbytes for name in names)


def test_a_mixture_of_experts_kept_in_runs_is_the_references(tmp_path, lib, pool):
    """A model with layers of two kinds and a mixture of experts made from a GGUF file: every expert's gate, up and
    down, and those of the expert every position goes through, are kept in runs as the file has them (the router
    and the row that expert is counted by, which the file keeps in floating point, in runs of 32 columns of 8 bits
    a weight, each with a scale of its own: nearer the file's than 8 bits a row), and every step of every layer
    on the processor's core is the reference's, with and without its vector instructions."""
    a_model_with_layers_of_two_kinds(tmp_path, experts=6, as_given_out=True, value_heads=4, value_wide=32, inner=(32, 64))
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of_two_kinds(tmp_path, tmp_path / "model.gguf")), said)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(source), [tokens(150, seed) for seed in range(10, 16)], run=32)[0]
    assert arrays["moe"].tolist() == [6, 2, 0, 1] and {"0.e0.gate.runs", "3.e5.down.runs", "0.shared.up.runs", "0.q.runs", "3.let.runs"} <= set(arrays)
    assert "0.route.w" not in arrays and arrays["0.route.runs"].tolist() == [3] and arrays["0.share.runs"].tolist() == [3]
    # ... and the router as written is within a 254th of each 32 weights' largest of the file's own
    router, written = source.read("layers.0.mlp.gate.weight" if "layers.0.mlp.gate.weight" in source.shapes else next(name for name in source.shapes if name.startswith("layers.0.") and name.endswith(("router.weight", "gate.weight")) and source.shapes[name][0] == 6)), runs.weights_of(arrays, "0.route")
    mine = torch.from_numpy(written.astype(np.float64)) / 2.0 ** torch.from_numpy(arrays["0.route.f"].astype(np.float64))[:, None]
    assert float((mine - router.to(torch.float64)).abs().max()) <= float(router.abs().max()) / 254 * 1.02 and float((mine - router).norm() / router.norm()) < 0.01
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):  # (an expert's products too go the way, with however many positions chose it)
        model = loaded(arrays, lib, pool, way, handle, from_=1)
        in_runs = way.name if way and way.runs else "own"
        assert model.experts == 6 and model.shared and model.goes["0.e3.gate"] == in_runs and model.goes["0.route"] == in_runs
        for piece in [*range(model.layers), "table", "scores"]:
            assert model.held(piece) == model.room_for(piece) > 0, piece
        model.tally()
        results = engine.checked(model, arrays, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"
        assert {how for how, count in model.tally().items() if count} == set(model.goes.values())
    plain = loaded(arrays, engine.build(plain=True), None)
    results = engine.checked(plain, arrays, reference, SHORT, LONG[:120] + LONG[:180], threads=(1, 2))
    assert not [what for what, same in results if not same]


@pytest.fixture(scope="module")
def exported_from_three_and_four_bits(tmp_path_factory):
    """A mixture of experts whose file keeps every expert's down 3 bits a weight (16 runs of 16 to a block) and its
    gate and up 4 bits less 8 (runs of 32, which no core sums as they lie: read into the kind of 8 bits, which
    holds the same small numbers and scales). As whole numbers."""
    directory = tmp_path_factory.mktemp("three_and_four_bits")
    a_model_with_layers_of_two_kinds(directory, experts=6, as_given_out=True, value_heads=4, value_wide=32, inner=(256, 64))
    said = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    kinds = {"experts.down_proj.weight": "Q3_K", "experts.gate_proj.weight": "Q4_0", "experts.up_proj.weight": "Q4_0"}
    file = gguf.File(a_gguf_of_two_kinds(directory, directory / "model.gguf", kinds=kinds))
    assert [file.tensors[f"blk.0.ffn_{short}_exps.weight"][:2] for short in ("down", "gate", "up")] == [("Q3_K", (6, 64, 256)), ("Q4_0", (6, 256, 64)), ("Q4_0", (6, 256, 64))]
    torch.manual_seed(0)
    with torch.no_grad():
        return integer_spec.whole_numbers(integer_model.Model(gguf.AsItsOriginal(file, said)), [tokens(150, seed) for seed in range(10, 16)], run=32)[0]


def test_experts_a_file_keeps_in_three_bits_and_in_four_are_the_references(exported_from_three_and_four_bits, lib, pool):
    """... every step of every layer on the processor's core is the reference's, every way of taking the sums, with
    and without its vector instructions; the small numbers written are the file's (-4..3 and -8..7), the 3-bit
    ones packed as the file packs them."""
    arrays = exported_from_three_and_four_bits
    assert [arrays[f"0.e5.{short}.runs"].tolist() for short in ("down", "gate", "up")] == [[4], [3], [3]] and arrays["0.e5.down.small"].shape == (64, 96)
    down, gate = runs.KINDS[4].small(arrays["1.e2.down.small"]), runs.KINDS[3].small(arrays["1.e2.gate.small"])
    assert -4 <= int(down.min()) <= -3 and int(down.max()) == 3 and -8 <= int(gate.min()) <= -7 and int(gate.max()) == 7 and np.abs(arrays["1.e2.down.run.scale"]).max() <= 32
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        model = loaded(arrays, lib, pool, way, handle, from_=1)
        results = engine.checked(model, arrays, reference, SHORT, LONG, threads=THREADS)
        assert not [what for what, same in results if not same], way.name if way else "own"
    plain = loaded(arrays, engine.build(plain=True), None)
    results = engine.checked(plain, arrays, reference, SHORT, LONG[:120] + LONG[:180], threads=(1, 2))
    assert not [what for what, same in results if not same]


@pytest.mark.parametrize("how", ["memory where it lies", "memory where it lies, step by step"] + (["recorded", "on a card, step by step"] if torch.cuda.is_available() else []))
def test_experts_a_file_keeps_in_three_bits_and_in_four_are_the_references_on_a_cards_core(exported_from_three_and_four_bits, how):
    """... and on a card's core, where they stay packed as the file has them."""
    arrays = exported_from_three_and_four_bits
    model = cards_core(how).open(arrays)
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(arrays), how, sizes=(1, 3, 56), split=3)
    held = model.kept[0]["experts"]
    assert all(held[short]["runs"]["small"].numel() == sum(arrays[f"0.e{expert}.{short}.small"].nbytes for expert in range(6)) for short in ("gate", "up", "down"))


def test_a_processors_core_takes_weights_kept_in_runs_where_they_lie_in_the_file(exported_from_three_and_four_bits, tmp_path):
    """Opened from a file, a model's matrices kept in runs are not read into memory of the process's own: their
    arrays of single bytes are the file's pages, in one mapping nothing can write through, and it computes from
    them what it computes from the same numbers read in. A piece let go keeps nothing of them; one held again
    has them there again. From a file that cannot be had so (compressed), everything is read as ever."""
    arrays = exported_from_three_and_four_bits
    path, pressed = tmp_path / "model.npz", tmp_path / "pressed.npz"
    np.savez(path, **arrays)
    np.savez_compressed(pressed, **arrays)
    processor = core.Processor(THREADS, laid=None)

    def answers(model):
        job = model.job(len(LONG) + 8, first=0, last=model.layers)
        for piece in ["table", *range(model.layers), "scores"]:
            model.hold(piece)
        return np.asarray(model.part(job, tokens=LONG, wanted=4, scores=True)[1])

    def lying(model, piece):
        return [value for value in model.kept[piece] if isinstance(value, np.ndarray) and not value.flags.writeable]

    read_in = answers(processor.open(arrays))
    with np.load(path) as opened:
        mapped = processor.open(opened, mapped_from=path)
        assert np.array_equal(answers(mapped), read_in)
        there = lying(mapped, 0)
        small = [value for value in there if value.dtype == np.uint8]
        # every expert's three matrices: their small numbers, and what scales their runs
        assert len(small) >= 3 * 6 and all(value.base is not None and not value.flags.owndata for value in there)
        # (and those of whatever else the layer keeps in runs)
        assert sum(value.nbytes for value in small) >= sum(opened[f"0.e{expert}.{short}.small"].nbytes for expert in range(6) for short in ("gate", "up", "down"))
        assert any(np.array_equal(value, opened["0.e5.down.small"]) for value in small)
        assert mapped.held(0) >= sum(value.nbytes for value in there)  # they are counted with what the piece takes, as ever
        mapped.let_go(0)
        assert 0 not in mapped.kept
        mapped.hold(0)
        assert len(lying(mapped, 0)) == len(there)
    with np.load(pressed) as opened:
        read = processor.open(opened, mapped_from=pressed)
        assert np.array_equal(answers(read), read_in) and not lying(read, 0)
    assert processor.open(arrays).lies is None  # (no file said: nothing to take from where it lies)


def test_a_sites_samples_can_be_kept_to_so_many(tmp_path):
    """Where a model is told how many of a site's samples to keep, a site drawn many times over keeps no more than
    twice as many, the largest value ever seen there among them, and what is drawn after a thinning is thinned
    alike; a grid is still chosen for it. A model told nothing keeps every sample drawn, as before."""
    random_weights(tmp_path)
    kept, free = integer_model.Model(tmp_path), integer_model.Model(tmp_path)
    kept.samples_most = 500
    generator = torch.Generator().manual_seed(4)
    drawn = [torch.randn(30, 100, generator=generator, dtype=torch.float64) * (50.0 if call == 3 else 1.0) for call in range(40)]  # (one call reaches far past the others)
    largest = float(drawn[3].abs().max())
    for model in (kept, free):
        model.recording = True
        for values in drawn:
            model.site("somewhere", 2, values, None)
        model.recording = False
    counts = [sum(len(part) for part in model.samples["somewhere", 2]) for model in (kept, free)]
    assert counts[1] == 40 * 3001 and 500 <= counts[0] <= 1000 + 3001 and 0 < kept.samples_share["somewhere", 2] < 0.02 and not free.samples_share
    assert all(float(torch.cat(model.samples["somewhere", 2]).abs().max()) == largest for model in (kept, free))
    assert abs(kept.grid("somewhere", 2, 16) - free.grid("somewhere", 2, 16)) <= 1


@pytest.fixture(scope="module")
def exported_several_streams_in_runs(tmp_path_factory):
    """The small model of several streams as its GGUF file gives it: weights kept in runs of small whole numbers
    where the file keeps them so, the sums against values in runs of 32 columns. What it reads from a table is
    taken out of the whole numbers written (the same file without those arrays is a model of its own, which every
    core computes), and its attention always looks at more positions than any text here has."""
    import shutil

    from gguf_files import a_gguf_of_several_streams

    directory = tmp_path_factory.mktemp("several_streams_in_runs")
    shutil.copy(SEVERAL_STREAMS / "model.safetensors", directory / "model.safetensors")
    said = {**json.loads((SEVERAL_STREAMS / "config.json").read_text(encoding="utf-8")), "indexer_budget": 512}
    (directory / "config.json").write_text(json.dumps(said), encoding="utf-8")
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of_several_streams(directory, directory / "model.gguf")), said)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(source), [its_tokens(150, seed) for seed in range(10, 16)], run=32)[0]
    assert "table" in arrays and "1.table.rows" in arrays
    return {key: value for key, value in arrays.items() if key != "table" and ".table." not in key and not key.startswith("table.")}


def test_several_streams_kept_in_runs_are_the_references_by_every_way(exported_several_streams_in_runs, lib, pool):
    """The form a real file of such a model has, on the processor's core: some of what mixes the streams kept in
    runs and some as 8-bit rows, as the file keeps them; every step is the reference's, every way of taking the sums."""
    arrays = exported_several_streams_in_runs
    kept = {("runs" if f"hc{place}.{short}.runs" in arrays else "rows") for place in range(9) for short in ("down", "up")}
    assert kept == {"runs", "rows"} and arrays["values.run"].tolist() == [32] and arrays["streams"].tolist() == [4] and "0.e0.gate.runs" in arrays
    reference = integer_spec.Reference(arrays)
    for way, handle in ways_for(lib, arrays):
        results = engine.checked(loaded(arrays, lib, pool, way, handle, from_=1), arrays, reference, its_tokens(24, 1), its_tokens(300, 2), threads=THREADS)
        different = [what for what, same in results if not same]
        assert not different, f"{way.name if way else 'own'}: {different}"


@pytest.mark.parametrize("how", ["memory where it lies", "memory where it lies, step by step"] + (["recorded", "on a card, step by step"] if torch.cuda.is_available() else []))
def test_several_streams_kept_in_runs_are_the_references_on_a_cards_core(exported_several_streams_in_runs, how):
    """... and on a card's core, where such weights stay packed as the file has them."""
    arrays = exported_several_streams_in_runs
    model = cards_core(how).open(arrays)
    read_on_a_card_as_the_reference_reads(model, integer_spec.Reference(arrays), how, sizes=(1, 3, 56), split=3, tokens=its_tokens)
    packed = [f"{layer} {called}.{short}" for layer in range(4) for called in ("first", "second") for short in ("down", "up") if "runs" in model.kept[layer][f"{called}.{short}"]]
    assert packed and len(packed) < 16  # some of what mixes the streams is on the card packed, some laid out as rows


def test_a_table_its_file_keeps_five_bits_a_weight_goes_into_the_model_as_it_lies_and_every_core_reads_it(tmp_path, monkeypatch, capsys, lib, pool):
    """A model whose GGUF file keeps the table 5 bits a weight (rows of whole runs of 32): the model's file has the
    table's bytes as they lie there with a 16-bit whole number a run, written at once or by the large models'
    program; the reference's scores from it are near the original's, and the processor's core, given the table
    mapped from the file, gives the reference's."""
    import integer_spec_large
    from gguf_files import a_gguf_of_several_streams
    from safetensors.torch import load_file, save_file

    from fjotur.engines.whole import table as by_tokens

    held, generator = load_file(SEVERAL_STREAMS / "model.safetensors"), torch.Generator().manual_seed(5)
    wider = [name for name in held if ".ple.ple_embedding.ngram_embedding." in name or name.endswith((".ple.key_proj.weight", ".ple.value_proj.weight"))]
    for name in wider:  # (a head's row twice as wide, 32: the file's runs then hold whole rows)
        held[name] = torch.cat([held[name], torch.randn(held[name].shape, generator=generator).to(held[name].dtype) * held[name].std()], 1)
    save_file(held, tmp_path / "model.safetensors")
    said = {**json.loads((SEVERAL_STREAMS / "config.json").read_text(encoding="utf-8")), "ple_embed_dim": 128, "indexer_budget": 512}
    (tmp_path / "config.json").write_text(json.dumps(said), encoding="utf-8")
    file = a_gguf_of_several_streams(tmp_path, tmp_path / "model.gguf", kinds={"": "F32"}, table="Q5_0")
    opened = gguf.File(file)
    assert opened.tensors["per_layer_token_embd.weight"][:2] == ("Q5_0", (1248, 32))
    texts = {"calibration": [its_text(40, seed, ends=(seed, 30)) for seed in range(10, 14)], "short": its_text(9, 3)}
    (tmp_path / "texts.json").write_text(json.dumps(texts), encoding="utf-8")
    torch.manual_seed(0)
    with torch.no_grad():
        original = integer_model.Model(gguf.AsItsOriginal(opened, said))
        arrays = integer_spec.whole_numbers(original, texts["calibration"], run=32)[0]
    lying, scales, _ = opened.steps("per_layer_token_embd.weight")
    assert "1.table.rows" not in arrays and arrays["1.table.five"].shape == (1248, 1, 20) and np.array_equal(arrays["1.table.five"], lying)
    by, f = arrays["1.table.m"], int(arrays["table.f"][0])
    assert by.dtype == np.int16 and by.shape == (1248, 1) and int((by < 0).sum()) > 400 and np.array_equal(by, np.floor(scales.astype(np.float64) * 2.0 ** (f + 4) + 0.5))
    assert 16384 <= int(np.abs(by).max()) <= 32767  # (the grid is as fine as the largest scale's 16 bits let it be)
    reference = integer_spec.Reference(arrays)
    text = its_text(30, 77, ends=(3, 11))
    with torch.no_grad():
        want, theirs = reference.forward(text, at=list(range(len(text)))), original.forward(text, integer_model.How("as the library computes it"), at=list(range(len(text))))
    gaps = (want.to(torch.float64) / 2.0**integer_spec.LOGIT - theirs).abs() / float(theirs.std())
    assert float(theirs.std()) > 0.05 and float(gaps.median()) < 0.08 and float(gaps.max()) < 0.8, "the whole numbers' scores are not the original's"
    # the large models' program writes the same file, the table's arrays among them
    argv = ["integer_spec_large.py", "--gguf", str(file), "--config", str(tmp_path / "config.json"), "--texts", str(tmp_path / "texts.json"), "--out", str(tmp_path / "large.npz"),
            "--run", "32", "--mix", "0", "--room-gib", str(1 / 128), "--written-from-kib", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    torch.manual_seed(0)
    integer_spec_large.main()
    capsys.readouterr()
    with np.load(tmp_path / "large.npz") as written:
        assert set(written.files) == set(arrays) and all(np.array_equal(written[key], arrays[key]) for key in arrays)
        given = core.table_mapped(written, tmp_path / "large.npz")
        assert sorted(given) == ["1.table.five", "1.table.m"] and all(isinstance(value, np.memmap) for value in given.values())
        rest = {key: written[key] for key in written.files if key not in given}
    model = core.Whole(rest, lib, 1, room=64, pool=pool, table_numbers=given)
    assert np.array_equal(model.read(text, wanted=len(text), scores=True)[1], want.numpy()) and model._by_tokens.way == "five" and model._by_tokens.steps is given["1.table.five"]
    # (a program from before this way of keeping a table knew two names: it says the file was written by a later one)
    with pytest.raises(ValueError, match="written by a later program"):
        by_tokens.said({("1.table.unknown" if key == "1.table.five" else key): value for key, value in arrays.items()})


def test_what_a_pass_reads_from_a_table_is_what_the_reference_reads():
    """The rows a pass reads from a model's table and their numbers, as every core is given them
    (``fjotur.engines.whole.table``): the reference's, for a text with ends of text in it; the same read in pieces,
    each given the tokens just before it, wherever the pieces are cut (on an end of text, just after one, one
    token in); and the same from a table kept in steps of 4 bits as from that table multiplied out."""
    from fjotur.engines.whole import table as by_tokens

    generator = np.random.default_rng(3)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(SEVERAL_STREAMS), [[int(token) for token in generator.integers(8, 150, size=19)] for _ in range(6)], run=16)[0]
    reference, said = integer_spec.Reference(arrays), by_tokens.said(arrays)
    assert (said.layer, said.size, said.per, said.end, said.heads, said.wide) == (1, 3, 2, 7, 4, 64) and by_tokens.said({key: value for key, value in arrays.items() if key != "table"}) is None
    text = [int(token) for token in generator.integers(8, 150, size=40)]
    for at in (0, 5, 6, 17, 30, 39):
        text[at] = 7  # ends of text: at the start, two in a row, alone, and last
    rows = integer_spec.TABLE.which(reference, 1, torch.tensor(text))
    want = integer_spec.TABLE.rows(reference, 1, rows).numpy()
    assert np.array_equal(by_tokens.which(said, text), rows.numpy()) and len({tuple(row) for row in rows.tolist()}) > 30
    whole = by_tokens.read(said, text)
    assert whole.dtype == np.int16 and whole.shape == (40, 64) and np.array_equal(whole, want)
    for cuts in ([1, 2, 3], [5, 6, 7, 8], [17, 18], [19, 31], [39], list(range(1, 40))):
        pieces = [by_tokens.read(said, text[first:last], text[max(first - 2, 0):first]) for first, last in zip([0, *cuts], [*cuts, 40])]
        assert np.array_equal(np.concatenate(pieces), whole), cuts
    assert np.array_equal(by_tokens.read(said, text[20:], text[:20]), whole[20:])  # (more of what came before than is looked at: the nearest are taken)
    # the same table kept in steps: every weight one of sixteen steps times its run's whole number over 2^8
    steps = generator.integers(0, 256, size=(arrays["1.table.rows"].shape[0], 2, 16)).astype(np.uint8)
    by_run = generator.integers(-3000, 3000, size=steps.shape[:2]).astype(np.int16)
    out = (by_tokens.SIXTEEN_STEPS[np.concatenate([steps & 15, steps >> 4], -1)] * by_run.astype(np.int64)[:, :, None] + 128) >> 8
    in_steps = {**{key: value for key, value in arrays.items() if key != "1.table.rows"}, "1.table.steps": steps, "1.table.m": by_run}
    lying, multiplied = by_tokens.said(in_steps), by_tokens.said({**arrays, "1.table.rows": out.reshape(len(steps), -1).astype(np.int16)})
    assert lying.rows is None and lying.wide == multiplied.wide == 4 * 64 and np.array_equal(by_tokens.read(lying, text), by_tokens.read(multiplied, text))
    kept = type("Kept", (), {"of_table": {"1.table.steps": steps, "1.table.m": by_run}})
    assert np.array_equal(by_tokens.read(lying, text), integer_spec.TABLE.rows(kept, 1, rows).numpy())
    apart = by_tokens.said({key: value for key, value in in_steps.items() if ".table.steps" not in key and ".table.m" not in key}, {"1.table.steps": steps, "1.table.m": by_run})
    assert np.array_equal(by_tokens.read(apart, text), by_tokens.read(lying, text))  # (the table's own arrays given apart from the rest, as a mapped file gives them)
    for wrong, refused in (({"table": np.array([1, 3, 2, 7])}, "5 are known"), ({"1.table.by": arrays["1.table.by"][:2]}, "do not go together")):
        with pytest.raises(ValueError, match=refused):
            by_tokens.said({**arrays, **wrong})
    # ... and kept evenly: every weight its 4 bits less 8, times its run's whole number over 2^4
    even = ((np.concatenate([steps & 15, steps >> 4], -1).astype(np.int64) - 8) * by_run.astype(np.int64)[:, :, None] + 8) >> 4
    evenly = {**{key: value for key, value in arrays.items() if key != "1.table.rows"}, "1.table.even": steps, "1.table.m": by_run}
    lying, multiplied = by_tokens.said(evenly), by_tokens.said({**arrays, "1.table.rows": even.reshape(len(steps), -1).astype(np.int16)})
    assert lying.way == "even" and np.array_equal(by_tokens.read(lying, text), by_tokens.read(multiplied, text)) and not np.array_equal(even, out)
    kept = type("Kept", (), {"of_table": {"1.table.even": steps, "1.table.m": by_run}})
    assert np.array_equal(by_tokens.read(lying, text), integer_spec.TABLE.rows(kept, 1, rows).numpy())
    with pytest.raises(ValueError, match="neither multiplied out nor in a way known here"):
        by_tokens.said({key: value for key, value in arrays.items() if key != "1.table.rows"})
    # ... and 5 bits a weight: each its 5 bits less 16, times its run's whole number over 2^4. A run's fifth bits
    # are its first four bytes (weight j's is bit j of them as one number, low byte first), its low halves the rest.
    fives = generator.integers(0, 256, size=(len(steps), 2, 20)).astype(np.uint8)
    bits = np.array([[[(int.from_bytes(bytes(run[:4]), "little") >> j & 1) << 4 | (int(run[4 + j % 16]) >> (4 if j >= 16 else 0)) & 15 for j in range(32)] for run in row] for row in fives.tolist()])
    five = ((bits - 16) * by_run.astype(np.int64)[:, :, None] + 8) >> 4
    in_fives = {**{key: value for key, value in arrays.items() if key != "1.table.rows"}, "1.table.five": fives, "1.table.m": by_run}
    lying, multiplied = by_tokens.said(in_fives), by_tokens.said({**arrays, "1.table.rows": five.reshape(len(fives), -1).astype(np.int16)})
    assert lying.way == "five" and lying.wide == multiplied.wide == 4 * 64 and (int(bits.min()), int(bits.max())) == (0, 31)
    assert np.array_equal(by_tokens.read(lying, text), by_tokens.read(multiplied, text))
    kept = type("Kept", (), {"of_table": {"1.table.five": fives, "1.table.m": by_run}})
    assert np.array_equal(by_tokens.read(lying, text), integer_spec.TABLE.rows(kept, 1, rows).numpy())
    # (the largest a weight can be, either sign: the least small number times the largest whole number of a run, still 16 bits)
    ends = {**in_fives, "1.table.five": np.zeros_like(fives), "1.table.m": np.where(np.arange(len(fives))[:, None] % 2, 32767, -32767).astype(np.int16) * np.ones((1, 2), dtype=np.int16)}
    largest = by_tokens.numbers(by_tokens.said(ends), [[0, 1]])
    assert largest.dtype == np.int16 and set(largest[0, :64].tolist()) == {32767} and set(largest[0, 64:].tolist()) == {-32767}
    kept = type("Kept", (), {"of_table": {"1.table.five": ends["1.table.five"], "1.table.m": ends["1.table.m"]}})
    assert np.array_equal(integer_spec.TABLE.rows(kept, 1, torch.tensor([[0, 1]])).numpy(), largest)
    with pytest.raises(ValueError, match="rows x runs x 20 bytes"):  # (a run's bytes are as many as the way's)
        by_tokens.said({**in_fives, "1.table.five": steps})
    with pytest.raises(ValueError, match="rows x runs x 16 bytes"):
        by_tokens.said({**evenly, "1.table.even": fives})


def its_text(count, seed, ends=()):
    """A text of the small model's tokens with ends of text at the places given."""
    text = its_tokens(count, seed)
    for at in ends:
        text[at] = 7
    return text


@pytest.fixture(scope="module")
def exported_with_a_table(tmp_path_factory):
    """The whole small model of several streams, with what it reads from a table by its tokens, as whole numbers;
    its attention always looking at more positions than any text here has."""
    import shutil

    directory = tmp_path_factory.mktemp("with_a_table")
    shutil.copy(SEVERAL_STREAMS / "model.safetensors", directory / "model.safetensors")
    said = {**json.loads((SEVERAL_STREAMS / "config.json").read_text(encoding="utf-8")), "indexer_budget": 512}
    (directory / "config.json").write_text(json.dumps(said), encoding="utf-8")
    torch.manual_seed(0)
    with torch.no_grad():
        return integer_spec.whole_numbers(integer_model.Model(directory), [its_text(40, seed, ends=(seed, 30)) for seed in range(10, 16)], run=16)[0]


def test_what_is_read_from_a_table_is_the_references_by_every_way(exported_with_a_table, lib, pool):
    """A model that adds to its streams what it reads from a table by its tokens, on the processor's core: every
    step of every layer is the reference's, every way of taking the sums, a text read one token at a time and in
    calls of every size (so what the last positions added is remembered between calls as the reference has it
    across the whole text), with ends of text in it. A part with that layer finds the rows its positions read by
    their tokens and the last ones its job read, and remembers the last positions' additions; a job handed to
    another model's memory in the middle of a text goes on exactly; jobs sharing a pass each read their own rows.
    Such a part starts the model. The layer's piece takes the room worked out for it."""
    from fjotur.engines.whole import table as by_tokens

    arrays = exported_with_a_table
    assert arrays["table"].tolist() == [1, 3, 2, 7, 4] and arrays["streams"].tolist() == [4]
    reference, said = integer_spec.Reference(arrays), by_tokens.said(arrays)
    short, long = its_text(24, 1, ends=(0, 9, 10, 23)), its_text(300, 2, ends=(50, 51, 120, 200, 299))
    for way, handle in ways_for(lib, arrays):
        name = way.name if way else "own"
        model = loaded(arrays, lib, pool, way, handle, from_=1)
        assert (model.table_before, model.table_wide, model.own.table_tail.shape, model.own.table_last.tolist()) == ((1, 9, 2, 7), 64, (9, 256), [7, 7])
        results = engine.checked(model, arrays, reference, short, long, threads=THREADS)
        different = [what for what, same in results if not same]
        assert not different, f"{name}: {different}"
        text = its_text(33, 93, ends=(4, 20))
        reference.seen = []
        with torch.no_grad():
            want = reference.forward(text, at=list(range(len(text)))).numpy()
        streams, reference.seen = dict(reference.seen), None
        # in two parts and three passes: the part with the table's layer remembers between the passes, and what it
        # remembers of that layer (with the last tokens read) goes to another job after the second pass
        first, rest, got = model.job(64, 0, 2, gives_scores=False), model.job(64, 2, 4, reads_tokens=False), []
        assert first.reads_table and not rest.reads_table and first.nbytes - model.job(64, 0, 1, gives_scores=False).nbytes >= 9 * 256 * 2
        for start, end in ((0, 5), (5, 6), (6, 33)):
            if start == 6:
                handed = model.job(64, 0, 2, gives_scores=False)
                for layer in (0, 1):
                    handed.put(layer, *[numbers.copy() for numbers in first.layer(layer)], first.read)
                handed.stands_at(first.read)
                assert len(first.layer(1)) == len(first.layer(0)) + 2 and first.layer(1)[-1].tolist() == text[4:6] and first.layer(1)[-2].shape == (9, 256)
                first = handed
            between = model.part(first, tokens=text[start:end])
            assert np.array_equal(between, streams["1 stream"].numpy()[start:end]), (name, start)
            got += list(model.part(rest, hidden=between, wanted=end - start, scores=True)[1])
        assert np.array_equal(np.stack(got), want), name
        with pytest.raises(ValueError, match="such a part reads them"):
            model.job(64, 1, 3, reads_tokens=False)
        assert model.table_numbers is None and model._by_tokens.rows is not None
        # jobs sharing passes, each after a text of its own, each reading its own rows
        texts = [its_text(length, 60 + length, ends=(2,)) for length in (8, 12, 15, 33, 4, 5, 6)]
        jobs = [model.job(64) for _ in texts]
        for job, mine in zip(jobs, texts):
            model.part(job, tokens=mine[:-3])
        for back in (3, 2, 1):
            _, scores = model.together(jobs, [mine[-back] for mine in texts], scores=True)
            with torch.no_grad():
                for mine, row in zip(texts, scores):
                    assert np.array_equal(row, reference.forward(mine[:len(mine) - back + 1])[0].numpy()), (name, len(mine), back)
        with pytest.raises(ValueError, match="cannot take back"):
            jobs[3].take_back(1)  # (what the last positions added is not kept as it stood at each token)
        # ... unless the pass was read to be taken back: fewer positions than the table's sums reach and more
        for before, more in ((4, 5), (3, 12), (0, 3), (9, 20)):
            gives_back_what_was_read_to_be_taken_back(lambda: model.job(64), lambda job, start, stop, **how: model.part(
                job, tokens=text[start:stop], wanted=stop - start, scores=True, **how)[1], before, more)
            gives_back_what_was_read_to_be_taken_back(lambda: model.job(64, 0, 2, gives_scores=False), lambda job, start, stop, **how: model.part(
                job, tokens=text[start:stop], **how), before, more)
        gives_back_with_its_layers_let_go(model, text, lambda job, start, stop, **how: model.part(job, tokens=text[start:stop], wanted=stop - start, scores=True, **how)[1])
        eighty = its_text(80, 94, ends=(4, 20, 50))
        gives_back_what_was_read_to_be_taken_back(lambda: model.job(128), lambda job, start, stop, **how: model.part(
            job, tokens=eighty[start:stop], wanted=stop - start, scores=True, **how)[1], 3, core.MOST_TAKEN_BACK)
        jobs[3].take_back(jobs[3].read)
        assert jobs[3].table_last.tolist() == [7, 7]
        assert np.array_equal(model.part(jobs[3], tokens=text, wanted=len(text), scores=True)[1], want), name  # (all taken back: it reads another text as a new job does)
        apart = core.Whole(arrays, lib, 1, way=way, handle=handle, pool=pool, pieces=[])
        for piece in (0, 1):
            apart.hold(piece)
            assert apart.held(piece) == apart.room_for(piece) > 0, (piece, name)
        assert apart.model.table and apart.room_for(1) > apart.room_for(0)
        apart.let_go(1)
        assert not apart.model.table
    # grids that happen to be alike in this model, set apart: each is still taken where the reference takes it
    assert arrays["table.asked_x.f"].tolist() == arrays["table.key_x.f"].tolist() and arrays["table.again.f"].tolist() == arrays["table.summed.f"].tolist()
    unlike = {**arrays, "table.asked_x.f": arrays["table.asked_x.f"] - 1, "table.summed.f": arrays["table.summed.f"] - 1}
    with torch.no_grad():
        other = integer_spec.Reference(unlike).forward(text, at=list(range(len(text)))).numpy()
    assert np.array_equal(loaded(unlike, lib, pool).read(text, wanted=len(text), scores=True)[1], other) and not np.array_equal(other, want)


def test_the_root_with_its_sign_is_the_references_on_the_processor(lib):
    """The root that keeps the sign, as the processor's core takes it: the reference's for nothing, small numbers,
    every size where the bits dropped change, and numbers of either sign up to 2^60."""
    generator = np.random.default_rng(8)
    edges = [n for pair in range(20) for n in (2 ** (22 + 2 * pair) - 1, 2 ** (22 + 2 * pair), 2 ** (22 + 2 * pair) + 1)]
    squares = [n * n + more for n in (1, 2, 3, 1000, 2047, 2048, 4095, 1 << 20) for more in (-1, 0, 1)]
    values = [0, 1, 2, 3, *edges, *squares, *(int(n) for n in generator.integers(1, 2**60, size=500)), *(int(n) for n in generator.integers(1, 2**24, size=500))]
    values = [n for n in values if n < 2**61]
    want = integer_spec.signed_root(torch.tensor(values + [-n for n in values])).tolist()
    assert [lib.signed_root_alone(n) for n in values + [-n for n in values]] == want


def test_a_table_is_read_from_the_models_file_where_it_lies(exported_with_a_table, tmp_path, lib, pool):
    """A table's numbers given apart from the rest of a model's arrays, mapped where they lie in the model's file
    and not read into memory: what the model reads through them is the reference's. A model opened with its file
    said has the arrays of a table kept in steps (the kind too large to read whole) mapped so; one whose table is
    multiplied out, or opened with no file said, has nothing mapped."""
    from fjotur import npz_map
    from fjotur.engines.whole import table as by_tokens

    arrays, path = exported_with_a_table, tmp_path / "with_a_table.npz"
    np.savez(path, **arrays)
    lying = npz_map.mapped(path, "1.table.rows")
    assert isinstance(lying, np.memmap) and not lying.flags.writeable and np.array_equal(lying, arrays["1.table.rows"])
    without = {key: value for key, value in arrays.items() if key != "1.table.rows"}
    model = core.Whole(without, lib, 1, room=64, pool=pool, table_numbers={"1.table.rows": lying})
    text = its_text(30, 77, ends=(3, 11))
    with torch.no_grad():
        want = integer_spec.Reference(arrays).forward(text, at=list(range(len(text)))).numpy()
    assert np.array_equal(model.read(text, wanted=len(text), scores=True)[1], want) and model._by_tokens.rows is lying
    with np.load(path) as opened:
        assert core.table_mapped(opened, path) is None and core.table_mapped(opened, None) is None  # (multiplied out: read with the rest)
    # a table kept in steps: its two arrays are mapped from the file, and found there by the model's own names
    generator = np.random.default_rng(12)
    heads = len(arrays["1.table.sizes"])
    in_steps = {**without, "1.table.sizes": np.full(heads, 10), "1.table.starts": np.arange(heads) * 10 % 40, "1.table.steps": generator.integers(0, 256, size=(40, 2, 16)).astype(np.uint8), "1.table.m": generator.integers(-900, 900, size=(40, 2)).astype(np.int16)}
    np.savez(tmp_path / "in_steps.npz", **in_steps)
    with np.load(tmp_path / "in_steps.npz") as opened:
        given = core.table_mapped(opened, tmp_path / "in_steps.npz")
        assert sorted(given) == ["1.table.m", "1.table.steps"] and all(isinstance(value, np.memmap) for value in given.values()) and core.table_mapped(opened, None) is None
        said = by_tokens.said(opened, given)
    assert said.steps is given["1.table.steps"] and np.array_equal(by_tokens.numbers(said, [[3, 39], [0, 3]]), by_tokens.numbers(by_tokens.said(in_steps), [[3, 39], [0, 3]]))
    # the pages a pass's rows lie in are asked of the system together before any is read (each would be waited for by itself)
    import mmap

    assert by_tokens.pages_of(100, 64, [0, 1, 300], 4096) == [(0, 4096), (16384, 4096)]
    assert by_tokens.pages_of(4000, 200, [0], 4096) == [(0, 4096), (4096, 4096)]  # a row that lies across two pages

    class Asked:
        def __init__(self):
            self.of = []

        def madvise(self, option, start, length):
            self.of.append((start, length))

        def __len__(self):
            return 10**7

    class Lying:
        _mmap, offset, shape, dtype = Asked(), mmap.ALLOCATIONGRANULARITY + 100, (500, 4, 16), np.dtype(np.uint8)

    by_tokens.told_ahead(Lying, [0, 300])
    assert Lying._mmap.of == (by_tokens.pages_of(100, 64, [0, 300], mmap.ALLOCATIONGRANULARITY) if hasattr(mmap, "MADV_WILLNEED") else [])
    by_tokens.told_ahead(np.zeros((4, 2)), [0])  # a table that is not mapped: nothing to tell
    # ... or kept evenly (each weight its 4 bits less 8): mapped alike, by that name, and read as that
    evenly = {("1.table.even" if key == "1.table.steps" else key): value for key, value in in_steps.items()}
    np.savez(tmp_path / "evenly.npz", **evenly)
    with np.load(tmp_path / "evenly.npz") as opened:
        given = core.table_mapped(opened, tmp_path / "evenly.npz")
        assert sorted(given) == ["1.table.even", "1.table.m"] and all(isinstance(value, np.memmap) for value in given.values())
        even = by_tokens.said(opened, given)
    assert even.way == "even" and even.steps is given["1.table.even"] and np.array_equal(by_tokens.numbers(even, [[3, 39], [0, 3]]), by_tokens.numbers(by_tokens.said(evenly), [[3, 39], [0, 3]]))
    assert not np.array_equal(by_tokens.numbers(even, [[3, 39]]), by_tokens.numbers(said, [[3, 39]]))
    # ... or 5 bits a weight, a run's 20 bytes: mapped alike, by that name
    in_fives = {**without, "1.table.sizes": np.full(heads, 10), "1.table.starts": np.arange(heads) * 10 % 40, "1.table.five": generator.integers(0, 256, size=(40, 2, 20)).astype(np.uint8), "1.table.m": in_steps["1.table.m"]}
    np.savez(tmp_path / "in_fives.npz", **in_fives)
    with np.load(tmp_path / "in_fives.npz") as opened:
        given = core.table_mapped(opened, tmp_path / "in_fives.npz")
        assert sorted(given) == ["1.table.five", "1.table.m"] and all(isinstance(value, np.memmap) for value in given.values())
        five = by_tokens.said(opened, given)
    assert five.way == "five" and five.steps is given["1.table.five"] and np.array_equal(by_tokens.numbers(five, [[3, 39], [0, 3]]), by_tokens.numbers(by_tokens.said(in_fives), [[3, 39], [0, 3]]))


@pytest.mark.parametrize("how", ["memory where it lies", "memory where it lies, step by step"] + (["recorded", "on a card, step by step"] if torch.cuda.is_available() else []))
def test_what_is_read_from_a_table_is_the_references_on_a_cards_core(exported_with_a_table, how, lib, pool):
    """A model that adds to its streams what it reads from a table by its tokens, on a card's core, which computes
    that step where it is given the layer: a text read at once, one token at a time and in calls shorter and longer than the step's sums reach
    gives the reference's scores, and the part with that layer leaves the reference's streams. What a job of that
    layer remembers (what the last positions added, and the last tokens read) is the processor's core's to the
    byte, and a job goes on exactly from a card to a processor and back, and to another job on the card, in the
    middle of a text. Jobs sharing a pass each read their own rows. What the last positions added is kept as it
    stands only: taken back all or none, or of a pass read for that. The layers after the table's, given the
    streams a processor's core leaves, give the reference's scores too. Such a part starts the model, and the
    layer's piece takes the room worked out for it."""
    arrays = exported_with_a_table
    reference = integer_spec.Reference(arrays)
    model, before = cards_core(how).open(arrays), loaded(arrays, lib, pool)
    assert (model.table_before, model.table_wide) == (before.table_before, before.table_wide) == ((1, 9, 2, 7), 64)
    assert core.Processor.computes_table and not model.card.computes_table  # (a card does not say so to a pool: none has begun such a model's line on a real card)
    for piece in ("table", 0, 1, 2, 3, "scores"):
        model.hold(piece)
    assert model.held(1) == model.room_for(1) > model.room_for(0) == model.held(0)
    text = its_text(40, 31, ends=(6, 7, 25))
    reference.seen = []
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
    streams, reference.seen = dict(reference.seen), None
    of_all = lambda job, start, stop, **asked: model.part(job, tokens=text[start:stop], wanted=stop - start, scores=True, **asked)[1]  # noqa: E731
    # at once; a token at a time; and in calls shorter and longer than the nine positions the step's sums reach
    whole = model.job(64)
    assert (whole.reads_table, tuple(whole.table_tail.shape), whole.table_last.tolist()) == (True, (9, 256), [7, 7])
    assert whole.nbytes - model.job(64, 0, 1, gives_scores=False).nbytes >= 9 * 256 * 2
    assert np.array_equal(of_all(whole, 0, len(text)), want), how
    for calls in ([(at, at + 1) for at in range(len(text))], ((0, 3), (3, 4), (4, 6), (6, 17), (17, 40)), ((0, 12), (12, 40))):
        job = model.job(64)
        assert np.array_equal(np.concatenate([of_all(job, start, stop) for start, stop in calls]), want), (how, calls[:2])
    # in two parts: the one with the table's layer leaves the reference's streams, and remembers what the processor's does
    first, theirs, rest, got = model.job(64, 0, 2, gives_scores=False), before.job(64, 0, 2, gives_scores=False), model.job(64, 2, 4, reads_tokens=False), []
    for start, end in ((0, 5), (5, 6), (6, 17), (17, 40)):
        if start == 6:  # ... which goes to another job on the card, with the last tokens read
            handed = model.job(64, 0, 2, gives_scores=False)
            for layer in (0, 1):
                handed.put(layer, *[numbers.copy() for numbers in first.layer(layer)], first.read)
            handed.stands_at(first.read)
            first = handed
        if start == 17:  # ... and to a processor's core, and from there to the card again
            for to, of in ((before.job(64, 0, 2, gives_scores=False), first), (model.job(64, 0, 2, gives_scores=False), None)):
                of = of or first
                for layer in (0, 1):
                    to.put(layer, *[np.array(numbers) for numbers in of.layer(layer)], of.read)
                to.stands_at(of.read)
                first = to
            assert first.model is model
        between = model.part(first, tokens=text[start:end])
        assert np.array_equal(between, streams["1 stream"].numpy()[start:end]), (how, start)
        assert np.array_equal(between, before.part(theirs, tokens=text[start:end])), (how, start)
        mine, its = first.layer(1), theirs.layer(1)
        assert len(mine) == len(its) == len(first.layer(0)) + 2 and mine[-1].tolist() == text[end - 2:end] and mine[-2].shape == (9, 256)
        assert all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(mine, its)), (how, start)
        got += list(model.part(rest, hidden=between, wanted=end - start, scores=True)[1])
    assert np.array_equal(np.stack(got), want), how
    with pytest.raises(ValueError, match="such a part reads them"):
        model.job(64, 1, 3, reads_tokens=False)
    # the layers after the table's, given the streams a processor's core leaves
    first, rest, got = before.job(64, 0, 2, gives_scores=False), model.job(64, 2, 4, reads_tokens=False), []
    for start, end in ((0, 3), (3, 4), (4, 40)):
        got += list(model.part(rest, hidden=before.part(first, tokens=text[start:end]), wanted=end - start, scores=True)[1])
    assert np.array_equal(np.stack(got), want), how
    # jobs sharing passes, each after a text of its own, each reading its own rows
    texts = [its_text(length, 60 + length, ends=(2,)) for length in (8, 12, 15, 33, 4, 5, 6)]
    jobs = [model.job(64) for _ in texts]
    for job, mine in zip(jobs, texts):
        model.part(job, tokens=mine[:-3])
    for back in (3, 2, 1):
        _, scores = model.together(jobs, [mine[-back] for mine in texts], scores=True)
        with torch.no_grad():
            for mine, row in zip(texts, scores):
                assert np.array_equal(row, reference.forward(mine[:len(mine) - back + 1])[0].numpy()), (how, len(mine), back)
    assert jobs[3].table_last.tolist() == texts[3][-2:]
    with pytest.raises(ValueError, match="cannot take back 1 of the 33 tokens read"):
        jobs[3].take_back(1)  # (what the last positions added is not kept as it stood at each token, nor is a matrix)
    with pytest.raises(ValueError, match="or a table is read"):
        jobs[3].marked()
    # ... unless the pass was read to be taken back: fewer positions than the table's sums reach and more
    for count, more in ((4, 5), (3, 12), (0, 3), (9, 20)):
        gives_back_what_was_read_to_be_taken_back(lambda: model.job(64), of_all, count, more)
        gives_back_what_was_read_to_be_taken_back(lambda: model.job(64, 0, 2, gives_scores=False), lambda job, start, stop, **asked: model.part(
            job, tokens=text[start:stop], **asked), count, more)
    gives_back_what_was_read_to_be_taken_back(lambda: model.job(64), of_all, 2, 3, reads_first=True)
    jobs[3].take_back(jobs[3].read)
    assert jobs[3].table_last.tolist() == [7, 7]
    assert np.array_equal(of_all(jobs[3], 0, len(text)), want), how  # (all taken back: it reads another text as a new job does)


def test_the_root_with_its_sign_is_the_references_on_a_cards_core(exported_with_a_table):
    """The root that keeps the sign, as a card's core takes it: the reference's for nothing, small numbers, every
    size where the bits dropped change, and numbers of either sign up to 2^60."""
    model = cards_core("memory where it lies, step by step").open(exported_with_a_table)
    generator = np.random.default_rng(8)
    edges = [n for pair in range(20) for n in (2 ** (22 + 2 * pair) - 1, 2 ** (22 + 2 * pair), 2 ** (22 + 2 * pair) + 1)]
    squares = [n * n + more for n in (1, 2, 3, 1000, 2047, 2048, 4095, 1 << 20) for more in (-1, 0, 1)]
    values = [0, 1, 2, 3, *edges, *squares, *(int(n) for n in generator.integers(1, 2**60, size=500)), *(int(n) for n in generator.integers(1, 2**24, size=500))]
    values = torch.tensor([n for n in values if n < 2**61] + [-n for n in values if n < 2**61])
    assert torch.equal(model._signed_root(values), integer_spec.signed_root(values))
    # every number a root is taken of once the bits are dropped: the core takes it in floating point of 32 bits
    # (a card need not have 64), which is the same for each of them
    every = torch.arange(1 << 22)
    assert torch.equal(model._signed_root(every), integer_spec.signed_root(every))

    class LastPlacesOff:
        """The library, with a root some last places off either way, as a device's may be."""

        def __init__(self, places):
            self.places = places

        def __getattr__(self, name):
            return getattr(torch, name)

        def sqrt(self, x):
            root = torch.sqrt(x)
            for _ in range(abs(self.places)):
                root = torch.nextafter(root, torch.full_like(root, float("inf") if self.places > 0 else 0.0))
            return root

    theirs = model.card.t
    try:
        for places in (-3, 3):
            model.card.t = LastPlacesOff(places)
            assert torch.equal(model._signed_root(every), integer_spec.signed_root(every)), places
            assert torch.equal(model._signed_root(values), integer_spec.signed_root(values)), places
    finally:
        model.card.t = theirs


def test_a_normalisation_with_a_number_under_its_root_is_the_references(exported_several_streams, lib):
    """A stream brought to length one with a number standing under the root beside its squares, as the processor's
    core and a card's take it: the reference's, for rows far larger than the number's root, about as large, far
    smaller, of nothing, and at the stream's limit; and the number matters where the row is small (the row comes
    out shorter than without it)."""
    from fjotur.engines.whole import card

    reference = integer_spec.Reference(exported_several_streams)
    on_card = cards_core("memory where it lies, step by step").open(exported_several_streams)
    generator, width = np.random.default_rng(21), 64
    gain = generator.integers(-2047, 2048, size=width).astype(np.int32)
    for floor in ([1, 1], [5000, 71], [288230376152, 536871], [2**44, 2**22], [2**45 + 12345, 5931642]):
        for size in (0, 3, 300, 70000, 2**21, integer_spec.STREAM):
            for bare, by in ((8, 5), (10, 9), (14, 12)):
                row = generator.integers(-size, size + 1, size=width).astype(np.int32)
                row[:2] = size, -size
                out = np.zeros(width, dtype=np.int16)
                lib.norm_under_alone(row.ctypes.data, width, gain.ctypes.data, bare, by, out.ctypes.data, (ctypes.c_int64 * 2)(*floor))
                unit = reference.bare(torch.from_numpy(row.astype(np.int64))[None], bare, floor=floor)
                want = integer_spec.shift(unit * torch.from_numpy(gain.astype(np.int64)), by).clamp(-integer_spec.TOP, integer_spec.TOP)[0]
                assert np.array_equal(out, want.numpy()), (floor, size, bare, by)
                assert torch.equal(card.OnCard._norm(on_card, torch.from_numpy(row.astype(np.int64))[None], torch.from_numpy(gain.astype(np.int64)), bare, by, floor)[0], want), (floor, size)
    small = np.full(width, 40000, dtype=np.int32)
    with_it, without = np.zeros(width, dtype=np.int16), np.zeros(width, dtype=np.int16)
    ones = np.full(width, 1024, dtype=np.int32)
    lib.norm_under_alone(small.ctypes.data, width, ones.ctypes.data, 12, 10, with_it.ctypes.data, (ctypes.c_int64 * 2)(2**37, 370728))
    lib.norm_alone(small.ctypes.data, width, ones.ctypes.data, 12, 10, without.ctypes.data)
    assert 0 < int(with_it[0]) < int(without[0]) and abs(int(without[0]) / int(with_it[0]) - math.sqrt(1 + 2**37 / (width * 40000**2))) < 0.01


def test_what_an_expert_makes_may_pass_the_streams_limit_where_streams_are_several(exported_several_streams, lib, pool):
    """With several streams what an expert makes goes back to a stream by a share of it, so it is cut off some bits
    past the stream's own limit, not at it. A model whose experts' sums are made large (their last products' rows
    counted for more): both cores give the reference's scores, and those are not what cutting off at the stream's
    limit gives."""
    arrays = dict(exported_several_streams)
    experts = int(arrays["moe"][0])
    for layer in range(4):
        for part in [f"{layer}.e{expert}" for expert in range(experts)] + [f"{layer}.shared"]:
            arrays[part + ".down.f"] = arrays[part + ".down.f"] - 7
    text = its_tokens(30, 14)
    reference = integer_spec.Reference(arrays)
    reference.cut = {}
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
        assert reference.cut["an expert's sums"][0] == 0 and reference.streams.reach == 8
        reference.streams.reach = 0
        try:
            cut_at_the_limit = integer_spec.Reference(arrays)
            cut_at_the_limit.streams, cut_at_the_limit.cut = reference.streams, {}
            short = cut_at_the_limit.forward(text, at=list(range(len(text)))).numpy()
        finally:
            reference.streams.reach = integer_spec.REACH
        assert type(reference.streams).reach == integer_spec.REACH and cut_at_the_limit.cut["an expert's sums"][0] > 100 and not np.array_equal(short, want)
    assert np.array_equal(loaded(arrays, lib, pool).read(text, wanted=len(text), scores=True)[1], want)
    on_card = cards_core("memory where it lies").open(arrays)
    for piece in [*range(4), "table", "scores"]:
        on_card.hold(piece)
    assert np.array_equal(on_card.part(on_card.job(64), tokens=text, wanted=len(text), scores=True)[1], want)


def test_a_gguf_files_model_is_written_by_the_large_models_program_and_again_from_what_its_reading_left(tmp_path, monkeypatch, capsys):
    """The program that writes a large model's file takes a GGUF file's weights for the original, the texts read a
    layer at a time and so many of a site's samples kept: the file it writes is the one made of the same source
    told the same. What reading the texts left is kept the first time, and a run after it writes the same file from
    that without reading them; kept apart from a file, it makes the same arrays in a model that never read."""
    import integer_spec_large

    random_weights(tmp_path, inner=512, heads=4, kv_heads=2, width=256)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    file = a_gguf_of(tmp_path, tmp_path / "model.gguf", {**IN_RUNS, "embed_tokens.weight": "Q4_K"})
    texts = {"calibration": [tokens(40, seed) for seed in range(10, 14)], "short": tokens(9, 3)}
    (tmp_path / "texts.json").write_text(json.dumps(texts), encoding="utf-8")

    def source():
        model = integer_model.Model(gguf.AsItsOriginal(gguf.File(file), said), room=8 << 20)
        model.samples_most = 300
        return model

    torch.manual_seed(0)
    with torch.no_grad():
        want = integer_spec.whole_numbers(source(), texts["calibration"], run=32, a_layer_at_a_time=True)[0]
    for run in ("the first", "after it"):
        argv = ["integer_spec_large.py", "--gguf", str(file), "--config", str(tmp_path / "config.json"), "--texts", str(tmp_path / "texts.json"), "--out", str(tmp_path / f"{run}.npz"),
                "--run", "32", "--mix", "0", "--a-layer-at-a-time", "--samples-most", "300", "--samples", str(tmp_path / "kept.pt"), "--room-gib", str(1 / 128)]
        monkeypatch.setattr(sys, "argv", argv)
        integer_spec_large.main()
        said_so = capsys.readouterr().out
        assert ("the samples read from kept.pt" in said_so) == (run == "after it") and "cut off at a limit" in said_so
        written = np.load(tmp_path / f"{run}.npz")
        assert set(written.files) == set(want) and all(np.array_equal(written[key], want[key]) for key in want), run
        with torch.no_grad():
            assert np.array_equal(np.load(str(tmp_path / f"{run}.npz") + ".short_scores.npy"), integer_spec.Reference(want).forward(texts["short"])[0].numpy())
    # (Asked to put smaller arrays into the file as they are made, the weights kept in runs among them: the same arrays, lying in another order.)
    monkeypatch.setattr(sys, "argv", [*argv[:7], "--out", str(tmp_path / "early.npz"), *argv[9:], "--written-from-kib", "1"])
    integer_spec_large.main()
    capsys.readouterr()
    early = np.load(tmp_path / "early.npz")
    assert early.files != written.files and set(early.files) == set(want) and all(np.array_equal(early[key], want[key]) for key in want)
    in_runs = [key for key in want if key.endswith(".small") and want[key].nbytes >= 1024]
    assert in_runs and all(early.files.index(key) < early.files.index("embed.runs") and written.files.index("embed.runs") < written.files.index(key) for key in in_runs)  # (written when made, before what is kept to the end)
    torch.manual_seed(0)
    with torch.no_grad():
        first = source()
        integer_spec.record(first, texts["calibration"], a_layer_at_a_time=True)
        never_read = source()
        never_read.take_recorded(first.recorded())
        again = integer_spec.whole_numbers(never_read, texts["calibration"], run=32, a_layer_at_a_time=True, recorded=True)[0]
    assert not first.recording and all(np.array_equal(again[key], want[key]) for key in want)
    with pytest.raises(SystemExit, match="--gguf goes with --config"):
        monkeypatch.setattr(sys, "argv", [*argv[:3], "--texts", str(tmp_path / "texts.json"), "--out", str(tmp_path / "refused.npz")])
        integer_spec_large.main()


def test_a_long_run_looks_at_the_machines_memory_and_ends_before_it_runs_out(tmp_path, capsys):
    """How much of the machine's memory is free is asked of the system; a run that watches says it every so often
    with what it holds, writes where it is working every fourth time, and where less is free than it was to leave,
    says so and ends (by what it was given to end with), once."""
    import threading
    import time

    import memory_watch

    assert 0 < memory_watch.free_gib() < 1 << 20 and 0 < memory_watch.peak_gib() < memory_watch.free_gib() + 1024
    # What the system counts as the process's own, where it is asked: it grows by what the process makes, and what
    # is said of the memory held says it beside the most that was resident.
    if sys.platform in memory_watch.OWN:
        # (pages asked of the system anew: memory another test has let go is this process's own still, and would be used again)
        import mmap

        before = memory_watch.own_gib()
        made = mmap.mmap(-1, 192 << 20)
        made.write(b"\x01" * (192 << 20))
        after = memory_watch.own_gib()
        assert 0 < before < after and 0.15 < after - before < 0.4 and len(made) == 192 << 20
        assert " resident, its own " in memory_watch.held() and "at most when looked at" in memory_watch.held()
    else:
        assert memory_watch.own_gib() is None and memory_watch.held() == f"peak {memory_watch.peak_gib():.1f} GiB"
    looked = threading.Semaphore(0)
    stop = memory_watch.watch(0.0, tmp_path / "trace.log", every=0.01, holds=lambda: (looked.release(), "three matrices held")[1])
    assert all(looked.acquire(timeout=10) for _ in range(5))
    stop()
    time.sleep(0.2)
    said, where = capsys.readouterr().out, (tmp_path / "trace.log").read_text(encoding="utf-8")
    assert "GiB free; three matrices held" in said and "ENDED" not in said and where.startswith("--- ") and "File " in where
    endings, ended = [], threading.Event()
    memory_watch.watch(float(1 << 30), tmp_path / "ended.log", every=0.01, holds=lambda: 1 // 0, ended=lambda status: (endings.append(status), ended.set()))
    assert ended.wait(10)
    time.sleep(0.2)
    said = capsys.readouterr().out
    assert endings == [3] and "(ZeroDivisionError)" in said and said.count("ENDED: the machine has") == 1 and "File " in (tmp_path / "ended.log").read_text(encoding="utf-8")


def test_texts_are_worded_as_a_chat_format_words_them_and_two_readings_set_side_by_side():
    """A conversation as the format of several streams' model words it: its pieces made tokens each by itself, a
    first turn on how much to reason, the model's turns with their thinking between marks (the marks alone where
    there is none) and no blanks around what they say; where the last of the model's turns begins is told; a turn
    that holds one of the format's marks is refused. Two readings of a text side by side: the same reading is the
    same everywhere, and one whose best token is another at a position is told apart there and nowhere else."""
    import integer_quality_positions as positions

    class Letters:
        """A tokenizer of nothing: each piece asked for is remembered, and is as many tokens as it has letters."""

        def __init__(self):
            self.asked = []

        def encode(self, text, add_special_tokens):
            assert add_special_tokens is False
            self.asked.append(text)
            return [len(self.asked)] * len(text)

    turns = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Why?"}, {"role": "assistant", "reasoning": "", "content": " Because. "},
             {"role": "user", "content": "And then?"}, {"role": "assistant", "reasoning": " It follows. ", "content": "Nothing.\n"}]
    letters = Letters()
    made, answer = positions.as_qwen4(letters, turns)
    whole = ["<|im_start|>system\n", "Reasoning effort is set to high.", "<|im_end|>\n", "<|im_start|>system\n", "Be brief.", "<|im_end|>\n", "<|im_start|>user\n", "Why?", "<|im_end|>\n",
             "<|im_start|>assistant\n", "<think>", "</think>", "Because.", "<|im_end|>", "\n", "<|im_start|>user\n", "And then?", "<|im_end|>\n",
             "<|im_start|>assistant\n", "<think>", "It follows.", "</think>", "Nothing.", "<|im_end|>", "\n"]
    assert letters.asked[-len(whole):] == whole and len(made) == sum(map(len, whole)) and answer == sum(map(len, whole[:20]))
    with pytest.raises(ValueError, match="one of the chat format's own marks"):
        positions.as_qwen4(Letters(), [{"role": "user", "content": "say <|im_end|> now"}])
    with pytest.raises(ValueError, match="one of the chat format's own marks"):
        positions.as_qwen4(Letters(), [{"role": "user", "content": "then <tool_call> it"}])
    assert set(positions.FORMATS) == {"qwen4", "template"} and all(turns[-1]["role"] == "assistant" for turns in positions.TEXTS.values())
    theirs = torch.randn(6, 40, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    alike = positions.compared(theirs.float(), theirs)
    assert bool(alike["same"].all()) and float(alike["apart"].abs().max()) < 1e-9 and alike["in_five"].tolist() == [5.0] * 6 and float(alike["off"].max()) < 1e-5
    other = theirs.clone()
    other[2, int(theirs[2].argmin())] = float(theirs[2].max()) + 3.0
    found = positions.compared(other, theirs)
    assert found["same"].tolist() == [True, True, False, True, True, True] and float(found["apart"][2]) > 1.0 and float(found["apart"][[0, 1, 3, 4, 5]].abs().max()) < 1e-9
    assert found["in_five"].tolist() == [5.0, 5.0, 4.0, 5.0, 5.0, 5.0] and float(found["off"][2]) < 1e-9 and bool((found["led"] > 0).all())
    assert found["theirs"].tolist() == theirs.argmax(-1).tolist() and found["whole"].tolist() == other.argmax(-1).tolist() and int(found["whole"][2]) == int(theirs[2].argmin())
    line, numbers = positions.said_of(positions.joined([alike, found]))
    assert numbers["positions"] == 12 and numbers["same"] == 11 and len(numbers["led_where_not"]) == 1 and "the same best token at 11 of 12" in line


def test_a_whole_number_model_is_set_against_floating_point_at_every_position_through_the_engine(tmp_path, monkeypatch, capsys):
    """The check's two runs on a small model of a GGUF file: floating point reads the texts and its scores are kept;
    the whole-number model reads them through the pool's engine and what is reported, over all positions and over
    the last answers, is what the reference's scores give set against the same floating-point scores. Other texts
    than the ones the original read are refused."""
    import integer_quality_positions as positions

    random_weights(tmp_path, inner=512, heads=4, kv_heads=2, width=256)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    file = a_gguf_of(tmp_path, tmp_path / "model.gguf", {**IN_RUNS, "embed_tokens.weight": "Q4_K"})
    torch.manual_seed(0)
    with torch.no_grad():
        source = integer_model.Model(gguf.AsItsOriginal(gguf.File(file), said))
        arrays = integer_spec.whole_numbers(source, [tokens(40, seed) for seed in range(10, 16)], run=32)[0]
    np.savez(tmp_path / "whole.npz", **arrays)
    texts = {"format": "none", "texts": {"one": {"tokens": tokens(30, 21), "answer": 12}, "another": {"tokens": tokens(17, 22), "answer": 1}}}
    (tmp_path / "texts.json").write_text(json.dumps(texts), encoding="utf-8")
    shared = ["integer_quality_positions.py", "--texts", str(tmp_path / "texts.json"), "--original", str(tmp_path / "theirs")]
    monkeypatch.setattr(sys, "argv", [*shared, "--gguf", str(file), "--config", str(tmp_path / "config.json"), "--room-gib", "1"])
    positions.main()
    monkeypatch.setattr(sys, "argv", [*shared, "--model", str(tmp_path / "whole.npz"), "--out", str(tmp_path / "found.json"), "--threads", "1,1"])
    positions.main()
    report, said_so = json.loads((tmp_path / "found.json").read_text(encoding="utf-8")), capsys.readouterr().out
    reference, plain, everywhere, answers = integer_spec.Reference(arrays), integer_model.How("as the library computes it"), [], []
    with torch.no_grad():
        for name, text in texts["texts"].items():
            at = list(range(len(text["tokens"])))
            theirs = source.forward(text["tokens"], plain, at=at).to(torch.float32)
            found = positions.compared(reference.forward(text["tokens"], at=at).double() / 2.0**integer_spec.LOGIT, theirs)
            everywhere.append(found)
            answers.append({key: value[text["answer"] - 1:] for key, value in found.items()})
            assert report["texts"][name]["same"] == [int(same) for same in found["same"]] and report["texts"][name]["all"] == positions.said_of(found)[1]
            assert report["texts"][name]["theirs"] == found["theirs"].tolist() and report["texts"][name]["whole"] == found["whole"].tolist()
            assert report["texts"][name]["led"] == [round(float(lead), 3) for lead in found["led"]] and len(report["texts"][name]["led"]) == len(text["tokens"])
    assert report["all positions"] == positions.said_of(positions.joined(everywhere))[1] and report["all positions"]["positions"] == 47
    assert report["the last answers"] == positions.said_of(positions.joined(answers))[1] and report["the last answers"]["positions"] == 19 + 17
    assert report["numerics"][0] == "whole numbers" and "floating point read 'one' (30 tokens)" in said_so and "all positions, 2 texts" in said_so
    # what was found is said of the file that was read and of those texts: the report names both
    assert report["sha256"] == hashlib.sha256((tmp_path / "whole.npz").read_bytes()).hexdigest()
    assert report["texts_sha256"] == hashlib.sha256(json.dumps(texts, sort_keys=True).encode()).hexdigest()
    # ... and of the weights the original read the texts with
    assert report["original"] == {"weights": "a GGUF file's", "files": {"model.gguf": file.stat().st_size}} and report["parts"] == 1
    (tmp_path / "other.json").write_text(json.dumps({**texts, "format": "another"}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["integer_quality_positions.py", "--texts", str(tmp_path / "other.json"), "--original", str(tmp_path / "theirs"), "--model", str(tmp_path / "whole.npz")])
    with pytest.raises(SystemExit, match="other texts than"):
        positions.main()
    # A model the machine has no room for at once is held a part at a time: what is found is the same.
    for parts in (2, integer_spec.Reference(arrays).layers):
        monkeypatch.setattr(sys, "argv", [*shared, "--model", str(tmp_path / "whole.npz"), "--out", str(tmp_path / "in_parts.json"), "--threads", "1,1", "--parts", str(parts)])
        positions.main()
        assert json.loads((tmp_path / "in_parts.json").read_text(encoding="utf-8")) == {**report, "parts": parts}
    monkeypatch.setattr(sys, "argv", [*shared, "--model", str(tmp_path / "whole.npz"), "--parts", "99"])
    with pytest.raises(SystemExit, match="is held in 1 to"):
        positions.main()
    monkeypatch.setattr(sys, "argv", [*shared, "--model", str(tmp_path / "whole.npz"), "--weights", str(tmp_path)])
    with pytest.raises(SystemExit, match="one of"):
        positions.main()


def test_the_original_reads_the_texts_from_its_own_files_too(tmp_path, monkeypatch):
    """A model given out as its own files is read from those: the scores kept are the original's, and what is
    found says which weights read the texts."""
    import integer_quality_positions as positions

    random_weights(tmp_path, inner=512, heads=4, kv_heads=2, width=256)
    torch.manual_seed(0)
    with torch.no_grad():
        source = integer_model.Model(tmp_path)
        arrays = integer_spec.whole_numbers(source, [tokens(40, seed) for seed in range(10, 16)], run=16)[0]
    np.savez(tmp_path / "whole.npz", **arrays)
    texts = {"format": "none", "texts": {"one": {"tokens": tokens(30, 21), "answer": 12}, "another": {"tokens": tokens(17, 22), "answer": 1}}}
    (tmp_path / "texts.json").write_text(json.dumps(texts), encoding="utf-8")
    shared = ["integer_quality_positions.py", "--texts", str(tmp_path / "texts.json"), "--original", str(tmp_path / "theirs")]
    monkeypatch.setattr(sys, "argv", [*shared, "--weights", str(tmp_path), "--room-gib", "1"])
    positions.main()
    with torch.no_grad():
        for number, text in enumerate(texts["texts"].values()):
            theirs = source.forward(text["tokens"], integer_model.How("as the library computes it"), at=list(range(len(text["tokens"]))))
            assert np.array_equal(np.load(tmp_path / "theirs" / f"{number}.npy"), theirs.to(torch.float32).numpy())
    monkeypatch.setattr(sys, "argv", [*shared, "--model", str(tmp_path / "whole.npz"), "--out", str(tmp_path / "found.json"), "--threads", "1,1", "--parts", "2"])
    positions.main()
    report = json.loads((tmp_path / "found.json").read_text(encoding="utf-8"))
    own = {file.name: file.stat().st_size for file in tmp_path.glob("*.safetensors")}
    assert own and report["original"] == {"weights": "the original's own files", "files": own} and report["all positions"]["positions"] == 47
    # (what an earlier form of this kept of the original does not say which weights read it: then nothing is said)
    (tmp_path / "theirs" / "read.json").unlink()
    positions.main()
    assert json.loads((tmp_path / "found.json").read_text(encoding="utf-8")) == {**report, "original": None}


def test_what_floating_point_would_write_is_found_with_the_whole_numbers_drafts_through_the_engine(tmp_path, monkeypatch, capsys):
    """The answers check's middle step on a small model of a GGUF file: the whole-number model's answers are what
    the reference writes a token at a time; what is found for floating point, with the whole numbers' drafts and
    floating point only ever reading, is what floating point writes a token at a time (to the end token or the
    most allowed); an answer to a question is written by both, the same way, no further than where its letter can
    be told. Run again, nothing is read again; other tasks than the ones kept are refused."""
    import integer_quality_answers as answers

    random_weights(tmp_path, inner=512, heads=4, kv_heads=2, width=256)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    file = a_gguf_of(tmp_path, tmp_path / "model.gguf", {**IN_RUNS, "embed_tokens.weight": "Q4_K"})
    torch.manual_seed(0)
    plain, most = integer_model.How("as the library computes it"), 16
    with torch.no_grad():
        source = integer_model.Model(gguf.AsItsOriginal(gguf.File(file), said))
        arrays = integer_spec.whole_numbers(source, [tokens(40, seed) for seed in range(10, 16)], run=32)[0]
        np.savez(tmp_path / "whole.npz", **arrays)
        reference = integer_spec.Reference(arrays)

        def alone(best, prompt, ends, most=most, said=None):
            wrote = []
            while len(wrote) < most and (not wrote or wrote[-1] not in ends) and not (said is not None and wrote and said(wrote)):
                wrote.append(best(prompt + wrote))
            return wrote

        theirs = lambda text: int(source.forward(text, plain)[0].argmax())  # noqa: E731
        ours = lambda text: int(reference.forward(text, at=[len(text) - 1])[0].argmax())  # noqa: E731
        prompts = [tokens(9 + seed % 7, seed) for seed in range(31, 39)]
        end = alone(theirs, prompts[0], ())[4]  # (a token floating point does write: an answer of its own ends early)
        expected = {"float": [alone(theirs, prompt, (end,)) for prompt in prompts], "whole": [alone(ours, prompt, (end,)) for prompt in prompts]}
        pieces = ["*B\n"[token % 3] for token in range(VOCAB)]  # (what the tokens spell here: marks, a letter and line ends)
        told = lambda answer: answers.letter_of(answers.text_of(pieces, answer), False) is not None  # noqa: E731
        # Six questions, with one among them whose letter is told and one whose letter never is. Floating point rounds
        # otherwise on another processor and these weights are random, so which ones those are is found out here.
        written = {}
        for seed in range(41, 101):
            written[seed] = alone(theirs, tokens(6 + seed % 5, seed), (end,), 12, told)
            one_told = next((each for each, wrote in written.items() if told(wrote)), None)
            never = next((each for each, wrote in written.items() if len(wrote) == 12 and not told(wrote)), None)
            if len(written) >= 6 and None not in (one_told, never):
                break
        seeds = sorted([each for each in written if each not in (one_told, never)][:4] + [each for each in (one_told, never) if each is not None])
        questions = [tokens(6 + seed % 5, seed) for seed in seeds]
        chosen = {"float": [written[seed] for seed in seeds], "whole": [alone(ours, text, (end,), 12, told) for text in questions]}
    assert expected["float"] != expected["whole"] and len(expected["float"][0]) <= 5  # (the two write otherwise somewhere: a draft is put right)
    assert any(told(each) for each in chosen["float"]) and any(len(each) == 12 and not told(each) for each in chosen["float"])  # (a letter is told in some, and never in others)
    names = [f"task {number}" for number in range(len(prompts))]
    tasks = {"format": "none", "ends": [end], "tasks": {name: {"tokens": prompt} for name, prompt in zip(names, prompts)},
             "questions": {"tokens": questions, "answers": ["A", "B"] * 3}, "pieces": pieces}
    (tmp_path / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    asked = ["integer_quality_answers.py", "--tasks", str(tmp_path / "tasks.json"), "--state", str(tmp_path / "state"), "--model", str(tmp_path / "whole.npz"), "--gguf", str(file),
             "--config", str(tmp_path / "config.json"), "--room-gib", "1", "--threads", "1,1", "--most", str(most), "--window", "3", "--questions-most", "12", "--tokens-at-once", "40"]
    monkeypatch.setattr(sys, "argv", asked)
    answers.main()
    kept = {name: json.loads((tmp_path / "state" / f"{name}.json").read_text(encoding="utf-8")) for name in ("whole", "passes", "questions_written", "questions_passes")}
    assert kept["whole"] == {"names": names, "answers": expected["whole"], "seconds": kept["whole"]["seconds"]} and len(kept["whole"]["seconds"]) == len(names)
    assert kept["passes"]["answers"] == expected["float"] and kept["passes"]["open"] == [] and len(kept["passes"]["passes"]) > 1
    assert [each["draft"] for each in kept["passes"]["passes"][0].values()] == expected["whole"]  # the first pass reads the whole numbers' own answers whole
    assert kept["questions_written"]["answers"] == chosen["whole"] and len(kept["questions_written"]["seconds"]) == len(questions)
    assert kept["questions_passes"]["answers"] == chosen["float"] and kept["questions_passes"]["open"] == []
    said_so = capsys.readouterr().out
    read = [int(line.split()[3]) for line in said_so.splitlines() if "floating point read" in line]
    assert sum(read) == sum(len(each) for name in ("passes", "questions_passes") for each in kept[name]["passes"]) and len(read) > len(kept["passes"]["passes"]) + len(kept["questions_passes"]["passes"])
    assert "the whole numbers wrote" in said_so
    answers.main()
    assert "floating point read" not in capsys.readouterr().out
    assert {name: json.loads((tmp_path / "state" / f"{name}.json").read_text(encoding="utf-8")) for name in kept} == kept
    (tmp_path / "tasks.json").write_text(json.dumps({**tasks, "ends": [end + 1]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="other tasks"):
        answers.main()


def test_a_model_that_chooses_with_its_weights_kept_in_runs_is_the_references_past_what_it_always_looks_at(tmp_path, lib, pool):
    """The form a real file of such a model has: made of a GGUF file, the matrices its small queries and small
    key are summed with kept in runs of small whole numbers as the file keeps them (not as 8-bit rows), the table
    with it. On the processor's core, by every way of taking the sums, a text past what is always looked at gives
    the reference's scores at every position, read whole and in pieces; a piece takes the room worked out for it."""
    import shutil

    from gguf_files import a_gguf_of_several_streams

    shutil.copy(SEVERAL_STREAMS / "model.safetensors", tmp_path / "model.safetensors")
    said = json.loads((SEVERAL_STREAMS / "config.json").read_text(encoding="utf-8"))
    (tmp_path / "config.json").write_text(json.dumps(said), encoding="utf-8")
    source = gguf.AsItsOriginal(gguf.File(a_gguf_of_several_streams(tmp_path, tmp_path / "model.gguf")), said)
    torch.manual_seed(0)
    with torch.no_grad():
        arrays = integer_spec.whole_numbers(integer_model.Model(source), [its_text(150, seed, ends=(seed,)) for seed in range(10, 16)], run=32)[0]
    kept = {short: "runs" if f"3.choose.{short}.runs" in arrays else "rows" for short in "qk"}
    assert "choose.f" in arrays and arrays["chosen"].tolist() == [16, 4, 4, 32] and "table" in arrays and "runs" in kept.values(), kept
    reference, text = integer_spec.Reference(arrays), its_text(90, 5, ends=(8, 61))
    with torch.no_grad():
        want = reference.forward(text, at=list(range(len(text)))).numpy()
    for way, handle in ways_for(lib, arrays):
        name = way.name if way else "own"
        model = loaded(arrays, lib, pool, way, handle, from_=1)
        assert model.chooses == (16, 4, 4, 32) and model.positions == 2048, name
        assert np.array_equal(model.read(text, wanted=len(text), scores=True)[1], want), name
        job = core.Job(model, 128)
        pieces = [model.part(job, tokens=text[start:stop], wanted=stop - start, scores=True)[1] for start, stop in ((0, 5), (5, 6), (6, 30), (30, 67), (67, 90))]
        assert np.array_equal(np.concatenate(pieces), want), name
        assert model.held(3) == model.room_for(3), name


@pytest.mark.parametrize("how", ["memory where it lies", "memory where it lies, step by step", "step by step", "passes kept"])
def test_no_position_of_a_pass_looks_at_a_place_its_job_has_not(exported_choosing, how, without_kernels_too, monkeypatch):
    """What tells a pass where its positions look is within what their jobs remember, whatever is read and however
    the groups are scored. Where a job's memory is read where it lies, the last place a position looks at is no
    further than its own place, which its job has; one that only fills the pass out looks at the first place and
    (in a pass of one job) writes to the one place more. The places chosen for a position, as far as the last of
    them that counts, are places up to its own, with the scores of its groups all alike, turned about or very
    large, with the groups not yet whole scored above the whole ones, and with the whole ones scored below
    nothing. Where a job's memory is gathered, a pass said to look over more places than a
    layer has, at every place or at a list of them, is refused before anything of the layer is gathered; and
    where it is read where it lies, a pass that would read on past what the job remembers, alone or sharing a
    pass, is refused before any of the card's kernels is reached. (One job read in passes of several sizes past
    where it chooses, and jobs that have read very different lengths sharing passes.)"""
    import collections

    from fjotur.engines.whole import card

    model = cards_core(how).open(exported_choosing)
    for piece in [*range(model.layers), "table", "scores"]:
        model.hold(piece)
    t, (budget, group) = model.card.t, model.chooses[:2]
    seen, shared, scored = collections.Counter(), [], ["as they are"]

    def after(of, name, look):
        plain = getattr(of, name)

        def called(self, *given, **named):
            out = plain(self, *given, **named)
            look(self, given, out)
            return out

        monkeypatch.setattr(of, name, called)

    def of_one_where_it_lies(rows, given, _):
        size, real, kv = int(given[2]), rows.real, rows.model.kv_heads
        last = rows.last.reshape(kv, rows.n)
        if not bool(real.any()):
            return
        assert int(rows.text[real].max()) < size and bool((rows.place[~real] == size).all()), (how, size)
        assert bool((last[:, real] <= rows.text[real]).all()) and bool((last[:, ~real] == 0).all()) and 0 <= int(last.min()) and int(last.max()) < rows.looks_over, (how, size)
        seen["one job, where it lies"] += 1

    def of_several_where_they_lie(rows, given, _):
        last = rows.last.reshape(rows.n, rows.model.kv_heads)
        assert bool((last <= given[2][:, None]).all()) and bool((last[~rows.real] == 0).all()) and 0 <= int(last.min()) and int(last.max()) < rows.looks_over, how
        shared.append([int(start) for start, real in zip(given[2], rows.real) if real])
        seen["several jobs, where they lie"] += 1

    def chosen(self, given, out):
        if out is None:
            return
        (looks, last), (place, real) = out, given[3].placed(given[4])
        for position in range(given[5]):
            at, counts = int(place[position]), int(last[position])
            assert 0 <= counts < looks.shape[1], (how, at, counts)
            if not bool(real[position]):
                assert counts == 0 and int(looks[position, 0]) == 0, how
                continue
            looked = looks[position, :counts + 1]
            assert 0 <= int(looked.min()) and int(looked.max()) <= at, (how, scored[0], at, looked.tolist())
            seen["chose" if (at + 1) // group * group > budget else "looked at every place"] += 1

    def scores_otherwise(of):
        plain = of.groups_scored

        def groups_scored(self, *given, **named):
            order = plain(self, *given, **named)  # (a group not yet whole: -1, which the first three ways of scoring leave so)
            if scored[0] == "as they are":
                return order
            other = {"all alike": order * 0, "turned about": order.max() - order, "very large": order * 0 + (2**62 - 1),
                     "those not yet whole the best": order * 0, "the whole ones below nothing": order * 0 - 7}[scored[0]]
            if scored[0] == "those not yet whole the best":  # (what no kernel of ours gives: a group not yet whole scored, and above every whole one)
                return t.where(order >= 0, other, other + 5).to(order.dtype)
            return t.where(order >= 0, other.to(order.dtype), order)

        monkeypatch.setattr(of, "groups_scored", groups_scored)

    def refused_past_what_a_layer_has(of, places_at):
        plain = of.remember

        def remember(self, number, k, v, at):
            places, was = self.kept[number][0].shape[places_at] - 1, (self.looks_over, self.looked_at)
            hidden = self.looked_at[at.window][1]
            try:
                for listed in (None, t.zeros((1, places + 1), dtype=t.int64)):  # at every place, and at a list of places
                    self.looks_over, self.looked_at = places + 1, {at.window: (listed, hidden)}
                    with pytest.raises(ValueError, match=f"a pass looks over {places + 1} places of a layer that has {places}"):
                        plain(self, number, k, v, at)
                    seen["refused"] += 1
            finally:
                self.looks_over, self.looked_at = was
            return plain(self, number, k, v, at)

        monkeypatch.setattr(of, "remember", remember)

    after(card._OfOneJobWhereItLies, "__init__", of_one_where_it_lies)
    after(card._OfSeveralJobsWhereTheyLie, "__init__", of_several_where_they_lie)
    after(type(model), "_places_chosen", chosen)
    for of in (card._OfOneJob, card._OfSeveralJobs, card._OfOneJobWhereItLies):
        scores_otherwise(of)
    monkeypatch.setattr(card._OfSeveralJobsWhereTheyLie, "groups_scored", card._OfOneJobWhereItLies.groups_scored)
    refused_past_what_a_layer_has(card._OfOneJob, 1), refused_past_what_a_layer_has(card._OfSeveralJobs, 2)
    with pytest.raises(ValueError, match="a pass looks over 5 places of a layer that has 4"):
        card._has_them(5, 4)
    card._has_them(4, 4)

    for scored[0] in ("as they are", "all alike", "turned about", "very large", "those not yet whole the best", "the whole ones below nothing"):
        text, job, at = its_text(90, 5, ends=(8, 61)), model.job(128), 0
        for size in (1, 2, 5, 12, 3, 1, 1, 30, 1, 20, 7):
            model.part(job, tokens=text[at:at + size], wanted=0)
            at += size
        assert job.read == at == 83 <= job.size
        texts = [its_text(length, 20 + length) for length in (4, 22, 41, 80, 5)]
        jobs = [model.job(128) for _ in texts]
        for one, its in zip(jobs, texts):
            model.part(one, tokens=its[:-3], wanted=0)
        for back in (3, 2, 1):
            del shared[:]
            read = [one.read for one in jobs]
            model.together(jobs, [its[-back] for its in texts])
            assert all(now == before + 1 <= one.size for one, now, before in zip(jobs, (one.read for one in jobs), read)), how
            assert all(told == read for told in shared), (how, shared, read)  # (each position is told its own job's count, and that job has the place)
    assert seen["chose"] and seen["looked at every place"], (how, seen)
    if how.startswith("memory where it lies"):
        assert seen["one job, where it lies"] and seen["several jobs, where they lie"] and not seen["refused"], (how, seen)

        class NoKernel:
            """The card's own kernels, none of which is to be reached: what refuses comes before them."""

            def __init__(self, real):
                self.real = real

            def __getattr__(self, name):
                got = getattr(self.real, name)
                if not callable(got):
                    return got

                def reached(*given, **named):
                    raise AssertionError(f"the kernel {name} was reached")

                return reached

        scored[0] = "as they are"
        full, others = model.job(128), [model.job(128) for _ in range(2)]
        model.part(full, tokens=text[:full.size], wanted=0)
        assert full.read == full.size == card.LOOKS_OVER[0] < full.room
        for one in others:
            model.part(one, tokens=text[:3], wanted=0)
        monkeypatch.setattr(card.Memory, "hold", lambda self, positions: None)  # (a job whose memory was not made larger for the pass)
        monkeypatch.setattr(model, "lies", NoKernel(model.lies))
        for more in (1, 5):
            with pytest.raises(ValueError, match=f"a pass reads on to {full.size + more} positions of a job that remembers {full.size}"):
                model.part(full, tokens=text[full.size:full.size + more], wanted=0)
        with pytest.raises(ValueError, match=f"a pass reads on to {full.size + 1} positions of a job that remembers {full.size}"):
            model.together([others[0], full, others[1]], [9, 9, 9])
        assert full.read == full.size and [one.read for one in others] == [3, 3], how
        # ... and a pass that would look over more places than the job has, though the job has the positions it reads on to
        monkeypatch.setattr(type(model), "_looks_over", lambda self, places: others[0].size + 1)
        with pytest.raises(ValueError, match=f"a pass looks over {others[0].size + 1} places of a layer that has {others[0].size}"):
            model.part(others[0], tokens=text[3:5], wanted=0)
        assert others[0].read == 3, how
    else:
        assert seen["refused"] and not seen["one job, where it lies"], (how, seen)
