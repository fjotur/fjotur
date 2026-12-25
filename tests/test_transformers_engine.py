"""The engine that has the transformers library compute a model, on small models made here of made-up weights, one of
each family it is meant for: its scores set beside those of another implementation of the same family (``mlx_lm``;
for Qwen4, the scores kept in ``qwen4_small``), and what it refuses.

Skipped unless PyTorch and transformers are installed; nothing is downloaded.
"""

import json
import pathlib
import shutil
import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers", minversion="5.24")

from dataclasses import replace  # noqa: E402

import numpy as np  # noqa: E402

from fjotur.agent import DeviceAgent  # noqa: E402
from fjotur.contract import Allowed, Array, ChunkRef, Part, Sampling, Slot  # noqa: E402
from fjotur.engine import CannotTakeBack, EngineError, NoRoom, NotOffered  # noqa: E402
from fjotur.engines.transformers import TransformersEngine  # noqa: E402

TOKENS = 320
TEXT = [(n * 37) % 310 + 3 for n in range(90)]  # longer than the windows below
SMALL = dict(vocab_size=TOKENS, hidden_size=64, intermediate_size=128, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2,
             head_dim=16, max_position_embeddings=512)
LINEAR = dict(layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2, linear_num_value_heads=4, linear_num_key_heads=2,
              linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4)
SEEN = dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64)
EXPERTS = dict(moe_intermediate_size=32, num_experts_per_tok=2)
WINDOWS = (["sliding_attention"] * 3 + ["full_attention"]) * 2
FAMILIES = {  # the library's class, its configuration's, and what it is made with
    "Qwen2": ("Qwen2ForCausalLM", "Qwen2Config", SMALL),
    "Qwen3.5": ("Qwen3_5ForConditionalGeneration", "Qwen3_5Config", dict(text_config=SMALL | LINEAR, vision_config=SEEN)),
    "Qwen3.5 MoE": ("Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeConfig", dict(
        text_config=SMALL | LINEAR | EXPERTS | dict(num_experts=8, shared_expert_intermediate_size=32), vision_config=SEEN)),
    "Gemma 4": ("Gemma4ForConditionalGeneration", "Gemma4Config", dict(
        text_config=SMALL | dict(sliding_window=32, layer_types=WINDOWS, global_head_dim=32, num_global_key_value_heads=1,
                                 hidden_size_per_layer_input=0, num_kv_shared_layers=0, tie_word_embeddings=True),
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, head_dim=16),
        audio_config=None)),
    "Muse Glimmer": ("MuseGlimmerForConditionalGeneration", "MuseGlimmerConfig", dict(
        text_config=SMALL | dict(sliding_window=32, bos_token_id=1, eos_token_id=2, pad_token_id=0), out_hidden_size=128, projector_hidden_size=64,
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, layer_types=["full_attention"]))),
    "GLM-4.7-Flash": ("Glm4MoeLiteForCausalLM", "Glm4MoeLiteConfig", SMALL | EXPERTS | dict(
        num_key_value_heads=4, n_routed_experts=8, first_k_dense_replace=1)),
}
TAKEN_BACK = {"Qwen2", "GLM-4.7-Flash"}  # every layer keeps every position


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """family -> the folder of a small model of it, made once."""
    folders = {}

    def make(family: str) -> str:
        if family not in folders:
            cls, config, given = FAMILIES[family]
            torch.manual_seed(3)
            model = getattr(transformers, cls)(getattr(transformers, config)(**json.loads(json.dumps(given))))
            folder = tmp_path_factory.mktemp("models") / cls
            model.save_pretrained(folder)
            folders[family] = str(folder)
        return folders[family]

    return make


@pytest.fixture
def opened():
    engines = []

    def make(folder: str, dtype: str = "float32"):
        engines.append(TransformersEngine("cpu", dtype, locate=pathlib.Path))
        ref = ChunkRef(folder)
        engines[-1].load(ref)
        return engines[-1], ref

    yield make
    for engine in engines:
        engine.close()


def scores(out) -> np.ndarray:
    return np.frombuffer(out.scores.data, dtype=np.float32).reshape(out.scores.shape)


def read(engine, ref, job, *pieces) -> np.ndarray:
    return np.concatenate([scores(engine.run(ref, job, tokens=piece, last=len(piece), with_scores=True)) for piece in pieces])


def off(ours, right) -> float:
    """How far off scores are, on average, as a share of how far the right ones spread."""
    return float(np.sqrt(np.square(ours - right).mean()) / right.std())


def by_mlx(folder: str) -> np.ndarray:
    """The scores of ``TEXT`` by mlx_lm's own writing of the family, from the same files."""
    import importlib

    import mlx.core as mx
    from mlx.utils import tree_flatten

    config = json.loads((pathlib.Path(folder) / "config.json").read_text())
    for said in (config, config.get("text_config") or {}):  # where mlx_lm looks for what the library keeps elsewhere
        if (said.get("rope_parameters") or {}).get("rope_theta"):
            said.setdefault("rope_theta", said["rope_parameters"]["rope_theta"])
    config.setdefault("vocab_size", TOKENS)
    if config["model_type"] == "gemma4":
        config["text_config"].update(global_head_dim=32, num_global_key_value_heads=1)
    kind = importlib.import_module("mlx_lm.models." + config["model_type"])
    model = kind.Model(kind.ModelArgs.from_dict(config))
    weights = dict(mx.load(folder + "/model.safetensors"))
    for name in [n for n in weights if ".mlp.experts.0." in n and "qwen3_5" in config["model_type"]]:  # one array for all experts there
        one = [weights.pop(name.replace(".experts.0.", f".experts.{n}.")) for n in range(8)]
        weights[name.replace(".experts.0.", ".switch_mlp.")] = mx.stack(one)
    weights = model.sanitize(weights) if hasattr(model, "sanitize") else weights
    wanted = {name for name, _ in tree_flatten(model.parameters())}
    left = [name for name in weights if name not in wanted and "vis" not in name and "multi_modal" not in name]
    assert not left and wanted <= set(weights), (left[:3], sorted(wanted - set(weights))[:3])
    model.load_weights([(name, w) for name, w in weights.items() if name in wanted])
    return np.array(model(mx.array([TEXT]))[0].astype(mx.float32))


@pytest.mark.parametrize("family", FAMILIES)
def test_the_scores_are_those_of_another_implementation_of_the_family(made, opened, family):
    pytest.importorskip("mlx_lm")
    engine, ref = opened(made(family))
    ours, theirs = read(engine, ref, "a", TEXT), by_mlx(made(family))
    assert np.abs(ours - theirs).max() < 1e-3 * ours.std() and (ours.argmax(1) == theirs.argmax(1)).all()


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("name", ["muse_glimmer", "qwen3_5_moe"])
def test_the_scores_are_those_another_implementation_gave_on_another_machine(name, dtype):
    """As the test above, where mlx_lm does not run: on Linux this is the only other implementation they are set beside."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "small_originals"))
    import compared

    found = compared.said_of(*compared.read(compared.KEPT / name, "cpu", dtype))
    assert compared.passes(found, name, dtype), found
    with np.load(compared.KEPT / name / "scores.npz") as kept:
        wrong = np.roll(kept["scores"], 1, axis=0)  # (the check does tell: another position's scores do not pass)
    assert not compared.passes(compared.said_of(wrong, np.roll(wrong, -1, axis=0)), name, dtype)


def of_equals_the(which, monkeypatch):
    """Of equal values ``Tensor.topk`` takes any, and takes others on another kind of processor. Qwen4 chooses the
    stretches of text a position looks at with it, by scores that are exactly 0 for a stretch no head is drawn to: here
    the earliest or the latest of those that stand at the cut is taken, whatever the processor. Says how often."""
    topk, met = torch.Tensor.topk, []

    def settled(self, k, dim=-1, **said):
        if self.shape[dim] <= k:
            return topk(self, k, dim=dim, **said)
        each = self if which == "earliest" else self.flip(dim)
        values, at = each.sort(dim=dim, descending=True, stable=True)
        met.extend(values.select(dim, k)[values.select(dim, k) == values.select(dim, k - 1)].flatten().tolist())
        at = at.narrow(dim, 0, k)
        return torch.return_types.topk((values.narrow(dim, 0, k), at if which == "earliest" else self.shape[dim] - 1 - at))

    monkeypatch.setattr(torch.Tensor, "topk", settled)
    return met


@pytest.mark.parametrize("dtype, within", [("float32", 1e-5), ("float16", 0.01), ("bfloat16", 0.1)])
def test_qwen4s_scores_are_the_ones_kept(opened, tmp_path, monkeypatch, dtype, within):
    met = of_equals_the("earliest", monkeypatch)
    kept = pathlib.Path(__file__).parent / "qwen4_small"
    shutil.copy(kept / "model.safetensors", tmp_path)
    config = json.loads((kept / "config.json").read_text()) | {"architectures": ["Qwen4ExpForCausalLM"], "model_type": "qwen4_exp_text"}
    (tmp_path / "config.json").write_text(json.dumps(config))  # the library's names for the family in 5.24; the published files are named as the kept ones are, and need 5.26
    engine, ref = opened(str(tmp_path), dtype)
    texts = json.loads((kept / "texts.json").read_text())
    for name, theirs in np.load(kept / "scores.npz").items():
        assert off(read(engine, ref, name, texts[name]), theirs) < within
    assert 0 in met and not any(level for level in met if level > -1e30)  # two of the texts have stretches level at the cut, all of them at 0 (from 5.27 also those out of sight, level at the lowest number)
    if dtype == "float32":  # which of them is taken does show: the last position of those texts looks elsewhere
        of_equals_the("latest", monkeypatch)
        assert off(read(engine, ref, "again", texts["21"]), np.load(kept / "scores.npz")["21"]) == pytest.approx(0.0088080, abs=1e-5)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_one_pass_is_the_librarys_own_and_a_text_in_pieces_or_a_token_at_a_time_is_no_further_off(made, opened, family, dtype):
    model = getattr(transformers, FAMILIES[family][0])
    with torch.no_grad():
        right, theirs = (model.from_pretrained(made(family), dtype=kind).eval()(torch.tensor([TEXT])).logits[0].float().numpy()
                         for kind in (torch.float32, getattr(torch, dtype)))
    engine, ref = opened(made(family), dtype)
    assert np.array_equal(read(engine, ref, "one", TEXT), theirs)
    # how far the type itself is off in one pass is what reading otherwise may be off by too
    within = max(1.5 * off(theirs, right), 1e-4)
    assert off(scores(engine.run(ref, "last", tokens=TEXT, with_scores=True)), right[-1:]) < 2 * within  # asked for the last alone
    # two jobs by turns: neither sees what the other read
    read(engine, ref, "other", TEXT[40:80])
    several = [read(engine, ref, "several", TEXT[:50])]
    for token in TEXT[50:]:
        several.append(read(engine, ref, "several", [token]))
        engine.run(ref, "other", tokens=[token])
    assert off(np.concatenate(several), right) < within
    assert engine.tokens_read(ref, "several") == 90 and engine.job_bytes(ref, "several") > 0


@pytest.mark.parametrize("family", FAMILIES)
def test_a_job_is_taken_back_where_every_position_is_kept_and_else_only_whole(made, opened, family):
    engine, ref = opened(made(family))
    right = read(engine, ref, "a", TEXT)
    read(engine, ref, "b", TEXT[:60])
    engine.fork(ref, "b", "c")
    assert np.abs(read(engine, ref, "c", TEXT[60:]) - right[60:]).max() < 1e-3 * right.std()  # and "b" is left as it stood
    if family in TAKEN_BACK:
        assert engine.goes_back(ref) is None and engine.given_back(ref) is None
        engine.fork(ref, "b", "d", upto=40)
        engine.rewind(ref, "b", 20)
        for job in "bd":
            assert np.abs(read(engine, ref, job, TEXT[40:]) - right[40:]).max() < 1e-3 * right.std()
    else:
        assert engine.goes_back(ref) == 0 and engine.given_back(ref) == 0
        with pytest.raises(CannotTakeBack):
            engine.rewind(ref, "b", 1)
        with pytest.raises(CannotTakeBack):
            engine.fork(ref, "b", "d", upto=40)
        assert engine.tokens_read(ref, "b") == 60 and engine.tokens_read(ref, "d") == 0
        assert np.abs(read(engine, ref, "b", TEXT[60:]) - right[60:]).max() < 1e-3 * right.std()
    engine.rewind(ref, "c", 90)
    assert np.abs(read(engine, ref, "c", TEXT) - right).max() < 1e-3 * right.std()


def test_a_token_is_chosen_among_allowed_ones_and_the_first_of_equals_is_taken(made, opened):
    engine, ref = opened(made("Qwen2"))
    row = scores(engine.run(ref, "a", tokens=TEXT, with_scores=True))[0]
    some = [4, 17, 200]
    bits = np.zeros(TOKENS, dtype=np.uint8)
    bits[some] = 1
    mask = np.packbits(bits, bitorder="little").tobytes()
    out = engine.run(ref, "b", tokens=TEXT, last=2, allowed=Allowed((Array((40,), "uint8", mask),), (None, 0)))
    right = some[int(row[some].argmax())]
    assert out.tokens[1] == right and out.unmasked[0] is None
    assert out.unmasked[1] == (int(row.argmax()), round(float(row.max()) * 4096), round(float(row[right]) * 4096))
    for wrong in (Allowed((Array((39,), "uint8", mask[:39]),), (0,)), Allowed((Array((40,), "uint8", bytes(40)),), (0,))):
        with pytest.raises(EngineError):
            engine.run(ref, "a", tokens=[5], allowed=wrong)
    assert engine.tokens_read(ref, "a") == 90 and engine.scored_tokens(ref) == TOKENS
    drawn = engine.run(ref, "c", tokens=TEXT, sampling=Sampling(0.8, seed=1), allowed=Allowed((Array((40,), "uint8", mask),), (0,)))
    assert drawn.tokens[0] in some
    held = engine._held[ref].model
    with torch.no_grad():
        held.lm_head.weight[11] = held.lm_head.weight[7]
    for n in range(20):
        assert engine.run(ref, f"equal {n}", tokens=[n + 20]).tokens[0] != 11


def test_drawing_follows_the_seed_and_the_place_in_the_text(made, opened):
    engine, ref = opened(made("Qwen2"))
    texts = [list(engine.generate(ref, f"{seed} {n}", TEXT[:10], 12, Sampling(1.0, seed=seed))) for seed in (1, 2) for n in (1, 2)]
    assert texts[0] == texts[1] != texts[2] == texts[3]
    with pytest.raises(NotOffered):
        engine.run(ref, "a", tokens=[5], sampling=Sampling(1.0, seed=1, top_k=5))


def test_what_is_not_the_model_as_published_is_refused_and_not_put_right(made, opened, tmp_path, monkeypatch):
    engine, ref = opened(made("Qwen2"))
    with pytest.raises(EngineError, match="whole model only"):
        engine.bytes_together([replace(ref, part=Part(0, 4, reads_tokens=True, gives_scores=False))])
    with pytest.raises(EngineError, match="computes in"):
        engine.bytes_together([replace(ref, compute_dtype="float16")])

    def changed(name, config=lambda c: None, weights=lambda w: None):
        from safetensors.torch import load_file, save_file

        folder = tmp_path / name
        shutil.copytree(made("Qwen2"), folder)
        said = json.loads((folder / "config.json").read_text())
        config(said)
        (folder / "config.json").write_text(json.dumps(said))
        held = load_file(folder / "model.safetensors")
        weights(held)
        save_file(held, folder / "model.safetensors", metadata={"format": "pt"})
        return str(folder)

    for name, why, how in (
        ("unknown", "does not have", dict(config=lambda c: c.update(architectures=["NoSuchForCausalLM"]))),
        ("unnamed", "does not have", dict(config=lambda c: c.pop("architectures"))),
        ("absent", "not on this machine", dict(weights=lambda w: None)),
        ("bits", "fewer bits", dict(config=lambda c: c.update(quantization_config={"bits": 4}))),
        ("lacking", "missing keys", dict(weights=lambda w: w.pop("model.layers.3.self_attn.q_proj.weight"))),
        ("more", "unexpected keys", dict(weights=lambda w: w.update({"model.layers.3.extra.weight": torch.ones(4)}))),
    ):
        folder = changed(name, **how)
        if name == "absent":
            (pathlib.Path(folder) / "model.safetensors").unlink()
        with pytest.raises(EngineError, match=why):
            opened(folder)
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path / "hub"))
    with pytest.raises(EngineError, match="fetch its files first"):  # nothing is fetched by being asked about
        TransformersEngine("cpu", "float32").bytes_together([ChunkRef("nobody/has-this-model")])


def test_a_model_in_several_files_is_held_whole_and_one_file_short_is_refused(made, opened, tmp_path):
    folder = tmp_path / "parts"
    transformers.Qwen2ForCausalLM.from_pretrained(made("Qwen2"), dtype=torch.float32).save_pretrained(folder, max_shard_size="200KB")
    parts = sorted(folder.glob("*.safetensors"))
    assert len(parts) > 2
    (one, ref), (several, its) = opened(made("Qwen2")), opened(str(folder))
    assert np.array_equal(read(one, ref, "a", TEXT), read(several, its, "a", TEXT)) and several.bytes_together([its]) == one.bytes_together([ref])
    parts[1].unlink()
    with pytest.raises(EngineError, match="1 of its"):
        opened(str(folder))


@pytest.mark.parametrize("raised", [torch.OutOfMemoryError("CUDA out of memory"), RuntimeError("MPS backend out of memory (MPS allocated: 0 bytes)"),
                                    RuntimeError("Invalid buffer size: 400.00 GiB")])  # (the last two as an Apple GPU says it)
def test_a_text_the_device_has_no_memory_for_is_told_as_that_with_how_far_it_had_read(made, opened, monkeypatch, raised):
    from fjotur.front import no_room_here

    engine, ref = opened(made("Qwen2"))
    engine.run(ref, "long", tokens=TEXT[:10])

    def full(*_, **__):
        raise raised

    with monkeypatch.context() as short:
        short.setattr(type(engine._loaded(ref).model), "forward", full)
        with pytest.raises(NoRoom) as error:
            engine.run(ref, "long", tokens=TEXT[10:40])
    told = no_room_here(error.value, 5)
    assert (told.positions, told.read) == (40, 10) and "not the memory for a text this long" in str(told)
    read(engine, ref, "long", TEXT)  # and the job is gone, to be read again from its start


def test_drawn_tokens_come_as_often_as_their_scores_say(made, opened):
    engine, ref = opened(made("Qwen2"))
    row = scores(engine.run(ref, "a", tokens=TEXT[:10], with_scores=True))[0].astype(np.float64)
    some = [4, 17]
    bits = np.zeros(TOKENS, dtype=np.uint8)
    bits[some] = 1
    allowed = Allowed((Array((40,), "uint8", np.packbits(bits, bitorder="little").tobytes()),), (0,))
    temperature = abs(row[4] - row[17])  # so that one is e times as likely as the other
    got = [engine.run(ref, f"{seed}", tokens=TEXT[:10], sampling=Sampling(temperature, seed=seed), allowed=allowed).tokens[0] for seed in range(400)]
    likelier = some[int(row[some].argmax())]
    assert abs(got.count(likelier) / 400 - np.e / (1 + np.e)) < 0.08


def test_scores_that_are_no_numbers_are_refused_and_not_taken_for_token_0(made, opened):
    engine, ref = opened(made("Qwen2"), "float16")
    with torch.no_grad():
        for layer in engine._held[ref].model.model.layers:
            layer.mlp.up_proj.weight[:] = layer.mlp.down_proj.weight[:] = 6e4  # past what 16 bits hold, once added up
    with pytest.raises(EngineError, match="not numbers"):
        engine.run(ref, "a", tokens=TEXT)
    assert engine.tokens_read(ref, "a") == 0


def test_a_device_with_it_writes_the_librarys_own_greedy_text(made, opened):
    folder = made("Muse Glimmer")
    engine = TransformersEngine("cpu", "float32", locate=pathlib.Path)
    try:
        ref = ChunkRef(folder)
        device = DeviceAgent("card", engine, 2**30)
        device.assign([Slot("0", 1, None, frozenset({ref}))])
        wrote = list(device.generate("g", ref, "a", TEXT[:40], 20))
        model = transformers.MuseGlimmerForConditionalGeneration.from_pretrained(folder, dtype=torch.float32)
        theirs = model.generate(torch.tensor([TEXT[:40]]), max_new_tokens=20, do_sample=False, eos_token_id=None)[0, 40:].tolist()
        assert wrote == theirs
        assert engine.used_bytes() >= engine.bytes_together([ref]) > 0 and engine.positions(ref) == 512
        device.assign([])
        assert engine.used_bytes() == 0
    finally:
        engine.close()


def test_what_a_pass_cannot_do_is_refused_before_anything_of_the_job_is_touched(made, opened):
    engine, ref = opened(made("Qwen2"))
    right = read(engine, ref, "a", TEXT[:50])
    state = Array((1, 64), "float32", bytes(256))
    for why, asked in (("reads tokens", dict(hidden=state)), ("reads tokens", dict(tokens=[5], hidden=state)), ("last 2 positions", dict(tokens=[5], last=2)),
                       ("last 0 positions", dict(tokens=[5], last=0)), ("at most", dict(tokens=[5] * 463)), ("at most", dict(tokens=[5] * 473, rewind=10)),
                       ("only 50 were read", dict(tokens=[5], rewind=51))):
        with pytest.raises(EngineError, match=why):
            engine.run(ref, "a", **asked)
        assert engine.tokens_read(ref, "a") == 50
    again = scores(engine.run(ref, "a", tokens=TEXT[40:50], rewind=10, last=10, with_scores=True))
    assert np.abs(again - right[40:]).max() < 1e-3 * right.std() and engine.tokens_read(ref, "a") == 50
    assert engine.run(ref, "a", tokens=[5] * 462).read == 512  # as many as it reads, and no more
    with pytest.raises(EngineError, match="already loaded"):
        engine.load(ref)
    with pytest.raises(EngineError, match="stays on this device"):
        engine.export_state(ref, "a")
    with pytest.raises(EngineError, match="no job from another device"):
        engine.import_state(ref, "b", None)


def test_allowed_tokens_the_model_rules_out_are_still_chosen_among_and_said(made, opened, monkeypatch):
    engine, ref = opened(made("Qwen2"))
    plain = engine._pass

    def ruled_out(*given):
        rows, memory = plain(*given)
        rows = rows.clone()
        rows[:, [4, 17]] = -torch.inf
        return rows, memory

    monkeypatch.setattr(engine, "_pass", ruled_out)
    bits = np.zeros(TOKENS, dtype=np.uint8)
    bits[[4, 17]] = 1
    allowed = Allowed((Array((40,), "uint8", np.packbits(bits, bitorder="little").tobytes()),), (0,))
    out = engine.run(ref, "a", tokens=TEXT, allowed=allowed)
    assert out.tokens == (4,) and out.unmasked[0][2] == -(2**31) and out.read == 90


def test_a_library_older_than_it_has_been_run_with_is_refused(monkeypatch):
    for version, right in (("4.57.1", False), ("5.23.9", False), ("5.24.0", True), ("5.30.0.dev0", True), ("6.0.0", True)):
        monkeypatch.setattr("transformers.__version__", version)
        if right:
            TransformersEngine("cpu", "float32").close()
        else:
            with pytest.raises(EngineError, match="5.24 or later"):
                TransformersEngine("cpu", "float32")


@pytest.mark.parametrize("family", ["Qwen2", "Qwen3.5"])
def test_a_token_the_model_has_not_and_a_count_that_is_no_count_are_refused_before_the_job_is_touched(made, opened, family):
    engine, ref = opened(made(family))
    right = read(engine, ref, "never asked", TEXT[:60])
    read(engine, ref, "asked", TEXT[:60])
    for token in (TOKENS, TOKENS + 1, 10**6, 2**31, 2**40, -1, -TOKENS - 1, True, 1.0, "3", None):
        with pytest.raises(EngineError, match="not a token of this model"):
            engine.run(ref, "asked", tokens=[9, token])
        with pytest.raises(EngineError, match="not a token of this model"):
            engine.run(ref, "asked", tokens=[token], rewind=60)  # (nothing is taken back for a pass that is refused)
        with pytest.raises(EngineError, match="not a token of this model"):
            list(engine.generate(ref, "writes", [3, token], 2))
    for count in (-1, -60, -(2**40), True, 1.0, "1", None):
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            engine.rewind(ref, "asked", count)
        with pytest.raises(EngineError, match="that is not a number of tokens"):
            engine.run(ref, "asked", tokens=[9], rewind=count)
    with pytest.raises(EngineError, match="only 60 were read"):
        engine.rewind(ref, "asked", 61)
    for last in (0, 3, -1, 1.5, True, "1", None, 2**40):
        with pytest.raises(EngineError, match="asked for the last"):
            engine.run(ref, "asked", tokens=[9, 9], rewind=2, last=last, with_scores=True)  # (nor for one asked about positions it has not)
    # It stands as it stood: what it reads next is what a job that was never asked reads.
    assert engine.tokens_read(ref, "asked") == 60
    assert np.array_equal(read(engine, ref, "asked", TEXT[60:]), read(engine, ref, "never asked", TEXT[60:])) and len(right) == 60
