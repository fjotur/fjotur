"""Muse Glimmer's text model in the float original (``integer_model``), against the library's own computation of
the same weights: small random models the library makes."""
import json
import math
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reference"))
import integer_model  # noqa: E402

VOCAB, WIDTH, HEADS, HEAD = 97, 32, 4, 8
PLAIN = integer_model.How("as the library computes it")


def a_muse(directory, layers=6, window=5, change=None, small=1e-5, small_back=1e-8, factor=3.87, inner=48, cap=1.5):
    """A small random Muse Glimmer, made and saved by the library with the part that reads pictures beside it: of
    every four layers, counted from the last, three look at the last ``window`` positions and turn by the position,
    and one looks at everything and turns nothing. Every gain is moved off what it starts as (a layer's four are
    kept as what they are over 1, and start at nothing), and the matrix of the scores is one of its own.
    ``small``: the number under the root where the stream, a query and a key are read; ``small_back``: the one
    under the root of what a step makes; ``factor``: what a query is multiplied by after it is normalised;
    ``cap``: the limit the scores are bent towards (the model's own is 20, which scores of random weights, a fifth
    of what the matrix gives, come nowhere near)."""
    pytest.importorskip("transformers")
    try:
        from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration
    except ImportError:
        pytest.skip("this library has no Muse Glimmer")
    config = MuseGlimmerConfig(
        text_config=dict(vocab_size=VOCAB, hidden_size=WIDTH, intermediate_size=inner, num_hidden_layers=layers, num_attention_heads=HEADS, num_key_value_heads=2,
                         head_dim=HEAD, sliding_window=window, rms_norm_eps=small, post_norm_eps=small_back, qk_scale_factor=factor, max_position_embeddings=64,
                         final_logit_softcapping=cap, tie_word_embeddings=False, pad_token_id=0, eos_token_id=1, bos_token_id=2),
        vision_config=dict(hidden_size=16, intermediate_size=24, num_hidden_layers=1, num_attention_heads=2, patch_size=2, pos_emb_height=2, pos_emb_width=2),
        out_hidden_size=64, projector_hidden_size=24, image_token_id=VOCAB - 1, video_token_id=VOCAB - 2)
    torch.manual_seed(5)
    theirs = MuseGlimmerForConditionalGeneration(config).eval()
    with torch.no_grad():
        for name, held in theirs.named_parameters():
            if "language_model" not in name and not name.startswith("lm_head"):
                continue
            if name.endswith("layernorm.weight"):
                held.copy_(torch.rand_like(held) * 1.5 - 0.75)  # (kept as what the gain is over 1)
            elif "norm" in name:
                held.copy_(torch.rand_like(held) * 1.5 + 0.25)
            elif held.dim() >= 2:
                held.copy_(torch.randn_like(held) / math.sqrt(held.shape[-1]) * 2.0)
        for name, to in (change or {}).items():
            dict(theirs.named_parameters())[name].copy_(torch.as_tensor(to))
    theirs.save_pretrained(directory)
    return theirs


@pytest.fixture
def in_64_bits(monkeypatch):
    """The library's Muse Glimmer made to compute in 64-bit floating point throughout. Whatever the weights are,
    its normalisations, its turning and the softmax of its scores drop to 32 bits; what that loses is no part of
    the model, and a few layers of random weights make it large enough to hide a real difference."""
    from transformers.models.muse_glimmer import modeling_muse_glimmer as library

    def normed(self, hidden_states):
        out = self._norm(hidden_states)
        return out * self.weight if self.with_scale else out

    def centred(self, x):
        return self._norm(x) * (1.0 + self.weight)

    def turning(self, x, position_ids):
        angles = position_ids[..., None].to(torch.float64) * self.inv_freq.to(torch.float64)
        both = torch.cat((angles, angles), dim=-1)
        return both.cos(), both.sin()

    def attended(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        shares = torch.matmul(query, library.repeat_kv(key, module.num_key_value_groups).transpose(2, 3)) * scaling
        shares = torch.softmax(shares if attention_mask is None else shares + attention_mask, dim=-1)
        return torch.matmul(shares, library.repeat_kv(value, module.num_key_value_groups)).transpose(1, 2).contiguous(), shares

    monkeypatch.setattr(library.MuseGlimmerRMSNorm, "forward", normed)
    monkeypatch.setattr(library.MuseGlimmerTextCenteredRMSNorm, "forward", centred)
    monkeypatch.setattr(library.MuseGlimmerTextRotaryEmbedding, "forward", turning)
    monkeypatch.setattr(library, "eager_attention_forward", attended)

    def made(theirs, layouts):
        theirs = theirs.double()
        theirs.config.text_config._attn_implementation = "eager"
        turnings = theirs.model.language_model.rotary_emb
        at = next(layout for layout in layouts if layout.pairs)  # the angles' rates again, in 64 bits, by the library's own formula
        rates = at.theta ** (-torch.arange(0, at.head, 2, dtype=torch.float64) / at.head)
        assert torch.allclose(turnings.inv_freq.double(), rates, rtol=1e-6)
        turnings.inv_freq = rates
        return theirs

    return made


def scores_of(theirs, tokens):
    with torch.no_grad():
        return theirs(input_ids=torch.tensor([tokens])).logits[0].double()


def some_tokens(count, seed=1):
    return torch.randint(3, VOCAB - 2, (count,), generator=torch.Generator().manual_seed(seed)).tolist()


@pytest.mark.parametrize("small", [(1e-5, 1e-8), (3.0, 0.5)], ids=["the model's small numbers", "small numbers as large as the rows"])
def test_muse_is_computed_as_the_library_computes_it(tmp_path, in_64_bits, small):
    """Every position's scores, to what 64-bit floating point keeps: with a window shorter than the text, layers
    that turn nothing among layers that turn every pair, a value taken as its matrix gives it, what attention gives
    passed through a gate of its own matrix, a token's row normalised and the scores' factor taken into the
    weights, and the scores bent towards their limit. And with the small numbers under the roots as large as the
    rows' mean squares: where each stands then decides the scores, and the two are told apart."""
    theirs = a_muse(tmp_path, small=small[0], small_back=small[1])
    model = integer_model.Model(tmp_path)
    layouts = model.source.layouts
    assert isinstance(model.family, integer_model.GatedStepsNormedBack) and model.cap == 1.5 and model.head_name == "lm_head.weight"
    assert [at.window for at in layouts] == [5, None, 5, 5, 5, None] and [at.pairs for at in layouts] == [4, 0, 4, 4, 4, 0]
    assert {(at.heads, at.head, at.kv_heads, at.v_from_k, at.values_normed, at.gate) for at in layouts} == {(HEADS, HEAD, 2, False, False, True)}
    assert model.left_out == {part: len([name for name in theirs.state_dict() if name.startswith("model." + part)]) for part in ("vision_tower.", "vision_adapter.", "vision_projection.")}
    assert all(model.left_out.values())  # (the part that reads pictures is in the files, and passed over knowingly)
    tokens = some_tokens(23)
    want = scores_of(in_64_bits(theirs, layouts), tokens)
    with torch.no_grad():
        got = model.forward(tokens, PLAIN, at=list(range(len(tokens))))
    assert got.shape == want.shape and 0.6 * 1.5 < float(want.abs().max()) < 1.5  # (scores large enough for the limit to bend them)
    assert float((got - want).abs().max()) < 1e-9


@pytest.mark.parametrize("what", ["a layer that looks at everything turned as the others are", "no window", "a value normalised", "no gate",
                                  "a query not multiplied", "a layer's gains taken as they are kept", "the last gains taken as over 1",
                                  "a token's row as it is kept", "the scores not multiplied", "one small number for every root"])
def test_each_thing_muse_does_its_own_way_is_what_decides_its_scores(tmp_path, in_64_bits, what, monkeypatch):
    """The same weights read with one of the model's own ways left out give other scores than the library's: none
    of them is a thing the comparison above would pass without."""
    theirs = a_muse(tmp_path, small=0.3, small_back=0.05)
    tokens = some_tokens(23)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    text = said["text_config"]
    if what == "a layer that looks at everything turned as the others are":
        text["layer_rope_theta"] = [text["rope_parameters"]["rope_theta"]] * len(text["layer_rope_theta"])
    elif what == "no window":
        text["layer_types"] = ["full_attention"] * len(text["layer_types"])
    elif what == "a query not multiplied":
        text["qk_scale_factor"] = 1.0
    elif what == "the scores not multiplied":
        text["output_multiplier"] = 1.0
    elif what == "one small number for every root":
        text["post_norm_eps"] = text["rms_norm_eps"]
    (tmp_path / "config.json").write_text(json.dumps(said), encoding="utf-8")
    family = integer_model.GatedStepsNormedBack
    if what == "a value normalised":
        monkeypatch.setattr(family, "values_normed", True)
    elif what == "no gate":
        monkeypatch.setattr(family, "gate", False)
        with pytest.raises(ValueError, match="gate_proj"):  # (a matrix of the files that nothing reads is a model not computed)
            integer_model.Model(tmp_path)
        monkeypatch.setattr(family, "left_out", (*family.left_out, *(f"layers.{layer}.self_attn.gate_proj." for layer in range(6))))
    elif what == "a layer's gains taken as they are kept":
        monkeypatch.setattr(family, "over_one", ())
    elif what == "the last gains taken as over 1":
        monkeypatch.setattr(family, "over_one", (*family.over_one, "norm.weight"))
    elif what == "a token's row as it is kept":
        monkeypatch.setattr(family, "rows_normed", False)
    model = integer_model.Model(tmp_path)
    want = scores_of(in_64_bits(theirs, model.source.layouts if what != "a layer that looks at everything turned as the others are" else model.source.layouts[:1]), tokens)
    with torch.no_grad():
        got = model.forward(tokens, PLAIN, at=list(range(len(tokens))))
    assert float((got - want).abs().max()) > 1e-3


def test_a_muse_of_a_kind_not_computed_is_refused(tmp_path):
    """A configuration that asks for something the reading here does not do is refused, by what it asks for."""
    a_muse(tmp_path)
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    for key, other, saying in (("attention_bias", True, "attention_bias"), ("hidden_activation", "relu6", "hidden_activation"),
                               ("layer_types", ["full_attention", "chunked_attention"] * 3, "chunked_attention")):
        (tmp_path / "config.json").write_text(json.dumps({**said, "text_config": {**said["text_config"], key: other}}), encoding="utf-8")
        with pytest.raises(ValueError, match=saying):
            integer_model.Model(tmp_path)
