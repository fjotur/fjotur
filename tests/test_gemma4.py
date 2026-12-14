"""Gemma 4's text model in the float original (``integer_model``), against the library's own computation of the same
weights: small random models the library makes, dense and with experts."""
import json
import math
import pathlib
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reference"))
import integer_model  # noqa: E402

VOCAB, WIDTH, HEADS = 97, 32, 4
PLAIN = integer_model.How("as the library computes it")


def a_gemma4(directory, experts=False, kinds=None, window=5, change=None, small=1e-6, inner=48, expert_inner=12):
    """A small random Gemma 4 text model, made and saved by the library: two layers that look at the last ``window``
    positions to one that looks at everything, heads of 8 and of 16 columns, a quarter of the wider head turned,
    its value the key's sum. Every gain, every layer's own number and (``experts``) the router's numbers are moved
    off what they start as: started as they are, half of what is checked here would be multiplying by 1.
    ``small``: the number the model has under the root of every normalisation."""
    pytest.importorskip("transformers")
    try:
        from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
        from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
    except ImportError:
        pytest.skip("this library has no Gemma 4")
    kinds = kinds or ["sliding_attention", "sliding_attention", "full_attention"] * 2
    config = Gemma4TextConfig(
        vocab_size=VOCAB, hidden_size=WIDTH, intermediate_size=inner, num_hidden_layers=len(kinds), num_attention_heads=HEADS, num_key_value_heads=2,
        head_dim=8, global_head_dim=16, num_global_key_value_heads=1, attention_k_eq_v=True, sliding_window=window, layer_types=kinds,
        final_logit_softcapping=30.0, hidden_size_per_layer_input=0, rms_norm_eps=small, max_position_embeddings=64,
        rope_parameters={"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                         "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}},
        enable_moe_block=experts, num_experts=8 if experts else None, top_k_experts=3 if experts else None, moe_intermediate_size=expert_inner if experts else None,
        pad_token_id=0, eos_token_id=1, bos_token_id=2)
    torch.manual_seed(5)
    theirs = Gemma4ForCausalLM(config).eval()
    held_by_name = {**dict(theirs.named_parameters()), **dict(theirs.named_buffers())}  # (a layer's own number is kept as a buffer)
    assert "model.layers.0.layer_scalar" in held_by_name and "model.layers.0.layer_scalar" in theirs.state_dict()
    with torch.no_grad():
        for name, held in held_by_name.items():
            if name.endswith("layer_scalar"):
                held.copy_(torch.rand(1) * 0.95 + 0.04)
            elif "norm" in name or name.endswith(("router.scale", "per_expert_scale")):
                held.copy_(torch.rand_like(held) * 1.5 + 0.25)
            elif held.is_floating_point() and held.dim() >= 2:
                held.copy_(torch.randn_like(held) / math.sqrt(held.shape[-1]) * 2.0)
        for name, to in (change or {}).items():
            held_by_name[name].copy_(torch.as_tensor(to))
    theirs.save_pretrained(directory)
    return theirs


@pytest.fixture
def in_64_bits(monkeypatch):
    """The library's Gemma 4 made to compute in 64-bit floating point throughout. Whatever the weights are, its
    normalisations, its turning and its router drop to 32 bits, and its experts are summed by a product that takes
    no 64-bit numbers; what that loses is no part of the model, and a few layers of random weights make it large
    enough to hide a real difference."""
    from transformers.models.gemma4 import modeling_gemma4 as library

    def normed(self, hidden_states):
        out = self._norm(hidden_states)
        return out * self.weight if self.with_scale else out

    def turning(self, x, position_ids, layer_type):
        angles = position_ids[..., None].to(torch.float64) * getattr(self, f"{layer_type}_inv_freq").to(torch.float64)
        both = torch.cat((angles, angles), dim=-1)
        return both.cos(), both.sin()

    def routed(self, hidden_states):
        hidden_states = self.norm(hidden_states) * self.scale * self.scalar_root_size
        shares = torch.nn.functional.softmax(self.proj(hidden_states), dim=-1)
        weights, index = torch.topk(shares, k=self.config.top_k_experts, dim=-1)
        return shares, weights / weights.sum(dim=-1, keepdim=True) * self.per_expert_scale[index], index

    def experts(self, hidden_states, top_k_index, top_k_weights):
        total = torch.zeros_like(hidden_states)
        for row in range(hidden_states.shape[0]):
            for slot in range(top_k_index.shape[1]):
                expert = int(top_k_index[row, slot])
                gate, up = torch.nn.functional.linear(hidden_states[row], self.gate_up_proj[expert]).chunk(2, dim=-1)
                total[row] += torch.nn.functional.linear(self.act_fn(gate) * up, self.down_proj[expert]) * top_k_weights[row, slot]
        return total

    monkeypatch.setattr(library.Gemma4RMSNorm, "forward", normed)
    monkeypatch.setattr(library.Gemma4TextRotaryEmbedding, "forward", turning)
    monkeypatch.setattr(library.Gemma4TextRouter, "forward", routed)
    monkeypatch.setattr(library.Gemma4TextExperts, "forward", experts)

    def made(theirs, layouts):
        theirs = theirs.double()
        turnings = theirs.model.rotary_emb
        for kind in sorted(set(theirs.config.layer_types)):  # the angles' rates again, in 64 bits, by the library's own formula
            at = next(layout for layout, named in zip(layouts, theirs.config.layer_types) if named == kind)
            rates = torch.cat([at.theta ** (-torch.arange(0, 2 * at.pairs, 2, dtype=torch.float64) / at.head), torch.zeros(at.head // 2 - at.pairs, dtype=torch.float64)])
            assert torch.allclose(getattr(turnings, f"{kind}_inv_freq").double(), rates, rtol=1e-6)
            setattr(turnings, f"{kind}_inv_freq", rates)
        return theirs

    return made


def scores_of(theirs, tokens):
    with torch.no_grad():
        return theirs(input_ids=torch.tensor([tokens])).logits[0].double()


@pytest.mark.parametrize("small", [1e-6, 3.0], ids=["a small number of a millionth", "a small number as large as the rows"])
@pytest.mark.parametrize("experts", [False, True], ids=["dense", "dense beside experts"])
def test_gemma4_is_computed_as_the_library_computes_it(tmp_path, in_64_bits, experts, small):
    """Every position's scores, to what 64-bit floating point keeps: with a window shorter than the text, a layer
    whose heads are wider and turned only in part, a value that is the key's sum, each layer's own number and the
    embedding's constant taken into the weights, and the scores bent towards their limit. And with a small number
    under the roots as large as the rows' mean squares: where it stands in each normalisation then decides the
    scores (at a millionth, one left out or taken times a constant would not show)."""
    theirs = a_gemma4(tmp_path, experts, small=small)
    model = integer_model.Model(tmp_path)
    assert isinstance(model.family, integer_model.StepsNormedBack) and model.cap == 30.0
    assert [at.window for at in model.source.layouts] == [5, 5, None] * 2 and [at.head for at in model.source.layouts] == [8, 8, 16] * 2
    assert [(at.kv_heads, at.pairs, at.v_from_k) for at in model.source.layouts[1:3]] == [(2, 4, False), (1, 2, True)]
    assert model.source.scales[0] == float(torch.tensor(WIDTH ** 0.5, dtype=torch.float32)) and model.source.scales[-1] < 0.5 * model.source.scales[0]
    assert not any(name.endswith("layer_scalar") for name in model.shapes) and "layers.2.self_attn.v_proj.weight" not in model.shapes
    tokens = torch.randint(3, VOCAB, (23,), generator=torch.Generator().manual_seed(1)).tolist()
    want = scores_of(in_64_bits(theirs, model.source.layouts), tokens)
    with torch.no_grad():
        got = model.forward(tokens, PLAIN, at=list(range(len(tokens))))
    assert got.shape == want.shape and float(want.abs().max()) > (3 if small < 1 else 0.1)  # (scores large enough for the limit to bend them, at the model's usual small number)
    assert float((got - want).abs().max()) < 1e-9


def test_a_window_is_the_positions_a_layer_looks_at_itself_among_them(tmp_path, in_64_bits):
    """At a window of W a position looks at itself and the W - 1 before it: the texts one shorter than the window,
    as long, and one longer are where a window off by one shows."""
    theirs = a_gemma4(tmp_path, kinds=["sliding_attention"] * 2, window=6)
    model = integer_model.Model(tmp_path)
    theirs = in_64_bits(theirs, model.source.layouts)
    for count in (5, 6, 7, 13):
        tokens = torch.randint(3, VOCAB, (count,), generator=torch.Generator().manual_seed(count)).tolist()
        with torch.no_grad():
            got = model.forward(tokens, PLAIN, at=list(range(count)))
        assert float((got - scores_of(theirs, tokens)).abs().max()) < 1e-9
    # and the window is what decides it: the same weights read with a window one shorter give other scores from the seventh position on
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    (tmp_path / "config.json").write_text(json.dumps({**said, "sliding_window": 5}), encoding="utf-8")
    with torch.no_grad():
        shorter = integer_model.Model(tmp_path).forward(tokens, PLAIN, at=list(range(count)))
    assert float((shorter[:5] - got[:5]).abs().max()) < 1e-12 and float((shorter[5:] - got[5:]).abs().max()) > 1e-6


def test_the_columns_put_in_another_order_are_the_ones_the_model_turns(tmp_path, in_64_bits):
    """A layer that looks at everything, with all it reads through the columns that are moved: the key's (and so the
    value's) weights only in the second turned run of a head, columns [head/2, head/2 + pairs), and a last matrix
    whose columns all differ. An order wrong in the query, the key, their gains or the last matrix's columns
    changes the scores; at position 0 nothing is turned, so the texts are longer than one."""
    kinds, head, pairs = ["full_attention"], 16, 2
    theirs = a_gemma4(tmp_path, kinds=kinds)
    with torch.no_grad():
        k = theirs.model.layers[0].self_attn.k_proj.weight
        kept = torch.zeros_like(k).reshape(-1, head, WIDTH)
        kept[:, head // 2:head // 2 + pairs] = k.reshape(-1, head, WIDTH)[:, head // 2:head // 2 + pairs]
        k.copy_(kept.reshape(k.shape))
        o = theirs.model.layers[0].self_attn.o_proj.weight
        o.copy_(o * torch.linspace(0.5, 2.0, o.shape[1])[None])
        theirs.model.layers[0].self_attn.q_norm.weight.copy_(torch.linspace(0.3, 1.7, head))
        theirs.model.layers[0].self_attn.k_norm.weight.copy_(torch.linspace(1.9, 0.4, head))
    theirs.save_pretrained(tmp_path)
    model = integer_model.Model(tmp_path)
    assert model.source.layouts[0].order()[:4] == [0, 1, 8, 9]
    tokens = torch.randint(3, VOCAB, (17,), generator=torch.Generator().manual_seed(2)).tolist()
    want = scores_of(in_64_bits(theirs, model.source.layouts), tokens)
    with torch.no_grad():
        got = model.forward(tokens, PLAIN, at=list(range(len(tokens))))
        assert float((got - want).abs().max()) < 1e-9
        # read without the reordering of any one of them, the scores are others
        for short in ("q_proj.weight", "k_proj.weight", "q_norm.weight", "k_norm.weight", "o_proj.weight"):
            other = integer_model.Model(tmp_path)
            other.raw[f"layers.0.self_attn.{short}"] = other.source.source.read(f"layers.0.self_attn.{short}")
            assert float((other.forward(tokens, PLAIN, at=list(range(len(tokens)))) - want).abs().max()) > 1e-6, short


def test_what_a_gemma4_configuration_turns_on_that_is_not_computed_is_refused(tmp_path):
    a_gemma4(tmp_path, kinds=["sliding_attention", "full_attention"])
    said = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    for change, refused in (({"hidden_size_per_layer_input": 8}, "hidden_size_per_layer_input = 8"), ({"num_kv_shared_layers": 1}, "num_kv_shared_layers = 1"),
                            ({"use_double_wide_mlp": True}, "use_double_wide_mlp = True"), ({"use_bidirectional_attention": "all"}, "read both ways"),
                            ({"hidden_activation": "relu"}, "hidden_activation = 'relu'"), ({"layer_types": ["sliding_attention", "chunked_attention"]}, "kind of layer not computed here"),
                            ({"rope_parameters": {**said["rope_parameters"], "full_attention": {"rope_theta": 1e6, "rope_type": "yarn"}}}, "rope_type = 'yarn'")):
        (tmp_path / "config.json").write_text(json.dumps({**said, **change}), encoding="utf-8")
        with pytest.raises(ValueError, match=refused):
            integer_model.Model(tmp_path)


@pytest.mark.parametrize("own", [0.0, -0.5])
def test_a_layer_whose_own_number_is_not_above_zero_is_refused(tmp_path, own):
    a_gemma4(tmp_path, kinds=["sliding_attention", "full_attention"], change={"model.layers.1.layer_scalar": [own]})
    with pytest.raises(ValueError, match="layer 1 multiplies the stream by"):
        integer_model.Model(tmp_path)


def given_out(saved, directory, kind=None, beside=None):
    """The model saved in ``saved`` as its makers give such a model out, in ``directory``: the part that reads text
    under a top configuration of the larger model, which leaves each layer's numbers of attention to be worked out
    (no ``per_layer_config``); the text's tensors under ``model.language_model.``, the tied table of scores not
    kept twice, and beside them the tensors of what reads pictures (and ``beside``: others, by name). ``kind``:
    the kind of number the tensors are kept in, where it is not to be the saved one."""
    from safetensors.torch import load_file, save_file

    directory.mkdir()
    text = {key: value for key, value in json.loads((saved / "config.json").read_text(encoding="utf-8")).items() if key != "per_layer_config"}
    assert "global_head_dim" not in text and "num_global_key_value_heads" not in text  # (the library saves what it worked out of these two, not them)
    text |= {"global_head_dim": 16, "num_global_key_value_heads": 1}  # as ``a_gemma4`` made it, and as the models given out say it
    (directory / "config.json").write_text(json.dumps({"model_type": "gemma4", "eos_token_id": [1, 106], "tie_word_embeddings": True,
                                                       "text_config": {**text, "model_type": "gemma4_text"}}), encoding="utf-8")
    held = {"model.language_model." + key.removeprefix("model."): value for key, value in load_file(saved / "model.safetensors").items() if key != "lm_head.weight"}
    held |= {"model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight": torch.ones(3, 3), "model.vision_tower.std_bias": torch.ones(3),
             "model.embed_vision.embedding_projection.weight": torch.ones(3, 3), **(beside or {})}
    save_file({key: value if kind is None else value.to(kind) for key, value in held.items()}, directory / "model.safetensors")
    return directory


@pytest.mark.parametrize("experts", [False, True], ids=["dense", "dense beside experts"])
def test_a_gemma4_as_it_is_given_out_is_read_as_the_one_the_library_saved(tmp_path, experts):
    """The library saves a model otherwise than its makers give it out: each layer's own numbers of attention
    written into the configuration, and the text model alone. Both are the same model here, to the last bit, and
    the files of what reads pictures are passed over and counted."""
    a_gemma4(tmp_path / "saved", experts)
    saved, given = integer_model.Model(tmp_path / "saved"), integer_model.Model(given_out(tmp_path / "saved", tmp_path / "given"))
    assert "per_layer_config" in saved.config and "per_layer_config" not in given.config
    assert given.source.layouts == saved.source.layouts and given.source.scales == saved.source.scales
    assert given.left_out == {"vision_tower.": 2, "embed_vision.": 1} and saved.left_out == {"vision_tower.": 0, "embed_vision.": 0}
    assert given.head_name == "embed_tokens.weight" and "lm_head.weight" not in given.shapes
    tokens = torch.randint(3, VOCAB, (19,), generator=torch.Generator().manual_seed(4)).tolist()
    with torch.no_grad():
        assert torch.equal(given.forward(tokens, PLAIN, at=list(range(19))), saved.forward(tokens, PLAIN, at=list(range(19))))
    # a tensor of a part that is neither the text's nor one passed over knowingly is refused, by name
    with pytest.raises(ValueError, match="1 tensor.s. that are not read here, the first 'audio_tower.proj.weight'"):
        integer_model.Model(given_out(tmp_path / "saved", tmp_path / "heard", beside={"model.audio_tower.proj.weight": torch.ones(2, 2)}))


def test_the_constant_a_tokens_row_is_multiplied_by_is_as_the_weights_are_kept(tmp_path):
    """The library holds the root of the width in the kind of number the weights are kept in: in bfloat16, as the
    models are given out, the root of 32 is 5.65625 and of 5,376 is 73.5 (not 5.6568... and 73.32...). A model read
    with the nearer number would be another model, by that much in everything a layer adds."""
    a_gemma4(tmp_path / "saved")
    model = integer_model.Model(given_out(tmp_path / "saved", tmp_path / "given", kind=torch.bfloat16))
    assert model.source.scales[0] == 5.65625 != float(torch.tensor(WIDTH ** 0.5, dtype=torch.float32))
    assert float(torch.tensor(5376 ** 0.5, dtype=torch.float32).to(integer_model.STORED["BF16"])) == 73.5
    with torch.no_grad():
        assert bool(torch.isfinite(model.forward([5, 9, 40, 77, 12], PLAIN, at=[4])).all())


def test_sixty_layers_whose_numbers_make_the_stream_a_thousand_million_times_smaller(tmp_path, in_64_bits):
    """The larger model given out has 60 layers, and their own numbers multiply to about 1.3e-9: kept without
    them, the stream grows by as much, and the small number under each root shrinks by the square. As deep and as
    small as that, the scores are still the library's, to what 60 layers leave of 64 bits: at the first position,
    which looks only at itself, nearly all of them; at the later ones, whose every layer weighs positions by sums
    that are not divided by anything (a rounding in one is a rounding in every weight after it), fewer."""
    kinds = (["sliding_attention"] * 5 + ["full_attention"]) * 10
    numbers = (torch.rand(60, generator=torch.Generator().manual_seed(8)) * 0.3 + 0.56).tolist()
    theirs = a_gemma4(tmp_path, kinds=kinds, change={f"model.layers.{layer}.layer_scalar": [own] for layer, own in enumerate(numbers)})
    model = integer_model.Model(tmp_path)
    assert "05" in model.config["per_layer_config"]  # (the library writes a layer's number with zeros before it once there are ten layers)
    assert [at.head for at in model.source.layouts] == [8, 8, 8, 8, 8, 16] * 10
    assert 1e-10 < model.source.scales[-1] / model.source.scales[0] < 1e-8
    tokens = torch.randint(3, VOCAB, (23,), generator=torch.Generator().manual_seed(3)).tolist()
    want = scores_of(in_64_bits(theirs, model.source.layouts), tokens)
    with torch.no_grad():
        got = model.forward(tokens, PLAIN, at=list(range(len(tokens))))
    assert float((got[0] - want[0]).abs().max()) < 1e-9
    assert float((got - want).abs().max()) < 1e-4 and torch.equal(got.argmax(-1), want.argmax(-1))
