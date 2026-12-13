"""How the files beside this one were made: a small random model of the kind after the one with layers of two kinds
(Qwen4-35B-A3B's and Qwen3.8-Flash-Next's structure), made and saved by the library, and the scores the library
gives it for a few texts. The library's releases did not have this kind of model yet; this was run once with the
library at commit 5851118f of its repository (2026-12-04), in an environment of its own:

    python made_by.py OUT_DIR

The weights are rounded to 16-bit floating point before anything is computed, and saved so: the file is half the
size and holds exactly the numbers the scores were computed with. Texts longer than 19 tokens are past what its
attention may look at (16 positions and the last few), and have an end-of-text token in the middle, which the
n-grams do not reach across."""
import json
import pathlib
import sys

import numpy as np
import torch
import transformers
from safetensors.torch import save_file

out = pathlib.Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
VOCAB, EOS = 150, 7
config = transformers.AutoConfig.for_model(
    "qwen4_moe_text", vocab_size=VOCAB, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=24, linear_conv_kernel_dim=4, tie_word_embeddings=False,
    max_position_embeddings=512, moe_intermediate_size=24, shared_expert_intermediate_size=40, num_experts=8, num_experts_per_tok=2,
    hc_count=4, hc_lowrank=16, ple_layer_ids=[2], ple_embed_dim=64, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=300,
    make_ngram_vocab_size_divisible_by=16, split_ngram_parts=4, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=16, indexer_compress_ratio=4,
    output_gate_type="sigmoid", eos_token_id=EOS, bos_token_id=EOS)
torch.manual_seed(3)
theirs = transformers.AutoModelForCausalLM.from_config(config).eval()
with torch.no_grad():
    for name, value in theirs.named_parameters():
        if float(value.abs().max()) == 0 and value.ndim > 1:
            value.copy_(torch.randn_like(value) * 0.3)  # a part that starts as nothing would not be tested
        elif value.ndim == 1:
            value.add_(torch.randn_like(value) * 0.3)
        elif "embed_tokens" not in name and "lm_head" not in name:
            value.mul_(4)  # weights as they start are so small that every layer adds next to nothing
        value.copy_(value.half().float())
theirs.save_pretrained(out)  # for the configuration and the names the library saves under
from safetensors.torch import load_file  # noqa: E402

held = load_file(out / "model.safetensors")
save_file({name: value.half() if value.is_floating_point() else value for name, value in held.items()}, str(out / "model.safetensors"))
(out / "generation_config.json").unlink(missing_ok=True)
generator = np.random.default_rng(11)
texts, scores = {}, {}
with torch.no_grad():
    for count in (3, 19, 21, 40, 70):
        text = [int(t) for t in generator.integers(8, VOCAB, size=count)]
        if count >= 20:
            text[count // 2] = EOS
        whole = theirs(torch.tensor([text])).logits[0]
        cache, each = None, []
        for token in text:  # ... and a token at a time, with what the library keeps between calls
            got = theirs(torch.tensor([[token]]), cache=cache, use_cache=True)
            cache = got.cache
            each.append(got.logits[0, -1])
        print(f"{count:>3} tokens: the scores' spread {float(whole.std()):.3f}; one pass and a token at a time differ by at most {float((whole - torch.stack(each)).abs().max()):.1e}")
        texts[str(count)], scores[str(count)] = text, whole.numpy().astype(np.float32)
np.savez_compressed(out / "scores.npz", **scores)
(out / "texts.json").write_text(json.dumps(texts) + "\n", encoding="utf-8")
print("layer kinds as saved:", config.layer_types, "|", sum(p.numel() for p in theirs.parameters()), "parameters")
