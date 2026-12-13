"""How far a whole-number model is from the model it was made of, where the original is too large to hold whole.

    python reference/integer_quality_large.py --prepare TOKENIZER_DIR --data MMLU_TEST_DIR --questions 300 --texts FILE   (where the tokenizer is)
    python reference/integer_quality_large.py --weights DIR --model FILE.npz --texts FILE --out FILE [--device cuda] [--on-card N] [--original FILE]
    python reference/integer_quality_large.py --letters FILE --tokenizer TOKENIZER_DIR                                   (where the tokenizer is)

The two measures ``integer_spec.py`` reports for a small model: the scores at the 8 positions after each of the
tolerance test's prompts (the largest difference in any token's score, the two distributions apart, where the
best token differs), and multiple-choice questions (how many each answers right, and on how many they give the
same letter). The original is computed a layer at a time, every text taken through one layer before the next is
read, in 32-bit floating point on ``--device``: one layer of it is all that is ever held. The whole-number model
is read by the pool's engine: by the processor, or with ``--on-card N`` its first N layers by a card and the
rest by the processor. ``--original FILE``: what the original gave is kept there the first time and read from
there after, for setting several whole-number models of one original against it (the original is most of the time).
"""
import argparse
import json
import math
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import integer_model as before  # noqa: E402


class Original:
    """The original model, a layer at a time."""

    def __init__(self, directory, device):
        from safetensors import safe_open

        self.open, self.device = safe_open, torch.device(device)
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.where = {}
        for path in sorted(directory.glob("*.safetensors")):
            with safe_open(path, "pt") as opened:
                self.where.update({key: path for key in opened.keys()})
        c = self.config
        self.layers, self.width, self.heads, self.kv_heads = c["num_hidden_layers"], c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
        self.head = self.width // self.heads
        own = "lm_head.weight" in self.where and not c.get("tie_word_embeddings", True)
        self.scores_from = "lm_head.weight" if own else "model.embed_tokens.weight"

    def tensor(self, key):
        with self.open(self.where[key], "pt") as opened:
            return opened.get_tensor(key).to(self.device, torch.float32)

    def norm(self, h, gain):
        return h * torch.rsqrt((h * h).mean(-1, keepdim=True) + self.config["rms_norm_eps"]) * gain

    def turn(self, x):
        half = self.head // 2
        positions = torch.arange(x.shape[1], device=self.device, dtype=torch.float64)
        angles = positions[:, None] * (self.config["rope_theta"] ** (-torch.arange(half, device=self.device, dtype=torch.float64) / half))[None]
        cos, sin = (torch.cat([part, part], -1).to(torch.float32) for part in (torch.cos(angles), torch.sin(angles)))
        return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin

    def layer(self, h, w):
        count, share = h.shape[0], self.heads // self.kv_heads
        x = self.norm(h, w["input_layernorm.weight"])
        q, k, v = (x @ w[f"self_attn.{name}_proj.weight"].T + w[f"self_attn.{name}_proj.bias"] for name in "qkv")
        q = self.turn(q.reshape(count, self.heads, self.head).transpose(0, 1))
        k = self.turn(k.reshape(count, self.kv_heads, self.head).transpose(0, 1)).repeat_interleave(share, 0)
        v = v.reshape(count, self.kv_heads, self.head).transpose(0, 1).repeat_interleave(share, 0)
        scores = q @ k.transpose(1, 2) / math.sqrt(self.head)
        hidden = torch.triu(torch.ones(count, count, dtype=torch.bool, device=self.device), 1)
        mixed = torch.softmax(scores.masked_fill(hidden, -math.inf), -1) @ v
        h = h + mixed.transpose(0, 1).reshape(count, self.width) @ w["self_attn.o_proj.weight"].T
        x = self.norm(h, w["post_attention_layernorm.weight"])
        gate = x @ w["mlp.gate_proj.weight"].T
        return h + (gate * torch.sigmoid(gate) * (x @ w["mlp.up_proj.weight"].T)) @ w["mlp.down_proj.weight"].T

    def scores(self, texts, last):
        """The scores at the last ``last`` positions of each text (a list of token lists)."""
        table = self.tensor("model.embed_tokens.weight")
        streams = [table[torch.tensor(tokens, device=self.device)] for tokens in texts]
        del table
        names = ["input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
                 "mlp.down_proj.weight"] + [f"self_attn.{name}_proj.{kind}" for name in "qkv" for kind in ("weight", "bias")]
        for layer in range(self.layers):
            w = {name: self.tensor(f"model.layers.{layer}.{name}") for name in names}
            streams = [self.layer(h, w) for h in streams]
            del w
        gain, head = self.tensor("model.norm.weight"), self.tensor(self.scores_from)
        return [(self.norm(h[-last:], gain) @ head.T).cpu() for h in streams]


def whole_numbers(model, on_card, threads):
    """What reads a text with the whole-number model and gives the scores at its last positions."""
    from fjotur.contract import ChunkRef, Part
    from fjotur.engines.whole.engine import WholeEngine
    from fjotur.engines.whole.forward import Processor

    locate = lambda weights: model  # noqa: E731
    if not on_card:
        engine, ref = WholeEngine(locate, Processor(threads)), ChunkRef("model")
        engine.load(ref)

        def read(tokens, last):
            out = engine.run(ref, "a", tokens=tokens, last=last, with_scores=True)
            engine.drop(ref, "a")
            return torch.frombuffer(bytearray(out.scores.data), dtype=torch.float32).reshape(last, -1)

        return read
    from fjotur.engines.whole.card import Card

    front, back = ChunkRef("model", Part(0, on_card, reads_tokens=True, gives_scores=False)), ChunkRef("model", Part(on_card, None, reads_tokens=False, gives_scores=True))
    card, processor = WholeEngine(locate, Card("cuda")), WholeEngine(locate, Processor(threads))
    card.load(front)
    processor.load(back)

    def read(tokens, last):
        out = processor.run(back, "a", hidden=card.run(front, "a", tokens=tokens).hidden, last=last, with_scores=True)
        card.drop(front, "a")
        processor.drop(back, "a")
        return torch.frombuffer(bytearray(out.scores.data), dtype=torch.float32).reshape(last, -1)

    return read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", type=pathlib.Path)
    parser.add_argument("--data", type=pathlib.Path)
    parser.add_argument("--questions", type=int, default=300)
    parser.add_argument("--texts", type=pathlib.Path)
    parser.add_argument("--weights", type=pathlib.Path)
    parser.add_argument("--model", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--on-card", type=int, default=0)
    parser.add_argument("--threads", default="8,16")
    parser.add_argument("--letters", type=pathlib.Path)
    parser.add_argument("--tokenizer", type=pathlib.Path)
    parser.add_argument("--original", type=pathlib.Path, help="keep what the original gave here, or read it from here if it is there")
    args = parser.parse_args()
    if args.prepare or args.letters:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.prepare or args.tokenizer, local_files_only=True)
    if args.prepare:
        def encode(text):
            worded = tokenizer.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
            return list(tokenizer.encode(worded, add_special_tokens=False))

        rows = before.questions_from(args.data, args.questions)
        if not rows:
            raise SystemExit(f"no questions in {args.data}")
        args.texts.write_text(json.dumps({"steps": [encode(question) for question in before.QUESTIONS], "questions": [encode(before.worded(row)) for row in rows],
                                          "answers": [row[6] for row in rows]}), encoding="utf-8")
        return
    if args.letters:
        found = json.loads(args.letters.read_text(encoding="utf-8"))
        letters = {name: [tokenizer.decode([token]).strip()[:1].upper() for token in tokens] for name, tokens in found["chosen"].items()}
        for name, given in letters.items():
            right = sum(letter == answer for letter, answer in zip(given, found["answers"]))
            print(f"  {name}: {right}/{len(given)} right ({right / len(given):.1%})")
        print(f"  the same letter on {sum(x == y for x, y in zip(*letters.values()))}/{len(found['answers'])}")
        return
    texts = json.loads(args.texts.read_text(encoding="utf-8"))
    with torch.no_grad():
        if args.original and args.original.exists():
            kept = torch.load(args.original)
            if kept["texts"] != texts:
                raise SystemExit(f"{args.original} holds what the original gave for other texts than {args.texts}")
            written, theirs, chosen = kept["written"], kept["theirs"], {"the original": kept["chosen"]}
            print(f"what the original gave is read from {args.original}", flush=True)
        else:
            original = Original(args.weights, args.device)
            began = time.time()
            written = [list(tokens) for tokens in texts["steps"]]
            for _ in range(before.STEPS - 1):  # the original writes on, a token a sweep
                for tokens, scores in zip(written, original.scores(written, 1)):
                    tokens.append(int(scores[0].argmax()))
            theirs = original.scores(written, before.STEPS)
            print(f"the original wrote {before.STEPS - 1} tokens after each of {len(written)} prompts and was read once more: {time.time() - began:.0f} s", flush=True)
            began = time.time()
            chosen = {"the original": [int(scores[0].argmax()) for scores in original.scores(texts["questions"], 1)]}
            print(f"the original answered {len(chosen['the original'])} questions in {time.time() - began:.0f} s", flush=True)
            del original  # and only then the whole numbers: the card is theirs now
            if args.original:
                torch.save({"texts": texts, "written": written, "theirs": theirs, "chosen": chosen["the original"]}, args.original)
        if args.device != "cpu":
            torch.cuda.empty_cache()
        read = whole_numbers(args.model, args.on_card, tuple(int(n) for n in args.threads.split(",")))
        began, gaps, aparts, differ, widest = time.time(), [], [], 0, 0.0
        for tokens, scores in zip(written, theirs):
            gap, apart, d, margin = before.distance(read(tokens, before.STEPS), scores)
            gaps.append(gap)
            aparts.append(apart)
            differ, widest = differ + d, max(widest, margin)
        gaps, aparts = torch.cat(gaps), torch.cat(aparts)
        said = (f"against the original: score gap {float(gaps.median()):.3f} / {float(gaps.max()):.3f}; distributions apart {float(aparts.median()):.4f} / "
                f"{float(aparts.max()):.4f}; best token differs at {differ} of {len(gaps)} (widest lead given up {widest:.2f})")
        print(said + f"; the whole numbers read in {time.time() - began:.0f} s", flush=True)
        began = time.time()
        chosen["whole numbers"] = [int(read(tokens, 1)[0].argmax()) for tokens in texts["questions"]]
        print(f"the whole numbers answered them in {time.time() - began:.0f} s; the same token on {sum(x == y for x, y in zip(*chosen.values()))}", flush=True)
    args.out.write_text(json.dumps({"measures": said, "chosen": chosen, "answers": texts["answers"]}), encoding="utf-8")


if __name__ == "__main__":
    main()
