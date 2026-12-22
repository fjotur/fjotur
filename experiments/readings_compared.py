"""How far a model's whole-number file is from its original, over many short texts, and how sure that is.

    uv run python experiments/readings_compared.py TEXTS.json ORIGINAL.npz (--model FILE.npz [--threads 8,8] [--parts 1]
        | --reading OTHER.npz) [--judged-model Qwen/Qwen3.5-4B] [--out FILE.json]

TEXTS.json is from ``texts_to_read.py``, ORIGINAL.npz from ``library_reads.py`` over the same tokens (checked).
``--model``: the whole-number file reads the texts here, through the pool's engine. ``--reading``: another reading
``library_reads.py`` kept, such as the original's in another number type; its nats are said over the positions both
kept whole.

For every position of an answer: whether both have the same best token, and how far the original's distribution is
from the other, in nats, the tokens outside the original's kept ones taken as one (which can only make it less: by how
much is measured on the positions kept whole). The bounds are of the texts drawn again, whole, 2,000 times over: 2.5%
and 97.5%. Texts that the judged model wrote itself are said apart and not judged on: it is surer of its own words.

Passed: the same-token rate at least 97.0% at its lower bound, and the nats at most 0.005 at their upper. Not passed:
the rate below 97.0% at its upper bound, or the nats above 0.005 at their lower. Else: not enough to say.
"""
import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from library_reads import tokens_digest  # noqa: E402

SAME, NATS = 0.970, 0.005
PIECE = 128  # positions read at once: each has a score for every token, and they are held several times over


def apart(tokens, logp, rest, scores):
    """Per position, from what is kept of one distribution to the whole scores of another, in nats."""
    import torch

    theirs = torch.log_softmax(scores.double(), -1)
    tokens, logp, rest = torch.from_numpy(tokens).long(), torch.from_numpy(logp).double(), torch.from_numpy(rest).double()
    others = torch.logsumexp(theirs.scatter(-1, tokens, -torch.inf), -1)
    return ((logp.exp() * (logp - theirs.gather(-1, tokens))).sum(-1) + rest.exp() * (rest - others)).numpy()


def apart_whole(scores, others):
    """The same with nothing taken as one."""
    import torch

    p, q = torch.log_softmax(scores.double(), -1), torch.log_softmax(others.double(), -1)
    return (p.exp() * (p - q)).sum(-1).numpy()


def drawn_again(texts, times=2000, seed=0):
    """``texts``: per text (positions, same, positions whose nats are known, the sum of those). The two rates, each
    over its own positions, and, of the texts drawn again, their bounds; no nats where none are known."""
    rows = np.array(texts, dtype=np.float64)
    picked = np.random.default_rng(seed).integers(0, len(rows), (times, len(rows)))
    again = rows[picked].sum(1)
    said = {}
    for what, over, column in (("same", 0, 1), ("nats", 2, 3)):
        some = again[again[:, over] > 0]
        if not len(some):
            said[what] = None
            continue
        low, high = np.quantile(some[:, column] / some[:, over], (0.025, 0.975))
        said[what] = {"is": rows[:, column].sum() / rows[:, over].sum(), "low": float(low), "high": float(high)}
    return {"texts": len(rows), "positions": int(rows[:, 0].sum()), **said}


def judged(found):
    if found["same"]["low"] >= SAME and found["nats"]["high"] <= NATS:
        return "passed"
    if found["same"]["high"] < SAME or found["nats"]["low"] > NATS:
        return "not passed"
    return "not enough to say"


def beginnings_once(engine, ref, texts):
    """The texts in an order in which those that begin alike follow one another, a beginning read once for all that
    have it: a text's number, the position the rows begin at, and the rows, at most ``PIECE`` at a time. What comes
    before a text's first rows was read for the text before it, and is the same to the last bit (whole numbers, in
    whatever pieces a text is read)."""
    import torch

    order = sorted(range(len(texts)), key=lambda n: texts[n]["tokens"])
    like = [0] * (len(order) + 1)  # how many tokens each shares with the one before it
    for n in range(1, len(order)):
        one, other = texts[order[n - 1]]["tokens"], texts[order[n]]["tokens"]
        like[n] = next((i for i, (a, b) in enumerate(zip(one, other)) if a != b), min(len(one), len(other)))
        like[n] = min(like[n], len(other) - 1)  # (a pass reads one token at least)
    kept = []  # the beginnings that later texts may have: (how many tokens, the job that stands there), longer ones last
    for n, number in enumerate(order):
        tokens = texts[number]["tokens"]
        while kept and kept[-1][0] > like[n]:
            engine.drop(ref, kept.pop()[1])
        at = kept[-1][0] if kept else 0
        if kept:
            engine.fork(ref, kept[-1][1], "text")
        for end in (like[n + 1], len(tokens)):
            if end <= at:
                continue
            while at < end:
                piece = tokens[at:min(at + PIECE, end)]
                out = engine.run(ref, "text", tokens=piece, last=len(piece), with_scores=True)
                yield number, at, torch.frombuffer(bytearray(out.scores.data), dtype=torch.float32).reshape(len(piece), -1)
                at += len(piece)
            if end < len(tokens):
                engine.fork(ref, "text", f"to {end}")
                kept.append((end, f"to {end}"))
        engine.drop(ref, "text")
    for _, job in kept:
        engine.drop(ref, job)


def whole_number_scores(args, texts):
    """Each text's scores by the file's own engine, as ``beginnings_once`` gives them; where a part of its layers is
    held at a time, every text is read from its start."""
    import torch

    from fjotur.contract import ChunkRef
    from fjotur.engines.whole.engine import WholeEngine
    from fjotur.engines.whole.forward import Processor

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "reference"))
    from integer_quality_positions import in_parts

    with np.load(args.model) as arrays:
        layers = int(arrays["shape"][0])
    engine, streams = WholeEngine(lambda weights: args.model, Processor(tuple(int(n) for n in args.threads.split(",")))), {}
    for part in in_parts(layers, args.parts):
        ref = ChunkRef("model", part)
        engine.load(ref)
        try:
            if args.parts == 1:
                yield from beginnings_once(engine, ref, texts)
                continue
            for number, text in enumerate(texts):
                out = engine.run(ref, "a", tokens=text["tokens"] if part.reads_tokens else None, hidden=streams.pop(number, None), last=len(text["tokens"]), with_scores=part.gives_scores)
                engine.drop(ref, "a")
                if part.gives_scores:
                    yield number, 0, torch.frombuffer(bytearray(out.scores.data), dtype=torch.float32).reshape(len(text["tokens"]), -1)
                else:
                    streams[number] = out.hidden
        finally:
            engine.unload(ref)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("texts", type=pathlib.Path)
    parser.add_argument("original", type=pathlib.Path)
    other = parser.add_mutually_exclusive_group(required=True)
    other.add_argument("--model", type=pathlib.Path)
    other.add_argument("--reading", type=pathlib.Path)
    parser.add_argument("--judged-model", default="", help="the model's name, so that what it wrote itself is not judged on")
    parser.add_argument("--threads", default="8,8")
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args()
    if args.model and not args.judged_model:
        parser.error("--model goes with --judged-model: what a model wrote itself is not judged on")
    import torch

    texts, kept = json.loads(args.texts.read_text(encoding="utf-8")), np.load(args.original)
    kept = {name: kept[name] for name in kept.files}
    about = json.loads(str(kept["about"]))
    if about["tokens_digest"] != tokens_digest(texts):
        raise SystemExit("the original was read over other tokens than these texts")
    starts, count = kept["starts"], len(kept["tokens"])
    same, nats, less = np.zeros(count, bool), np.full(count, np.nan), []
    place = {int(at): n for n, at in enumerate(kept["full_at"])}
    began = time.monotonic()
    if args.model:
        before = now = None
        for number, read_from, scores in whole_number_scores(args, texts):
            first = int(starts[number]) + read_from
            last = first + len(scores)
            if number != now:
                before, now, begins = now, number, True
            if begins and read_from:  # (the original read every text by itself, so its rows of a beginning may differ in their last bits: the first text's are taken)
                there, here = slice(int(starts[before]), int(starts[before]) + read_from), slice(int(starts[number]), first)
                same[here], nats[here] = same[there], nats[there]
            begins = False
            same[first:last] = scores.argmax(-1).numpy() == kept["tokens"][first:last, 0]
            for at in range(first, last, 256):
                some = slice(at, min(at + 256, last))
                nats[some] = apart(kept["tokens"][some], kept["logp"][some], kept["rest"][some], scores[some.start - first:some.stop - first])
            here = [at for at in range(first, last) if at in place]
            if here:
                in_full = apart_whole(torch.from_numpy(kept["full"][[place[at] for at in here]].astype(np.float32)), scores[[at - first for at in here]])
                less += list(in_full - nats[here])
        other_about = {"whole_number_file": hashlib.file_digest(open(args.model, "rb"), "sha256").hexdigest()}
    else:
        theirs = np.load(args.reading)
        other_about = json.loads(str(theirs["about"]))
        if other_about["tokens_digest"] != about["tokens_digest"] or not np.array_equal(theirs["full_at"], kept["full_at"]):
            raise SystemExit("the two readings are not of the same tokens, or kept other positions whole")
        same = theirs["tokens"][:, 0] == kept["tokens"][:, 0]
        ours, full = kept["full"], theirs["full"]
        for n in range(0, len(ours), 256):
            nats[kept["full_at"][n:n + 256]] = apart_whole(torch.from_numpy(ours[n:n + 256].astype(np.float32)), torch.from_numpy(full[n:n + 256].astype(np.float32)))

    def of(some):
        rows = []
        for number, text in enumerate(texts):
            if not some(text):
                continue
            # the position before the answer's first token is the one that chooses it, and its last chooses nothing of it
            here = slice(int(starts[number]) + text["answer"][0] - 1, int(starts[number]) + text["answer"][1] - 1)
            known = ~np.isnan(nats[here])
            rows.append((here.stop - here.start, same[here].sum(), known.sum(), nats[here][known].sum()))
        return drawn_again(rows) if rows else None

    def foreign(text):
        return text["by"] != args.judged_model

    report = {"original": about, "other": other_about, "judged_model": args.judged_model, "judged_on": of(foreign), "its_own": of(lambda text: not foreign(text)),
              "groups": {group: of(lambda text: text["group"] == group) for group in dict.fromkeys(text["group"] for text in texts)}}
    if args.model:
        report["verdict"] = judged(report["judged_on"])
        report["left_out_by_taking_the_rest_as_one"] = {"positions": len(less), "mean": float(np.mean(less)), "most": float(np.max(less))}
    for name, found in (("judged on", report["judged_on"]), ("its own writing", report["its_own"]), *report["groups"].items()):
        if found:
            print(f"{name}: {found['texts']} texts, {found['positions']} positions; the same best token at {found['same']['is']:.2%} ({found['same']['low']:.2%} to {found['same']['high']:.2%}); "
                  + (f"apart {found['nats']['is']:.5f} nats ({found['nats']['low']:.5f} to {found['nats']['high']:.5f})" if found["nats"] else "no position's nats are known"))
    print(f"{report.get('verdict', 'no verdict on a reading')}; in {time.monotonic() - began:.0f} s" + (f"; taking the rest as one leaves out {np.mean(less):.6f} nats on average, {np.max(less):.5f} at most" if less else ""))
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
