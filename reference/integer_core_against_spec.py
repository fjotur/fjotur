"""Does the processor's core give, for a model's file, the scores the spec gives?

    python reference/integer_core_against_spec.py --model FILE.npz --texts TEXTS.json [--parts 3] [--threads 8,16]

``integer_spec_large.py`` writes a model's file and, beside it, what the spec's own reading of those whole numbers
gives for the short text after its last token (``FILE.npz.short_scores.npy``: the scores before the model bends
them). Here the pool's engine reads the same text from the same file on the processor's core, and the two are set
side by side, every token's score: they are whole numbers on both sides, so they are the same or the core does not
compute this file as the spec does. A file larger than the memory there is, is held a part of its layers at a time
(``--parts``, as ``integer_quality_positions.py`` holds one).

Ends with a line that says so, and with a status other than 0 where they differ.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import integer_quality_positions as positions  # noqa: E402
import integer_spec as spec  # noqa: E402


def as_given_out(scores, arrays):
    """The spec's scores as the model gives them out: bent by the file's table where it has one (as
    ``integer_spec.Reference.bent`` says), on the grid the engine gives scores on."""
    if "cap" in arrays.keys():
        table = np.asarray(arrays["cap"]).astype(np.int64)
        scores = np.sign(scores) * table[np.minimum(np.abs(scores), len(table) - 1)]
    return (scores / 2.0**spec.LOGIT).astype(np.float32)


def read_on_the_core(model, tokens, parts, threads):
    """The scores after the last of ``tokens``, the engine holding ``model`` so many parts one after another; and
    what the engine says it computes."""
    from fjotur.contract import ChunkRef
    from fjotur.engines.whole.engine import WholeEngine
    from fjotur.engines.whole.forward import Processor

    with np.load(model) as arrays:
        layers = int(arrays["shape"][0])
    engine, stream, numerics = WholeEngine(lambda weights: model, Processor(threads)), None, None
    for part in positions.in_parts(layers, parts):
        ref, began = ChunkRef("model", part), time.time()
        engine.load(ref)
        try:
            numerics = numerics or list(engine.numerics(ref))
            out = engine.run(ref, "a", tokens=tokens if part.reads_tokens else None, hidden=stream, last=1, with_scores=part.gives_scores)
            engine.drop(ref, "a")
            stream = out.hidden
        finally:
            engine.unload(ref)
        print(f"  its layers from {part.first_layer} to {part.last_layer or layers}: held and read in {time.time() - began:.0f} s", flush=True)
    return np.frombuffer(out.scores.data, dtype=np.float32).reshape(-1), numerics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=pathlib.Path, required=True, help="the whole-number model, with what the spec gave for the short text beside it")
    parser.add_argument("--texts", type=pathlib.Path, required=True, help="the texts the model was written with (JSON): its short text is read")
    parser.add_argument("--parts", type=int, default=1, help="the engine holds the model so many parts of its layers one after another")
    parser.add_argument("--threads", default="8,16")
    args = parser.parse_args()
    beside = pathlib.Path(str(args.model) + ".short_scores.npy")
    if not beside.exists():
        raise SystemExit(f"{beside.name} is not beside the model: integer_spec_large.py writes it with the file")
    short = json.loads(args.texts.read_text(encoding="utf-8"))["short"]
    with np.load(args.model) as arrays:
        want = as_given_out(np.load(beside).astype(np.int64), arrays)
    got, numerics = read_on_the_core(args.model, short, args.parts, tuple(int(n) for n in args.threads.split(",")))
    if got.shape != want.shape:
        raise SystemExit(f"the core gave {got.shape[0]} scores and the spec {want.shape[0]}: not the same model, or not the same text")
    differ = int((got != want).sum())
    print(f"{args.model.name} ({' '.join(numerics)}), after a short text of {len(short)} tokens: the core's best token is {int(got.argmax())}, the spec's {int(want.argmax())}; "
          + (f"all {len(want)} scores are the same" if not differ else f"{differ} of {len(want)} scores differ, by {float(np.abs(got - want).max()):.4f} at most"), flush=True)
    if differ:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
