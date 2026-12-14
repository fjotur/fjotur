"""How the files beside this one were made: a whole-number file of two kinds of small model the tests build (the
kinds whose files devices hold today: a model of one kind of layer with its values mixed, and one with several
streams to a position), as the specification wrote it on 2026-12-13 (arithmetic 2), and what the specification
read from it then: a hash of every step's whole numbers for one text, and of the scores after its last token.

    PYTHONPATH=src:reference:tests python tests/whole_files/made_by.py tests/whole_files

A file written before a change to the specification has to give the same whole numbers after it: devices hold
such files, and say of a model only which file and which arithmetic. These are kept as they were written and
not made again by the tests (what a new export writes may change; what an old file means may not)."""
import hashlib
import json
import pathlib
import sys
import tempfile

import numpy as np
import torch

import integer_model
import integer_spec
import test_integer_forward as small

TEXT = small.tokens(24, 7)
POSITIONS = 64  # how long a text the files' tables of turnings are for (the texts here are shorter; the tables are most of a small file)
KINDS = {  # name -> (the model's files into a folder, runs of how many columns, mixed in blocks of how many)
    "dense_mixed": (small.random_weights, 16, 8),
    "several_streams": (small.with_several_streams, 16, 0),
}


def read(arrays, text=TEXT):
    """What the specification reads from a file for ``text``: a hash of every step's whole numbers in order, and of
    the scores after every token (``of_scores``)."""
    reference = integer_spec.Reference(arrays)
    reference.seen = []
    reference.forward(text)
    steps, noted = hashlib.sha256(), len(reference.seen)
    for what, value in reference.seen:
        steps.update(what.encode())
        steps.update(np.ascontiguousarray(value.to(torch.int64).numpy()).tobytes())
    reference.seen = None
    return {"steps": steps.hexdigest()[:24], "noted": noted, "scores": of_scores(reference.forward(text, at=list(range(len(text)))).numpy())}


def of_scores(scores):
    """A hash of scores as whole numbers (positions x tokens)."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(scores).astype(np.int64)).tobytes()).hexdigest()[:24]


def fitted(model, text):
    """(A model whose table has fewer tokens than the tests' texts use reads them folded into it.)"""
    tokens = int(model.raw["embed_tokens.weight"].shape[0]) if "embed_tokens.weight" in model.raw else small.VOCAB
    return [token % min(tokens, 140) for token in text] if tokens < small.VOCAB else text


if __name__ == "__main__":
    out, expected = pathlib.Path(sys.argv[1]), {}
    for name, (make, run, mix) in KINDS.items():
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            make(pathlib.Path(folder))
            model = integer_model.Model(pathlib.Path(folder))
            torch.manual_seed(0)
            arrays = integer_spec.whole_numbers(model, [fitted(model, small.tokens(40, seed)) for seed in range(10, 14)], run=run, mix=mix, positions=POSITIONS)[0]
            np.savez_compressed(out / f"{name}.npz", **arrays)
            expected[name] = {"text": fitted(model, TEXT), **read(dict(np.load(out / f"{name}.npz")), fitted(model, TEXT))}
            print(name, expected[name]["noted"], expected[name]["steps"], expected[name]["scores"], f"{(out / (name + '.npz')).stat().st_size / 1024:.0f} KiB", flush=True)
    (out / "expected.json").write_text(json.dumps(expected, indent=1), encoding="utf-8")
