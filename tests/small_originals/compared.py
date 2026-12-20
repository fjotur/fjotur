"""Whether the transformers engine computes a family rightly on this machine, before a large model is fetched to it:
the small models of made-up weights beside this file, their scores set beside those mlx_lm gave for the same
files on another machine.

    PYTHONPATH=src python tests/small_originals/compared.py [--device cpu|mps|cuda] [--dtype float32 ...] [NAME ...]

For each model and number type: how far off the scores are, as a share of how far they spread, and at how many
positions both have the same best token. float32 fails where it is off by more than 0.001 anywhere. The kept scores are
float32's, so a 16-bit type is off by its own rounding, which made-up weights make large: it fails where it is off by
about twice what mlx_lm itself was when it computed the same model in that type (``WITHIN``).
"""
import argparse
import pathlib
import sys

import numpy as np

KEPT = pathlib.Path(__file__).resolve().parent
WITHIN = {  # on average; mlx_lm itself in 16 bits: Muse 0.022 and 0.158, Qwen3.5 MoE 0.001 and 0.020 (this engine on an Apple GPU 0.004 and 0.015)
    "muse_glimmer": {"float32": 1e-4, "float16": 0.04, "bfloat16": 0.3},
    "qwen3_5_moe": {"float32": 1e-4, "float16": 0.01, "bfloat16": 0.04},
}
DTYPES = ["float32", "float16", "bfloat16"]


def read(folder: pathlib.Path, device: str, dtype: str):
    """The engine's scores of the kept text, read in two pieces as a long prompt is, and the kept ones."""
    from fjotur.contract import ChunkRef
    from fjotur.engines.transformers import TransformersEngine

    with np.load(folder / "scores.npz") as kept:
        text, right = kept["text"].tolist(), kept["scores"]
    engine, ref, rows = TransformersEngine(device, dtype, locate=pathlib.Path), ChunkRef(str(folder)), []
    try:
        engine.load(ref)
        for piece in (text[:50], text[50:]):
            out = engine.run(ref, "a", tokens=piece, last=len(piece), with_scores=True).scores
            rows.append(np.frombuffer(out.data, dtype=np.float32).reshape(out.shape))
    finally:
        engine.close()
    return np.concatenate(rows), right


def said_of(ours: np.ndarray, right: np.ndarray) -> dict:
    return {"average": float(np.sqrt(np.square(ours - right).mean()) / right.std()), "most": float(np.abs(ours - right).max() / right.std()),
            "same": int((ours.argmax(1) == right.argmax(1)).sum()), "of": len(right)}


def passes(found: dict, name: str, dtype: str) -> bool:
    if not np.isfinite(found["most"]) or found["average"] > WITHIN[name][dtype]:
        return False
    return dtype != "float32" or (found["most"] < 1e-3 and found["same"] == found["of"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", nargs="+", default=DTYPES, choices=DTYPES)
    args = parser.parse_args()
    names, failed = args.names or sorted(folder.name for folder in KEPT.iterdir() if (folder / "scores.npz").exists()), 0
    if not names:
        raise SystemExit(f"no small models in {KEPT}")
    for name in names:
        for dtype in args.dtype:
            found = said_of(*read(KEPT / name, args.device, dtype))
            good = passes(found, name, dtype)
            failed += not good
            print(f"{'ok ' if good else 'BAD'} {name} on {args.device} in {dtype}: off by {found['average']:.2e} on average, {found['most']:.2e} at most; the same best token at {found['same']} of {found['of']}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
