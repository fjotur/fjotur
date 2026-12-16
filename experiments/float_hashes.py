"""What a model's original weights give in floating point on this device, kept as numbers: the control for
``device_hashes.py``. The whole-number model gives the same lines on every device; this says what the same request
gives when the same engine's floating-point core computes the original weights, on each device, twice on one
device, read at once and in pieces, so that the two can be set side by side.

    python experiments/float_hashes.py WEIGHTS --texts FILE --prompts FILE --device cpu|mps|cuda --out DIR
        [--dtype float32] [--threads N] [--write 48] [--pieces 512] [--answer 256] [--stop 151645,151643]
    python experiments/float_hashes.py --compare DIR DIR [DIR ...]

``WEIGHTS``: the original model's folder (config.json and safetensors), or its name on the hub, which is fetched
if it is not on this machine (the version found is kept with the run). ``--texts``: the texts ``device_hashes.py`` reads (``short`` and ``long``, as tokens). ``--prompts``: prompts as
tokens by name; each is answered, best token first, for ``--answer`` tokens or until one of ``--stop``. What is
kept in ``DIR``: the scores after reading ``short``, and the same asked a second time; the ``--write`` tokens then
written and each one's scores; of ``long``, the scores at its last 16 positions read at once and read ``--pieces``
tokens at a time; every prompt's answer; and how the run was made (the library, the device, the threads).

``--compare``: every run beside the first, array by array: whether the bits are the same, how far the scores are
apart at most, at how many positions the best token differs, and at which token a written text first differs.
Within one run: the second asking beside the first, and in pieces beside at once.
"""
import argparse
import hashlib
import json
import pathlib
import platform
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from fjotur.contract import ChunkRef, Part  # noqa: E402

LAST = 16  # of the long text, the positions whose scores are kept
WITHIN = (("the scores after reading, asked again", "the scores after reading"), ("the long text read in pieces", "the long text read at once"))


def scores_of(out) -> np.ndarray:
    """A pass's scores as numbers: positions x tokens."""
    return np.frombuffer(out.scores.data, dtype=out.scores.dtype).reshape(out.scores.shape).copy()


def found(engine, ref, texts: dict, prompts: dict, write: int, pieces: int, answer: int, stop: frozenset) -> dict:
    """Every array a run keeps, by name. ``engine``: a core that reads tokens and gives scores (``run``, ``drop``),
    with ``ref`` loaded."""
    kept, short = {}, texts["short"]
    for name in ("the scores after reading", "the scores after reading, asked again"):
        kept[name] = scores_of(engine.run(ref, "read", tokens=short, with_scores=True))
        engine.drop(ref, "read")
    out = engine.run(ref, "write", tokens=short, with_scores=True)
    tokens, each = [out.tokens[0]], []
    for _ in range(write):
        out = engine.run(ref, "write", tokens=[tokens[-1]], with_scores=True)
        each.append(scores_of(out)[0])
        tokens.append(out.tokens[0])
    engine.drop(ref, "write")
    kept["the tokens written"], kept["the written tokens' scores"] = np.array(tokens[:write], dtype=np.int64), np.stack(each)
    if "long" in texts:
        long = texts["long"]
        kept["the long text read at once"] = scores_of(engine.run(ref, "long", tokens=long, last=LAST, with_scores=True))
        engine.drop(ref, "long")
        cuts = list(range(0, len(long), pieces))
        if len(long) - cuts[-1] < LAST:  # the last piece holds the positions that are kept
            cuts.pop()
        for start, end in zip(cuts, [*cuts[1:], len(long)]):
            out = engine.run(ref, "long", tokens=long[start:end], last=LAST if end == len(long) else 1, with_scores=end == len(long))
        engine.drop(ref, "long")
        kept["the long text read in pieces"] = scores_of(out)
    for name, prompt in prompts.items():
        written = []
        for token in engine.generate(ref, "answer", prompt, answer, stop=stop):
            written.append(token)
        engine.drop(ref, "answer")
        kept[f"answer: {name}"] = np.array(written, dtype=np.int64)
    return kept


def said(numbers: np.ndarray) -> str:
    """An array in a few characters: by its bytes as it is kept."""
    return hashlib.sha256(np.ascontiguousarray(numbers).tobytes()).hexdigest()[:16]


def beside(first: np.ndarray, other: np.ndarray) -> str:
    """One array beside another of the same request, in words."""
    if first.dtype.kind == "i":
        both = min(len(first), len(other))
        differ = np.nonzero(first[:both] != other[:both])[0]
        if len(differ):
            return f"differs from token {int(differ[0]) + 1} of {len(first)} and {len(other)}"
        return f"the same {both} tokens" if len(first) == len(other) else f"the same for {both} tokens, then one is longer ({len(first)} and {len(other)})"
    if first.shape != other.shape:
        return f"shapes {first.shape} and {other.shape}"
    if np.array_equal(first, other):
        return "the same bits"
    apart = np.abs(first.astype(np.float64) - other.astype(np.float64))
    best = int((first.argmax(-1) != other.argmax(-1)).sum())
    return f"bits differ; at most {apart.max():.3g} apart (mean {apart.mean():.3g}); the best token differs at {best} of {first.shape[0]} positions"


def compared(runs: dict) -> list[str]:
    """The lines of ``--compare``: ``runs``, by name, each (how it was made, its arrays by name)."""
    lines = []
    for name, (made, kept) in runs.items():
        lines.append(f"{name}: {made}")
        lines += [f"  within the run, {one} beside {other}: {beside(kept[other], kept[one])}" for one, other in WITHIN if one in kept and other in kept]
    (first, (_, base)), *others = runs.items()
    for name, (_, kept) in others:
        lines.append(f"{name} beside {first}:")
        lines += [f"  {line}: {beside(base[line], kept[line])}" for line in base if line in kept]
        answers = [line for line in base if line.startswith("answer: ") and line in kept]
        parted = sum(not np.array_equal(base[line], kept[line]) for line in answers)
        lines.append(f"  answers that differ: {parted} of {len(answers)}")
    return lines


def made_with(torch, device: str, dtype: str) -> dict:
    """How a run was made: what could make two runs of one request differ."""
    made = {"torch": torch.__version__, "device": device, "dtype": dtype, "threads": torch.get_num_threads(), "system": platform.system(), "machine": platform.machine(),
            "tf32 for products": bool(torch.backends.cuda.matmul.allow_tf32), "tf32 in cudnn": bool(torch.backends.cudnn.allow_tf32)}
    if device.startswith("cuda"):
        made["card"], made["cuda"] = torch.cuda.get_device_name(), torch.version.cuda
    return made


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights", nargs="?", help="the original model's folder (config.json and safetensors), or its name on the hub")
    parser.add_argument("--texts", type=pathlib.Path)
    parser.add_argument("--prompts", type=pathlib.Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--write", type=int, default=48)
    parser.add_argument("--pieces", type=int, default=512)
    parser.add_argument("--answer", type=int, default=256)
    parser.add_argument("--stop", default="151645,151643", help="the tokens an answer ends at")
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--compare", type=pathlib.Path, nargs="+")
    args = parser.parse_args()
    if args.compare:
        runs = {}
        for folder in args.compare:
            with np.load(folder / "float.npz") as kept:
                runs[folder.name] = (json.loads((folder / "float.json").read_text(encoding="utf-8"))["made with"], {name: kept[name] for name in kept.files})
        print("\n".join(compared(runs)))
        return
    import torch

    from fjotur.engines.torch import TorchEngine, from_hub

    if args.threads:
        torch.set_num_threads(args.threads)
    texts = json.loads(args.texts.read_text(encoding="utf-8"))
    texts = texts.get("texts", texts)
    prompts = json.loads(args.prompts.read_text(encoding="utf-8")) if args.prompts else {}
    folder = pathlib.Path(args.weights) if pathlib.Path(args.weights).is_dir() else from_hub(args.weights)
    engine = TorchEngine(args.device, args.dtype, locate=lambda name: folder)
    ref = ChunkRef(args.weights if folder != pathlib.Path(args.weights) else folder.name, Part.whole())
    engine.load(ref)
    try:
        kept = found(engine, ref, texts, prompts, args.write, args.pieces, args.answer, frozenset(int(token) for token in args.stop.split(",") if token))
    finally:
        engine.unload(ref)
        engine.close()
    made = made_with(torch, args.device, args.dtype)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "float.npz", **kept)
    (args.out / "float.json").write_text(json.dumps({"weights": ref.weights, "version": folder.name, "made with": made, "lines": {name: said(value) for name, value in kept.items()}}, indent=1), encoding="utf-8")
    print(json.dumps(made))
    for name, value in kept.items():
        print(f"{said(value)}  {name}" + (f" ({len(value)} tokens)" if name.startswith("answer: ") else ""))


if __name__ == "__main__":
    main()
