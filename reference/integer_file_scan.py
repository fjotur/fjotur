"""What a whole-number model's file says about the things its arithmetic takes for granted.

    python reference/integer_file_scan.py FILE.npz [--small 1e-6] [--texts TEXTS.json] [--json OUT.json]

The arithmetic of ``integer_spec.py`` leaves things out, cuts values off at limits and keeps numbers in few bits
where a model's own numbers were measured, or assumed, to allow it. Some of that can be read off a model's file,
with no text and no original: this reads it, an array at a time, and says what it finds. It decides nothing; a
number here is set beside what the same file scores against its original before anything is said of the file.

- the token table where it enters the stream: rows cut off at the stream's limit (the grid there is chosen on the
  calibration text unless the form makes room for every token), and rows whose mean square is under, or near,
  the small number under the first normalisation's root. A file that keeps that number reads those rows as the
  original does. A file with none divides every row by its own length alone, and reads them otherwise:
  ``--small`` says the number the original has there (its ``rms_norm_eps``), and the rows are counted against
  it. Most such rows are tokens no text has; ``--texts`` (texts as tokens, as the model's own template makes
  them: the calibration file of ``integer_spec_large.py --tokens-of``) says which of them a text does have.
  (Of Qwen2.5-14B's own table, 2,454 rows are under its small number; a text in its template has two of them,
  the tokens that open and close every turn.)
- the small numbers under the roots: which normalisations have one, and which came to nothing on their grid;
- gains: how many of a normalisation's gains are kept in fewer than 6 of their 12 bits (one scale to a
  normalisation leaves the small ones few; a scale to a column leaves every one all of them);
- weights: how many of a matrix's 8-bit weights are -1, 0 or 1, and how many rows are mostly that (one scale to a
  row leaves the rest of a row with one outlier few bits);
- the curve's table of each layer: how many entries are cut off at 16 bits.

What only a text shows (a stream outgrowing its grid, attention scores past theirs, a matrix filling up) is not
here: the reference counts those as it reads (``Reference.cut``).
"""
import argparse
import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import runs  # noqa: E402

TOP = 2**15 - 1
FEW = 32  # a 12-bit gain below this has fewer than 6 bits
# (what is found of the token table, by name)
BITS = "the stream's bits"
CUT = "cut off at the stream's limit"
SMALL = "rows by the small number under the first root"


def rows_of(arrays, first, last):
    """Tokens ``first`` to ``last``'s rows as the file has them (whole numbers, each row over 2 to its "embed.f"),
    whether the table is kept as 8-bit weights or in runs."""
    if "embed.w" in arrays:
        return np.asarray(arrays["embed.w"][first:last]).astype(np.float64)
    theirs = {key: arrays[key] if key == "embed.runs" else np.asarray(arrays[key][first:last]) for key in arrays if key.startswith("embed.")}
    return runs.weights_of(theirs, "embed").astype(np.float64)


def of_tokens(arrays, small=None, texts=()):
    """The token table where it enters the stream: the rows cut off at the stream's limit, and the rows the small
    number under the first root matters to: how many have a mean square under it, under 10 and under 100 times
    it (at 1 the row comes out about 0.7 of what dividing by its own length gives; at 10, 5% short; at 100,
    half a percent). The small number is the file's where it keeps one, and those rows are then read as the
    original reads them; ``small`` is the original's, for a file that keeps none, which reads them otherwise.
    ``texts``: texts as tokens; which of their tokens are among those rows is said by token, nearest the small
    number first (a vocabulary has thousands of such rows no text uses: the ones a text has are the ones read)."""
    scales = np.asarray(arrays["embed.f"]).astype(np.int64)
    entry, bits = int(arrays["resid.f"][0]), int(arrays["resid.bits"][0]) if "resid.bits" in arrays else 24
    most, found = 2 ** (bits - 1) - 1, {"rows": int(len(scales)), BITS: bits}
    cut, far, squares = [], 0.0, []
    for first in range(0, len(scales), 4096):  # (a part of the table at a time: a large model's is gigabytes)
        rows = rows_of(arrays, first, first + 4096) * 2.0 ** (entry - scales[first:first + 4096, None])
        largest = np.abs(rows).max(-1)
        cut += (first + np.nonzero(largest > most)[0]).tolist()
        far = max(far, float(largest.max()) / most)
        squares.append((rows * rows).sum(-1))
    squares, width = np.concatenate(squares), rows.shape[1]
    found.update({CUT: len(cut), "those tokens": cut[:20], "the largest row over the limit": round(far, 4)})
    kept = "floor_attn" in arrays and int(arrays["floor_attn"][0][0]) > 0
    under = float(arrays["floor_attn"][0][0]) if kept else None if small is None else small * width * 4.0**entry
    if under is not None:
        over = squares / under
        found[SMALL] = {"kept by the file": kept, "under it": int((over < 1).sum()), "under 10 times it": int((over < 10).sum()), "under 100 times it": int((over < 100).sum()),
                        "the nearest": np.argsort(over, kind="stable")[:20].tolist()}
        if texts:
            theirs = sorted({int(token) for text in texts for token in text}, key=lambda token: (over[token], token))
            found[SMALL]["of the texts' tokens"] = [[token, float(f"{over[token]:.3g}")] for token in theirs if over[token] < 100]
    return found


def of_small_numbers(arrays):
    """Which normalisations keep the original's small number under their root, and which of those came to nothing."""
    kept = sorted({re.sub(r"\d+", "N", key) for key in arrays if key.startswith("floor") or key.endswith(".floor")})
    nothing = sorted(key for key in arrays if (key.startswith("floor") or key.endswith(".floor")) and not np.asarray(arrays[key]).reshape(-1, 2)[:, 0].all())
    return {"kept by": kept, "the stream's normalisations keep one": "floor_attn" in arrays, "nothing on their grid": len(nothing), "those": nothing[:20]}


def of_gains(arrays):
    """Per set of gains ("G_attn", a head's "N.q.gain" taken together as "N.q.gain"): how many there are, the share
    kept in fewer than 6 bits, and whether a column has a scale of its own."""
    found = {}
    for key in arrays:
        if (key.startswith("G_") or key.endswith(".gain")) and not key.endswith(".f"):
            gains = np.abs(np.asarray(arrays[key]).astype(np.int64))
            name = re.sub(r"\d+", "N", key)
            each = found.setdefault(name, {"gains": 0, "in fewer than 6 bits": 0, "nothing": 0, "a scale to a column": np.asarray(arrays[key + ".f"]).shape == gains.shape})
            each["gains"] += gains.size
            each["in fewer than 6 bits"] += int(((gains < FEW) & (gains > 0)).sum())
            each["nothing"] += int((gains == 0).sum())
    for each in found.values():
        each["share in fewer than 6 bits"] = round(each["in fewer than 6 bits"] / max(each["gains"], 1), 5)
    return found


def of_weights(arrays):
    """Per kind of matrix ("N.q", "embed"...): its weights, the share that are -1, 0 or 1, and the rows of which
    more than half are."""
    found = {}
    for key in arrays:
        if key.endswith(".w") and np.asarray(arrays[key]).dtype == np.int8:
            name = re.sub(r"\d+", "N", key[:-2])
            each = found.setdefault(name, {"weights": 0, "at most 1": 0, "rows": 0, "rows mostly at most 1": 0})
            whole = arrays[key]
            for first in range(0, whole.shape[0], 4096):
                small = np.abs(np.asarray(whole[first:first + 4096]).astype(np.int16)).reshape(min(4096, whole.shape[0] - first), -1) <= 1
                each["weights"] += small.size
                each["at most 1"] += int(small.sum())
                each["rows"] += small.shape[0]
                each["rows mostly at most 1"] += int((small.mean(-1) > 0.5).sum())
    for each in found.values():
        each["share at most 1"] = round(each["at most 1"] / max(each["weights"], 1), 5)
    return found


def of_curves(arrays):
    """The layers' tables of the curve (a layer's own, and the one its experts or its shared expert have):
    entries, and how many are cut off at 16 bits."""
    tables = [np.asarray(arrays[key]).astype(np.int64) for key in arrays if re.fullmatch(r"\d+\.(\w+\.)?curve", key)]
    return {"tables": len(tables), "entries": int(sum(table.size for table in tables)), "cut off at 16 bits": int(sum((np.abs(table) >= TOP).sum() for table in tables))}


def scanned(arrays, small=None, texts=()):
    """``arrays``: a model's file opened (name -> numbers; read an array at a time). ``small``, ``texts``:
    ``of_tokens``."""
    in_runs = sorted({re.sub(r"\d+", "N", key[:-len(".runs")]) for key in arrays if key.endswith(".runs") and key != "embed.runs"})
    return {"tokens": of_tokens(arrays, small, texts), "small numbers": of_small_numbers(arrays), "gains": of_gains(arrays), "weights": of_weights(arrays),
            "weights in runs, not read": in_runs, "curves": of_curves(arrays)}


def said(found):
    """A scan in lines, one finding to a line."""
    tokens, small, curves = found["tokens"], found["small numbers"], found["curves"]
    lines = [f"tokens: {tokens['rows']:,} rows entering a stream of {tokens[BITS]} bits"]
    lines.append(f"  cut off at the stream's limit: {tokens[CUT]:,}" + (f" (tokens {tokens['those tokens']})" if tokens["those tokens"] else "")
                 + f"; the largest row is {tokens['the largest row over the limit']:.3g} of the limit")
    if SMALL in tokens:
        by = tokens[SMALL]
        lines.append("  rows with a mean square under the small number of the first root (" + ("which the file keeps" if by["kept by the file"] else "the original's, which this file leaves out")
                     + f"): {by['under it']:,}; under 10 times it: {by['under 10 times it']:,}; under 100 times: {by['under 100 times it']:,}; the nearest: tokens {by['the nearest'][:8]}")
        if "of the texts' tokens" in by:
            lines.append("  of the texts' tokens, under 100 times it: " + (", ".join(f"{token} ({over:g} times)" for token, over in by["of the texts' tokens"]) or "none"))
    lines.append("small numbers under the roots: " + (", ".join(small["kept by"]) or "none") + ("" if small["the stream's normalisations keep one"] else "; the stream is divided by its own length alone"))
    if small["nothing on their grid"]:
        lines.append(f"  came to nothing on their grid: {small['nothing on their grid']:,} ({', '.join(small['those'])})")
    for name, each in found["gains"].items():
        lines.append(f"gains {name}: {each['gains']:,}, " + ("a scale to a column" if each["a scale to a column"] else "one scale to a normalisation")
                     + f"; in fewer than 6 bits {each['share in fewer than 6 bits']:.2%}" + (f"; nothing: {each['nothing']:,}" if each["nothing"] else ""))
    if found["weights in runs, not read"]:
        lines.append("weights kept in runs, not read here: " + ", ".join(found["weights in runs, not read"]))
    for name, each in found["weights"].items():
        lines.append(f"weights {name}: {each['weights']:,}; -1, 0 or 1: {each['share at most 1']:.2%}; rows mostly so: {each['rows mostly at most 1']:,} of {each['rows']:,}")
    lines.append(f"curves: {curves['tables']} tables, cut off at 16 bits: {curves['cut off at 16 bits']:,} of {curves['entries']:,} entries")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=pathlib.Path, help="a whole-number model's file")
    parser.add_argument("--small", type=float, help="the small number the original has under its roots, for a file that keeps none")
    parser.add_argument("--texts", type=pathlib.Path, help="texts as tokens (JSON: lists of tokens, or names to such lists), to say which of their tokens are near the small number")
    parser.add_argument("--json", type=pathlib.Path, help="write what was found here as well")
    args = parser.parse_args()
    texts = json.loads(args.texts.read_text(encoding="utf-8")) if args.texts else []
    texts = [text for part in texts.values() for text in (part if part and isinstance(part[0], list) else [part])] if isinstance(texts, dict) else texts
    found = scanned(np.load(args.file, mmap_mode="r"), args.small, texts)
    print("\n".join(said(found)))
    if args.json:
        args.json.write_text(json.dumps(found, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
