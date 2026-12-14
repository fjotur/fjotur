"""What a whole-number model's file says about the things its arithmetic takes for granted.

    python reference/integer_file_scan.py FILE.npz [--small 1e-6] [--json OUT.json]

The arithmetic of ``integer_spec.py`` leaves things out, cuts values off at limits and keeps numbers in few bits
where a model's own numbers were measured, or assumed, to allow it. Some of that can be read off a model's file,
with no text and no original: this reads it, an array at a time, and says what it finds. It decides nothing; a
number here is set beside what the same file scores against its original before anything is said of the file.

- the token table where it enters the stream: rows cut off at the stream's limit (the grid there is chosen on the
  calibration text unless the form makes room for every token), and rows whose squares add up to less than the
  small number under the first normalisation's root, where the file has one (for those rows that number decides
  what the model reads). A file with none divides every row by its own length alone: ``--small`` (the number
  the original has there, its ``rms_norm_eps``) counts the rows whose mean square is not a hundred times it,
  which such a file reads as the original does not;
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

import numpy as np

TOP = 2**15 - 1
FEW = 32  # a 12-bit gain below this has fewer than 6 bits
# (what is found of the token table, by name)
BITS = "the stream's bits"
CUT = "cut off at the stream's limit"
CUT_AT_MOST = "cut off at the stream's limit, at most"
NEAR = "mean square not a hundred times the original's small number"


def of_tokens(arrays, small=None):
    """The token table where it enters the stream. ``small``: the original's small number under the first root,
    for a file that has none (its rows are then counted against a hundred times that number, as mean squares)."""
    scales = np.asarray(arrays["embed.f"]).astype(np.int64)
    entry, bits = int(arrays["resid.f"][0]), int(arrays["resid.bits"][0]) if "resid.bits" in arrays else 24
    most, found = 2 ** (bits - 1) - 1, {"rows": int(len(scales)), BITS: bits}
    if "embed.w" not in arrays:  # (kept in runs, as a source that is: its rows are not read here)
        up_to = 127.0 * 2.0 ** (entry - scales)
        found[CUT_AT_MOST] = int((up_to > most).sum())
        return found
    floor = int(arrays["floor_attn"][0][0]) if "floor_attn" in arrays else None
    cut, under, near, far, least = [], [], [], 0.0, None
    for first in range(0, len(scales), 4096):  # (a part of the table at a time: a large model's is gigabytes)
        rows = np.asarray(arrays["embed.w"][first:first + 4096]).astype(np.float64) * 2.0 ** (entry - scales[first:first + 4096, None])
        largest, squares = np.abs(rows).max(-1), (rows * rows).sum(-1)
        cut += (first + np.nonzero(largest > most)[0]).tolist()
        far = max(far, float(largest.max()) / most)
        if floor is not None:
            under += (first + np.nonzero(squares < floor)[0]).tolist()
        elif small is not None:
            near += (first + np.nonzero(squares / rows.shape[1] / 4.0**entry < 100 * small)[0]).tolist()
        least = float(squares.min()) if least is None else min(least, float(squares.min()))
    found.update({CUT: len(cut), "those tokens": cut[:20], "the largest row over the limit": round(far, 4)})
    if floor is not None:
        found.update({"under the first small number": len(under), "those tokens ": under[:20], "the smallest row's squares over it": least / floor if floor else None})
    elif small is not None:
        found.update({NEAR: len(near), "those tokens ": near[:20]})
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
    """The layers' tables of the curve: entries, and how many are cut off at 16 bits."""
    tables = [np.asarray(arrays[key]).astype(np.int64) for key in arrays if re.fullmatch(r"\d+\.curve", key)]
    return {"tables": len(tables), "entries": int(sum(table.size for table in tables)), "cut off at 16 bits": int(sum((np.abs(table) >= TOP).sum() for table in tables))}


def scanned(arrays, small=None):
    """``arrays``: a model's file opened (name -> numbers; read an array at a time). ``small``: ``of_tokens``."""
    return {"tokens": of_tokens(arrays, small), "small numbers": of_small_numbers(arrays), "gains": of_gains(arrays), "weights": of_weights(arrays), "curves": of_curves(arrays)}


def said(found):
    """A scan in lines, one finding to a line."""
    tokens, small, curves = found["tokens"], found["small numbers"], found["curves"]
    lines = [f"tokens: {tokens['rows']:,} rows entering a stream of {tokens[BITS]} bits"]
    if CUT in tokens:
        lines.append(f"  cut off at the stream's limit: {tokens[CUT]:,}" + (f" (tokens {tokens['those tokens']})" if tokens["those tokens"] else "")
                     + f"; the largest row is {tokens['the largest row over the limit']:.3g} of the limit")
    else:
        lines.append(f"  cut off at the stream's limit, at most: {tokens[CUT_AT_MOST]:,} (the table is kept in runs: its rows were not read)")
    if "under the first small number" in tokens:
        lines.append(f"  rows whose squares are under the first small number: {tokens['under the first small number']:,}" + (f" (tokens {tokens['those tokens ']})" if tokens["those tokens "] else ""))
    if NEAR in tokens:
        lines.append(f"  rows whose mean square is not a hundred times the original's small number, which this file leaves out: {tokens[NEAR]:,}"
                     + (f" (tokens {tokens['those tokens ']})" if tokens["those tokens "] else ""))
    lines.append("small numbers under the roots: " + (", ".join(small["kept by"]) or "none") + ("" if small["the stream's normalisations keep one"] else "; the stream is divided by its own length alone"))
    if small["nothing on their grid"]:
        lines.append(f"  came to nothing on their grid: {small['nothing on their grid']:,} ({', '.join(small['those'])})")
    for name, each in found["gains"].items():
        lines.append(f"gains {name}: {each['gains']:,}, " + ("a scale to a column" if each["a scale to a column"] else "one scale to a normalisation")
                     + f"; in fewer than 6 bits {each['share in fewer than 6 bits']:.2%}" + (f"; nothing: {each['nothing']:,}" if each["nothing"] else ""))
    for name, each in found["weights"].items():
        lines.append(f"weights {name}: {each['weights']:,}; -1, 0 or 1: {each['share at most 1']:.2%}; rows mostly so: {each['rows mostly at most 1']:,} of {each['rows']:,}")
    lines.append(f"curves: {curves['tables']} tables, cut off at 16 bits: {curves['cut off at 16 bits']:,} of {curves['entries']:,} entries")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=pathlib.Path, help="a whole-number model's file")
    parser.add_argument("--small", type=float, help="the small number the original has under its roots, for a file that keeps none")
    parser.add_argument("--json", type=pathlib.Path, help="write what was found here as well")
    args = parser.parse_args()
    found = scanned(np.load(args.file, mmap_mode="r"), args.small)
    print("\n".join(said(found)))
    if args.json:
        args.json.write_text(json.dumps(found, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
