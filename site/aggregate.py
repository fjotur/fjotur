"""Turn shared device catalog reports into the catalog the public page reads: one entry per combination of devices.

The terms say only totals are published (docs/device-catalog.md), so the page never sees a report as it was sent:
no single speed, no single nickname but the discoverer's, no dates but the first. A combination is the set of
devices on the main line, whatever order they were reported in; helpers do not count. Answers are only compared
between reports of the same model file and the same Fjotur version, where the integer engine writes the same text.

    python site/aggregate.py reports.json site/catalog.json

reports.json is a list of reports as the host makes them (docs/web-api.md "機器圖鑑的報告") with the receiving
service's `date` and the sender's optional `nickname` added. The `wanted` list already in the output file is kept.
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence

FORMAT = 2


def device_name(d: Mapping) -> str:
    name = d.get("model") or d.get("kind") or "?"
    return f"{name} · {d['memory_gb']} GB" if d.get("memory_gb") else str(name)


def combo_key(report: Mapping) -> str:
    return " + ".join(sorted(device_name(d) for d in report.get("devices", []) if not d.get("helper")))


def _test_key(report: Mapping) -> tuple:
    t = report.get("test", {})
    return (t.get("model"), t.get("revision"), report.get("fjotur"))


def _size(model: str) -> float:
    """Parameters in billions as the name says (Qwen2.5-14B -> 14), for picking the largest model a combination runs."""
    tail = str(model).rsplit("/", 1)[-1]
    for part in tail.replace("_", "-").split("-"):
        if part[:-1].replace(".", "", 1).isdigit() and part[-1:].upper() == "B":
            return float(part[:-1])
    return 0.0


def aggregate(reports: Iterable[Mapping], wanted: Sequence[str] = ()) -> dict:
    reports = list(reports)
    # The answer each test should have: the hash most reports of that test carry.
    by_test: dict[tuple, Counter] = defaultdict(Counter)
    for r in reports:
        by_test[_test_key(r)][r.get("answer_sha256")] += 1
    expected = {k: c.most_common(1)[0][0] for k, c in by_test.items()}

    groups: dict[str, list[Mapping]] = defaultdict(list)
    for r in reports:
        groups[combo_key(r)].append(r)

    combos = []
    for key, group in groups.items():
        first = min(group, key=lambda r: str(r.get("date", "")))
        main = [d for d in first.get("devices", []) if not d.get("helper")]
        models: dict[tuple, list[Mapping]] = defaultdict(list)
        for r in group:
            models[_test_key(r)].append(r)
        runs = []
        for (model, revision, version), rs in models.items():
            write = [r["speed"]["write_tokens_per_s"] for r in rs if r.get("speed", {}).get("write_tokens_per_s") is not None]
            runs.append({
                "model": model, "revision": revision, "fjotur": version, "reports": len(rs),
                "write_per_s": round(statistics.median(write), 1) if write else None,
                "same_answer": all(r.get("answer_sha256") == expected[(model, revision, version)] for r in rs),
            })
        runs.sort(key=lambda m: (-_size(m["model"] or ""), -(m["reports"])))
        combos.append({
            "key": key,
            "devices": sorted(({"kind": d.get("kind"), "model": d.get("model"), "memory_gb": d.get("memory_gb")} for d in main),
                              key=device_name),
            "reports": len(group),
            "largest": runs[0]["model"] if runs else None,
            "models": runs,
            "same_answer": all(m["same_answer"] for m in runs),
            "discoverer": first.get("nickname") or None,
            "since": str(first.get("date", ""))[:10] or None,
        })
    combos.sort(key=lambda c: (-c["reports"], c["key"]))
    return {"v": FORMAT, "combos": combos, "wanted": list(wanted)}


def main(argv: Sequence[str]) -> int:
    if len(argv) != 3:
        print(__doc__.strip().splitlines()[-3], file=sys.stderr)
        return 2
    with open(argv[1], encoding="utf-8") as f:
        reports = json.load(f)
    try:
        with open(argv[2], encoding="utf-8") as f:
            wanted = json.load(f).get("wanted", [])
    except FileNotFoundError:
        wanted = []
    out = aggregate(reports, wanted)
    with open(argv[2], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
