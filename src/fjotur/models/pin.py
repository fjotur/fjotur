"""Pin a model in the catalog: one commit of its repository, every file's size and sha256, and its whole-number file.

    python -m fjotur.models.pin Qwen/Qwen2.5-1.5B-Instruct --revision <commit> --layers 28 \
        [--whole FILE.npz [--whole-repo REPO --whole-revision COMMIT --whole-path PATH] [--measured REPORT.json]
         [--guessing FILE.guessing.npz [--guessing-repo REPO --guessing-revision COMMIT --guessing-path PATH]]] [--as NAME]
        [--catalog PATH]

Sizes and the sha256 of large files come from the site's API (they are kept in Git LFS, which hashes them); a small
file is downloaded once and hashed here. A revision must be a commit, never a branch: a branch moves. How the model's
conversations are written (``chat_format``), how long a request may be in a new pool (``context``), what is said of
writing code with it (``coding``) and the model to use in place of a retired one (``retired``), set by hand, are kept
from the entry pinned before.

``--as``: the name the entry is listed under, which the front and its users ask for, where it is not the original's
repository: a second whole-number file of the same model (one made of a file with more bits, say) is listed beside the
first under a name of its own, and the first stays as it is.

``--measured``: what ``reference/integer_quality_positions.py`` wrote (its ``--out``) of this whole-number file set
against the original. It is kept with the file's pin and is of that file alone: a report of a file with another sha256
is refused, and pinning another file drops what was measured of the one before. Pinning the same file again keeps it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import urllib.request
from typing import Callable

from .catalog import DOCS, Measured, ReadWith
from .fetch import CHUNK
from .huggingface import BASE

COMMIT = re.compile(r"[0-9a-f]{40}")
KEPT = ("chat_format", "context", "coding", "slow_without_card", "retired")  # set by hand in an entry, and kept when it is pinned again


def _sha256_of_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def original_files(repo: str, revision: str, *, base: str = BASE, opener: Callable = urllib.request.urlopen) -> dict:
    if not COMMIT.fullmatch(revision):
        raise SystemExit(f"{revision!r} is not a commit: pin one (40 hex digits), never a branch")
    with opener(urllib.request.Request(f"{base}/api/models/{repo}/revision/{revision}?blobs=true", headers={"User-Agent": "fjotur"}), timeout=60) as r:
        listing = json.load(r)
    files = {}
    for sibling in listing["siblings"]:
        path = sibling["rfilename"]
        if path in DOCS or path.startswith("."):
            continue
        sha = (sibling.get("lfs") or {}).get("sha256")
        if sha is None:
            digest = hashlib.sha256()
            with opener(urllib.request.Request(f"{base}/{repo}/resolve/{revision}/{path}", headers={"User-Agent": "fjotur"}), timeout=60) as r:
                while chunk := r.read(CHUNK):
                    digest.update(chunk)
            sha = digest.hexdigest()
        files[path] = {"size": int(sibling["size"]), "sha256": sha}
    return files


def _file(path: pathlib.Path, named: str | None, repo: str | None, revision: str | None, flag: str) -> dict:
    """A file made here, pinned: its name in the repository, size and sha256, and where it can be downloaded."""
    pinned = {"path": named or path.name, "size": path.stat().st_size, "sha256": _sha256_of_file(path)}
    if repo:
        if not revision or not COMMIT.fullmatch(revision):
            raise SystemExit(f"{flag}-repo needs {flag}-revision, a commit")
        pinned |= {"repo": repo, "revision": revision}
    return pinned


def in_memory_of(path: pathlib.Path) -> int | None:
    """How much of a whole-number file is held in memory: all but the rows of a table by tokens, which the core reads from
    the file as they are asked for (``forward.table_mapped``). None where there is no such table."""
    import zipfile

    from ..engines.whole.table import AS_IT_LIES

    if not zipfile.is_zipfile(path):  # no arrays, so no table among them
        return None
    rows = {f"{name}.npy" for name in (*AS_IT_LIES, "m")}
    with zipfile.ZipFile(path) as arrays:
        read = [a.file_size for a in arrays.infolist() if ".table." in a.filename and a.filename.split(".table.", 1)[1] in rows]
    return path.stat().st_size - sum(read) if read else None


def measured_of(report: pathlib.Path, sha256: str) -> Measured:
    """What the measuring program wrote (its ``--out``) of the file with this sha256. A report that does not say
    which file it read or which texts is of no file, and one of another file is not of this one: both are refused.
    Which weights read the texts as the original is kept where the report says it."""
    said = json.loads(report.read_text(encoding="utf-8"))
    if not said.get("sha256") or not said.get("texts_sha256"):
        raise SystemExit(f"{report} does not say which file was read or which texts (sha256, texts_sha256): measure the file again")
    if said["sha256"] != sha256:
        raise SystemExit(f"{report} is of a file with sha256 {said['sha256'][:12]}, not of this one ({sha256[:12]}): what was measured of one file is not said of another")
    everywhere, answers = said["all positions"], said["the last answers"]
    return Measured(sha256, len(said["texts"]), said["texts_sha256"], int(everywhere["positions"]), int(everywhere["same"]), float(everywhere["apart_mean"]),
                    int(answers["positions"]), int(answers["same"]),
                    ReadWith.of_entry(said["original"]) if said.get("original") else None)  # (an earlier report does not say)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Pin a model in the catalog.")
    parser.add_argument("repo")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--whole", type=pathlib.Path, help="the whole-number model's file, made by reference/integer_spec.py")
    parser.add_argument("--whole-repo")
    parser.add_argument("--whole-revision")
    parser.add_argument("--whole-path")
    parser.add_argument("--measured", type=pathlib.Path, help="what reference/integer_quality_positions.py wrote of --whole set against the original (its --out)")
    parser.add_argument("--guessing", type=pathlib.Path,
                        help="the model's layer for guessing, in whole numbers, made by reference/guessing_layer_spec.py for that whole-number file")
    parser.add_argument("--guessing-repo")
    parser.add_argument("--guessing-revision")
    parser.add_argument("--guessing-path")
    parser.add_argument("--as", dest="named", help="the name the entry is listed under, where it is not the original's repository (a second file of the same model)")
    parser.add_argument("--catalog", type=pathlib.Path, default=pathlib.Path(__file__).with_name("catalog.json"))
    args = parser.parse_args(argv)
    if (args.guessing or args.measured) and not args.whole:
        raise SystemExit("--guessing is kept beside a whole-number file, and --measured is of one: give --whole too")
    catalog = json.loads(args.catalog.read_text(encoding="utf-8")) if args.catalog.exists() else {"models": {}}
    entry = {"layers": args.layers, "original": {"repo": args.repo, "revision": args.revision, "files": original_files(args.repo, args.revision)}}
    if args.whole:
        entry["whole"] = _file(args.whole, args.whole_path, args.whole_repo, args.whole_revision, "--whole")
        if (held := in_memory_of(args.whole)) is not None:
            entry["whole"]["in_memory"] = held
    if args.guessing:
        entry["guessing"] = _file(args.guessing, args.guessing_path, args.guessing_repo, args.guessing_revision, "--guessing")
    name = args.named or args.repo
    before = catalog["models"].get(name, {})
    entry |= {key: before[key] for key in KEPT if key in before}
    if args.measured:
        entry["whole"]["measured"] = measured_of(args.measured, entry["whole"]["sha256"]).as_entry()
    elif args.whole and before.get("whole", {}).get("sha256") == entry["whole"]["sha256"] and "measured" in before["whole"]:
        entry["whole"]["measured"] = before["whole"]["measured"]  # (the same file: what was measured of it still is)
    catalog["models"][name] = entry
    args.catalog.write_text(json.dumps(catalog, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"pinned {name}" + (f" (of {args.repo})" if name != args.repo else "") + f" at {args.revision[:12]}: {len(entry['original']['files'])} files"
          + (f", whole-number file {entry['whole']['sha256'][:12]}" + ("" if "measured" in entry["whole"] else " (not measured against the original)") if args.whole else "")
          + (f", layer for guessing {entry['guessing']['sha256'][:12]}" if args.guessing else ""))


if __name__ == "__main__":
    main()
