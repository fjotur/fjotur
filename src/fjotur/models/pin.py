"""Pin a model in the catalog: one commit of its repository, every file's size and sha256, and its whole-number file.

    python -m fjotur.models.pin Qwen/Qwen2.5-1.5B-Instruct --revision <commit> --layers 28 \
        [--whole FILE.npz [--whole-repo REPO --whole-revision COMMIT --whole-path PATH]
         [--guessing FILE.guessing.npz [--guessing-repo REPO --guessing-revision COMMIT --guessing-path PATH]]] [--catalog PATH]

Sizes and the sha256 of large files come from the site's API (they are kept in Git LFS, which hashes them); a small
file is downloaded once and hashed here. A revision must be a commit, never a branch: a branch moves. How the model's
conversations are written (``chat_format``) and how long a request may be in a new pool (``context``), set by hand,
are kept from the entry pinned before.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import urllib.request
from typing import Callable

from .catalog import DOCS
from .fetch import CHUNK
from .huggingface import BASE

COMMIT = re.compile(r"[0-9a-f]{40}")
KEPT = ("chat_format", "context")  # set by hand in an entry, and kept when it is pinned again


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


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Pin a model in the catalog.")
    parser.add_argument("repo")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--whole", type=pathlib.Path, help="the whole-number model's file, made by reference/integer_spec.py")
    parser.add_argument("--whole-repo")
    parser.add_argument("--whole-revision")
    parser.add_argument("--whole-path")
    parser.add_argument("--guessing", type=pathlib.Path,
                        help="the model's layer for guessing, in whole numbers, made by reference/guessing_layer_spec.py for that whole-number file")
    parser.add_argument("--guessing-repo")
    parser.add_argument("--guessing-revision")
    parser.add_argument("--guessing-path")
    parser.add_argument("--catalog", type=pathlib.Path, default=pathlib.Path(__file__).with_name("catalog.json"))
    args = parser.parse_args(argv)
    if args.guessing and not args.whole:
        raise SystemExit("--guessing is kept beside a whole-number file: give --whole too")
    catalog = json.loads(args.catalog.read_text(encoding="utf-8")) if args.catalog.exists() else {"models": {}}
    entry = {"layers": args.layers, "original": {"repo": args.repo, "revision": args.revision, "files": original_files(args.repo, args.revision)}}
    if args.whole:
        entry["whole"] = _file(args.whole, args.whole_path, args.whole_repo, args.whole_revision, "--whole")
    if args.guessing:
        entry["guessing"] = _file(args.guessing, args.guessing_path, args.guessing_repo, args.guessing_revision, "--guessing")
    before = catalog["models"].get(args.repo, {})
    entry |= {key: before[key] for key in KEPT if key in before}
    catalog["models"][args.repo] = entry
    args.catalog.write_text(json.dumps(catalog, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"pinned {args.repo} at {args.revision[:12]}: {len(entry['original']['files'])} files"
          + (f", whole-number file {entry['whole']['sha256'][:12]}" if args.whole else "")
          + (f", layer for guessing {entry['guessing']['sha256'][:12]}" if args.guessing else ""))


if __name__ == "__main__":
    main()
