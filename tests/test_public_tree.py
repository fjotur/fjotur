"""The public tree keeps to itself: no file under internal/ is tracked, and no published page links to a file that is
not published.

internal/ is a private repository nested in the project folder (business, research notes, experiments) and ignored by
this one. Locally its files exist, so a link into it opens on the maintainer's machine and is broken for everyone else:
links are checked against what git tracks, not against the disk. While publish.txt exists (the private repository,
before the public one is cut), the pages checked are the ones it lists; in the public repository, every tracked page.
"""

import pathlib
import re
import subprocess
import urllib.parse

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")
IMAGE = re.compile(r"<img[^>]*\ssrc=\"([^\"]+)\"")


def tracked() -> set[str]:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout (an exported copy): nothing to tell tracked from untracked")
    return {p for p in out.split("\0") if p}


def published(files: set[str]) -> set[str]:
    listing = ROOT / "publish.txt"
    if not listing.exists():
        return files
    names = [line.split("#", 1)[0].strip() for line in listing.read_text(encoding="utf-8").splitlines()]
    listed = [n for n in names if n and not n.startswith("!")]
    left_out = [n[1:] for n in names if n.startswith("!")]

    def under(f: str, names: list[str]) -> bool:
        return any(f == n or f.startswith(n.rstrip("/") + "/") for n in names)

    return {f for f in files if under(f, listed) and not under(f, left_out)}


def experiments_imported(source: str, scripts: set[str]) -> set[str]:
    """The scripts under experiments/ that a file imports, of those named in ``scripts`` (module names)."""
    names = set(re.findall(r"^\s*(?:import|from)\s+([A-Za-z_]\w*)", source, flags=re.M))
    return names & scripts


def broken_links(page: str, files: set[str], root: pathlib.Path = ROOT) -> list[str]:
    folders = {str(pathlib.PurePosixPath(f).parent) for f in files}
    text = (root / page).read_text(encoding="utf-8")
    broken = []
    for target in LINK.findall(text) + IMAGE.findall(text):
        if re.match(r"[a-z][a-z0-9+.-]*:", target):
            continue
        resolved = (root / page).parent.joinpath(urllib.parse.unquote(target)).resolve()
        try:
            relative = resolved.relative_to(root.resolve()).as_posix()
        except ValueError:
            broken.append(target)
            continue
        if relative not in files and relative not in folders:
            broken.append(target)
    return broken


def test_nothing_under_internal_is_tracked():
    assert sorted(f for f in tracked() if f == "internal" or f.startswith("internal/")) == []


def test_internal_is_ignored():
    rules = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/internal/" in rules


def test_published_pages_link_only_to_published_files():
    files = tracked()
    public = published(files)
    pages = sorted(f for f in public if f.endswith(".md") and "node_modules" not in f.split("/"))
    assert pages
    broken = {page: links for page in pages if (links := broken_links(page, public))}
    assert broken == {}


def test_published_code_imports_only_published_experiments():
    """A published test that imports a script under experiments/ fails to load in the public repository unless the
    script is published too: publish it, or leave the test out with a ! line in publish.txt."""
    files = tracked()
    public = published(files)
    scripts = {pathlib.PurePosixPath(f).stem for f in files if f.startswith("experiments/") and f.endswith(".py")}
    missing = {}
    for f in sorted(p for p in public if p.endswith(".py") and not p.startswith("experiments/")):
        wanted = experiments_imported((ROOT / f).read_text(encoding="utf-8"), scripts)
        if lacking := sorted(m for m in wanted if f"experiments/{m}.py" not in public):
            missing[f] = lacking
    assert missing == {}


def test_a_bang_line_leaves_a_file_out_and_imports_are_read(tmp_path, monkeypatch):
    (tmp_path / "publish.txt").write_text("tests\n!tests/test_b.py  # stays private\n", encoding="utf-8")
    monkeypatch.setattr(__import__(__name__), "ROOT", tmp_path)
    assert published({"tests/test_a.py", "tests/test_b.py", "src/x.py"}) == {"tests/test_a.py"}
    assert experiments_imported("import sys\nimport server_speed as speed\nfrom device_hashes import x\n", {"server_speed", "device_hashes", "other"}) == {"server_speed", "device_hashes"}


def test_a_link_into_internal_is_broken_even_where_the_file_exists(tmp_path):
    (tmp_path / "internal").mkdir()
    (tmp_path / "internal" / "plan.md").write_text("private\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("See [the plan](internal/plan.md) and [the license](LICENSE).\n", encoding="utf-8")
    (tmp_path / "LICENSE").write_text("Apache\n", encoding="utf-8")
    assert broken_links("README.md", {"README.md", "LICENSE"}, tmp_path) == ["internal/plan.md"]
