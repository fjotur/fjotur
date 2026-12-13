import os
import pathlib
import subprocess
import tarfile

import pytest

from fjotur.job.pack import GitListing, Listed, NamedListing, Refused, Undecided, choose, snapshot


def git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"})


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "project"
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "src" / "pkg" / "__init__.py").write_text("X = 1\n")
    (root / "run.sh").write_text("#!/bin/sh\necho hi\n")
    (root / "run.sh").chmod(0o755)
    (root / ".gitignore").write_text("data/\n*.log\n")
    (root / "data").mkdir()
    (root / "data" / "big.h5ad").write_bytes(b"x" * 100)
    (root / "a.log").write_text("noise")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "first")
    return root


def test_the_folder_as_it_is_now_goes_and_the_same_files_make_the_same_bytes(repo, tmp_path):
    (repo / "src" / "pkg" / "__init__.py").write_text("X = 2\n")  # not committed: goes as it is on disk
    os.remove(repo / "run.sh")  # tracked, deleted: does not go
    first = snapshot(repo, GitListing(), tmp_path / "one.tgz")
    assert [f[0] for f in first.files] == [".gitignore", "src/pkg/__init__.py"]
    assert first.skipped == 2  # data/ and a.log
    with tarfile.open(first.tar) as tar:
        member = tar.getmember("src/pkg/__init__.py")
        assert tar.extractfile(member).read() == b"X = 2\n"
        assert (member.mtime, member.uid, member.uname, member.mode) == (0, 0, "", 0o644)
    os.utime(repo / ".gitignore", (1, 1))  # another time on disk: the same bytes packed
    again = snapshot(repo, GitListing(), tmp_path / "two.tgz")
    assert again.sha256 == first.sha256 and (tmp_path / "one.tgz").read_bytes() == (tmp_path / "two.tgz").read_bytes()


def test_new_files_go_only_when_asked_and_are_asked_about_otherwise(repo, tmp_path):
    (repo / "notes.py").write_text("print(1)\n")
    with pytest.raises(Undecided) as asked:
        snapshot(repo, GitListing(), tmp_path / "x.tgz")
    assert asked.value.untracked == ("notes.py",)
    left = snapshot(repo, GitListing(), tmp_path / "x.tgz", untracked=False)
    assert "notes.py" not in [f[0] for f in left.files] and left.untracked == ("notes.py",) and not left.untracked_went
    taken = snapshot(repo, GitListing(), tmp_path / "y.tgz", untracked=True)
    assert "notes.py" in [f[0] for f in taken.files]
    with tarfile.open(taken.tar) as tar:
        assert tar.getmember("run.sh").mode == 0o755


def test_what_looks_like_a_secret_is_refused_unless_let_through_by_name(repo, tmp_path):
    (repo / ".env").write_text("TOKEN=x\n")
    (repo / "deploy").mkdir()
    (repo / "deploy" / "server.pem").write_text("-----BEGIN")
    git(repo, "add", "-f", ".env", "deploy/server.pem")
    with pytest.raises(Refused) as refused:
        snapshot(repo, GitListing(), tmp_path / "x.tgz")
    assert {p for p, _ in refused.value.reasons} == {".env", "deploy/server.pem"}
    assert not (tmp_path / "x.tgz").exists()  # nothing packed
    went = snapshot(repo, GitListing(), tmp_path / "x.tgz", allowed={".env", "deploy/server.pem"})
    assert ".env" in [f[0] for f in went.files]


def test_links_lfs_pointers_case_twins_and_submodules_are_refused_with_why(repo, tmp_path):
    (repo / "link").symlink_to("run.sh")
    (repo / "weights.bin").write_bytes(b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 9\n")
    other = tmp_path / "other"
    other.mkdir()
    (other / "f").write_text("f")
    git(other, "init", "-q")
    git(other, "add", "-A")
    git(other, "commit", "-qm", "o")
    git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(other), "vendor/other")
    with pytest.raises(Refused) as refused:
        snapshot(repo, GitListing(), tmp_path / "x.tgz", untracked=True)
    why = dict(refused.value.reasons)
    assert "link" in why["link"]
    assert "git-lfs" in why["weights.bin"]
    assert "submodule" in why["vendor/other"]


def test_inputs_sent_apart_and_former_outputs_do_not_go_again(repo, tmp_path):
    (repo / "fjotur-out" / "b1").mkdir(parents=True)
    (repo / "fjotur-out" / "b1" / "scores.csv").write_text("1")
    (repo / "ref.fa").write_text(">x\nACGT\n")
    git(repo, "add", "-f", "fjotur-out/b1/scores.csv", "ref.fa")
    packed = snapshot(repo, GitListing(), tmp_path / "x.tgz", apart={"ref.fa"})
    names = [f[0] for f in packed.files]
    assert "ref.fa" not in names and "fjotur-out/b1/scores.csv" not in names
    assert set(packed.left) == {"ref.fa", "fjotur-out/b1/scores.csv"}


def test_a_folder_outside_git_goes_whole_only_while_small(tmp_path):
    root = tmp_path / "loose"
    (root / ".venv").mkdir(parents=True)
    (root / ".venv" / "x").write_text("venv")
    (root / "score.py").write_text("print(1)\n")
    packed = snapshot(root, NamedListing(), tmp_path / "x.tgz")
    assert [f[0] for f in packed.files] == ["score.py"]
    (root / "huge.bin").write_bytes(b"\0" * (51 * 2**20))
    with pytest.raises(Refused, match="name what goes"):
        snapshot(root, NamedListing(), tmp_path / "y.tgz")
    named = snapshot(root, NamedListing(("score.py",)), tmp_path / "z.tgz")
    assert [f[0] for f in named.files] == ["score.py"]


def test_two_names_that_differ_only_in_case_or_unicode_form_are_refused(tmp_path):
    (tmp_path / "Readme.md").write_text("a")  # on a disk that tells case apart these are two files; here one is enough
    (tmp_path / "caf\u00e9.py").write_text("a")
    listed = Listed(("README.md", "Readme.md", "cafe\u0301.py", "caf\u00e9.py"))
    if not (tmp_path / "README.md").exists():
        (tmp_path / "README.md").write_text("b")
    if not (tmp_path / "cafe\u0301.py").exists():
        (tmp_path / "cafe\u0301.py").write_text("b")
    with pytest.raises(Refused) as refused:
        choose(tmp_path, listed, None)
    assert sorted(p for p, w in refused.value.reasons if "letter case" in w) == ["Readme.md", "caf\u00e9.py"]
