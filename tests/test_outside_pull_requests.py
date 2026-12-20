"""An outside pull request taken in with bin/take-pr.py goes out through bin/sync-public.sh under its author's name and
sign-off, and a public main holding what did not come from here stops the sync. Both scripts stay in the private
repository, so in the public one there is nothing to test."""

import os
import pathlib
import shutil
import subprocess
import sys

import pytest

BIN = pathlib.Path(__file__).resolve().parent.parent / "bin"
pytestmark = pytest.mark.skipif(not (BIN / "sync-public.sh").exists() or os.name == "nt" or not shutil.which("rsync"),
                                reason="the sync's scripts are not here, or cannot run here")
MAINTAINER = ("maintainer", "maintainer@users.noreply.github.com")
OUTSIDER = ("A Contributor", "contributor@example.org")
URL = "https://github.com/fjotur/fjotur/pull/7"


def run(*args, cwd, ok=True, **env):
    done = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True, text=True, env={**os.environ, **env})
    assert not ok or done.returncode == 0, done.stdout + done.stderr
    return done


def git(repo, *args, who=MAINTAINER):
    return run("git", *args, cwd=repo, GIT_AUTHOR_NAME=who[0], GIT_AUTHOR_EMAIL=who[1],
               GIT_COMMITTER_NAME=who[0], GIT_COMMITTER_EMAIL=who[1]).stdout.strip()


def commit(repo, message, files, who=MAINTAINER):
    for path, words in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(words, encoding="utf-8")
    git(repo, "add", "-A", who=who)
    git(repo, "commit", "-q", "-m", message, who=who)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repos(tmp_path, monkeypatch):
    """The private repository, the public one (bare) with the same files, its clone for the sync, and a fork."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "gitleaks").write_text("#!/bin/sh\nexit 0\n")
    (tools / "gitleaks").chmod(0o755)
    (tmp_path / "patterns.txt").write_text("a-private-name\n")
    (tmp_path / "gitconfig").write_text("[safe]\n\tbareRepository = explicit\n")
    for name, value in {"PATH": f"{tools}:{os.environ['PATH']}", "GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"), "GIT_CONFIG_NOSYSTEM": "1",
                        "FJOTUR_PUBLIC_PATTERNS": str(tmp_path / "patterns.txt"), "FJOTUR_PUBLIC_APPROVED": os.devnull}.items():
        monkeypatch.setenv(name, value)
    private, public, clone, fork = (tmp_path / n for n in ("private", "public.git", "clone", "fork"))
    private.mkdir()
    git(private, "init", "-q", "-b", "main")
    git(private, "config", "user.name", MAINTAINER[0])
    git(private, "config", "user.email", MAINTAINER[1])
    (private / "bin").mkdir()
    for script in ("sync-public.sh", "publish-tree.sh", "take-pr.py"):
        shutil.copy(BIN / script, private / "bin" / script)
    base = commit(private, "feat: start", {"publish.txt": "README.md\nsrc\n", "README.md": "one\ntwo\nthree\n", "src/a.py": "a = 1\n", "private.md": "p\n"})
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(public))
    git(tmp_path, "clone", "-q", str(public), str(fork))
    git(fork, "checkout", "-q", "-b", "main")
    commit(fork, f"feat: start\n\nSigned-off-by: {MAINTAINER[0]} <{MAINTAINER[1]}>", {"README.md": "one\ntwo\nthree\n", "src/a.py": "a = 1\n"})
    git(fork, "push", "-q", "origin", "main")
    git(tmp_path, "clone", "-q", str(public), str(clone))
    git(private, "update-ref", "refs/sync/public", base)
    return private, public, clone, fork


def propose(fork, files, message=f"fix: say it right\n\nSigned-off-by: {OUTSIDER[0]} <{OUTSIDER[1]}>"):
    git(fork, "checkout", "-q", "-B", "change", "main")
    commit(fork, message, files, who=OUTSIDER)
    git(fork, "push", "-q", "-f", "origin", "change:refs/pull/7/head")


def take(private, public, ok=True):
    git(private, "checkout", "-q", "-B", "pr-7", "main")
    return run(sys.executable, "bin/take-pr.py", "7", "--source", public, cwd=private, ok=ok)


def sync(private, clone, *args, ok=True, **env):
    return run("bash", "bin/sync-public.sh", clone, *args, cwd=private, ok=ok, **env)


def test_a_contributor_keeps_name_and_sign_off_in_public(repos):
    private, public, clone, fork = repos
    commit(private, "docs: ours", {"src/b.py": "b = 1\n"})
    propose(fork, {"README.md": "one\n2\nthree\n"})
    take(private, public)
    assert (private / "private.md").exists()
    git(private, "checkout", "-q", "main")
    git(private, "merge", "-q", "--ff-only", "pr-7")
    commit(private, "fix: ours again", {"src/b.py": "b = 2\n"})
    assert "3 new commits" in sync(private, clone).stdout
    out = git(clone, "log", "--reverse", "--format=%an <%ae>|%ce|%s", "origin/main..HEAD").splitlines()
    ours = f"{MAINTAINER[0]} <{MAINTAINER[1]}>|{MAINTAINER[1]}|"
    assert out == [ours + "docs: ours", f"{OUTSIDER[0]} <{OUTSIDER[1]}>|{MAINTAINER[1]}|fix: say it right", ours + "fix: ours again"]
    said = git(clone, "log", "-1", "--format=%B", "HEAD~1")
    assert f"Signed-off-by: {OUTSIDER[0]} <{OUTSIDER[1]}>" in said and f"Pull-request: {URL}" in said
    assert (clone / ".git/fjotur-sync-credits").read_text() == f"Signed-off-by: {OUTSIDER[0]} <{OUTSIDER[1]}>\n"


def test_the_maintainer_still_commits_after_a_contributors_commit_was_last(repos):
    private, public, clone, fork = repos
    propose(fork, {"README.md": "one\n2\nthree\n"})
    take(private, public)
    git(private, "branch", "-f", "main", "pr-7")
    git(private, "checkout", "-q", "main")
    sync(private, clone)
    (clone / ".git/fjotur-sync.read").write_text(git(clone, "rev-parse", "HEAD"))
    sync(private, clone, "--push")
    commit(private, "fix: ours", {"src/a.py": "a = 2\n"})
    sync(private, clone)
    assert git(clone, "log", "-1", "--format=%an %ae %ce") == f"{MAINTAINER[0]} {MAINTAINER[1]} {MAINTAINER[1]}"


def test_another_author_goes_out_only_with_the_pull_request_and_the_sign_off(repos):
    private, _, clone, _ = repos
    commit(private, "fix: whose", {"src/a.py": "a = 2\n"}, who=OUTSIDER)
    said = sync(private, clone, ok=False)
    assert said.returncode and "NO Pull-request LINE" in said.stdout and "NOT SIGNED OFF BY ITS AUTHOR" in said.stdout
    said = sync(private, clone, "--squash", ok=False)
    assert said.returncode and "NO Pull-request LINE" in said.stderr


def test_one_commit_of_the_final_tree_makes_up_no_sign_off(repos):
    private, _, clone, _ = repos
    commit(private, f"fix: x\n\nPull-request: {URL}", {"src/a.py": "a = 2\n"}, who=OUTSIDER)
    said = sync(private, clone, "--squash", ok=False)
    assert said.returncode and "NOT SIGNED OFF BY ITS AUTHOR" in said.stderr


def test_a_name_kept_private_is_found_in_a_contributors_name(repos):
    private, _, clone, _ = repos
    who = ("a-private-name", OUTSIDER[1])
    commit(private, f"fix: x\n\nPull-request: {URL}\nSigned-off-by: someone <{OUTSIDER[1]}>", {"src/a.py": "a = 2\n"}, who=who)
    assert "PERSONAL NAMES" in sync(private, clone, ok=False).stdout


def test_one_commit_of_the_final_tree_still_credits_the_contributor(repos):
    private, public, clone, fork = repos
    propose(fork, {"README.md": "one\n2\nthree\n"})
    take(private, public)
    git(private, "branch", "-f", "main", "pr-7")
    sync(private, clone, "--squash")
    trailers = git(clone, "log", "-1", "--format=%(trailers)")
    for line in (f"Pull-request: {URL}", f"Co-authored-by: {OUTSIDER[0]} <{OUTSIDER[1]}>", f"Signed-off-by: {OUTSIDER[0]} <{OUTSIDER[1]}>"):
        assert line in trailers


def test_a_pull_request_merged_in_public_stops_the_sync_until_it_is_taken_in(repos):
    private, public, clone, fork = repos
    propose(fork, {"README.md": "one\n2\nthree\n"})
    git(fork, "push", "-q", "origin", "change:main")
    commit(private, "fix: ours", {"src/a.py": "a = 2\n"})
    for how in ((), ("--squash",)):
        said = sync(private, clone, *how, ok=False)
        assert said.returncode and "DID NOT COME FROM HERE" in said.stderr and "README.md" in said.stderr
    (private / "README.md").write_text("one\n2\nthree\n")
    git(private, "commit", "-qam", "fix: taken in")
    sync(private, clone, "--squash", PUBLIC_MAIN_TAKEN_IN=git(public, "--git-dir", str(public), "rev-parse", "main"))
    assert (clone / "README.md").read_text() == "one\n2\nthree\n" and (clone / "src/a.py").read_text() == "a = 2\n"


@pytest.mark.parametrize("files, message, why", [
    ({"README.md": "x\n"}, "fix: not signed", "no sign-off by its author"),
    ({"notes/x.md": "x\n"}, None, "not a path publish.txt lets out"),
    ({"src/.claude/settings.json": "{}\n"}, None, "tools act on this file"),
    ({"src/Claude.md": "x\n"}, None, "tools act on this file"),
    ({"src/sitecustomize.py": "x = 1\n"}, None, "tools act on this file"),
])
def test_what_is_not_taken_in(repos, files, message, why):
    private, public, _, fork = repos
    propose(fork, files, **({"message": message} if message else {}))
    before = git(private, "rev-parse", "main")
    said = take(private, public, ok=False)
    assert said.returncode == 1 and why in said.stderr
    assert git(private, "rev-parse", "HEAD") == before and not git(private, "status", "--porcelain")


def test_a_link_is_not_taken_in(repos):
    private, public, _, fork = repos
    git(fork, "checkout", "-q", "-B", "change", "main")
    (fork / "src/link").symlink_to("../../elsewhere")
    git(fork, "add", "-A")
    git(fork, "commit", "-q", "-m", f"fix: x\n\nSigned-off-by: {OUTSIDER[0]} <{OUTSIDER[1]}>", who=OUTSIDER)
    git(fork, "push", "-q", "-f", "origin", "change:refs/pull/7/head")
    assert "a link or a submodule" in take(private, public, ok=False).stderr


def test_a_merge_commit_is_not_taken_in(repos):
    private, public, _, fork = repos
    propose(fork, {"src/c.py": "c = 1\n"})
    git(fork, "checkout", "-q", "main")
    commit(fork, "fix: theirs", {"src/d.py": "d = 1\n"})
    git(fork, "push", "-q", "origin", "main")
    git(fork, "checkout", "-q", "change")
    git(fork, "merge", "-q", "--no-edit", "main", who=OUTSIDER)
    git(fork, "push", "-q", "-f", "origin", "change:refs/pull/7/head")
    assert "merge commit" in take(private, public, ok=False).stderr


def test_a_commit_that_does_not_apply_leaves_the_branch_as_it_was(repos):
    private, public, _, fork = repos
    propose(fork, {"src/c.py": "c = 1\n"})
    commit(fork, f"fix: second\n\nSigned-off-by: {OUTSIDER[0]} <{OUTSIDER[1]}>", {"README.md": "one\n2\nthree\n"}, who=OUTSIDER)
    git(fork, "push", "-q", "-f", "origin", "change:refs/pull/7/head")
    before = commit(private, "fix: ours", {"README.md": "one\ndeux\nthree\n"})
    assert "nothing was taken in" in take(private, public, ok=False).stderr
    assert git(private, "rev-parse", "HEAD") == before and not git(private, "status", "--porcelain")
