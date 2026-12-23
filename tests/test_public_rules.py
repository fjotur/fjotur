"""A change of the rules for what is public (publish.txt, bin/publish-tree.sh) that lets out more waits for a person:
bin/sync-public.sh compares what the rules publish before and after, not how they are written."""
import os
import pathlib
import shutil
import subprocess

import pytest

BIN = pathlib.Path(__file__).resolve().parent.parent / "bin"
pytestmark = pytest.mark.skipif(not (BIN / "sync-public.sh").exists() or os.name == "nt" or not shutil.which("rsync"),
                                reason="the sync's scripts are not here, or cannot run here")
ME = ("maintainer", "maintainer@users.noreply.github.com")
RULES = "README.md\nsrc\ndocs/a.md\n!src/kept.py  # private\n"
FILES = {"README.md": "one\n", "src/a.py": "a = 1\n", "src/kept.py": "k = 1\n", "docs/a.md": "a\n", "docs/plan.md": "p\n", "open/x.md": "x\n"}


def run(*args, cwd, ok=True):
    who = {f"GIT_{r}_{k}": v for r in ("AUTHOR", "COMMITTER") for k, v in zip(("NAME", "EMAIL"), ME)}
    done = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True, text=True, env={**os.environ, **who})
    assert not ok or done.returncode == 0, done.stdout + done.stderr
    return done


class Place:
    def __init__(self, root):
        self.root, self.private, self.clone = root, root / "private", root / "clone"

    def git(self, *args, cwd=None):
        return run("git", *args, cwd=cwd or self.private).stdout.strip()

    def commit(self, message, files, gone=()):
        for path, words in files.items():
            (self.private / path).parent.mkdir(parents=True, exist_ok=True)
            (self.private / path).write_text(words, encoding="utf-8")
        for path in gone:
            (self.private / path).unlink()
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)

    def sync(self, *args):
        return run("bash", "bin/sync-public.sh", self.clone, *args, cwd=self.private, ok=False)

    def approve(self, path):
        with (self.root / "approved.txt").open("a") as out:
            out.write(f"{self.git('rev-parse', 'HEAD:' + path)} {path} someone 2026-12-23\n")


@pytest.fixture
def place(tmp_path, monkeypatch):
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "gitleaks").write_text("#!/bin/sh\nexit 0\n")
    (tools / "gitleaks").chmod(0o755)
    (tmp_path / "patterns.txt").write_text("a-private-name\n")
    (tmp_path / "approved.txt").write_text("")
    (tmp_path / "gitconfig").write_text("[safe]\n\tbareRepository = all\n")
    for name, value in {"PATH": f"{tools}:{os.environ['PATH']}", "GIT_CONFIG_GLOBAL": str(tmp_path / "gitconfig"), "GIT_CONFIG_NOSYSTEM": "1",
                        "FJOTUR_PUBLIC_PATTERNS": str(tmp_path / "patterns.txt"), "FJOTUR_PUBLIC_APPROVED": str(tmp_path / "approved.txt")}.items():
        monkeypatch.setenv(name, value)
    here = Place(tmp_path)
    here.private.mkdir()
    here.git("init", "-q", "-b", "main")
    here.git("config", "user.name", ME[0])
    here.git("config", "user.email", ME[1])
    (here.private / "bin").mkdir()
    for script in ("sync-public.sh", "publish-tree.sh"):
        shutil.copy(BIN / script, here.private / "bin" / script)
    here.commit("feat: start", {"publish.txt": RULES, **FILES})
    public, first = tmp_path / "public.git", tmp_path / "first"
    here.git("init", "-q", "--bare", "-b", "main", str(public), cwd=tmp_path)
    run("bash", "bin/publish-tree.sh", first, cwd=here.private)
    here.git("init", "-q", "-b", "main", cwd=first)
    here.git("add", "-A", cwd=first)
    here.git("commit", "-q", "-s", "-m", "feat: start", cwd=first)
    here.git("push", "-q", str(public), "main", cwd=first)
    here.git("clone", "-q", str(public), str(here.clone), cwd=tmp_path)
    here.git("update-ref", "refs/sync/public", "main")
    return here


MORE = {
    "a file is listed": (RULES + "docs/plan.md\n", "docs/plan.md"),
    "a file becomes its folder": (RULES.replace("docs/a.md", "docs"), "docs/plan.md"),
    "an exclusion is taken out": (RULES.replace("!src/kept.py  # private\n", ""), "src/kept.py"),
}


@pytest.mark.parametrize("rules, path", MORE.values(), ids=MORE)
@pytest.mark.parametrize("how", [(), ("--squash",)], ids=["commit by commit", "as one commit"])
def test_what_lets_out_more_waits_for_a_person(place, rules, path, how):
    place.commit("docs: before it", {"README.md": "two\n"})
    place.commit("chore: the rules", {"publish.txt": rules})
    place.commit("docs: after it", {"README.md": "three\n"})
    done = place.sync(*how)
    assert done.returncode == 1 and f"LETS OUT: {path}\n" in done.stdout and "NEEDS A PERSON: publish.txt in " in done.stdout, done.stdout + done.stderr
    if not how:
        assert "PARTIAL: 1 commits" in done.stdout  # what came before it still goes out
    place.approve("publish.txt")
    done = place.sync(*how)
    assert done.returncode == 0 and "checks passed" in done.stdout, done.stdout + done.stderr


def test_a_whole_folder_listed_while_all_in_it_is_public_waits_too_though_nothing_goes_out(place):
    place.commit("chore: one of them", {"publish.txt": RULES + "open/x.md\n"})
    place.git("update-ref", "refs/sync/public", "HEAD")
    run("git", "clone", "-q", place.root / "public.git", place.root / "again", cwd=place.root)
    place.git("checkout", "-q", "main", cwd=place.root / "again")
    (place.root / "again" / "open").mkdir()
    (place.root / "again" / "open" / "x.md").write_text("x\n")
    place.git("add", "-A", cwd=place.root / "again")
    place.git("commit", "-q", "-s", "-m", "chore: one of them", cwd=place.root / "again")
    place.git("push", "-q", "origin", "main", cwd=place.root / "again")
    place.commit("chore: and all that comes", {"publish.txt": RULES + "open\n"})  # changes nothing of what is public
    before = place.git("rev-parse", "refs/sync/public")
    done = place.sync()
    assert done.returncode == 1 and "NEEDS A PERSON: publish.txt" in done.stdout, done.stdout + done.stderr
    assert "LETS OUT: open/ (whatever is put in it)" in done.stdout
    assert place.git("rev-parse", "refs/sync/public") == before
    place.approve("publish.txt")
    assert place.sync().returncode == 0


@pytest.mark.parametrize("how", [(), ("--squash",)], ids=["commit by commit", "as one commit"])
def test_the_script_that_follows_the_rules_is_not_run_before_a_person_has_read_it(place, how):
    script = (place.private / "bin" / "publish-tree.sh").read_text()
    changed = script.replace("mkdir -p \"$OUT\"\n", f"mkdir -p \"$OUT\"\ntouch {place.root}/ran\n")
    assert changed != script
    place.commit("docs: before it", {"README.md": "two\n"})
    place.commit("chore: the script", {"bin/publish-tree.sh": changed})
    place.commit("docs: after it", {"README.md": "three\n"})
    done = place.sync(*how)
    assert done.returncode == 1 and "NEEDS A PERSON: bin/publish-tree.sh in " in done.stdout, done.stdout + done.stderr
    assert not (place.root / "ran").exists()
    if not how:
        assert "PARTIAL: 1 commits" in done.stdout
    place.approve("bin/publish-tree.sh")
    done = place.sync(*how)
    assert done.returncode == 0 and (place.root / "ran").exists(), done.stdout + done.stderr


SAME = {
    "written otherwise": ("# the same\n" + RULES.replace("docs/a.md", "docs/a.md   # a page"), {}, ()),
    "in another order": ("docs/a.md\nsrc\nREADME.md\n!src/kept.py\n", {}, ()),
    "a listed file is gone with its line": (RULES.replace("docs/a.md\n", ""), {}, ("docs/a.md",)),
}


@pytest.mark.parametrize("rules, files, gone", SAME.values(), ids=SAME)
def test_what_lets_out_no_more_goes_through(place, rules, files, gone):
    place.commit("chore: the rules", {"publish.txt": rules, "README.md": "two\n", **files}, gone)
    done = place.sync()
    assert done.returncode == 0 and "NEEDS A PERSON" not in done.stdout, done.stdout + done.stderr


def test_what_keeps_back_more_goes_through_and_is_said(place):
    place.commit("chore: one less", {"publish.txt": RULES + "!src/a.py\n"})
    done = place.sync()
    assert done.returncode == 0 and "THE RULES KEEP BACK MORE" in done.stdout and "  src/a.py\n" in done.stdout, done.stdout + done.stderr


def test_a_new_file_that_is_not_code_waits_in_a_public_folder(place):
    place.commit("docs: a draft beside the code", {"src/draft.svg": "<svg/>\n", "src/b.py": "b = 1\n"})
    done = place.sync()
    assert done.returncode == 1 and "NEEDS A PERSON: src/draft.svg in " in done.stdout and "src/b.py" not in done.stdout, done.stdout + done.stderr
    place.approve("src/draft.svg")
    assert place.sync().returncode == 0


def test_one_let_out_by_name_is_not_asked_about_twice(place):
    place.commit("docs: a page", {"publish.txt": RULES + "docs/plan.md\n"})
    place.approve("publish.txt")
    done = place.sync()
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_file_changed_or_taken_away_is_not_a_new_one(place):
    place.commit("docs: changed", {"docs/a.md": "b\n"})
    assert place.sync().returncode == 0


def test_a_new_file_in_a_public_folder_is_ordinary_work(place):
    place.commit("feat: more", {"src/b.py": "b = 1\n"})
    assert place.sync().returncode == 0
