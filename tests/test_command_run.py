import io
import json
import os
import pathlib
import subprocess
import sys
import time

import pytest

from fjotur.job.command_run import main
from fjotur.job.run import Lend, Runner
from fjotur.job.store import Desk, Folder
from fjotur.job.here import LinuxTools, MacTools


class Tools(LinuxTools if sys.platform == "linux" else MacTools):
    """The real processes and copies; the machine's facts made up."""

    def __init__(self):
        super().__init__("test")

    def load(self):
        return (0.0, 0.0, 16)

    def platform(self):
        return "macos-arm64"

    def processor(self):
        return "Test CPU"

    def free_memory_gib(self):
        return 32.0

    def notify(self, caller, kind, text):
        pass


def git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"})


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "study"
    (root / "data").mkdir(parents=True)
    for name, text in (("a.txt", "one"), ("b.txt", "three"), ("c.txt", "seventeen")):
        (root / "data" / name).write_text(text)
    (root / "count.sh").write_text('#!/bin/sh\nwc -c < "$1" | tr -d " " > "$2"\n')
    (root / "count.sh").chmod(0o755)
    git(root, "init", "-q")
    git(root, "add", "count.sh")
    git(root, "commit", "-qm", "first")
    jobs = tmp_path / "jobs"
    runner = Runner(Folder(jobs), Lend(8, 16, ("owner",)), Tools(), say=lambda line: None, every=0.05)
    return root, jobs, runner


def fjotur(root, jobs, *words, interactive=False, answers=()):
    out = io.StringIO()
    asked = []
    answers = list(answers)

    def ask(question):
        asked.append(question)
        return answers.pop(0) if answers else ""

    code = main([words[0], *words[1:], "--folder", str(jobs)] if words[0] != "run" else
                ["run", "--folder", str(jobs), *words[1:]], cwd=root, out=out, ask=ask, interactive=interactive,
                here_platform="macos-arm64", sleep=lambda s: None)
    return code, out.getvalue(), asked


def run_all(runner, jobs, batch, seconds=30):
    desk = Desk(Folder(jobs))
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        runner.step()
        states = desk.status("owner", batch)
        if all(s["state"] in ("done", "failed", "cancelled") for s in states):
            for a in list(runner.here.values()):
                a.thread and a.thread.join(5)
            return states
        time.sleep(0.05)
    raise AssertionError(desk.status("owner", batch))


def test_each_file_is_an_item_its_output_comes_back_with_a_record_and_the_same_plan_is_not_handed_in_twice(project):
    root, jobs, runner = project
    words = ["run", "--each", "data/*.txt", "--memory", "1", "--yes", "--detach", "--exclude-untracked",
             "--", "./count.sh", "{each}", "{out:count}"]
    code, said, _ = fjotur(root, jobs, *words)
    assert code == 0, said
    batch = said.split("handed in: ")[1].split(" ")[0]
    assert "items     3: data/a.txt, data/b.txt, data/c.txt" in said and "with no sandbox" in said
    states = run_all(runner, jobs, batch)
    assert [s["state"] for s in states] == ["done"] * 3, states
    code, said, _ = fjotur(root, jobs, "get", batch, "--dest", "out")
    assert code == 0 and "took 3" in said, said
    assert (root / "out" / batch / "data" / "c.txt" / "count").read_text().strip() == "9"
    record = json.loads((root / "out" / batch / "data" / "c.txt.json").read_text())
    assert record["machine"] == "test" and record["command"][1] == "../each/c.txt" and record["outputs"]["count"]
    code, again, _ = fjotur(root, jobs, *words)  # the same plan: the same batch, nothing new
    assert f"handed in: {batch}" in again and len(Desk(Folder(jobs)).status("owner", batch)) == 3
    code, other, _ = fjotur(root, jobs, *words[:-4], "--again", *words[-4:])
    assert code == 0 and other.split("handed in: ")[1].split(" ")[0] != batch


def test_where_no_one_types_nothing_goes_in_without_yes_and_new_files_must_be_decided(project):
    root, jobs, runner = project
    (root / "notes.py").write_text("x = 1\n")
    code, said, _ = fjotur(root, jobs, "run", "--memory", "1", "--", "./count.sh", "count.sh", "{out:n}")
    assert code == 2 and "--include-untracked or --exclude-untracked" in said
    code, said, _ = fjotur(root, jobs, "run", "--memory", "1", "--exclude-untracked", "--", "./count.sh", "count.sh", "{out:n}")
    assert code == 2 and "add --yes" in said
    assert not (jobs / "requests").exists() or not list((jobs / "requests").iterdir())


def test_a_glob_the_shell_expanded_is_caught_and_memory_must_be_said(project):
    root, jobs, runner = project
    code, said, _ = fjotur(root, jobs, "run", "--memory", "1", "--each", "data/a.txt", "data/b.txt", "--", "./count.sh", "{each}")
    assert code == 2 and "put it in quotes" in said
    code, said, _ = fjotur(root, jobs, "run", "--each", "data/*.txt", "--", "./count.sh", "{each}")
    assert code == 2 and "--memory" in said


def test_a_small_plan_goes_in_once_shown_and_a_larger_one_waits_for_enter(project):
    root, jobs, runner = project
    code, said, asked = fjotur(root, jobs, "run", "--memory", "1", "--detach", "--exclude-untracked",
                               "--", "./count.sh", "count.sh", "{out:n}", interactive=True)
    assert code == 0 and asked == [] and "handed in" in said
    (root / "data" / "d.txt").write_text("four")
    code, said, asked = fjotur(root, jobs, "run", "--each", "data/*.txt", "--memory", "1", "--detach", "--exclude-untracked",
                               "--", "./count.sh", "{each}", "{out:n}", interactive=True, answers=["no"])
    assert code == 2 and asked == ["hand it in? [Enter / Ctrl-C] "] and "nothing handed in" in said


def test_a_command_batch_reads_as_the_page_shows_it_and_the_plan_says_which_machines_can_take_it(project):
    from fjotur.job.batches import CommandBatches
    from fjotur.job.run import MACHINES_FILE

    root, jobs, runner = project
    runner.step()  # it says which machines it has
    said = json.loads((jobs / MACHINES_FILE).read_text())["machines"]
    assert said[0]["machine"] == "test" and said[0]["platform"] == "macos-arm64" and said[0]["here"]
    code, shown, _ = fjotur(root, jobs, "run", "--each", "data/*.txt", "--memory", "3", "--yes", "--detach", "--exclude-untracked",
                            "--", "./count.sh", "{each}", "{out:count}")
    assert "a batch: its items may go to different machines" in shown
    assert "machines  test: yes, up to 5 at once (macos-arm64)" in shown and "cards: not lent" in shown
    batch = shown.split("handed in: ")[1].split(" ")[0]
    run_all(runner, jobs, batch)
    batches = CommandBatches(Folder(jobs), "mini")
    [listed] = batches.listed("owner")
    assert listed["kind"] == "command" and listed["state"] == "done" and listed["counts"]["done"] == 3
    assert listed["plan"]["command"] == ["./count.sh", "{each}", "{out:count}"] and listed["plan"]["workdir"] == "in/code"
    pieces = batches.results("owner", batch)
    assert [p["label"] for p in pieces] == ["data/a.txt", "data/b.txt", "data/c.txt"]
    assert pieces[2]["outputs"][0] | {"sha256": None} == {"name": "count", "bytes": 2, "sha256": None, "directory": False,
                                                            "where": "mini", "keep_until": None}
    assert pieces[0]["machines"] == ["test"] and pieces[0]["attempts"][0]["end"] == "done"
    code, again, _ = fjotur(root, jobs, "run", "--each", "data/*.txt", "--memory", "3", "--same-conditions", "--dry-run",
                            "--exclude-untracked", "--", "./count.sh", "{each}", "{out:count}")
    assert "a comparison: every item with what the first ran with" in again
    code, too_big, _ = fjotur(root, jobs, "run", "--each", "data/*.txt", "--memory", "40", "--dry-run", "--exclude-untracked",
                              "--", "./count.sh", "{each}", "{out:count}")
    assert "test: no: lends 16 GiB, an item asks 40" in too_big


def test_a_folder_given_with_in_reaches_every_item_with_its_own_paths(project):
    root, jobs, runner = project
    data = root.parent / "reference"
    (data / "processed" / "common").mkdir(parents=True)
    (data / "processed" / "common" / "aligned.txt").write_text("forty two")
    code, said, _ = fjotur(root, jobs, "run", "--each", "data/*.txt", "--in", f"ref={data}", "--memory", "1", "--yes", "--detach",
                           "--exclude-untracked", "--", "/bin/sh", "-c", 'cat "$0/processed/common/aligned.txt" > "$1"',
                           "{in:ref}", "{out:got}", "{each}")
    assert code == 0, said
    batch = said.split("handed in: ")[1].split(" ")[0]
    states = run_all(runner, jobs, batch)
    assert [s["state"] for s in states] == ["done"] * 3, states
    assert all(pathlib.Path(s["outputs"]["got"]["path"]).read_text() == "forty two" for s in states)
    again = fjotur(root, jobs, "run", "--each", "data/*.txt", "--in", f"ref={data}", "--memory", "1", "--dry-run",
                   "--exclude-untracked", "--", "/bin/sh", "-c", 'cat "$0/processed/common/aligned.txt" > "$1"', "{in:ref}", "{out:got}", "{each}")[1]
    assert f"batch     {batch}" in again  # the same folder packs to the same bytes: the same plan


def test_an_item_for_each_number_puts_the_number_in_the_command(project):
    root, jobs, runner = project
    code, said, _ = fjotur(root, jobs, "run", "--each-number", "0..3", "--memory", "1", "--yes", "--detach", "--exclude-untracked",
                           "--", "/bin/sh", "-c", 'echo "part $0 of 4" > "$1"', "{each}", "{out:part}")
    assert code == 0 and "items     4: 0, 1, 2, 3" in said, said
    batch = said.split("handed in: ")[1].split(" ")[0]
    states = run_all(runner, jobs, batch)
    assert sorted(pathlib.Path(s["outputs"]["part"]["path"]).read_text() for s in states) == [f"part {n} of 4\n" for n in range(4)]
    for bad in ("3..1", "a..b", "5"):
        assert fjotur(root, jobs, "run", "--each-number", bad, "--memory", "1", "--dry-run", "--", "x", "{each}")[0] == 2
    assert "not both" in fjotur(root, jobs, "run", "--each-number", "0..1", "--each", "data/*.txt", "--memory", "1", "--dry-run",
                                "--", "x", "{each}")[1]


def test_python_with_no_project_is_said_to_be_the_machines_own(project):
    root, jobs, runner = project
    said = fjotur(root, jobs, "run", "--memory", "1", "--dry-run", "--exclude-untracked", "--", "python", "count.sh")[1]
    assert "macOS has no `python`" in said, said
    said = fjotur(root, jobs, "run", "--memory", "1", "--dry-run", "--exclude-untracked", "--", "/bin/sh", "count.sh")[1]
    assert "macOS has no" not in said and "machine's own programs only" in said, said


def run_stepping(root, jobs, runner, *words):
    """``fjotur run`` that waits for its jobs, the runner taking a step each time it waits."""
    out = io.StringIO()

    def step(_):
        runner.step()
        time.sleep(0.05)

    code = main(["run", "--folder", str(jobs), *words], cwd=root, out=out, ask=lambda q: "", interactive=False,
                here_platform="macos-arm64", sleep=step)
    for a in list(runner.here.values()):
        a.thread and a.thread.join(5)
    return code, out.getvalue()


def test_a_canary_runs_first_alone_and_the_rest_reserve_what_it_needed_or_are_not_handed_in(project):
    root, jobs, runner = project
    (root / "fails_on_a.sh").write_text('#!/bin/sh\ncase "$1" in *a.txt) exit 3;; esac\nwc -c < "$1" > "$2"\n')
    (root / "fails_on_a.sh").chmod(0o755)
    git(root, "add", "fails_on_a.sh")
    git(root, "commit", "-qm", "two")
    code, said = run_stepping(root, jobs, runner, "--each", "data/*.txt", "--memory", "4", "--canary", "--yes",
                              "--exclude-untracked", "--", "./fails_on_a.sh", "{each}", "{out:n}")
    assert code == 1 and "the other 2 are not handed in" in said, said
    batch = said.split("first item alone first: ")[1].split("-0001")[0]
    assert len(Desk(Folder(jobs)).status("owner", batch)) == 1
    code, said = run_stepping(root, jobs, runner, "--each", "data/*.txt", "--memory", "4", "--canary", "--yes",
                              "--exclude-untracked", "--", "./count.sh", "{each}", "{out:n}")
    assert code == 0 and "it worked: the other 2 reserve" in said, said
    states = Desk(Folder(jobs)).status("owner", said.split("handed in: ")[1].split(" ")[0])
    handed = [json.loads((jobs / "jobs" / "owner" / s["key"] / "job.json").read_text())["handed"] for s in states]
    # (it ends before its memory is first measured, so the others keep --memory: no smaller figure is guessed)
    assert all(h["resources"]["memory_gib"] <= 4 for h in handed)
    assert all(h["resources"]["max_minutes"] < 60 for h in handed[1:])


def test_follow_shows_what_the_jobs_write_and_external_effects_go_in_each_job(project):
    root, jobs, runner = project
    (root / "say.sh").write_text('#!/bin/sh\necho "reading $1"\nwc -c < "$1" > "$2"\n')
    (root / "say.sh").chmod(0o755)
    git(root, "add", "say.sh")
    git(root, "commit", "-qm", "say")
    code, said = run_stepping(root, jobs, runner, "--each", "data/b.txt", "--memory", "1", "--yes", "--follow",
                              "--effects", "external", "--exclude-untracked", "--", "./say.sh", "{each}", "{out:n}")
    assert code == 0 and "-0001  reading ../../each/b.txt" in said or "reading" in said, said
    batch = said.split("handed in: ")[1].split(" ")[0]
    key = Desk(Folder(jobs)).status("owner", batch)[0]["key"]
    assert json.loads((jobs / "jobs" / "owner" / key / "job.json").read_text())["handed"]["effects"] == "external"


def test_a_file_hashed_before_is_not_read_again_until_it_changes(tmp_path):
    from fjotur.job.command_run import Hashes, _sha_file

    data = tmp_path / "big.bin"
    data.write_bytes(b"x" * 1000)
    hashes = Hashes(tmp_path / "hashes.json")
    first = _sha_file(data, hashes)
    hashes.save()
    again = Hashes(tmp_path / "hashes.json")
    assert again.get(data) == first
    data.write_bytes(b"y" * 1001)
    assert again.get(data) is None and _sha_file(data, again) != first


def test_what_a_canary_was_seen_to_need_is_what_the_rest_reserve():
    import argparse

    from fjotur.job.command_run import canary_sized

    job = {"key": "k", "resources": {"threads": 1, "memory_gib": 8.0, "max_minutes": 60.0}}
    seen = {"peak_memory_gib": 2.0, "attempts": [{"started": "2026-12-14T10:00:00+00:00", "ended": "2026-12-14T10:05:00+00:00"}]}
    sized = canary_sized(seen, argparse.Namespace(memory=8.0, max_minutes_given=None), job)["resources"]
    assert (sized["memory_gib"], sized["max_minutes"]) == (2.5, 10)
    given = canary_sized(seen, argparse.Namespace(memory=8.0, max_minutes_given=30.0), job)["resources"]
    assert given["max_minutes"] == 60.0  # --max-minutes given: kept as given
    assert canary_sized({**seen, "peak_memory_gib": 20.0}, argparse.Namespace(memory=8.0, max_minutes_given=None), job)["resources"]["memory_gib"] == 8.0
