"""The reminder of the next round of reading: one letter on and after the date, none before, and a file without a
date is said aloud."""
import os
import pathlib
import subprocess

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parent.parent / "bin" / "research-reminder.sh"
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="the script stays in the private repository")


def run(tmp_path, due: str, today: str):
    """The script with a ``brunna`` of its own first on the path, which writes down what it was called with."""
    said, tools, date = tmp_path / "said", tmp_path / "tools", tmp_path / "next-round"
    tools.mkdir(exist_ok=True)
    (tools / "brunna").write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{said}"\n')
    (tools / "brunna").chmod(0o755)
    date.write_text(due)
    done = subprocess.run(["bash", str(SCRIPT), str(date)], capture_output=True, text=True,
                          env={**os.environ, "HOME": str(tmp_path / "nobody"), "PATH": f"{tools}:/usr/bin:/bin", "TODAY": today})
    return done, said.read_text().splitlines() if said.exists() else []


@pytest.mark.parametrize("today", ["2026-12-30", "2026-12-31", "2027-01-02"])
def test_on_and_after_the_date_one_letter_goes_to_the_projects_mailbox_under_that_dates_id(tmp_path, today):
    done, said = run(tmp_path, "2026-12-30\n", today)
    assert done.returncode == 0, done.stderr
    assert said[:7] == ["send", "--to", "fjotur", "--type", "request", "--id", "research-round-2026-12-30"]
    assert said[7] == "--text" and "2026-12-30" in said[8] and len(said) == 9


@pytest.mark.parametrize("today", ["2026-12-19", "2026-12-29"])
def test_before_the_date_nothing_is_written(tmp_path, today):
    done, said = run(tmp_path, "2026-12-30\n", today)
    assert done.returncode == 0 and said == []


@pytest.mark.parametrize("due", ["", "soon\n", "12-30\n"])
def test_a_file_without_a_date_is_said_and_no_letter_goes(tmp_path, due):
    done, said = run(tmp_path, due, "2027-01-01")
    assert done.returncode == 2 and "no date" in done.stderr and said == []
