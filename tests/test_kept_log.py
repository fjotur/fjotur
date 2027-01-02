import datetime
import os

import pytest

from fjotur.app import log_lines
from fjotur.host.kept_log import KeptLog, parts
from fjotur.host.stamped import Stamped


class Days:
    def __init__(self):
        self.day = datetime.date(2026, 12, 26)

    def __call__(self):
        return self.day

    def on(self, days=1):
        self.day += datetime.timedelta(days=days)


def names(log):
    return [path.name for path in parts(log)]


def test_each_day_has_a_file_of_its_own_and_the_old_ones_go(tmp_path):
    log, today = tmp_path / "host.log", Days()
    (tmp_path / "host-notes.log").write_text("its owner's")
    (tmp_path / "host-2026-99-99.log").write_text("its owner's too")
    kept = KeptLog(log, today, days=3)
    for day in range(6):
        kept.write(f"day {day}\n")
        kept.write(f"day {day} again\n")
        today.on()
    assert names(log) == ["host-2026-12-28.log", "host-2026-12-29.log", "host-2026-12-30.log", "host.log"]
    assert (tmp_path / "host-2026-12-30.log").read_text() == "day 4\nday 4 again\n" and log.read_text() == "day 5\nday 5 again\n"
    assert (tmp_path / "host-notes.log").exists() and (tmp_path / "host-2026-99-99.log").exists()


def test_all_of_it_together_stays_within_its_size_and_a_line_is_never_cut(tmp_path):
    log, today = tmp_path / "host.log", Days()
    kept = KeptLog(log, today, most=1000, part=200)
    for n in range(100):
        kept.write(f"[front] line {n:03d} ")  # as print writes: the words, and the end apart
        kept.write("x" * 20 + "\n")
    kept.flush()
    assert sum(path.stat().st_size for path in parts(log)) <= 1000 + 240 and len(parts(log)) > 3
    lines = "".join(path.read_text() for path in parts(log)).splitlines()
    assert [int(line.split()[2]) for line in lines] == list(range(100 - len(lines), 100)) and all(line.endswith("x" * 20) for line in lines)


def test_a_log_of_the_version_before_is_put_aside_whole_or_let_go_where_it_is_too_much(tmp_path):
    log, today = tmp_path / "host.log", Days()
    log.write_text("from last month\n")
    os.utime(log, (datetime.datetime(2026, 12, 20).timestamp(),) * 2)
    kept = KeptLog(log, today)
    kept.write("today\n")
    assert names(log) == ["host-2026-12-20.log", "host.log"] and log.read_text() == "today\n"
    big = tmp_path / "big" / "host.log"
    big.parent.mkdir()
    big.write_text("x" * 5000 + "\n")
    KeptLog(big, today, most=1000, part=200).write("on\n")
    assert names(big) == ["host.log"] and big.read_text() == "on\n"


def test_a_log_another_program_holds_is_written_on(tmp_path, monkeypatch):
    log, today = tmp_path / "host.log", Days()
    kept = KeptLog(log, today)
    kept.write("one\n")
    today.on()
    monkeypatch.setattr(type(log), "rename", lambda self, to: (_ for _ in ()).throw(PermissionError("held")))
    kept.write("two\n")
    kept.write("three\n")
    assert log.read_text() == "one\ntwo\nthree\n"


def test_the_last_lines_asked_for_are_read_over_the_days(tmp_path):
    log, today = tmp_path / "host.log", Days()
    said = Stamped(KeptLog(log, today), lambda: datetime.datetime.combine(today(), datetime.time(9)))
    for day in range(3):
        print(f"[front] day {day}\n[meet] day {day}", file=said, flush=True)
        today.on()
    assert [line.split(" ", 2)[2] for line in log_lines(log, None, 3)] == ["[meet] day 1", "[front] day 2", "[meet] day 2"]
    assert [line.split(" ", 2)[2] for line in log_lines(log, "front", 9)] == ["[front] day 0", "[front] day 1", "[front] day 2"]
    assert log_lines(tmp_path / "none" / "host.log", None, 5) == [f"no log at {tmp_path / 'none' / 'host.log'}"]


@pytest.mark.skipif(os.name == "nt", reason="Windows keeps a user's folder to that user")
def test_no_other_account_reads_the_log(tmp_path):
    log, today = tmp_path / "host.log", Days()
    log.write_text("by the version before\n")
    log.chmod(0o644)
    kept = KeptLog(log, today)
    today.on(100)
    kept.write("on\n")
    assert [path.stat().st_mode & 0o777 for path in parts(log)] == [0o600] * len(parts(log))
