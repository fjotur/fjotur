"""The host's log has the local time before every line."""
import datetime
import io

from fjotur.host.stamped import Stamped, unstamped


def test_every_line_of_the_log_begins_with_the_time_it_was_begun_at_however_it_is_written():
    """Three times in one day a stall could not be traced because no line of the host's log said when it was
    written. ``print`` writes a line's words and its end apart, a traceback many lines at once, and a child's line
    may come in pieces: the time is written once for each line, when it begins."""
    times = iter(datetime.datetime(2026, 12, 22, 9, 7, second) for second in range(1, 60))
    out = io.StringIO()
    log = Stamped(out, lambda: next(times))
    print("STARTED front", file=log)  # the words, then the end of the line
    log.write("[front] REA")
    log.write("DY 47312\n")  # a line in pieces: one time, the one it began at
    log.write("Traceback (most recent call last):\n  File x\nValueError: no\n")  # several lines at once
    log.write("\n")  # an empty line is a line
    log.flush()  # (the stream's own)
    assert out.getvalue().splitlines() == [
        "2026-12-22 09:07:01 STARTED front", "2026-12-22 09:07:02 [front] READY 47312", "2026-12-22 09:07:03 Traceback (most recent call last):",
        "2026-12-22 09:07:04   File x", "2026-12-22 09:07:05 ValueError: no", "2026-12-22 09:07:06 "]


def test_a_line_is_read_as_the_host_said_it_with_or_without_the_time_before_it():
    assert unstamped("2026-12-22 09:07:02 [front] READY 47312") == "[front] READY 47312"
    assert unstamped("[front] READY 47312") == "[front] READY 47312"  # a line from before lines had the time
    assert unstamped("[front] at 2026-12-22 09:07:02 it came") == "[front] at 2026-12-22 09:07:02 it came"  # only at its start


def test_what_a_host_run_with_a_log_says_is_written_there_with_the_time_before_it(tmp_path, monkeypatch):
    """Through the host's own command: a service is always run with ``--log``, so that is where its words go."""
    import re
    import sys

    from fjotur.host.__main__ import main

    monkeypatch.setattr(sys, "stdout", sys.stdout)  # (the command puts the log in their place: put back after)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    settings = tmp_path / "host.toml"
    settings.write_text('machine = "mini"\njoin = "127.0.0.1:1"\nweights = ["m"]\n')
    try:
        main(["pause", "--settings", str(settings), "--log", str(tmp_path / "host.log")])
    finally:
        sys.stdout.flush()
    said = (tmp_path / "host.log").read_text().splitlines()
    assert len(said) == 1 and re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} PAUSED: the running host sees it within seconds \(.*\)", said[0]), said
