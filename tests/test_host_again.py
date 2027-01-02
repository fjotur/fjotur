import os
import pathlib
import subprocess

import pytest

from fjotur.host import __main__ as host, again


def test_the_host_is_started_again_until_it_ends_for_another_reason():
    ends = iter([again.AGAIN, again.AGAIN, 0])
    started = []

    def start():
        started.append(1)
        return next(ends)

    assert again.again_and_again(start) == 0 and len(started) == 3


def test_what_the_host_ended_with_is_what_its_parent_ends_with():
    assert again.again_and_again(lambda: 3) == 3


def test_an_installed_host_has_one_console_that_nobody_sees():
    """Without one, every console program it starts is given its own, which Windows Terminal opens."""
    folder = pathlib.Path("env", "Scripts")
    python, how = again.behind_no_window(str(folder / "pythonw.exe"), exists=lambda path: path == folder / "python.exe")
    assert python == str(folder / "python.exe")
    assert how == {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}


def test_a_host_run_by_hand_keeps_its_terminal():
    assert again.behind_no_window("python.exe", exists=lambda path: True) == ("python.exe", {})


def test_with_no_python_beside_it_the_host_starts_as_before():
    assert again.behind_no_window("pythonw.exe", exists=lambda path: False) == ("pythonw.exe", {})


def test_the_parent_starts_the_host_so_each_time(monkeypatch, tmp_path):
    (tmp_path / "python.exe").touch()
    monkeypatch.setattr(host.sys, "executable", str(tmp_path / "pythonw.exe"))
    monkeypatch.setattr(host.again, "tie_to_this_process", lambda: None)
    monkeypatch.setattr(host.signal, "signal", lambda *_: None)
    ends, calls = iter([again.AGAIN, 0]), []

    def call(command, **how):
        calls.append((command, how["creationflags"], how["env"][again.UNDER_PARENT]))
        return next(ends)

    monkeypatch.setattr(host.subprocess, "call", call)
    with pytest.raises(SystemExit) as ended:
        host._parent_of_the_host(["run", "--forever"])
    assert ended.value.code == 0
    assert calls == [([str(tmp_path / "python.exe"), "-m", "fjotur.host", "run", "--forever"], 0x08000000, "1")] * 2


@pytest.mark.skipif(os.name != "nt", reason="consoles are Windows' own")
def test_what_the_host_starts_shares_its_console():
    """Really started: a program two steps below has the console that nobody sees, and not one of its own."""
    import sys

    python, how = again.behind_no_window(str(pathlib.Path(sys.executable).with_name("pythonw.exe")))
    asks = "import ctypes; k = ctypes.windll.kernel32; print(k.GetConsoleCP() != 0, k.GetConsoleProcessList((ctypes.c_uint32 * 16)(), 16) > 1)"
    starts = f"import subprocess, sys; print(subprocess.run([sys.executable, '-c', {asks!r}], capture_output=True, text=True).stdout)"
    said = subprocess.run([python, "-c", starts], capture_output=True, text=True, timeout=60, **how).stdout.split()
    assert said == ["True", "True"]
