import socket
import subprocess
import sys

import pytest

from fjotur import names
from fjotur.host import macos_app


def fake(said, code=0):
    asked = []

    def run(words, **_):
        asked.append(words)
        return subprocess.CompletedProcess(words, code, said, "no such name" if code else "")

    return run, asked


def test_a_local_name_is_looked_up_by_the_app_and_others_as_before():
    run, asked = fake("192.168.1.50\nfe80::1\n")
    look = names.through_app("/A/Fjotur", run=run)
    found = look("mini.local", 47311, socket.AF_INET, socket.SOCK_STREAM)
    assert asked == [["/A/Fjotur", "--resolve", "mini.local"]]
    assert [f[4] for f in found] == [("192.168.1.50", 47311)]
    assert look("127.0.0.1", 80, socket.AF_INET, socket.SOCK_STREAM)[0][4] == ("127.0.0.1", 80) and len(asked) == 1


def test_a_name_the_app_cannot_find_is_not_found():
    run, _ = fake("", code=1)
    with pytest.raises(socket.gaierror, match="not found on this network"):
        names.through_app("/A/Fjotur", run=run)("MINI.local.", 22)


def test_only_a_process_the_app_started_on_macos_looks_names_up_there(monkeypatch):
    real = socket.getaddrinfo
    names.install({}, "darwin")
    names.install({"FJOTUR_APP": "/A/Fjotur"}, "win32")
    assert socket.getaddrinfo is real
    monkeypatch.setattr(socket, "getaddrinfo", real)
    names.install({"FJOTUR_APP": "/A/Fjotur"}, "darwin")
    assert socket.getaddrinfo is not real and socket.getaddrinfo.__module__ == "fjotur.names"


@pytest.mark.skipif(sys.platform != "darwin", reason="runs the macOS program")
def test_the_apps_program_looks_a_name_up_and_marks_what_it_starts():
    done = subprocess.run([str(macos_app.PROGRAM), "--resolve", "localhost"], capture_output=True, text=True)
    assert done.returncode == 0 and "127.0.0.1" in done.stdout.split()
    env = subprocess.run([str(macos_app.PROGRAM), "/usr/bin/env"], capture_output=True, text=True).stdout
    assert f"FJOTUR_APP={macos_app.PROGRAM}" in env.splitlines()


def test_the_home_networks_own_addresses_are_tried_first_and_a_global_ipv6_one_only_without_them():
    assert names.usable(["2606:4700::5", "fe80::1", "192.168.1.50", "fd00::7"]) == ["192.168.1.50", "fd00::7"]
    assert names.usable(["2606:4700::5"]) == ["2606:4700::5"]
    run, _ = fake("2606:4700::20f1\n192.168.1.50\n")
    found = names.through_app("/A/Fjotur", run=run)("mini.local", 22, 0, socket.SOCK_STREAM)
    assert [f[4][0] for f in found] == ["192.168.1.50"]
