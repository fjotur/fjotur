import pytest

pytest.importorskip("numpy")  # the engine's module needs it; the unit tests run without

from fjotur.engines.whole import forward  # noqa: E402


def test_the_systems_own_compiler_first_then_the_one_ziglang_brings(monkeypatch):
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object() if name == "ziglang" else None)
    assert forward.compiling("Darwin", {}, lambda system: True)[0] == ["cc"]
    zig, _, system, suffix = forward.compiling("Darwin", {}, lambda system: False)  # a Mac without Xcode's tools
    assert zig[-3:] == ["-m", "ziglang", "cc"] and "-fPIC" in system and suffix == ".so"
    assert forward.compiling("Linux", {"FJOTUR_CC": "ziglang"}, lambda system: True)[0][-1] == "cc"
    assert forward.compiling("Windows", {}, lambda system: True)[0][-2:] == ["ziglang", "cc"]


def test_no_compiler_at_all_is_said_with_what_to_install(monkeypatch):
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(RuntimeError, match="ziglang.*xcode-select --install"):
        forward.compiling("Darwin", {}, lambda system: False)


def test_a_compiler_that_says_its_version_and_builds_nothing_is_none_here():
    """Apple's command line tools without their SDK, as a system's upgrade can leave them (macOS 27.3): xcode-select finds
    them and ``cc --version`` answers."""
    import subprocess

    asked = []

    def without_an_sdk(command, **how):
        asked.append(command[0])
        if command[0] == "cc" and "--version" not in command:
            return subprocess.CompletedProcess(command, 1, b"", b"cc: error: unable to locate a suitable SDK for the system\ncc: error: SDK \"macosx\" cannot be located\n")
        return subprocess.CompletedProcess(command, 0, b"/Library/Developer/CommandLineTools\n", b"")

    assert not forward._system_cc("Darwin", without_an_sdk) and asked == ["/usr/bin/xcode-select", "cc"]

    def no_tools(command, **how):  # (never tried: running it would open an installer)
        assert command[0] != "cc"
        return subprocess.CompletedProcess(command, 2, b"", b"")

    def slow(command, **how):
        raise subprocess.TimeoutExpired(command, 1)

    assert not forward._system_cc("Darwin", no_tools) and not forward._system_cc("Darwin", slow)


def test_the_compiler_here_is_taken_where_it_makes_a_library(tmp_path, monkeypatch):
    import os
    import platform
    import shutil

    if platform.system() == "Windows" or shutil.which("cc") is None:
        pytest.skip("this system has no compiler of its own")
    assert forward._system_cc(platform.system())
    broken = tmp_path / "cc"
    broken.write_text("#!/bin/sh\n[ \"$1\" = --version ] && { echo 'a compiler 1.0'; exit 0; }\necho 'no SDK' >&2\nexit 1\n")
    broken.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    assert not forward._system_cc(platform.system())
