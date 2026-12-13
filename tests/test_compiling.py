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
