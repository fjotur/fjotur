"""What a device process is, for keeping what was measured of it."""

from fjotur import build


def test_the_same_code_started_the_same_way_on_the_same_machine_is_the_same_build_and_any_change_is_another():
    code = [("engines/whole/engine.py", b"one"), ("agent.py", b"two")]
    started, machine = {"engine": "whole", "threads": "6,8"}, {"system": "Darwin", "cpus": 10}
    same = build.fingerprint(code, started, machine)
    assert same == build.fingerprint(list(reversed(code)), dict(reversed(list(started.items()))), machine)  # order does not matter
    assert same != build.fingerprint([("engines/whole/engine.py", b"one!"), ("agent.py", b"two")], started, machine)
    assert same != build.fingerprint(code, {**started, "threads": "8,16"}, machine)
    assert same != build.fingerprint(code, started, {**machine, "cpus": 20})
    assert len(same) == 16


def test_the_code_counted_is_the_engines_and_what_drives_them(tmp_path):
    (tmp_path / "engines" / "whole").mkdir(parents=True)
    (tmp_path / "engines" / "whole" / "engine.py").write_bytes(b"x")
    (tmp_path / "engines" / "whole" / "kernel.c").write_bytes(b"y")
    (tmp_path / "engines" / "whole" / "notes.txt").write_bytes(b"not code")
    (tmp_path / "agent.py").write_bytes(b"z")
    (tmp_path / "front.py").write_bytes(b"the front's own")
    names = [name for name, _ in build.code_of(tmp_path)]
    assert sorted(names) == ["agent.py", "engines/whole/engine.py", "engines/whole/kernel.c"]


def test_a_model_file_put_in_place_of_another_is_another_build(tmp_path):
    import os

    numbers = tmp_path / "Qwen--Qwen2.5-1.5B-Instruct.npz"
    code, machine = [("agent.py", b"two")], {"system": "Windows"}
    assert build.files_now([numbers]) == {numbers.name: []}  # not there yet
    numbers.write_bytes(b"x" * 2048)  # the file whose table holds 2,048 positions
    before = build.fingerprint(code, {"engine": "whole", "files": build.files_now([numbers])}, machine)
    numbers.write_bytes(b"x" * 8192)  # its successor of 8,192, under the same name
    os.utime(numbers, ns=(1, 2))
    after = build.fingerprint(code, {"engine": "whole", "files": build.files_now([numbers])}, machine)
    assert before != after and build.files_now([numbers]) == {numbers.name: [8192, 2]}
