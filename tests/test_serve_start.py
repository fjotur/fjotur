"""A device program starts as it is told, with or without its machine's credential."""

import os
import pathlib
import subprocess
import sys

import pytest


def test_a_unit_without_a_credential_starts_and_ends_with_its_input(tmp_path):
    pytest.importorskip("numpy")  # the whole-number engine
    done = subprocess.run(
        [sys.executable, "-m", "fjotur.serve", "--name", "x", "--engine", "whole", "--whole-models", str(tmp_path),
         "--weights", "m", "--join", "127.0.0.1:1"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
        env={**os.environ, "FJOTUR_SECRET": "a secret only this test knows", "PYTHONPATH": str(pathlib.Path(__file__).parents[1] / "src")})
    assert done.returncode == 0, done.stderr
    assert "JOINING 127.0.0.1:1" in done.stdout and "STOPPING: standard input has ended" in done.stdout


def test_a_whole_number_unit_gives_each_job_the_room_its_front_plans_for(tmp_path):
    pytest.importorskip("numpy")
    import argparse

    from fjotur.serve import _whole

    given = dict(dtype=None, whole_models=str(tmp_path), threads="1,1", one_token_a_pass=False, device=None, card_weights=None,
                 card_separate_steps=False, node=None)
    assert _whole(argparse.Namespace(**given, context=8192))._room == 8192  # not the engine's own 2048: a long prompt would not fit


@pytest.mark.parametrize("name", ["", ".", "..", "/somewhere/m", "D:\\m", "D:m", "\\\\192.0.2.7\\share\\m", "..\\m", "m\0"])
def test_the_file_of_a_model_is_looked_for_in_its_folder_only(tmp_path, name):
    from fjotur.serve import whole_file

    with pytest.raises(ValueError, match="is no name of a model"):
        whole_file(tmp_path, name)
    for known in ("Qwen/Qwen2.5-0.5B-Instruct", "m", "a/../b"):
        assert whole_file(tmp_path, known).parent == tmp_path  # (each "/" of a name is no folder's)


def test_a_unit_on_a_card_holds_its_pieces_by_the_compiled_library_where_that_can_be_had(tmp_path, monkeypatch):
    """A card's core holds a piece against the same limits as the processor's, and as fast: where the compiled
    library can be had it is given that to do it by. Where it cannot (no compiler here, or the folder it is kept
    in is not this user's alone) the unit starts all the same, and the core does it as the reference does."""
    pytest.importorskip("numpy")
    pytest.importorskip("torch")
    import argparse

    from fjotur import serve
    from fjotur.engines.whole import built, card, forward

    a_library = object()
    monkeypatch.setattr(forward, "build", lambda: a_library)
    said = []
    checks = serve._checks_by_the_library(said.append)
    assert isinstance(checks, forward.Checked) and checks.lib is a_library and not said
    given = dict(dtype=None, whole_models=str(tmp_path), threads="1,1", one_token_a_pass=False, device="cpu", card_weights=None,
                 card_separate_steps=False, node=None, context=2048)
    on_a_card = serve._whole(argparse.Namespace(**given))._core
    assert isinstance(on_a_card, card.Card) and isinstance(on_a_card.checks, forward.Checked) and on_a_card.checks.lib is a_library
    for cannot in (RuntimeError("no compiler"), OSError("not there"), subprocess.CalledProcessError(1, "cc"), built.Refused("not this user's alone")):
        def could_not(cannot=cannot):
            raise cannot

        monkeypatch.setattr(forward, "build", could_not)
        said = []
        assert serve._checks_by_the_library(said.append) is None
        assert len(said) == 1 and said[0].startswith("CHECKS ") and "slower" in said[0] and str(cannot) in said[0]  # not in silence
        assert isinstance(serve._whole(argparse.Namespace(**given))._core.checks, card.HeldAsTheReference)


def test_once_joined_what_failed_before_is_over_and_failing_again_is_said_again():
    from fjotur.serve import Joining

    joining, refused = Joining("driver.example:47311"), "ConnectionRefusedError: refused"
    assert joining.look(False, {}) == [] and joining.look(False, {refused: 1}) == [f"CANNOT JOIN: {refused}"]
    assert joining.look(False, {refused: 4}) == []
    assert joining.look(True, {refused: 5}) == ["JOINED driver.example:47311"]  # (the last line: the host keeps it)
    assert joining.look(True, {refused: 5}) == []
    assert joining.look(False, {refused: 6}) == [f"CANNOT JOIN: {refused}"] and joining.look(False, {refused: 9}) == []
    assert joining.look(True, {refused: 9, "TimeoutError: ": 1}) == ["JOINED driver.example:47311"]
    assert joining.look(True, {refused: 9, "TimeoutError: ": 1}) == []


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has a temporary folder for each account")
@pytest.mark.parametrize("device, shared, moved", [("cuda", True, True), ("cuda", False, False), (None, True, False)])
def test_a_unit_on_a_card_started_by_hand_has_a_temporary_folder_of_its_own_before_its_engine_is_made(tmp_path, device, shared, moved):
    """A unit on a card that no host started makes a temporary folder of its own before its engine is made."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    os.chmod(folder, 0o1777 if shared else 0o700)
    program = ("import os, sys, stat, tempfile; from fjotur import serve\n"
               "def engine(args):\n"
               "    here = os.environ['TMPDIR']; print(here, tempfile.gettempdir(), oct(stat.S_IMODE(os.stat(here).st_mode)), 'torch' in sys.modules, oct(0o777 & ~os.umask(0))); raise SystemExit(0)\n"
               "serve.ENGINES['whole'] = engine; serve.main(sys.argv[1:])")
    done = subprocess.run([sys.executable, "-c", program, "--name", "x", "--engine", "whole", "--weights", "m", *(["--device", device] if device else [])], umask=0o002,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
                          env={**os.environ, "TMPDIR": str(folder), "FJOTUR_SECRET": "a secret only this test knows",
                               "PYTHONPATH": str(pathlib.Path(__file__).parents[1] / "src")})
    assert done.returncode == 0, done.stderr
    used, pythons, mode, torch_loaded, made = done.stdout.split()
    assert made == ("0o700" if device else "0o775")  # what is made with no rights named: as under a host
    assert used == pythons and torch_loaded == "False" and (used != str(folder)) == moved
    if moved:
        assert pathlib.Path(used).parent == folder and mode == "0o700" and not list(folder.iterdir())  # (gone when it ends)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has a temporary folder for each account")
def test_a_unit_on_a_card_does_not_start_where_its_temporary_folder_could_be_changed_by_others(tmp_path):
    folder = tmp_path / "temporary"
    folder.mkdir()
    os.chmod(folder, 0o777)
    done = subprocess.run([sys.executable, "-m", "fjotur.serve", "--name", "x", "--engine", "whole", "--weights", "m", "--device", "cuda"],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
                          env={**os.environ, "TMPDIR": str(folder), "FJOTUR_SECRET": "a secret only this test knows",
                               "PYTHONPATH": str(pathlib.Path(__file__).parents[1] / "src")})
    assert done.returncode == 1 and not done.stdout and not list(folder.iterdir())
    assert "this unit does not start" in done.stderr and f"TMPDIR is {folder}" in done.stderr and "Traceback" not in done.stderr
