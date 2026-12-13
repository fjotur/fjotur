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
