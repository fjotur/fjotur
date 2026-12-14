"""A whole-number file written before a change still gives the whole numbers it gave: devices hold such files, and
say of a model only which file it is and by which arithmetic it is computed (``holds.of``, ``shifts.ARITHMETIC``).
The files are kept in ``whole_files`` as they were written (``made_by.py`` there), with a hash of every step's
whole numbers; a change to the specification or to an engine that moves one of them has changed what a file
already out means, and takes a new arithmetic number or a form of its own that the file says it has.

Skipped only where torch or numpy is missing.
"""

import json
import pathlib

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

from whole_files import made_by  # noqa: E402

KEPT = pathlib.Path(__file__).parent / "whole_files"
EXPECTED = json.loads((KEPT / "expected.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", list(EXPECTED))
def test_the_specification_reads_from_a_file_what_it_read_when_the_file_was_written(name):
    expected = EXPECTED[name]
    with torch.no_grad():
        found = made_by.read(dict(np.load(KEPT / f"{name}.npz")), expected["text"])
    assert found == {key: expected[key] for key in found}


@pytest.mark.parametrize("name", list(EXPECTED))
def test_the_processor_gives_a_files_scores_as_they_were_when_it_was_written(name):
    from fjotur.contract import ChunkRef
    from fjotur.engines.whole.engine import WholeEngine
    from fjotur.engines.whole.forward import Processor

    expected = EXPECTED[name]
    engine = WholeEngine(lambda weights: KEPT / f"{weights}.npz", Processor((1, 2), laid=None), room=128)
    try:
        engine.load(ChunkRef(name))
        out = engine.run(ChunkRef(name), "a", tokens=expected["text"], last=len(expected["text"]), with_scores=True)
        scores = np.frombuffer(out.scores.data, dtype=np.float32).reshape(out.scores.shape).astype(np.float64) * 4096.0  # (an engine gives scores over 4096)
        assert made_by.of_scores(scores) == expected["scores"]
    finally:
        engine.close()
