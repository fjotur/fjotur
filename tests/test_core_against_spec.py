"""A model's file read on the processor's core is set against what the spec gave for it when it was written
(``integer_core_against_spec``): the same scores, held whole or a part at a time; and a file the core computes
otherwise is told apart."""

import json
import sys

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "reference"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import integer_core_against_spec as against  # noqa: E402, I001
import integer_spec_large  # noqa: E402
from test_gemma4 import a_gemma4  # noqa: E402
from test_gemma4_whole import asking_softly, tokens as of_a_gemma  # noqa: E402
from test_integer_forward import random_weights, tokens  # noqa: E402

MODELS = {"the first family": (random_weights, tokens, ["--run", "16", "--mix", "0"]),
          "a Gemma 4, written as a large one": (lambda directory: a_gemma4(directory, change=asking_softly()), of_a_gemma, ["--run", "1024", "--mix", "16", "--positions", "64"])}


@pytest.mark.parametrize("name", list(MODELS))
def test_the_cores_scores_for_a_file_are_the_specs(name, tmp_path, monkeypatch, capsys):
    build, tokens_of, how = MODELS[name]
    build(tmp_path)
    texts, model = tmp_path / "texts.json", tmp_path / "model.npz"
    texts.write_text(json.dumps({"calibration": [tokens_of(40, seed) for seed in range(10, 16)], "short": tokens_of(9, 3)}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["integer_spec_large.py", "--weights", str(tmp_path), "--texts", str(texts), "--out", str(model), *how])
    integer_spec_large.main()
    capsys.readouterr()
    with np.load(model) as arrays:
        layers, bends, vocab = int(arrays["shape"][0]), "cap" in arrays.files, len(arrays["embed.w"])
    shared = ["integer_core_against_spec.py", "--model", str(model), "--texts", str(texts), "--threads", "1,1"]
    for parts in (1, 2, layers):
        monkeypatch.setattr(sys, "argv", [*shared, "--parts", str(parts)])
        against.main()
        said = capsys.readouterr().out
        assert f"all {vocab} scores are the same" in said and "whole numbers" in said and said.count("its layers from") == parts
    assert bends == name.startswith("a Gemma")  # (one of the two bends its scores before it gives them out: the spec's are bent as the file says before they are set beside the core's)
    # The scores are not ones that would agree whatever was computed: other tokens give other scores.
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"short": tokens_of(9, 4)}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [*shared[:3], "--texts", str(other), "--threads", "1,1"])
    with pytest.raises(SystemExit) as ended:
        against.main()
    assert ended.value.code == 1 and "scores differ, by" in capsys.readouterr().out
    # ... and a file whose numbers are not the ones the spec read is told apart
    with np.load(model) as arrays:
        changed = dict(arrays)
    weights = next(key for key in sorted(changed) if key.endswith(".w") and key[0].isdigit())
    changed[weights] = np.where(changed[weights] > 0, changed[weights] - 1, changed[weights]).astype(changed[weights].dtype)
    np.savez(tmp_path / "changed.npz", **changed)
    (tmp_path / "changed.npz.short_scores.npy").write_bytes((tmp_path / "model.npz.short_scores.npy").read_bytes())
    monkeypatch.setattr(sys, "argv", [shared[0], "--model", str(tmp_path / "changed.npz"), *shared[3:], "--parts", "2"])
    with pytest.raises(SystemExit) as ended:
        against.main()
    assert ended.value.code == 1 and "scores differ, by" in capsys.readouterr().out
    (tmp_path / "changed.npz.short_scores.npy").unlink()
    with pytest.raises(SystemExit, match="is not beside the model"):
        against.main()
