"""What a whole-number file's scan finds (``reference/integer_file_scan.py``): on files kept as they were written,
on the same files with one thing made wrong at a time, and on a small Gemma 4 with one token's row a hundred times
the rest and one a ten-thousandth."""
import pathlib
import sys

import pytest

np = pytest.importorskip("numpy")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reference"))
import integer_file_scan as scan  # noqa: E402

KEPT = pathlib.Path(__file__).parent / "whole_files"


def test_a_file_as_it_was_written():
    found = scan.scanned(np.load(KEPT / "dense_mixed.npz"))
    assert found["tokens"] == {"rows": 301, "the stream's bits": 24, "cut off at the stream's limit": 0, "those tokens": [], "the largest row over the limit": found["tokens"]["the largest row over the limit"]}
    assert 0.5 < found["tokens"]["the largest row over the limit"] <= 1
    assert found["small numbers"] == {"kept by": [], "the stream's normalisations keep one": False, "nothing on their grid": 0, "those": []}
    assert set(found["gains"]) == {"G_attn", "G_mlp", "G_last"} and not any(each["a scale to a column"] or each["in fewer than 6 bits"] for each in found["gains"].values())
    assert {"embed", "head", "N.q", "N.k", "N.v", "N.o", "N.gate", "N.up", "N.down"} <= set(found["weights"])
    assert all(each["share at most 1"] < 0.1 and not each["rows mostly at most 1"] for each in found["weights"].values())
    assert found["curves"]["tables"] == 2 and found["curves"]["cut off at 16 bits"] == 0
    lines = scan.said(found)
    assert lines[0] == "tokens: 301 rows entering a stream of 24 bits" and any("divided by its own length alone" in line for line in lines)
    several = scan.scanned(np.load(KEPT / "several_streams.npz"))  # (another family's: numbered names are taken together, and its small numbers are found)
    assert "hcN.down" in several["weights"] and "hcN.floor" not in several["small numbers"]["kept by"] and "hc.floor" in several["small numbers"]["kept by"]


def test_what_is_wrong_in_a_file_is_found():
    arrays = dict(np.load(KEPT / "dense_mixed.npz"))
    finer = {**arrays, "resid.f": arrays["resid.f"] + np.array([1] + [0] * (len(arrays["resid.f"]) - 1))}  # a grid where tokens enter that only the smaller rows fit
    tokens = scan.scanned(finer)["tokens"]
    assert 0 < tokens["cut off at the stream's limit"] < 301 and tokens["the largest row over the limit"] > 1.5 and len(tokens["those tokens"]) == min(20, tokens["cut off at the stream's limit"])
    assert any("cut off at the stream's limit: " + str(tokens["cut off at the stream's limit"]) in line for line in scan.said(scan.scanned(finer)))
    gains = arrays["G_attn"].copy()
    gains[0, :5], gains[1, 7] = [3, -31, 32, 0, 1], 0
    found = scan.scanned({**arrays, "G_attn": gains})["gains"]["G_attn"]
    assert (found["in fewer than 6 bits"], found["nothing"]) == (3, 2) and found["share in fewer than 6 bits"] == round(3 / 256, 5)
    weights = arrays["0.q.w"].copy()
    weights[4, 1:] = 0
    weights[9, : weights.shape[1] // 2 + 1] = 1
    assert scan.scanned({**arrays, "0.q.w": weights})["weights"]["N.q"]["rows mostly at most 1"] == 2
    curve = arrays["1.curve"].copy()
    curve[-3:], curve[0] = scan.TOP, -scan.TOP
    assert scan.scanned({**arrays, "1.curve": curve})["curves"]["cut off at 16 bits"] == 4
    floors = {"floor_attn": np.array([[10**9, 31623], [0, 0]]), "0.q.floor": np.array([0, 0]), "1.q.floor": np.array([5, 3])}
    found = scan.scanned({**arrays, **floors})
    assert found["small numbers"] == {"kept by": ["N.q.floor", "floor_attn"], "the stream's normalisations keep one": True, "nothing on their grid": 2, "those": ["0.q.floor", "floor_attn"]}
    assert found["tokens"]["under the first small number"] == 0 and found["tokens"]["the smallest row's squares over it"] > 1
    assert scan.scanned({**arrays, "floor_attn": np.array([[10**18, 10**9], [1, 1]])})["tokens"]["under the first small number"] > 0
    tiny = arrays["embed.f"].copy()  # two tokens' rows a million times smaller, in a file that keeps no small number: found once the original's is said
    tiny[[7, 250]] += 20
    assert "those tokens " not in scan.scanned({**arrays, "embed.f": tiny})["tokens"]
    found = scan.scanned({**arrays, "embed.f": tiny}, small=1e-6)
    assert found["tokens"]["those tokens "] == [7, 250] and any("which this file leaves out: 2 (tokens [7, 250])" in line for line in scan.said(found))
    assert scan.scanned(arrays, small=1e-6)["tokens"]["those tokens "] == []
    in_runs = {key: value for key, value in finer.items() if key != "embed.w"}  # a table kept in runs: by its rows' scales alone
    assert scan.scanned(in_runs)["tokens"]["cut off at the stream's limit, at most"] >= tokens["cut off at the stream's limit"]


def test_a_token_far_larger_and_one_far_smaller_than_the_calibration_texts(tmp_path):
    """A Gemma 4 with one token's row several times the others and one a ten-thousandth, neither in the
    calibration text. The stream has room for the first (16 times the largest the text has), and the file has the
    small number under the first root for the second: the scan finds no row cut off and the one row under the
    small number, and a text with both reads through the first layer as the float original reads it. The same
    file with a grid 4 bits finer where tokens enter (the text's own, without the room) has the large row cut
    off, and the scan says which. A row a hundred times the others is not written: it is refused, by its token."""
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    import integer_model
    import integer_spec
    from test_gemma4 import a_gemma4
    from test_gemma4_whole import stepped, tokens

    def written(times):
        a_gemma4(tmp_path)
        held = safetensors.load_file(tmp_path / "model.safetensors")
        table = next(name for name in held if name.endswith("embed_tokens.weight"))
        held[table][1] *= times
        held[table][2] *= 1e-4
        safetensors.save_file(held, tmp_path / "model.safetensors", metadata={"format": "pt"})
        torch.manual_seed(0)
        with torch.no_grad():
            model = integer_model.Model(tmp_path)
            return model, integer_spec.whole_numbers(model, [tokens(40, seed) for seed in range(10, 18)], run=16, mix=0, positions=64)[0]

    model, arrays = written(6)
    found = scan.scanned(arrays)
    assert found["tokens"]["cut off at the stream's limit"] == 0 and 0.1 < found["tokens"]["the largest row over the limit"] <= 1
    assert found["tokens"]["under the first small number"] == 1 and found["tokens"]["those tokens "] == [2]
    assert found["small numbers"]["the stream's normalisations keep one"] and all(each["a scale to a column"] for name, each in found["gains"].items() if name.startswith("G_"))
    text = tokens(12, 5)[:5] + [1, 2] + tokens(12, 6)[:5]
    off = stepped(model, arrays, text)
    assert max(off.values()) < 0.1, off
    without_the_room = {**arrays, "resid.f": arrays["resid.f"] + np.array([4] + [0] * (len(arrays["resid.f"]) - 1))}
    assert scan.scanned(without_the_room)["tokens"]["those tokens"] == [1]
    with pytest.raises(ValueError, match="token 1's row is about .* times what a stream of 32 bits has room for"):
        written(100)
