"""What a whole-number file's scan finds (``reference/integer_file_scan.py``): on files kept as they were written,
on the same files with one thing made wrong at a time, and on a small Gemma 4 with one token's row a hundred times
the rest and one a ten-thousandth."""
import math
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
    assert found["weights in runs, not read"] == []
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
    assert scan.scanned({**arrays, "1.experts.curve": curve, "0.shared.curve": curve})["curves"] == {"tables": 4, "entries": 4 * curve.size, "cut off at 16 bits": 8}
    floors = {"floor_attn": np.array([[10**9, 31623], [0, 0]]), "0.q.floor": np.array([0, 0]), "1.q.floor": np.array([5, 3])}
    found = scan.scanned({**arrays, **floors})
    assert found["small numbers"] == {"kept by": ["N.q.floor", "floor_attn"], "the stream's normalisations keep one": True, "nothing on their grid": 2, "those": ["0.q.floor", "floor_attn"]}
    assert found["tokens"][scan.SMALL]["kept by the file"] and found["tokens"][scan.SMALL]["under it"] == 0
    assert scan.scanned({**arrays, "floor_attn": np.array([[10**18, 10**9], [1, 1]])})["tokens"][scan.SMALL]["under it"] > 0
    # A file that keeps no small number, once the original's is said. Four tokens' rows set by hand, each weight
    # the same size: mean squares of 0.667, 1.35, 42 and 168 times a small number of 1.5 x 2^-20.
    small, weights, scales = 1.5 * 2.0**-20, arrays["embed.w"].copy(), arrays["embed.f"].copy()
    for token, (weight, scale) in {7: (64, 16), 9: (91, 16), 250: (127, 14), 30: (127, 13)}.items():
        weights[token], scales[token] = weight * np.sign(weights[token] + 0.5), scale
    assert scan.SMALL not in scan.scanned({**arrays, "embed.w": weights, "embed.f": scales})["tokens"]
    before = scan.scanned(arrays, small=small)["tokens"][scan.SMALL]
    assert before == {"kept by the file": False, "under it": 0, "under 10 times it": 0, "under 100 times it": 0, "the nearest": before["the nearest"]}
    found = scan.scanned({**arrays, "embed.w": weights, "embed.f": scales}, small=small, texts=[[5, 250, 9], [9, 7, 30, 12]])
    assert found["tokens"][scan.SMALL] == {"kept by the file": False, "under it": 1, "under 10 times it": 2, "under 100 times it": 3, "the nearest": [7, 9, 250, 30, *found["tokens"][scan.SMALL]["the nearest"][4:]],
                                           "of the texts' tokens": [[7, 0.667], [9, 1.35], [250, 42.0]]}
    lines = scan.said(found)
    assert any("which this file leaves out): 1; under 10 times it: 2; under 100 times: 3; the nearest: tokens [7, 9, 250, 30" in line for line in lines)
    assert any(line == "  of the texts' tokens, under 100 times it: 7 (0.667 times), 9 (1.35 times), 250 (42 times)" for line in lines)
    # The same table kept in runs (a scale to every 32 weights): its rows are read as that file's reader reads them.
    torch = pytest.importorskip("torch")
    import integer_spec

    real = torch.from_numpy(weights.astype(np.float64) * 2.0 ** -scales[:, None].astype(np.float64))
    in_runs = {key: value for key, value in arrays.items() if not key.startswith("embed.")} | {f"embed.{part}": value for part, value in integer_spec.in_runs_of_bytes(real).items()}
    assert "embed.runs" in in_runs and "embed.w" not in in_runs
    kept_so = scan.scanned(in_runs, small=small, texts=[[5, 250, 9], [9, 7, 30, 12]])["tokens"]
    assert kept_so[scan.CUT] == 0 and abs(kept_so["the largest row over the limit"] - found["tokens"]["the largest row over the limit"]) < 0.02
    assert [token for token, _ in kept_so[scan.SMALL]["of the texts' tokens"]] == [7, 9, 250] and kept_so[scan.SMALL]["the nearest"][:4] == [7, 9, 250, 30]
    assert {key: kept_so[scan.SMALL][key] for key in ("under it", "under 10 times it", "under 100 times it")} == {"under it": 1, "under 10 times it": 2, "under 100 times it": 3}
    assert scan.scanned({**arrays, "0.q.runs": np.array([3]), "1.q.runs": np.array([3])})["weights in runs, not read"] == ["N.q"]


def test_a_token_far_larger_and_tokens_at_the_small_number(tmp_path, monkeypatch, capsys):
    """A Gemma 4 with one token's row several times the others, one whose mean square is half the small number
    under the roots and one at twice it, none of them in the calibration text. The stream has room for the first
    (16 times the largest the text has), and the file keeps the small number: the scan finds no row cut off,
    the one row under the small number and the two under ten times it, and a text with all three reads through
    the first layer as the float original reads it. The same file with a grid 4 bits finer where tokens enter
    (the text's own, without the room) has the large row cut off, and the scan says which.

    The program that writes a large model's file writes this same file, the table scores are bent by in it. A
    row a hundred times the others is not written by either: it is refused, by its token."""
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    import json

    import integer_model
    import integer_spec
    import integer_spec_large
    from test_gemma4 import a_gemma4
    from test_gemma4_whole import stepped, tokens

    calibration = [tokens(40, seed) for seed in range(10, 18)]

    def made(times):
        a_gemma4(tmp_path)
        held = safetensors.load_file(tmp_path / "model.safetensors")
        table = next(name for name in held if name.endswith("embed_tokens.weight"))
        width = held[table].shape[1]
        held[table][1] *= times
        for token, of_small in ((0, 0.5), (2, 2.0)):  # (the stream's row is the table's times the root of the width; the small number 1e-6)
            held[table][token] = torch.sign(held[table][token] + 1e-30) * math.sqrt(of_small * 1e-6 / width)
        safetensors.save_file(held, tmp_path / "model.safetensors", metadata={"format": "pt"})

    def written():
        torch.manual_seed(0)
        with torch.no_grad():
            model = integer_model.Model(tmp_path)
            return model, integer_spec.whole_numbers(model, calibration, run=16, mix=0, positions=64)[0]

    made(6)
    model, arrays = written()
    assert model.config["rms_norm_eps"] == 1e-6
    found = scan.scanned(arrays, texts=[[5, 0, 2], [1, 9]])
    assert found["tokens"][scan.CUT] == 0 and 0.1 < found["tokens"]["the largest row over the limit"] <= 1
    by = found["tokens"][scan.SMALL]
    assert (by["kept by the file"], by["under it"], by["under 10 times it"], by["the nearest"][:2]) == (True, 1, 2, [0, 2])
    assert [token for token, _ in by["of the texts' tokens"]] == [0, 2] and abs(by["of the texts' tokens"][0][1] - 0.5) < 0.02 and abs(by["of the texts' tokens"][1][1] - 2) < 0.08
    assert any("which the file keeps): 1; under 10 times it: 2" in line for line in scan.said(found))
    assert found["small numbers"]["the stream's normalisations keep one"] and all(each["a scale to a column"] for name, each in found["gains"].items() if name.startswith("G_"))
    text = tokens(12, 5)[:5] + [1, 0, 2] + tokens(12, 6)[:5]
    off = stepped(model, arrays, text)
    assert max(off.values()) < 0.1, off
    without_the_room = {**arrays, "resid.f": arrays["resid.f"] + np.array([4] + [0] * (len(arrays["resid.f"]) - 1))}
    assert scan.scanned(without_the_room)["tokens"]["those tokens"] == [1]

    (tmp_path / "texts.json").write_text(json.dumps({"calibration": calibration, "short": tokens(9, 3)}), encoding="utf-8")
    argv = ["integer_spec_large.py", "--weights", str(tmp_path), "--texts", str(tmp_path / "texts.json"), "--out", str(tmp_path / "large.npz"), "--run", "16", "--mix", "0", "--positions", "64"]
    monkeypatch.setattr(sys, "argv", argv)
    integer_spec_large.main()
    assert "cut off at a limit" in capsys.readouterr().out
    large = np.load(tmp_path / "large.npz")
    assert set(large.files) == set(arrays) and all(np.array_equal(large[key], arrays[key]) for key in arrays)
    assert np.array_equal(large["cap"], integer_spec.bent_towards(30.0)) and large["resid.bits"][0] == 32
    made(100)
    with pytest.raises(ValueError, match="token 1's row is about .* times what a stream of 32 bits has room for"):
        written()
    with pytest.raises(ValueError, match="token 1's row is about .* times what a stream of 32 bits has room for"):
        integer_spec_large.main()
    # ... and one with experts, in the form that has them; told as a large model is (a layer at a time, so many
    # samples of a site kept, what the reading leaves kept in a file): the file the small program writes told the same.
    a_gemma4(tmp_path, experts=True)
    for run in ("the first", "after it"):
        monkeypatch.setattr(sys, "argv", [*argv[:6], str(tmp_path / f"{run}.npz"), *argv[7:], "--a-layer-at-a-time", "--samples-most", "300", "--samples", str(tmp_path / "kept.pt")])
        integer_spec_large.main()
        assert ("the samples read from kept.pt" in capsys.readouterr().out) == (run == "after it")
    torch.manual_seed(0)
    with torch.no_grad():
        model = integer_model.Model(tmp_path)
        model.samples_most = 300
        want = integer_spec.whole_numbers(model, calibration, run=16, mix=0, positions=64, a_layer_at_a_time=True)[0]
    assert want["feed"].tolist() == [1] and want["moe"].tolist() == [8, 3, 0, 0] and "5.e7.down.w" in want and "0.experts.curve" in want
    for run in ("the first", "after it"):
        large = np.load(tmp_path / f"{run}.npz")
        assert set(large.files) == set(want) and all(np.array_equal(large[key], want[key]) for key in want), run
