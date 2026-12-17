"""A model's file written an array at a time as the arrays are made (``written_as_they_come``), for a model too
large to hold whole: it is the file of the same arrays written at the end, and a model written into it is the
model written the other way, to the number and to what a device says it holds."""

import json
import sys
import zipfile

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "reference"))
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import integer_model  # noqa: E402, I001
import integer_spec  # noqa: E402
import integer_spec_large  # noqa: E402
import written_as_they_come  # noqa: E402
from test_gemma4 import a_gemma4  # noqa: E402
from test_gemma4_whole import asking_softly, tokens as of_a_gemma  # noqa: E402
from gguf_files import a_gguf_of_two_kinds  # noqa: E402
from test_integer_forward import a_model_with_layers_of_two_kinds, packed_in_two_bits, random_mixture, random_weights, tokens  # noqa: E402

from fjotur.engines.whole import holds, stored  # noqa: E402

MODELS = {
    "the first family": (random_weights, tokens, dict(run=16, mix=0)),
    "the first family, mixed": (random_weights, tokens, dict(run=1024, mix=32)),
    "a mixture of experts": (random_mixture, tokens, dict(run=16, mix=32)),
    "layers of two kinds": (a_model_with_layers_of_two_kinds, tokens, dict(run=16, mix=0)),
    "a Gemma 4": (lambda directory: a_gemma4(directory, change=asking_softly()), of_a_gemma, dict(run=1024, mix=16, positions=384)),
}


def test_arrays_go_into_the_file_as_they_come_and_are_read_from_there(tmp_path):
    made = np.random.default_rng(3)
    arrays = {"large": made.integers(-128, 128, (300, 40), dtype=np.int8), "small.f": np.array([3, 4, 5]), "wide": made.integers(-9, 9, (64, 16, 2), dtype=np.int16),
              "one": np.array([7]), "none": np.zeros((0, 4), dtype=np.int32), "numbers": made.standard_normal(700)}
    coming = written_as_they_come.AsTheyCome(tmp_path / "model.npz", large=1024)
    assert not (tmp_path / "model.npz").exists()
    for name, value in arrays.items():
        coming[name] = value
    assert set(coming.lying) == {"large", "wide", "numbers"} and len(coming) == 6 and set(coming) == set(arrays) and "wide" in coming
    assert all(np.array_equal(coming[name], value) and coming[name].dtype == value.dtype for name, value in arrays.items())
    assert isinstance(coming["large"], np.memmap) and not coming["large"].flags.writeable
    coming["small.f"][1] -= 2  # what is small is read back and changed while a model is written; then given again
    coming["one"] = np.array([8, 9])
    del coming["none"]
    for refused in (lambda: coming.__setitem__("large", arrays["large"]), lambda: coming.__delitem__("wide"), lambda: coming["large"].__setitem__(0, 1)):
        with pytest.raises(ValueError):
            refused()
    coming.close()
    coming.close()
    with pytest.raises(ValueError, match="is written"):
        coming["more"] = np.array([1])
    want = {**arrays, "small.f": np.array([3, 2, 5]), "one": np.array([8, 9])}
    del want["none"]
    assert [path.name for path in tmp_path.iterdir()] == ["model.npz"]
    with np.load(tmp_path / "model.npz") as read:
        assert set(read.files) == set(want) and all(np.array_equal(read[name], value) and read[name].dtype == value.dtype for name, value in want.items())
    assert all(np.array_equal(coming[name], value) for name, value in want.items())  # (and still read from where they lie, under the file's own name)
    with zipfile.ZipFile(tmp_path / "model.npz") as file:
        assert all(member.compress_type == zipfile.ZIP_STORED for member in file.infolist())
    np.savez(tmp_path / "at_the_end.npz", **want)
    assert holds.of(np.load(tmp_path / "model.npz")) == holds.of(np.load(tmp_path / "at_the_end.npz")) == holds.of(want)
    # A file that is written is read the same way, whoever wrote it: the large arrays from where they lie.
    for file in ("model.npz", "at_the_end.npz"):
        lie = written_as_they_come.AsTheyLie(tmp_path / file, large=1024)
        assert set(lie) == set(want) and len(lie) == len(want) and all(np.array_equal(lie[name], value) and lie[name].dtype == value.dtype and lie[name].shape == value.shape for name, value in want.items())
        assert {name for name in lie if isinstance(lie[name], np.memmap)} == {"large", "wide", "numbers"} and not lie["large"].flags.writeable
        assert lie["one"] is lie["one"] and integer_spec.digest_of(lie) == integer_spec.digest_of(want)
    np.savez_compressed(tmp_path / "pressed.npz", **want)
    with pytest.raises(ValueError, match="not stored as it is"):
        written_as_they_come.AsTheyLie(tmp_path / "pressed.npz")
    (tmp_path / "pressed.npz").unlink()
    # a run that ends before the file is whole leaves nothing that looks like a model
    other = written_as_they_come.AsTheyCome(tmp_path / "other.npz", large=1024)
    other["large"] = arrays["large"]
    other.abandon()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["at_the_end.npz", "model.npz"]


@pytest.mark.parametrize("name", list(MODELS))
def test_a_matrix_written_some_rows_at_a_time_is_the_same_matrix(name, tmp_path, monkeypatch):
    """A token table of a large model is several times the memory as the numbers it is made of, so a matrix is
    written some rows at a time: here every matrix of every family is, two or three rows at a time."""
    build, tokens_of, said = MODELS[name]
    build(tmp_path)
    texts = [tokens_of(40, seed) for seed in range(10, 16)]

    def written():
        torch.manual_seed(0)
        with torch.no_grad():
            return integer_spec.whole_numbers(integer_model.Model(tmp_path), texts, **said)[0]

    seen = []
    of_rows = integer_spec.rows_of
    monkeypatch.setattr(integer_spec, "rows_of", lambda value: seen.append(tuple(value.shape)) or of_rows(value))
    whole, at_once = written(), len(seen)
    widest = max(value.shape[-1] for key, value in whole.items() if key.endswith(".w") and value.ndim == 2)
    monkeypatch.setattr(integer_spec, "PIECE", 8 * widest * 2)  # (two rows of the widest matrix at a time, more of a narrower one)
    del seen[:]
    in_pieces = written()
    assert len(seen) > 2 * at_once  # (a matrix of the model's own went in pieces; one made here of plain numbers, as a layer that keeps a matrix has, is written whole)
    assert set(in_pieces) == set(whole)
    for key, value in whole.items():
        assert in_pieces[key].dtype == value.dtype and np.array_equal(in_pieces[key], value), key


@pytest.mark.parametrize("name", list(MODELS))
def test_a_model_written_as_its_arrays_come_is_the_model_written_at_the_end(name, tmp_path):
    """Every family's model, written both ways from the same original: the same arrays by name, to the number;
    the same short name of its numbers; what a device says it holds the same, read through the file as a large
    one is. Nearly every array is written as it comes here (anything of a kilobyte or more), so one that the
    writing changed after giving it would be refused."""
    build, tokens_of, said = MODELS[name]
    build(tmp_path)
    texts = [tokens_of(40, seed) for seed in range(10, 16)]

    def written(out):
        torch.manual_seed(0)
        with torch.no_grad():
            return integer_spec.whole_numbers(integer_model.Model(tmp_path), texts, out=out, **said)

    at_the_end, reach, fine = written(None)
    coming = written_as_they_come.AsTheyCome(tmp_path / "model.npz", large=1024)
    arrays, reach_too, fine_too = written(coming)
    assert arrays is coming and (reach, fine) == (reach_too, fine_too)
    assert len(coming.lying) > len(coming.small) // 4 and any(key.endswith(".w") for key in coming.lying)
    coming.close()
    np.savez(tmp_path / "at_the_end.npz", **at_the_end)
    with np.load(tmp_path / "model.npz") as mine, np.load(tmp_path / "at_the_end.npz") as theirs:
        assert set(mine.files) == set(theirs.files) == set(at_the_end)
        for key in theirs.files:
            assert mine[key].dtype == theirs[key].dtype and np.array_equal(mine[key], theirs[key]), key
        assert integer_spec.digest_of(dict(mine)) == integer_spec.digest_of(at_the_end) == integer_spec.digest_of(coming)
        said_of = [holds.of(read, stored.where_they_lie(tmp_path / file).read_through()) for read, file in ((mine, "model.npz"), (theirs, "at_the_end.npz"))]
        assert said_of[0] == said_of[1] == holds.of(at_the_end)
    with torch.no_grad():  # and the spec reads the model from the arrays as they lie
        text = tokens_of(30, 5)
        assert torch.equal(integer_spec.Reference(coming).forward(text), integer_spec.Reference(at_the_end).forward(text))


@pytest.mark.parametrize("name", MODELS)
def test_a_model_written_with_its_last_reading_sampled_everywhere_differs_in_that_readings_grids_alone(name, tmp_path):
    """Every kind of model, written with the last reading of its stream sampled at every position of the texts
    and without: no array of the file is another, but the grids of that reading."""
    make, text, how = MODELS[name]
    make(tmp_path)
    texts, files = [text(24, seed) for seed in range(6)], []
    for everywhere in (False, True):
        torch.manual_seed(0)
        with torch.no_grad():
            files.append(integer_spec.whole_numbers(integer_model.Model(tmp_path), texts, ends_everywhere=everywhere, **how)[0])
    assert set(files[0]) == set(files[1])
    assert {key for key in files[0] if not np.array_equal(files[0][key], files[1][key])} <= {"g_last.f", "x_last.f"}


def test_a_large_model_written_with_its_last_reading_sampled_everywhere_is_another_file_and_takes_no_samples_read_otherwise(tmp_path, monkeypatch, capsys):
    """``--last-reading-everywhere``: the file differs from the one written without it in the grid of the last
    reading alone. The samples a run keeps say how the texts were read for them, and a run asked for the other
    reading refuses them, in words, before it writes anything (it would write the other file under this name)."""
    a_gemma4(tmp_path, change=asking_softly())
    (tmp_path / "texts.json").write_text(json.dumps({"calibration": [of_a_gemma(40, seed) for seed in range(10, 16)], "short": of_a_gemma(9, 3)}), encoding="utf-8")
    shared = ["integer_spec_large.py", "--weights", str(tmp_path), "--texts", str(tmp_path / "texts.json"), "--run", "1024", "--mix", "16", "--positions", "64", "--step", "write"]

    def ran(*more):
        monkeypatch.setattr(sys, "argv", [*shared, *more])
        integer_spec_large.main()
        return capsys.readouterr().out

    ran("--out", str(tmp_path / "ends.npz"), "--samples", str(tmp_path / "ends.pt"))
    ran("--out", str(tmp_path / "everywhere.npz"), "--samples", str(tmp_path / "everywhere.pt"), "--last-reading-everywhere")
    with np.load(tmp_path / "ends.npz") as one, np.load(tmp_path / "everywhere.npz") as other:
        assert set(one.files) == set(other.files) and {key for key in one.files if not np.array_equal(one[key], other[key])} == {"g_last.f"}
        assert int(other["g_last.f"][0]) < int(one["g_last.f"][0])
        again = {key: one[key] for key in ("g_last.f", "G_last")}
    for kept, asked, said in (("ends.pt", ["--last-reading-everywhere"], "at each text's last position only"), ("everywhere.pt", [], "at every position")):
        with pytest.raises(SystemExit, match=f"{kept} holds samples read with the last reading sampled {said}"):
            ran("--out", str(tmp_path / "refused.npz"), "--samples", str(tmp_path / kept), *asked)
        assert not (tmp_path / "refused.npz").exists()
    assert "the samples read from ends.pt" in ran("--out", str(tmp_path / "ends_again.npz"), "--samples", str(tmp_path / "ends.pt"))  # (asked as they were read: taken)
    with np.load(tmp_path / "ends_again.npz") as written:
        assert all(np.array_equal(written[key], again[key]) for key in again)


def test_a_large_model_is_written_in_one_run_and_its_short_text_read_in_another(tmp_path, monkeypatch, capsys):
    """A machine with no room for the original beside what reads the arrays back: the original lets go of its
    samples and of the weights it holds once the arrays are made of it; and the file can be written in one run
    and the short text read with it in another, which says and keeps what one run for both does."""
    a_gemma4(tmp_path, change=asking_softly())
    (tmp_path / "texts.json").write_text(json.dumps({"calibration": [of_a_gemma(40, seed) for seed in range(10, 16)], "short": of_a_gemma(9, 3)}), encoding="utf-8")
    shared = ["integer_spec_large.py", "--weights", str(tmp_path), "--texts", str(tmp_path / "texts.json"), "--run", "1024", "--mix", "16", "--positions", "64"]
    models, held = [], []
    opened, read = integer_spec_large.original, integer_spec.Reference.__init__
    monkeypatch.setattr(integer_spec_large, "original", lambda *given: models.append(opened(*given)) or models[-1])
    monkeypatch.setattr(integer_spec.Reference, "__init__", lambda self, arrays: held.append((len(models[-1].samples), len(models[-1].raw.held))) or read(self, arrays))

    def ran(*more):
        del held[:]
        monkeypatch.setattr(sys, "argv", [*shared, *more])
        integer_spec_large.main()
        return [line for line in capsys.readouterr().out.splitlines() if not line.startswith(("made in", "the texts read"))]

    both = ran("--out", str(tmp_path / "both.npz"))
    assert held and set(held[:-1]) == {(0, 0)}  # (every reading back of the arrays, and the short text's, found the original holding nothing)
    only = ran("--out", str(tmp_path / "apart.npz"), "--step", "write")
    assert only == both[:1] and "digest" in only[0] and not (tmp_path / "apart.npz.short_scores.npy").exists()
    assert ran("--out", str(tmp_path / "apart.npz"), "--step", "short") == both and len(held) == 1
    assert np.array_equal(np.load(tmp_path / "apart.npz.short_scores.npy"), np.load(tmp_path / "both.npz.short_scores.npy"))
    with np.load(tmp_path / "both.npz") as one, np.load(tmp_path / "apart.npz") as other:
        assert set(one.files) == set(other.files) and all(np.array_equal(one[key], other[key]) for key in one.files)


def test_a_large_model_written_with_smaller_arrays_going_into_the_file_as_they_come_holds_the_same_arrays(tmp_path, monkeypatch, capsys):
    """``--written-from-kib``: a model of many experts has matrices that are each under the size from which an
    array is written when it is made, and together the size of the model. Asked to write from a smaller size, the
    run keeps fewer bytes in memory until the end, and says the same digest of the same arrays; the short text
    read with the file in a run of its own, asked the same, says what one run for both says."""
    a_gemma4(tmp_path, change=asking_softly())
    (tmp_path / "texts.json").write_text(json.dumps({"calibration": [of_a_gemma(40, seed) for seed in range(10, 16)], "short": of_a_gemma(9, 3)}), encoding="utf-8")
    shared = ["integer_spec_large.py", "--weights", str(tmp_path), "--texts", str(tmp_path / "texts.json"), "--run", "1024", "--mix", "16", "--positions", "64"]
    kept = []
    closed = written_as_they_come.AsTheyCome.close
    monkeypatch.setattr(written_as_they_come.AsTheyCome, "close", lambda self: kept.append((self.large, sum(value.nbytes for value in self.small.values()), len(self.lying))) or closed(self))

    def ran(*more):
        monkeypatch.setattr(sys, "argv", [*shared, *more])
        integer_spec_large.main()
        return [line for line in capsys.readouterr().out.splitlines() if not line.startswith(("made in", "the texts read"))]

    both = ran("--out", str(tmp_path / "late.npz"))
    assert ran("--out", str(tmp_path / "early.npz"), "--written-from-kib", "1", "--step", "write") == both[:1]
    assert ran("--out", str(tmp_path / "early.npz"), "--written-from-kib", "1", "--step", "short") == both
    (late, held_late, lying_late), (early, held_early, lying_early) = kept
    assert (late, early) == (written_as_they_come.LARGE, 1024) and held_early < held_late and lying_early > lying_late
    with np.load(tmp_path / "late.npz") as one, np.load(tmp_path / "early.npz") as other:
        assert one.files != other.files and set(one.files) == set(other.files) and all(np.array_equal(one[key], other[key]) for key in one.files)


def test_a_large_model_whose_file_keeps_it_turned_is_written_as_a_small_one_is(tmp_path, monkeypatch, capsys):
    """The program that writes a model too large to hold whole, given a GGUF file that keeps its matrices turned
    with 2 bits a weight: its arrays are those ``whole_numbers`` gives of the same file (the file's own bytes,
    said to be kept turned, and what the file says of the turning). The turning is the file's, so a mixing of
    this program's own is not put on top of it: asked for one (as it is unless told otherwise), the run stops
    in words and leaves no file."""
    import gguf

    a_model_with_layers_of_two_kinds(tmp_path, value_heads=4, value_wide=32, width=128, feeds=256, kinds=["linear_attention"] * 3 + ["full_attention"])
    a_gguf_of_two_kinds(tmp_path, tmp_path / "turned.gguf", kinds={"": "F32"}, turned=(64, np.random.default_rng(5), packed_in_two_bits))
    texts = [tokens(150, seed) for seed in range(10, 16)]
    (tmp_path / "texts.json").write_text(json.dumps({"calibration": texts, "short": tokens(9, 3)}), encoding="utf-8")
    shared = ["integer_spec_large.py", "--gguf", str(tmp_path / "turned.gguf"), "--config", str(tmp_path / "config.json"), "--texts", str(tmp_path / "texts.json"), "--run", "32", "--step", "write"]
    monkeypatch.setattr(sys, "argv", [*shared, "--mix", "0", "--out", str(tmp_path / "large.npz")])
    integer_spec_large.main()
    capsys.readouterr()
    source = gguf.AsItsOriginal(gguf.opened(tmp_path / "turned.gguf"), json.loads((tmp_path / "config.json").read_text(encoding="utf-8")))
    torch.manual_seed(0)
    with torch.no_grad():
        want = integer_spec.whole_numbers(integer_model.Model(source), texts, run=32)[0]
    with np.load(tmp_path / "large.npz") as got:
        assert set(got.files) == set(want) and not [key for key in want if not np.array_equal(got[key], want[key])]
        assert got["values.turned"].tolist() == [64] and int(got["0.q.runs"][0]) == 5 and got["0.q.turned"].tolist() == [1] and got["embed.turned"].tolist() == [1]
    monkeypatch.setattr(sys, "argv", [*shared, "--out", str(tmp_path / "mixed.npz")])
    with pytest.raises(ValueError, match="the source keeps its matrices turned, a mixing of its own"):
        integer_spec_large.main()
    assert not (tmp_path / "mixed.npz").exists()
