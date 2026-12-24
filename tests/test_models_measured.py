"""What was measured of a whole-number file against its original is said of that file alone: it is kept with the
file's pin by its sha256, goes on the file's card in counts, and is never carried over to another file."""

import hashlib
import json

import pytest
from test_models_upload import REV, Source, Target, whole

from fjotur.models import catalog, pin, upload


def a_report(path, of, **changed):
    report = {"model": "o--m.npz", "sha256": of, "texts_sha256": "7" * 64, "texts": {str(n): {} for n in range(8)},
              "all positions": {"positions": 2400, "same": 2280, "apart_mean": 0.0123},
              "the last answers": {"positions": 900, "same": 846, "apart_mean": 0.02}} | changed
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_what_was_measured_is_kept_with_the_files_pin_and_leaves_the_model_the_same_to_the_pool(tmp_path, monkeypatch):
    pytest.importorskip("numpy")  # what is pinned is looked into for a table read from the disk
    monkeypatch.setattr(pin, "original_files", lambda repo, revision: {})
    path, size, sha = whole(tmp_path)
    pinned, flags = tmp_path / "catalog.json", ["o/m", "--revision", REV, "--layers", "2", "--whole", str(path)]
    pin.main([*flags, "--catalog", str(pinned)])
    before = catalog.parse(pinned.read_text(encoding="utf-8"))["o/m"]
    assert before.measured is None
    pin.main([*flags, "--catalog", str(pinned), "--measured", str(a_report(tmp_path / "found.json", sha))])
    model = catalog.parse(pinned.read_text(encoding="utf-8"))["o/m"]
    assert model.measured == catalog.Measured(sha, 8, "7" * 64, 2400, 2280, 0.0123, 900, 846)
    assert "original" not in json.loads(pinned.read_text(encoding="utf-8"))["models"]["o/m"]["whole"]["measured"]  # (the report did not say)
    # A report that says which weights read the texts as the original: kept with the counts, by the files' names and sizes.
    own = {"weights": "the original's own files", "files": {"model-00002-of-00002.safetensors": 12, "model-00001-of-00002.safetensors": 34}}
    pin.main([*flags, "--catalog", str(pinned), "--measured", str(a_report(tmp_path / "own.json", sha, original=own))])
    said = catalog.parse(pinned.read_text(encoding="utf-8"))["o/m"]
    read = catalog.ReadWith("the original's own files", (("model-00001-of-00002.safetensors", 34), ("model-00002-of-00002.safetensors", 12)))
    assert said.measured == catalog.Measured(sha, 8, "7" * 64, 2400, 2280, 0.0123, 900, 846, read) and said.fingerprint == before.fingerprint
    assert json.loads(pinned.read_text(encoding="utf-8"))["models"]["o/m"]["whole"]["measured"]["original"] == own
    assert pin.measured_of(tmp_path / "own.json", sha) == said.measured  # (the same read from the report as from the list: the files in one order)
    pin.main([*flags, "--catalog", str(pinned)])  # pinned again without the report: still said
    assert catalog.parse(pinned.read_text(encoding="utf-8"))["o/m"].measured.original == read
    pin.main([*flags, "--catalog", str(pinned), "--measured", str(tmp_path / "found.json")])  # (back to the first report, for what follows)
    assert model.fingerprint == before.fingerprint  # an app that has the record serves the pool of one that has not
    pin.main([*flags, "--catalog", str(pinned)])  # the same file pinned again: what was measured of it still is
    assert catalog.parse(pinned.read_text(encoding="utf-8"))["o/m"].measured == model.measured
    path.write_bytes(b"another integer model")  # another file: nothing was measured of it
    pin.main([*flags, "--catalog", str(pinned)])
    other = catalog.parse(pinned.read_text(encoding="utf-8"))["o/m"]
    assert other.measured is None and other.whole.sha256 != sha and other.fingerprint != model.fingerprint


def test_a_report_of_another_file_or_of_no_file_is_not_said_of_this_one(tmp_path, monkeypatch):
    pytest.importorskip("numpy")  # what is pinned is looked into for a table read from the disk
    monkeypatch.setattr(pin, "original_files", lambda repo, revision: {})
    path, size, sha = whole(tmp_path)
    flags = ["o/m", "--revision", REV, "--layers", "2", "--whole", str(path), "--catalog", str(tmp_path / "catalog.json")]
    with pytest.raises(SystemExit, match="not of this one"):
        pin.main([*flags, "--measured", str(a_report(tmp_path / "other.json", "e" * 64))])
    for missing in ("sha256", "texts_sha256"):
        with pytest.raises(SystemExit, match="does not say which file was read or which texts"):
            pin.main([*flags, "--measured", str(a_report(tmp_path / "none.json", sha, **{missing: None}))])
    assert not (tmp_path / "catalog.json").exists()  # nothing was pinned on the way to refusing
    with pytest.raises(SystemExit, match="--measured is of one"):
        pin.main(["o/m", "--revision", REV, "--layers", "2", "--catalog", str(tmp_path / "catalog.json"), "--measured", str(tmp_path / "other.json")])
    with pytest.raises(ValueError, match="not of this one"):
        upload.card("o/m", REV, "o--m.npz", size, sha, 1024, 64, measured=catalog.Measured("e" * 64, 8, "7" * 64, 2400, 2280, 0.0123, 900, 846))


def test_the_card_says_what_was_measured_of_the_file_or_that_nothing_was(tmp_path):
    path, size, sha = whole(tmp_path)
    measured = pin.measured_of(a_report(tmp_path / "found.json", sha), sha)
    with_it = upload.card("o/m", REV, path.name, size, sha, 1024, 64, measured=measured)
    said = " ".join(with_it.split())
    assert "the same 8 conversations" in said and "at 2,280 of 2,400 positions (95.0%)" in said and "at 846 of the 900 where the model would be writing its last answer (94.0%)" in said
    assert "0.0123 nats apart on average" in said and "has not been measured" not in said
    assert "Which weights read them as the original was not recorded." in said
    stand_in = {"weights": "a GGUF file's", "files": {"m-Q8_0.gguf": 99}}
    by_gguf = upload.card("o/m", REV, path.name, size, sha, 1024, 64, measured=pin.measured_of(a_report(tmp_path / "gguf.json", sha, original=stand_in), sha))
    assert "The weights that read them as the original: a GGUF file's (`m-Q8_0.gguf`)." in by_gguf and "not recorded" not in by_gguf
    without = upload.card("o/m", REV, path.name, size, sha, 1024, 64)
    assert "How often has not been measured for this file." in without and "positions" not in without and "nats" not in without
    assert "differs a little" not in with_it + without  # how near is said in counts, of this file, or not at all
    target = Target()
    upload.upload(target, Source(tmp_path), "o/m", REV, path, org="f", size=size, sha256=sha, run=1024, mix=64, workdir=tmp_path, measured=measured)
    assert dict(target.committed)["README.md"].decode() == with_it


def test_a_file_goes_up_measured_and_a_card_is_written_again_either_way(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    path = tmp_path / "o--m.npz"
    np.savez(path, **{"values.run": np.array([1024]), "values.mix": np.array([64])})
    sha, made = hashlib.sha256(path.read_bytes()).hexdigest(), []
    monkeypatch.setattr(upload, "HuggingFace", lambda token=None: None)
    monkeypatch.setattr(upload, "upload", lambda target, source, original, revision, whole, **said: made.append(said) or ("f/m-integer", "c" * 40))
    monkeypatch.setattr(upload, "recard", lambda target, source, original, revision, name, **said: made.append(said) or ("f/m-integer", "d" * 40))
    flags = ["o/m", "--revision", REV, "--whole", str(path)]
    with pytest.raises(SystemExit):  # neither said: argparse refuses
        upload.main(flags)
    with pytest.raises(SystemExit, match="not of this one"):
        upload.main([*flags, "--offered", "--measured", str(a_report(tmp_path / "other.json", "e" * 64))])
    with pytest.raises(SystemExit, match="goes up with what was measured"):  # a new file does not go up unmeasured
        upload.main([*flags, "--offered", "--not-measured"])
    with pytest.raises(SystemExit):  # whether a release offers the model is said each time
        upload.main([*flags, "--measured", str(a_report(tmp_path / "found.json", sha))])
    assert made == []
    upload.main([*flags, "--offered", "--measured", str(a_report(tmp_path / "found.json", sha))])
    upload.main([*flags, "--offered", "--not-measured", "--card-only"])  # one already there: its card stops saying how near it is
    upload.main([*flags, "--offered", "--measured", str(tmp_path / "found.json"), "--card-only", "--message", "Model card: what was measured against the original"])
    assert [said["measured"] for said in made] == [pin.measured_of(tmp_path / "found.json", sha), None, pin.measured_of(tmp_path / "found.json", sha)]
    upload.main([*flags, "--not-offered", "Not in a release yet.", "--not-measured", "--card-only"])
    assert [said["not_offered"] for said in made] == [None, None, None, "Not in a release yet."]
    assert made[2]["message"] == "Model card: what was measured against the original" and made[0]["measured"].same == 2280
