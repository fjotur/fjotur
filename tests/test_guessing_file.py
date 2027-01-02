"""A model's layer for guessing as a pinned file: kept beside its whole-number file, downloaded before it, and never in
the way of the model's being served."""

import hashlib
import json
import pathlib

import pytest
from test_host_keep import WHOLE, Files, _until

from fjotur.host.keep import Keeper
from fjotur.models import catalog, pin

GUESSING = b"guessing numbers" * 100


def _entry(guessing=True):
    entry = {"layers": 2,
             "original": {"repo": "o/m", "revision": "a" * 40, "files": {}},
             "whole": {"path": "m.npz", "repo": "o/m-whole", "revision": "b" * 40, "size": len(WHOLE),
                       "sha256": hashlib.sha256(WHOLE).hexdigest()}}
    if guessing:
        entry["guessing"] = {"path": "m.guessing.npz", "repo": "o/m-whole", "revision": "c" * 40, "size": len(GUESSING),
                             "sha256": hashlib.sha256(GUESSING).hexdigest()}
    return entry


def _model(entry):
    return catalog.parse(json.dumps({"models": {"o/m": entry}}))["o/m"]


def test_the_layer_is_kept_where_the_engine_looks_for_it():
    pytest.importorskip("numpy")
    from fjotur.engines.whole.engine import guessing_beside

    shelf = catalog.Shelf(pathlib.Path("shelf"))
    model = _model(_entry())
    assert shelf.guessing(model) == guessing_beside(shelf.whole(model)) == pathlib.Path("shelf/whole/o--m.guessing.npz")


def test_the_layer_is_kept_beside_the_whole_number_file_and_comes_from_where_it_is_pinned(tmp_path):
    model, shelf = _model(_entry()), catalog.Shelf(tmp_path)
    assert model.guessing.path == "m.guessing.npz" and model.guessing_from == catalog.Origin("o/m-whole", "c" * 40)
    (wanted,) = catalog.needs(model, catalog.GUESSING, shelf, lambda origin: [origin])
    assert wanted.into == shelf.guessing(model) == tmp_path / "whole" / "o--m.guessing.npz"
    assert wanted.sources == (catalog.Origin("o/m-whole", "c" * 40),)
    with pytest.raises(ValueError, match="no layer for guessing"):
        catalog.needs(_model(_entry(guessing=False)), catalog.GUESSING, shelf, lambda origin: [])


def test_pinning_a_layer_or_another_leaves_the_model_the_same_to_the_pool():
    entry = _entry()
    with_one = _model(entry)
    entry["guessing"]["sha256"] = "e" * 64
    assert with_one.fingerprint == _model(entry).fingerprint == _model(_entry(guessing=False)).fingerprint


def test_a_layer_needs_a_whole_number_file_to_be_kept_beside():
    entry = _entry()
    del entry["whole"]
    with pytest.raises(ValueError, match="beside a whole-number file"):
        _model(entry)


def _keeper(tmp_path, source, entry):
    said = []
    models = catalog.parse(json.dumps({"models": {"o/m": entry}}))
    return Keeper(models, catalog.Shelf(tmp_path), lambda origin: [source], lambda folder: 10 * 2**30, say=said.append), said


def test_the_layer_comes_first_and_is_said_inside_the_whole_number_file_s_entry(tmp_path):
    source = Files({"m.npz": WHOLE, "m.guessing.npz": GUESSING})
    keeper, _ = _keeper(tmp_path, source, _entry())
    keeper.want_whole("o/m")
    _until(keeper, lambda: keeper.ready("o/m", catalog.WHOLE) and keeper.ready("o/m", catalog.GUESSING))
    assert source.asked == ["m.guessing.npz", "m.npz"]
    assert keeper.where("o/m", catalog.GUESSING).read_bytes() == GUESSING
    snap = keeper.snapshot()["o/m"]
    assert list(snap) == ["whole"] and snap["whole"]["state"] == "ready" and snap["whole"]["guessing"]["state"] == "ready"


class Nowhere(Files):
    def read(self, path, offset):
        if path not in self.files:
            self.asked.append(path)
            raise FileNotFoundError(path)
        return super().read(path, offset)


def test_a_layer_that_cannot_be_had_stops_nothing(tmp_path):
    source = Nowhere({"m.npz": WHOLE})  # the layer is nowhere
    keeper, said = _keeper(tmp_path, source, _entry())
    keeper.want_whole("o/m")
    _until(keeper, lambda: keeper.ready("o/m", catalog.WHOLE))
    assert keeper.ready("o/m", catalog.WHOLE) and not keeper.ready("o/m", catalog.GUESSING)
    snap = keeper.snapshot()["o/m"]
    assert list(snap) == ["whole"] and snap["whole"]["state"] == "ready" and snap["whole"]["guessing"]["state"] == "failed"
    assert any(line.startswith("DOWNLOAD FAILED o/m for the guessing") for line in said)


def test_a_model_without_a_layer_is_wanted_as_before(tmp_path):
    source = Files({"m.npz": WHOLE})
    keeper, _ = _keeper(tmp_path, source, _entry(guessing=False))
    keeper.want_whole("o/m")
    _until(keeper, lambda: keeper.ready("o/m", catalog.WHOLE))
    assert source.asked == ["m.npz"] and "guessing" not in keeper.snapshot()["o/m"]["whole"]


def test_pinning_writes_the_layer_beside_the_whole_number_file_and_keeps_how_conversations_are_written(tmp_path, monkeypatch):
    pytest.importorskip("numpy")  # what is pinned is looked into for a table read from the disk
    monkeypatch.setattr(pin, "original_files", lambda repo, revision: {})
    whole, layer, pinned = tmp_path / "m.npz", tmp_path / "layer.guessing.npz", tmp_path / "catalog.json"
    whole.write_bytes(WHOLE)
    layer.write_bytes(GUESSING)
    pinned.write_text(json.dumps({"models": {"o/m": {"layers": 2, "chat_format": "qwen4", "context": 8192, "coding": "recommended", "slow_without_card": True, "original": {}}}}))
    pin.main(["o/m", "--revision", "a" * 40, "--layers", "2", "--whole", str(whole), "--catalog", str(pinned),
              "--guessing", str(layer), "--guessing-path", "o--m.guessing.npz", "--guessing-repo", "o/m-whole",
              "--guessing-revision", "c" * 40])
    model = catalog.parse(pinned.read_text())["o/m"]
    assert model.chat_format == "qwen4" and model.context == 8192 and model.coding == "recommended"
    assert json.loads(pinned.read_text())["models"]["o/m"]["slow_without_card"] is True
    assert model.guessing == catalog.Pinned("o--m.guessing.npz", len(GUESSING), hashlib.sha256(GUESSING).hexdigest())
    assert model.guessing_from == catalog.Origin("o/m-whole", "c" * 40)
    with pytest.raises(SystemExit, match="give --whole too"):
        pin.main(["o/m", "--revision", "a" * 40, "--layers", "2", "--catalog", str(pinned), "--guessing", str(layer)])
    with pytest.raises(SystemExit, match="--guessing-repo needs --guessing-revision"):
        pin.main(["o/m", "--revision", "a" * 40, "--layers", "2", "--whole", str(whole), "--catalog", str(pinned),
                  "--guessing", str(layer), "--guessing-repo", "o/m-whole"])


def test_a_second_file_of_a_model_is_pinned_under_a_name_of_its_own_and_the_first_stays(tmp_path, monkeypatch):
    pytest.importorskip("numpy")  # what is pinned is looked into for a table read from the disk
    monkeypatch.setattr(pin, "original_files", lambda repo, revision: {})
    whole, pinned = tmp_path / "m.npz", tmp_path / "catalog.json"
    whole.write_bytes(WHOLE)
    first = {"layers": 2, "chat_format": "qwen4", "context": 8192, "original": {"repo": "o/m", "revision": "a" * 40, "files": {}}}
    pinned.write_text(json.dumps({"models": {"o/m": first}}))
    pin.main(["o/m", "--revision", "a" * 40, "--layers", "2", "--whole", str(whole), "--catalog", str(pinned), "--as", "o/m-4bit"])
    models = json.loads(pinned.read_text())["models"]
    assert models["o/m"] == first
    assert models["o/m-4bit"]["original"]["repo"] == "o/m" and "whole" in models["o/m-4bit"]
    assert catalog.parse(pinned.read_text())["o/m-4bit"].original == catalog.Origin("o/m", "a" * 40)
